#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""NDS KV file layout. All header integers are little endian."""

import itertools
import json
import struct
import time
import zlib

PAGE_SIZE = 4096
_MAGIC = b"NDSKV001"
_VERSION = 1
_HEADER = struct.Struct("<8sIIQQI")
_CRC = struct.Struct("<I")
_BODY_OFFSET = _HEADER.size + _CRC.size


def tail_offset(payload: int) -> int:
    return (payload + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE


def _pattern(sizes: list[int]) -> list[list[int]]:
    return [[size, sum(1 for _ in run)] for size, run in itertools.groupby(sizes)]


def encode_tail(key: str, sizes: list[int], ranks: dict[str, int]) -> bytes:
    """Encode the original (unpadded) vector layout and writer identity."""
    model, _, suffix = key.partition("@dcp:")
    parts = suffix.split("@")
    fields = dict(part.split(":", 1) for part in parts[1:-1] if ":" in part)
    metadata = {
        **ranks,
        "key": key,
        "model_name": model,
        "chunk_hash": parts[-1],
        "head_or_tp_rank": int(fields.get("head_or_tp_rank", ranks["tp_rank"])),
        "kv_cache_group_id": int(fields.get("group", 0)),
        "cache_role": fields.get("cache_role", ""),
        "cache_family": fields.get("cache_family", ""),
        "num_vectors": len(sizes),
        "vector_size_pattern": _pattern(sizes),
        "created_ts": time.time(),
    }
    body = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False).encode()
    if len(body) > PAGE_SIZE - _BODY_OFFSET:
        raise ValueError("NDS metadata exceeds the 4 KiB tail")
    payload = sum(sizes)
    header = _HEADER.pack(_MAGIC, _VERSION, 0, payload, tail_offset(payload), len(body))
    return (header + _CRC.pack(zlib.crc32(header + body)) + body).ljust(PAGE_SIZE, b"\0")


def decode_tail(page: bytes, key: str, sizes: list[int]) -> dict:
    """Verify a tail against the requested key and scatter-gather layout."""
    if len(page) != PAGE_SIZE:
        raise ValueError("short NDS tail")
    magic, version, flags, payload, offset, length = _HEADER.unpack_from(page)
    if (
        (magic, version, flags) != (_MAGIC, _VERSION, 0)
        or payload != sum(sizes)
        or offset != tail_offset(payload)
        or length > PAGE_SIZE - _BODY_OFFSET
    ):
        raise ValueError("invalid NDS header")
    body = page[_BODY_OFFSET : _BODY_OFFSET + length]
    if zlib.crc32(page[: _HEADER.size] + body) != _CRC.unpack_from(page, _HEADER.size)[0]:
        raise ValueError("NDS metadata CRC mismatch")
    metadata = json.loads(body)
    if (
        not isinstance(metadata, dict)
        or metadata.get("key") != key
        or metadata.get("num_vectors") != len(sizes)
        or metadata.get("vector_size_pattern") != _pattern(sizes)
    ):
        raise ValueError("NDS key or vector layout mismatch")
    return metadata
