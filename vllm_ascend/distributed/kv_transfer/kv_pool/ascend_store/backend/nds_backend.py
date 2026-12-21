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

"""Local NVMe KV storage with the NDS file layout."""

import errno
import hashlib
import math
import mmap
import os
import resource
import threading
import uuid
from abc import abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import logger

from .base import Backend, require_aligned_batch_results
from .nds_file import PAGE_SIZE, decode_tail, encode_tail, tail_offset

_MAX_DEPTH = 1024
_MAX_IO_BYTES = 0x7FFFF000
_MAX_IOV = 65536
_MAX_RANGES = 8192
_SECTOR = 512
_DIRECT = os.O_DIRECT | os.O_CLOEXEC


@dataclass(frozen=True)
class NdsConfig:
    storage_dir: str
    io_depth: int = 128
    completion_batch: int = 8
    io_timeout_sec: float = 60.0
    use_registered_mem: bool = True
    verify_tail_on_get: bool = False

    @classmethod
    def from_extra_config(cls, config):
        config = config or {}
        if config.get("use_layerwise"):
            raise ValueError("Local file backends require use_layerwise=False")
        directory = config.get("nds_storage_dir")
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError("nds_storage_dir must be a non-empty path")
        depth = config.get("nds_io_depth", cls.io_depth)
        batch = config.get("nds_completion_batch", cls.completion_batch)
        timeout = config.get("nds_io_timeout_sec", cls.io_timeout_sec)
        if type(depth) is not int or not 1 <= depth <= _MAX_DEPTH:
            raise ValueError(f"nds_io_depth must be in [1, {_MAX_DEPTH}]")
        if type(batch) is not int or not 1 <= batch <= depth:
            raise ValueError("nds_completion_batch must be in [1, nds_io_depth]")
        if type(timeout) not in (int, float) or not math.isfinite(timeout):
            raise ValueError("nds_io_timeout_sec must be finite")
        registered = config.get("nds_use_registered_mem", cls.use_registered_mem)
        verify = config.get("nds_verify_tail_on_get", cls.verify_tail_on_get)
        if not isinstance(registered, bool) or not isinstance(verify, bool):
            raise ValueError("nds_use_registered_mem and nds_verify_tail_on_get must be booleans")
        return cls(os.path.abspath(directory), depth, batch, timeout, registered, verify)


def _check(operation, result):
    if result:
        raise OSError(abs(result), f"nds.{operation} failed ({result})")


def _validate_vectors(addrs, sizes):
    if not addrs or len(addrs) != len(sizes):
        raise ValueError("invalid NDS vector count")
    for addr, size in zip(addrs, sizes):
        if addr <= 0 or size <= 0 or (addr | size) % _SECTOR:
            raise ValueError("NDS addresses and lengths must be positive and 512-byte aligned")


@dataclass
class _ThreadIO:
    page: mmap.mmap
    ctx: Any = None


@dataclass
class _Transfer:
    index: int
    path: str
    addrs: list[int]
    sizes: list[int]
    offset: int
    temp: str | None = None
    fd: int = -1

    def close(self):
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            os.close(fd)


class _NdsSchedulerClient:
    """Non-layerwise lookups use the rank-zero worker via LookupKeyClient."""

    def close(self) -> None:
        pass


class NdsFileBackend(Backend):
    """Common on-disk format and file lifecycle for direct and host-staged transfers."""

    _lock = threading.Lock()
    _max_io_bytes = _MAX_IO_BYTES

    def __init__(self, parallel_config, lazy_init=False, extra_config=None):
        self.config = config = NdsConfig.from_extra_config(extra_config)
        self.storage_dir = config.storage_dir
        self._tmp = os.path.join(self.storage_dir, ".tmp")
        os.makedirs(self._tmp, exist_ok=True)
        for shard in range(256):
            os.makedirs(os.path.join(self.storage_dir, f"{shard:02x}"), exist_ok=True)
        self._active = False

        self.device_id = torch.npu.current_device()
        tp = parallel_config.tensor_parallel_size
        pp = parallel_config.pipeline_parallel_size
        pcp = getattr(parallel_config, "prefill_context_parallel_size", 1)
        dcp = getattr(parallel_config, "decode_context_parallel_size", 1)
        rank = parallel_config.rank
        self._ranks = dict(
            tp_rank=rank % tp,
            tp_size=tp,
            pp_rank=rank // (tp * pcp) % pp,
            pp_size=pp,
            dcp_rank=rank % tp % dcp,
            pcp_rank=rank // tp % pcp,
        )
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        self.max_open_fds = max(config.io_depth, min(soft // 2, _MAX_DEPTH))
        self.fs_dio_align = max(PAGE_SIZE, os.statvfs(self.storage_dir).f_bsize)
        self._local = threading.local()
        self._threads: list[_ThreadIO] = []
        self._initialize(extra_config or {})

    @abstractmethod
    def _initialize(self, extra_config):
        """Initialize the worker transport and mark it active."""

    @abstractmethod
    def _new_context(self):
        """Create one queue per submitting thread."""

    @abstractmethod
    def _destroy(self, io):
        """Drain pending transfers before releasing the queue."""

    @abstractmethod
    def _transfer_payload(self, ctx, fds, addrs, sizes, write):
        """Return a byte count or negative errno for each file."""

    def _submit(self, io: _ThreadIO, items: list[_Transfer], write: bool) -> list[int]:
        try:
            results = self._transfer_payload(
                io.ctx,
                [item.fd for item in items],
                [item.addrs for item in items],
                [item.sizes for item in items],
                write,
            )
            results = require_aligned_batch_results(type(self).__name__, [item.path for item in items], results)
        except Exception:
            self._destroy(io)
            raise
        if -errno.ETIMEDOUT in results:
            self._destroy(io)
        return results

    def _unregister(self):
        pass

    def _release(self):
        pass

    @classmethod
    def create_scheduler_client(cls, parallel_config) -> _NdsSchedulerClient:
        return _NdsSchedulerClient()

    def set_device(self):
        if self._active:
            torch.npu.set_device(self.device_id)

    def _key_to_path(self, key):
        digest = hashlib.sha256(key.encode()).hexdigest()
        return os.path.join(self.storage_dir, digest[:2], digest + ".nds")

    def exists(self, keys: list[str]) -> list[int]:
        return [int(os.path.exists(self._key_to_path(key))) for key in keys]

    def _thread_io(self) -> _ThreadIO:
        io = getattr(self._local, "io", None)
        if io is None:
            io = self._local.io = _ThreadIO(mmap.mmap(-1, PAGE_SIZE))
            with self._lock:
                self._threads.append(io)
        if io.ctx is None:
            io.ctx = self._new_context()
        return io

    @abstractmethod
    def _pad_vectors(self, addrs, sizes, padding, write, slot):
        """Account for padding on the device or in host memory."""

    def _open(self, index, key, addrs, sizes, write, slot) -> _Transfer | None:
        path = self._key_to_path(key)
        if write and os.path.exists(path):
            return None
        _validate_vectors(addrs, sizes)
        payload = sum(sizes)
        offset = tail_offset(payload)
        if offset > self._max_io_bytes or offset % self.fs_dio_align:
            raise ValueError(f"unsupported KV payload length {offset}, limit {self._max_io_bytes}")
        if offset > payload:
            addrs, sizes = self._pad_vectors(addrs, sizes, offset - payload, write, slot)
        if len(addrs) > _MAX_IOV:
            raise ValueError("too many NDS vectors")
        item = _Transfer(index, path, addrs, sizes, offset)
        if write:
            item.temp = os.path.join(self._tmp, uuid.uuid4().hex + ".tmp")
            item.fd = os.open(item.temp, _DIRECT | os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        else:
            item.fd = os.open(path, _DIRECT | os.O_RDONLY)
        return item

    def _finish(self, item: _Transfer, page: mmap.mmap, key: str, sizes: list[int]) -> None:
        if item.temp is not None:
            page[:] = encode_tail(key, sizes, self._ranks)
            if os.pwrite(item.fd, page, item.offset) != PAGE_SIZE:
                raise OSError(errno.EIO, "short NDS metadata write")
            item.close()
            os.replace(item.temp, item.path)
            item.temp = None
        elif self.config.verify_tail_on_get:
            if (
                os.fstat(item.fd).st_size != item.offset + PAGE_SIZE
                or os.preadv(item.fd, [page], item.offset) != PAGE_SIZE
            ):
                raise OSError(errno.EIO, "invalid NDS file length")
            decode_tail(page[:], key, sizes)

    def _transfer(self, keys, addrs, sizes, *, write):
        if not self._active or len(keys) != len(addrs) or len(keys) != len(sizes):
            raise ValueError("invalid file batch or inactive backend")
        codes = [0] * len(keys)
        for start in range(0, len(keys), self.max_open_fds):
            items = []
            try:
                for i in range(start, min(start + self.max_open_fds, len(keys))):
                    try:
                        item = self._open(i, keys[i], addrs[i], sizes[i], write, len(items))
                        if item is not None:
                            items.append(item)
                    except (OSError, ValueError) as exc:
                        logger.warning("KV file open failed for %s: %s", keys[i], exc)
                        codes[i] = -(getattr(exc, "errno", None) or errno.EINVAL)
                if not items:
                    continue
                io = self._thread_io()
                for item, result in zip(items, self._submit(io, items, write)):
                    i = item.index
                    if result != item.offset:
                        logger.warning("KV file transfer for %s returned %d, expected %d", keys[i], result, item.offset)
                        codes[i] = result if result < 0 else -errno.EIO
                        continue
                    try:
                        self._finish(item, io.page, keys[i], sizes[i])
                    except (OSError, ValueError) as exc:
                        logger.warning("KV file metadata failed for %s: %s", keys[i], exc)
                        codes[i] = -(getattr(exc, "errno", None) or errno.EIO)
            finally:
                for item in items:
                    try:
                        item.close()
                    except OSError:
                        logger.exception("KV file close failed for %s", item.path)
                    if item.temp:
                        try:
                            os.unlink(item.temp)
                        except OSError:
                            logger.exception("KV file cleanup failed for %s", item.temp)
        return codes

    def put(self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]) -> bool:
        """Return success only if all keys are already present or published."""
        try:
            return not any(self._transfer(keys, addrs, sizes, write=True))
        except Exception:
            logger.exception("KV file write batch failed")
            return False

    def get(self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]) -> list[int] | None:
        """Return zero or negative errno per key, or None on a batch error."""
        try:
            return self._transfer(keys, addrs, sizes, write=False)
        except Exception:
            logger.exception("KV file read batch failed")
            return None

    def close(self) -> None:
        """Drain contexts before releasing registered memory and the process fd."""
        if not self._active:
            return
        self._active = False
        # Run every cleanup even when a context close reports an error.
        with ExitStack() as cleanup:
            cleanup.callback(self._release)
            for io in self._threads:
                cleanup.callback(io.page.close)
            cleanup.callback(self._unregister)
            for io in self._threads:
                cleanup.callback(self._destroy, io)


class NdsBackend(NdsFileBackend):
    """Publish immutable files shared by all local ranks in one cache namespace."""

    # The XDS library has one registration table and device fd per process.
    _users = 0

    def _initialize(self, extra_config):
        try:
            import nds
        except ImportError as exc:
            raise ImportError("Install the XDS nds binding with pip install -e /path/to/xds/file_p2p") from exc
        if not hasattr(nds, "io_batch_rw"):
            raise ImportError("Rebuild the XDS nds binding with io_batch_rw support")
        self._nds = nds
        self._ranges: list[tuple[int, int]] = []
        self._pad = None
        with self._lock:
            if not NdsBackend._users:
                _check("init", nds.init())
            NdsBackend._users += 1
            self._active = True
        try:
            fd = os.open(self.storage_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                _check("register_fs", nds.register_fs([fd]))
            finally:
                os.close(fd)
        except Exception:
            self.close()
            raise

    def register_buffer(self, ptrs: list[int], lengths: list[int]) -> None:
        """Register cache storage and padding for the worker lifetime."""
        if not self._active:
            raise RuntimeError("NDS data plane is inactive")
        _validate_vectors(ptrs, lengths)
        if self._pad is not None:
            raise RuntimeError("NDS buffers already registered")
        ranges = sorted(zip(ptrs, lengths))
        if len(ranges) + 1 > _MAX_RANGES or any(a + n > b for (a, n), (b, _) in zip(ranges, ranges[1:])):
            raise ValueError("too many or overlapping NDS memory ranges")
        # Keep the zero page separate from concurrent read destinations.
        pad = torch.zeros((self.max_open_fds + 1) * PAGE_SIZE, dtype=torch.uint8, device=f"npu:{self.device_id}")
        torch.npu.current_stream().synchronize()
        if self.config.use_registered_mem:
            ranges.append((pad.data_ptr(), pad.numel()))
            _check("register_mem", self._nds.register_mem(ranges))
            self._ranges = ranges
        self._pad = pad

    def _pad_vectors(self, addrs, sizes, padding, write, slot):
        pad_addr = self._pad.data_ptr() + (0 if write else slot + 1) * PAGE_SIZE
        return [*addrs, pad_addr], [*sizes, padding]

    def _new_context(self):
        ctx = self._nds.io_new_ctx(self.config.io_depth)
        if isinstance(ctx, int) and ctx < 0:
            _check("io_new_ctx", ctx)
        return ctx

    def _destroy(self, io):
        if io.ctx is not None:
            ctx, io.ctx = io.ctx, None
            _check("io_destroy_ctx", self._nds.io_destroy_ctx(ctx))

    def _transfer_payload(self, ctx, fds, addrs, sizes, write):
        nds = self._nds
        config = self.config
        return nds.io_batch_rw(
            ctx,
            nds.NDS_IO_OP_PWRITE if write else nds.NDS_IO_OP_PREAD,
            fds,
            [0] * len(fds),
            addrs,
            sizes,
            rw_flags=nds.NDS_IO_F_REGISTERED_MEM if config.use_registered_mem else 0,
            io_depth=config.io_depth,
            completion_batch=config.completion_batch,
            timeout_sec=config.io_timeout_sec,
        )

    def _unregister(self):
        if self._ranges:
            _check("unregister_mem", self._nds.unregister_mem(self._ranges))
            self._ranges.clear()
        self._pad = None

    def _release(self):
        with self._lock:
            NdsBackend._users -= 1
            if not NdsBackend._users:
                _check("exit", self._nds.exit())
