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

"""Host-staged comparison for the NDS file backend."""

from .nds_backend import NdsFileBackend, _validate_vectors

_MIB = 1 << 20
_DEFAULT_HOST_MIB = 64
_DEFAULT_COPY_BATCH = 64
_MAX_COPY_BATCH = 1024


class LibaioBackend(NdsFileBackend):
    """Use Linux AIO for files and synchronous ACL batches for HBM transfers."""

    def _initialize(self, extra_config):
        host_mib = extra_config.get("libaio_host_buffer_mib", _DEFAULT_HOST_MIB)
        self._copy_batch = extra_config.get("libaio_copy_batch", _DEFAULT_COPY_BATCH)
        if type(host_mib) is not int or host_mib <= 0:
            raise ValueError("libaio_host_buffer_mib must be a positive integer")
        if type(self._copy_batch) is not int or not 1 <= self._copy_batch <= _MAX_COPY_BATCH:
            raise ValueError(f"libaio_copy_batch must be in [1, {_MAX_COPY_BATCH}]")
        try:
            import ascend_store_libaio
        except ImportError as exc:
            raise ImportError("Build the optional backend with pip install ./csrc/ascend_store_libaio") from exc
        self._context = ascend_store_libaio.Context
        self._host_bytes = host_mib * _MIB
        self._max_io_bytes = min(self._max_io_bytes, self._host_bytes)
        self._ranges: list[tuple[int, int]] = []
        self._active = True

    def register_buffer(self, ptrs: list[int], lengths: list[int]) -> None:
        """Keep the worker's HBM bounds for validation before raw ACL copies."""
        if not self._active or self._ranges:
            raise RuntimeError("libaio backend is closed or already registered")
        _validate_vectors(ptrs, lengths)
        ranges = sorted(zip(ptrs, lengths))
        if any(a + n > b for (a, n), (b, _) in zip(ranges, ranges[1:])):
            raise ValueError("overlapping KV memory ranges")
        self._ranges = ranges

    def _new_context(self):
        if not self._ranges:
            raise RuntimeError("register KV buffers before libaio transfers")
        return self._context(
            self.device_id,
            self.config.io_depth,
            self.config.completion_batch,
            self.config.io_timeout_sec,
            self._host_bytes,
            self._copy_batch,
            self._ranges,
        )

    def _pad_vectors(self, addrs, sizes, padding, write, slot):
        # The native queue zeroes the host tail and copies only actual KV bytes.
        return addrs, sizes

    def _destroy(self, io):
        if io.ctx is not None:
            ctx, io.ctx = io.ctx, None
            ctx.close()

    def _transfer_payload(self, ctx, fds, addrs, sizes, write):
        return ctx.transfer(fds, addrs, sizes, write)
