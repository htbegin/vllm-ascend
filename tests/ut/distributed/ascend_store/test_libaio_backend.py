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

import ctypes
import errno
import importlib.util
import mmap
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.test_pool_scheduler import make_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import nds_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.libaio_backend import LibaioBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.nds_file import decode_tail
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

PARALLEL = SimpleNamespace(rank=0, tensor_parallel_size=1, pipeline_parallel_size=1)


@pytest.fixture
def config(tmp_path, monkeypatch):
    torch = MagicMock()
    torch.npu.current_device.return_value = 0
    monkeypatch.setattr(nds_backend, "torch", torch)
    return {
        "backend": "libaio",
        "nds_storage_dir": str(tmp_path),
        "nds_io_depth": 3,
        "nds_completion_batch": 2,
        "nds_verify_tail_on_get": True,
        "libaio_host_buffer_mib": 1,
        "libaio_copy_batch": 3,
    }


def test_scheduler_and_layerwise(config, monkeypatch):
    monkeypatch.setitem(sys.modules, "ascend_store_libaio", None)
    monkeypatch.setitem(sys.modules, "nds", None)
    cfg = make_config("kv_both", config)
    scheduler = KVPoolScheduler(cfg, False)
    scheduler.store_scheduler.close()
    assert not nds_backend.torch.npu.mock_calls
    with pytest.raises(ValueError, match="use_layerwise"):
        KVPoolScheduler(cfg, True)
    with pytest.raises(ValueError, match="use_layerwise"):
        KVPoolWorker.__new__(KVPoolWorker)._init_kv_transfer_config(cfg, config, True, None)
    with pytest.raises(ImportError, match="ascend_store_libaio"):
        LibaioBackend(PARALLEL, extra_config=config)


@pytest.mark.parametrize(
    "name,value", [("libaio_host_buffer_mib", 0), ("libaio_copy_batch", 1025), ("libaio_copy_batch", True)]
)
def test_config(config, name, value):
    with pytest.raises(ValueError, match=name):
        LibaioBackend(PARALLEL, extra_config=config | {name: value})


def test_context_recovery(config, monkeypatch):
    native = MagicMock()
    monkeypatch.setitem(sys.modules, "ascend_store_libaio", native)
    monkeypatch.setitem(sys.modules, "nds", None)
    store = LibaioBackend(PARALLEL, extra_config=config)
    store.register_buffer([4096], [8192])
    ctx = native.Context.return_value
    ctx.transfer.side_effect = [[-errno.ETIMEDOUT], RuntimeError("copy failed"), []]
    try:
        for _ in range(3):
            assert not store.put(["key"], [[4096]], [[512]])
            assert store.exists(["key"]) == [0]
        assert not list((Path(store.storage_dir) / ".tmp").iterdir())
        assert native.Context.call_count == ctx.close.call_count == 3
        native.Context.assert_called_with(0, 3, 2, 60.0, 1 << 20, 3, [(4096, 8192)])
        assert ctx.transfer.call_args.args[1:] == ([[4096]], [[512]], True)
    finally:
        store.close()


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    """Link the real Linux libaio queue with a host-only ACL copy stub."""
    pybind11 = pytest.importorskip("pybind11")
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    build = tmp_path_factory.mktemp("libaio")
    probe = subprocess.run(
        [compiler, "-x", "c++", "-", "-laio", "-o", str(build / "probe")],
        input="#include <libaio.h>\nint main() {}\n",
        text=True,
        capture_output=True,
    )
    if probe.returncode:
        pytest.skip("libaio development files unavailable")
    here = Path(__file__).resolve().parent
    source = here.parents[3] / "csrc/ascend_store_libaio/libaio.cpp"
    library = build / "ascend_store_libaio.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I" + str(here / "libaio_stub"),
            "-I" + pybind11.get_include(),
            "-I" + sysconfig.get_path("include"),
            str(source),
            "-laio",
            "-o",
            str(library),
        ],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("ascend_store_libaio", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_direct_roundtrip(config, native, monkeypatch):
    monkeypatch.setitem(sys.modules, "ascend_store_libaio", native)
    monkeypatch.setitem(sys.modules, "nds", None)
    store = LibaioBackend(PARALLEL, extra_config=config)
    keys = [f"key{i}" for i in range(8)]
    with mmap.mmap(-1, 2 * len(keys) * 4096) as data:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
        half = len(data) // 2
        store.register_buffer([ptr, ptr + half], [half, half])
        addrs = [[ptr + i * 4096, ptr + half + i * 4096] for i in range(len(keys))]
        sizes = [[512, 1024 + (i % 2) * 512] for i in range(len(keys))]
        for i in range(len(keys)):
            data[i * 4096 : (i + 1) * 4096] = bytes([i + 1]) * 4096
            data[half + i * 4096 : half + (i + 1) * 4096] = bytes([i + 11]) * 4096
        try:
            assert store.put(keys, addrs, sizes)
            for i, key in enumerate(keys):
                raw = Path(store._key_to_path(key)).read_bytes()
                expected = bytes([i + 1]) * 512 + bytes([i + 11]) * sizes[i][1]
                assert raw[:4096] == expected.ljust(4096, b"\0")
                assert decode_tail(raw[4096:], key, sizes[i])["num_vectors"] == 2
            data[:] = bytes(len(data))
            assert store.get(keys, addrs, sizes) == [0] * len(keys)
            for i, (a, b) in enumerate(addrs):
                assert data[a - ptr : a - ptr + 4096] == (bytes([i + 1]) * 512).ljust(4096, b"\0")
                assert data[b - ptr : b - ptr + 4096] == (bytes([i + 11]) * sizes[i][1]).ljust(4096, b"\0")
            Path(store._key_to_path(keys[1])).write_bytes(b"")
            data[:] = bytes(len(data))
            assert store.get(keys[:3], addrs[:3], sizes[:3]) == [0, -errno.EIO, 0]
            assert data[4096:8192] == bytes(4096)
            assert not store.put(["bad"], [[ptr + len(data)]], [[512]])
            assert store.exists(["bad"]) == [0]
        finally:
            store.close()


def test_partial_submit_and_staging_limit(native, tmp_path):
    with mmap.mmap(-1, 8192) as data, (tmp_path / "file").open("w+b") as file:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
        for buffer_size in (4096, 12288):
            ctx = native.Context(0, 3, 2, 1, buffer_size, 3, [(ptr, len(data))])
            try:
                fds = [file.fileno(), -1, file.fileno()]
                assert ctx.transfer(fds, [[ptr]] * 3, [[512]] * 3, True) == [4096, -errno.EBADF, 4096]
                if buffer_size == 4096:
                    with pytest.raises(ValueError, match="libaio_host_buffer_mib"):
                        ctx.transfer(fds[:1], [[ptr]], [[8192]], True)
            finally:
                ctx.close()
