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

import errno
import mmap
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.test_kv_transfer import FakeTokenDatabase
from tests.ut.distributed.ascend_store.test_pool_scheduler import make_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import nds_backend as backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.nds_backend import NdsBackend, NdsConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.nds_file import decode_tail
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVCacheStoreRecvingThread,
    record_failed_blocks,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

KEY = "model@dcp:0@head_or_tp_rank:0@pp_rank:1@group:2@cache_role:kv@cache_family:mla@abc"
ADDR = [4096, 8192]
SIZE = [512, 512]


def emulate_io(ctx, opcode, fds, offsets, addrs_list, sizes_list, **kwargs):
    results = []
    for fd, offset, sizes in zip(fds, offsets, sizes_list):
        with mmap.mmap(-1, sum(sizes)) as data:
            if opcode == 1:
                data[:1024] = b"x" * 1024
                results.append(os.pwrite(fd, data, offset))
            else:
                results.append(os.preadv(fd, [data], offset))
                assert data[:1024] == b"x" * 1024
    return results


@pytest.fixture
def config(tmp_path):
    return {"backend": "nds", "nds_storage_dir": str(tmp_path), "nds_verify_tail_on_get": True}


@pytest.fixture
def nds(monkeypatch):
    api = MagicMock(NDS_IO_OP_PREAD=0, NDS_IO_OP_PWRITE=1, NDS_IO_F_REGISTERED_MEM=1)
    for name in ("init", "exit", "register_mem", "unregister_mem", "register_fs", "io_destroy_ctx"):
        getattr(api, name).return_value = 0
    api.io_new_ctx.side_effect = lambda depth: object()
    api.io_batch_rw.side_effect = emulate_io
    monkeypatch.setitem(sys.modules, "nds", api)
    torch = MagicMock()
    torch.npu.current_device.return_value = 3
    torch.zeros.return_value.data_ptr.return_value = 65536
    torch.zeros.return_value.numel.return_value = 4096 * 1025
    monkeypatch.setattr(backend, "torch", torch)
    return api


def worker(config, rank=3):
    parallel = SimpleNamespace(rank=rank, tensor_parallel_size=2, pipeline_parallel_size=2)
    store = NdsBackend(parallel, extra_config=config)
    store.register_buffer([4096], [8192])
    return store


@pytest.fixture
def store(nds, config):
    instance = worker(config)
    yield instance
    instance.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {"nds_storage_dir": ""},
        {"nds_io_depth": 0},
        {"nds_io_depth": 1025},
        {"nds_io_depth": True},
        {"nds_completion_batch": 129},
        {"nds_completion_batch": 0},
        {"nds_io_timeout_sec": float("nan")},
        {"nds_io_timeout_sec": float("inf")},
        {"nds_verify_tail_on_get": "false"},
        {"use_layerwise": True},
    ],
)
def test_config(config, invalid):
    with pytest.raises(ValueError):
        NdsConfig.from_extra_config(config | invalid)


def test_scheduler(config, nds):
    with pytest.raises(ValueError, match="nds_storage_dir"):
        NdsBackend(None)
    cfg = make_config("kv_both", config)
    with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient") as lookup:
        scheduler = KVPoolScheduler(cfg, False)
        lookup.return_value.lookup.return_value = 0
        request = SimpleNamespace(request_id="req", prompt_token_ids=list(range(32)), block_hashes=[b"h0", b"h1"])
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        lookup.return_value.lookup.assert_called_once()
    scheduler.store_scheduler.close()
    assert not list(Path(config["nds_storage_dir"]).iterdir())
    assert not backend.torch.npu.mock_calls
    assert not nds.mock_calls
    with pytest.raises(ValueError, match="use_layerwise"):
        KVPoolScheduler(cfg, True)
    with pytest.raises(ValueError, match="use_layerwise"):
        KVPoolWorker.__new__(KVPoolWorker)._init_kv_transfer_config(cfg, config, True, None)


def test_file_layout(store, nds):
    assert store.put([KEY], [ADDR], [SIZE])
    args = nds.io_batch_rw.call_args
    assert args.args[4:] == ([[4096, 8192, 65536]], [[512, 512, 3072]])
    assert args.kwargs == dict(rw_flags=1, io_depth=128, completion_batch=8, timeout_sec=60)
    assert store.put([KEY], [ADDR], [SIZE])
    assert nds.io_batch_rw.call_count == 1
    path = Path(store._key_to_path(KEY))
    data = path.read_bytes()
    assert len(data) == 8192
    assert data[:4096] == b"x" * 1024 + bytes(3072)
    assert data[4096:4104] == b"NDSKV001"
    meta = decode_tail(data[4096:], KEY, SIZE)
    assert meta["tp_rank"] == meta["pp_rank"] == 1
    assert meta["head_or_tp_rank"] == 0
    assert meta["kv_cache_group_id"] == 2
    assert meta["cache_family"] == "mla"
    assert meta["vector_size_pattern"] == [[512, 2]]
    assert store.get([KEY], [ADDR], [SIZE]) == [0]
    assert store.get([KEY], [[4096]], [[1024]]) == [-errno.EIO]
    with path.open("r+b") as out:
        out.seek(4096 + 36)
        out.write(bytes([data[4096 + 36] ^ 1]))
    assert store.get([KEY], [ADDR], [SIZE]) == [-errno.EIO]


def test_errors_and_recycle(store, nds, tmp_path):
    keys = ["a", "b", "c"]
    assert store.put(keys, [ADDR] * 3, [SIZE] * 3)
    nds.io_batch_rw.side_effect = [[4096, -errno.EFAULT, 512], [-errno.ETIMEDOUT], [4096], RuntimeError(), [1]]
    result = store.get(["a", "missing", "b", "c"], [ADDR] * 4, [SIZE] * 4)
    assert result == [0, -errno.ENOENT, -errno.EFAULT, -errno.EIO]
    assert record_failed_blocks([2, 3, 4, 5], result) == {3, 4, 5}
    assert store.get(["a"], [ADDR], [SIZE]) == [-errno.ETIMEDOUT]
    nds.io_destroy_ctx.assert_called_once()
    assert store.get(["a"], [ADDR], [SIZE]) == [0]
    assert nds.io_new_ctx.call_count == 2
    assert store.get(["a"], [ADDR], [SIZE]) is None
    assert not store.put(["new"], [ADDR], [SIZE])
    assert store.exists(["new"]) == [0]
    assert not list((tmp_path / ".tmp").iterdir())


def test_alignment_and_chunking(store, nds):
    assert not store.put([KEY], [[4097]], [[512]])
    assert not store.put([KEY], [[4096]], [[513]])
    store.max_open_fds = 3
    keys = list("abcdefg")
    assert store.put(keys, [[4096]] * 7, [[4096]] * 7)
    assert [len(call.args[2]) for call in nds.io_batch_rw.call_args_list] == [3, 3, 1]
    assert nds.io_batch_rw.call_args.args[5] == [[4096]]


def test_no_registration_or_tail(config, nds):
    instance = worker(config | {"nds_use_registered_mem": False, "nds_verify_tail_on_get": False})
    try:
        assert instance.put([KEY], [ADDR], [SIZE])
        with patch.object(os, "preadv", wraps=os.preadv) as read:
            assert instance.get([KEY], [ADDR], [SIZE]) == [0]
            assert read.call_count == 1
        assert nds.io_batch_rw.call_args.kwargs["rw_flags"] == 0
    finally:
        instance.close()
    nds.register_mem.assert_not_called()
    nds.unregister_mem.assert_not_called()


def test_concurrent_io_and_shutdown(store, nds):
    assert store.put([KEY], [ADDR], [SIZE])
    barrier = threading.Barrier(3)

    def run(operation, key):
        store.set_device()
        barrier.wait(timeout=5)
        return operation([key], [ADDR], [SIZE])

    with ThreadPoolExecutor(2) as pool:
        reader = pool.submit(run, store.get, KEY)
        writer = pool.submit(run, store.put, "other")
        barrier.wait(timeout=5)
        assert store.exists([KEY]) == [1]
        assert reader.result() == [0] and writer.result()
    assert len({call.args[0] for call in nds.io_batch_rw.call_args_list}) == 3
    store.close()
    store.close()
    assert [c[0] for c in nds.mock_calls[-5:]] == ["io_destroy_ctx"] * 3 + ["unregister_mem", "exit"]


def _publish(config, barrier, rank):
    instance = worker(config, rank)
    try:
        barrier.wait(timeout=5)
        assert instance.put([KEY], [ADDR], [SIZE])
    finally:
        instance.close()


def test_shared_files(config, nds, tmp_path):
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(2)
    writers = [ctx.Process(target=_publish, args=(config, barrier, rank)) for rank in (2, 3)]
    for process in writers:
        process.start()
    for process in writers:
        process.join(timeout=10)
        assert process.exitcode == 0
    reader = worker(config, 0)
    try:
        assert reader.exists([KEY]) == [1]
        assert reader.get([KEY], [ADDR], [SIZE]) == [0]
        assert not list((tmp_path / ".tmp").iterdir())
    finally:
        reader.close()


def test_receive_finishes_on_exception(store, nds):
    db = FakeTokenDatabase()
    db.set_group_buffers({0: [4096]}, {0: [4096]}, {0: [4096]}, group_num_layers={0: 1})
    receiver = KVCacheStoreRecvingThread(store, db, 16, 0)
    req = ReqMeta(
        req_id="load",
        token_len_chunk=32,
        block_ids=[1, 2],
        block_hashes=[b"h0", b"h1"],
        load_spec=LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=True, token_len=32),
    )
    receiver.request_queue.put(req)
    with (
        patch.object(store, "_submit", side_effect=RuntimeError) as submit,
        patch.object(store, "_key_to_path", return_value=os.path.join(store.storage_dir, "block")),
    ):
        Path(store.storage_dir, "block").touch()
        receiver._handle_request(req)
    submit.assert_called_once()
    assert receiver.get_and_clear_finished_requests() == {"load"}
    assert receiver._invalid_block_ids == {1, 2}


def test_process_lifetime_and_failed_init(config, nds):
    first = worker(config)
    second = NdsBackend(SimpleNamespace(rank=0, tensor_parallel_size=1, pipeline_parallel_size=1), extra_config=config)
    first.close()
    nds.exit.assert_not_called()
    nds.init.assert_called_once()
    second.close()
    nds.exit.assert_called_once()
    nds.register_fs.return_value = -errno.EOPNOTSUPP
    with pytest.raises(OSError, match="register_fs"):
        worker(config)
    assert nds.exit.call_count == 2


def test_short_tail_and_batch_failure_cleanup(store, nds, tmp_path):
    with patch.object(os, "pwrite", return_value=1):
        nds.io_batch_rw.side_effect = [[4096], RuntimeError()]
        assert not store.put([KEY], [ADDR], [SIZE])
        assert not store.put([KEY], [ADDR], [SIZE])
    assert store.exists([KEY]) == [0]
    assert not list((tmp_path / ".tmp").iterdir())


def test_single_submission_above_depth(config, nds):
    instance = worker(config | {"nds_io_depth": 2, "nds_completion_batch": 1})
    try:
        assert instance.put(list("abcde"), [ADDR] * 5, [SIZE] * 5)
        nds.io_batch_rw.assert_called_once()
        assert nds.io_batch_rw.call_args.kwargs["io_depth"] == 2
    finally:
        instance.close()


def test_register_rejects_invalid_ranges(config, nds):
    instance = NdsBackend(
        SimpleNamespace(rank=0, tensor_parallel_size=1, pipeline_parallel_size=1), extra_config=config
    )
    try:
        for ptrs, sizes in (([4097], [512]), ([4096], [511]), ([4096, 4608], [1024, 512]), ([4096], [])):
            with pytest.raises(ValueError):
                instance.register_buffer(ptrs, sizes)
        nds.register_mem.assert_not_called()
    finally:
        instance.close()


def test_close_after_context_error(store, nds):
    assert store.put([KEY], [ADDR], [SIZE])
    nds.io_destroy_ctx.return_value = -errno.EIO
    with pytest.raises(OSError, match="io_destroy_ctx"):
        store.close()
    nds.unregister_mem.assert_called_once()
    nds.exit.assert_called_once()
