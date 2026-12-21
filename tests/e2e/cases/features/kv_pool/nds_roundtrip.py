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

"""Manual NPU test. Run with --model MODEL --storage-dir MOUNT [--tp 4]."""

import argparse
import json
import multiprocessing
import tempfile
from pathlib import Path


def generate(model, tp, pp, directory, mode, backend="nds"):
    # Initialize vLLM in a fresh process so each run releases all worker HBM.
    from vllm import LLM, SamplingParams

    options = {}
    if mode != "baseline":
        options["kv_transfer_config"] = {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "backend": backend,
                "lookup_rpc_port": "0",
                "nds_storage_dir": str(directory / mode),
                "nds_verify_tail_on_get": True,
                "use_layerwise": False,
                "load_async": mode == "async",
            },
        }
    sampling = SamplingParams(temperature=0, max_tokens=16)
    llm = LLM(model=model, tensor_parallel_size=tp, pipeline_parallel_size=pp, enable_prefix_caching=True, **options)
    try:
        _verify_generation(llm, sampling, tp, pp, directory, mode)
    finally:
        # Signal workers before multiprocessing tries to join them at child exit.
        llm.llm_engine.engine_core.shutdown()


def _verify_generation(llm, sampling, tp, pp, directory, mode):
    prompt = "The first five prime numbers are 2, 3, 5, 7 and 11. " * 128 + "List the next five primes."
    cold = llm.generate([prompt], sampling)[0]
    if mode == "baseline":
        (directory / "baseline.json").write_text(json.dumps(list(cold.outputs[0].token_ids)))
        return
    expected = json.loads((directory / "baseline.json").read_text())
    assert list(cold.outputs[0].token_ids) == expected
    assert llm.reset_prefix_cache(reset_connector=False)
    warm = llm.generate([prompt], sampling)[0]
    assert warm.num_cached_tokens and warm.num_cached_tokens > 0
    assert list(warm.outputs[0].token_ids) == expected
    files = list((directory / mode).glob("*/*.nds"))
    assert files
    for path in files:
        with path.open("rb") as stream:
            stream.seek(-4096, 2)
            page = stream.read(4096)
        assert page[:8] == b"NDSKV001"
        meta = json.loads(page[40 : 40 + int.from_bytes(page[32:36], "little")])
        assert meta["key"] and 0 <= meta["tp_rank"] < tp and 0 <= meta["pp_rank"] < pp
    print(f"{mode} passed with {warm.num_cached_tokens} cached tokens and {len(files)} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nds", "libaio"), default="nds")
    parser.add_argument("--model", required=True)
    parser.add_argument("--storage-dir", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    args = parser.parse_args()
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(dir=args.storage_dir) as tmp:
        for mode in ("baseline", "sync", "async"):
            child = ctx.Process(target=generate, args=(args.model, args.tp, args.pp, Path(tmp), mode, args.backend))
            child.start()
            child.join()
            if child.exitcode:
                raise RuntimeError(f"{mode} failed with exit code {child.exitcode}")


if __name__ == "__main__":
    main()
