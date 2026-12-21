# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from tests.e2e.nightly.scripts.bench_ascend_store import measure, sample


def output(cached):
    return SimpleNamespace(
        num_cached_tokens=cached,
        metrics=SimpleNamespace(first_token_latency=0.1, first_token_ts=1.0, last_token_ts=1.5),
        outputs=[SimpleNamespace(token_ids=[1, 2, 3])],
    )


@pytest.mark.parametrize("backend", ["none", "nds", "libaio"])
def test_burst(backend, capsys):
    args = SimpleNamespace(backend=backend, concurrency=[2], iterations=1, prefix_tokens=128, suffix_tokens=32)
    llm = MagicMock()
    llm.get_tokenizer.return_value.encode.return_value = list(range(256))
    hits = 0 if backend == "none" else args.prefix_tokens
    llm.generate.side_effect = [[output(n), output(n)] for n in (0, hits, 0, hits)]
    measure(llm, object(), args)
    assert llm.reset_prefix_cache.call_args_list == [call(reset_connector=False)] * 4
    prompts = [batch.args[0][0]["prompt_token_ids"] for batch in llm.generate.call_args_list]
    assert prompts[0][:128] != prompts[2][:128] == prompts[3][:128]
    assert prompts[2][128:] != prompts[3][128:]
    cold, reuse = map(json.loads, capsys.readouterr().out.splitlines())
    assert cold["requests"] == reuse["requests"] == 2
    assert cold["cached_tokens"]["max"] == 0
    assert reuse["cached_tokens"]["min"] == hits
    assert reuse["ttft_ms"]["p95"] == 100
    assert reuse["tpot_ms"]["mean"] == 250


def test_unexpected_cache_hit_or_miss():
    with pytest.raises(RuntimeError, match="cache reuse"):
        sample(output(0), True)
    with pytest.raises(RuntimeError, match="cache reuse"):
        sample(output(128), False)
