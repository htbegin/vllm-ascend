# SPDX-License-Identifier: Apache-2.0
"""Measure colocated prefill/decode latency with cold and reused KV prefixes."""

import argparse
import json
import random
import statistics
import tempfile


def summarize(samples):
    result = {"requests": len(samples)}
    cached, ttft, tpot = zip(*samples)
    result["cached_tokens"] = {"min": min(cached), "max": max(cached), "mean": statistics.mean(cached)}
    for name, values in (("ttft_ms", ttft), ("tpot_ms", tpot)):
        percentiles = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
        result[name] = {
            "mean": statistics.mean(values),
            "p50": percentiles[49],
            "p95": percentiles[94],
            "p99": percentiles[98],
        }
    return result


def sample(output, expect_hit):
    cached = output.num_cached_tokens or 0
    if (cached > 0) != expect_hit:
        raise RuntimeError(f"Unexpected cache reuse ({cached} tokens, expected hit={expect_hit})")
    metrics = output.metrics
    intervals = len(output.outputs[0].token_ids) - 1
    if intervals < 1 or not metrics or metrics.first_token_latency <= 0:
        raise RuntimeError("Need request metrics and at least two generated tokens")
    tpot = (metrics.last_token_ts - metrics.first_token_ts) / intervals
    return cached, metrics.first_token_latency * 1000, tpot * 1000


def measure(llm, sampling, args):
    vocab = llm.get_tokenizer().encode(
        "A wide range of input tokens helps generate distinct KV cache blocks for each request.",
        add_special_tokens=False,
    )
    for concurrency in args.concurrency:
        rng = random.Random(concurrency)
        samples = {"cold": [], "reuse": []}
        for trial in range(args.iterations + 1):
            prefixes = [rng.choices(vocab, k=args.prefix_tokens) for _ in range(concurrency)]
            for phase, rows in samples.items():
                if not llm.reset_prefix_cache(reset_connector=False):
                    raise RuntimeError("Could not clear local prefix cache")
                prompts = [
                    {"prompt_token_ids": prefix + rng.choices(vocab, k=args.suffix_tokens)} for prefix in prefixes
                ]
                outputs = llm.generate(prompts, sampling, use_tqdm=False)
                hits = phase == "reuse" and args.backend != "none"
                batch = [sample(output, hits) for output in outputs]
                if trial:  # Discard the first pair, including lazy I/O context creation.
                    rows.extend(batch)
        for phase, rows in samples.items():
            print(json.dumps({**vars(args), "concurrency": concurrency, "phase": phase, **summarize(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--storage-dir", required=True)
    parser.add_argument("--backend", choices=("none", "nds", "libaio"), required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--prefix-tokens", type=int, default=2048)
    parser.add_argument("--suffix-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--load-async", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--io-depth", type=int, default=8)
    parser.add_argument("--completion-batch", type=int, default=1)
    parser.add_argument("--host-buffer-mib", type=int, default=256)
    parser.add_argument("--copy-batch", type=int, default=64)
    args = parser.parse_args()
    if (
        min(*args.concurrency, args.iterations, args.prefix_tokens) < 1
        or args.suffix_tokens < 0
        or args.output_tokens < 2
    ):
        parser.error("Use positive concurrency, iterations and prefix length, nonnegative suffix and >=2 output tokens")

    from vllm import LLM, SamplingParams

    sampling = SamplingParams(temperature=0, ignore_eos=True, max_tokens=args.output_tokens)
    with tempfile.TemporaryDirectory(dir=args.storage_dir) as directory:
        options = {}
        if args.backend != "none":
            extra = {
                "backend": args.backend,
                "lookup_rpc_port": "0",
                "nds_storage_dir": directory,
                "nds_io_depth": args.io_depth,
                "nds_completion_batch": args.completion_batch,
                "use_layerwise": False,
                "load_async": args.load_async,
            }
            if args.backend == "libaio":
                extra.update(libaio_host_buffer_mib=args.host_buffer_mib, libaio_copy_batch=args.copy_batch)
            options["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": extra,
            }
        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tp,
            pipeline_parallel_size=args.pp,
            enable_prefix_caching=True,
            disable_log_stats=False,
            **options,
        )
        try:
            measure(llm, sampling, args)
        finally:
            llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
