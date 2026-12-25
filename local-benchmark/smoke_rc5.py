"""Exercise stock generation or n-sample shared-prefix dispatch on a local checkpoint."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--shared", action="store_true")
    args = parser.parse_args()
    if args.shared:
        os.environ["TLLM_FMHA_LIBS"] = "+sampling_shared_prefix,+flash_attn4_generation"
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig, NGramDecodingConfig

    kwargs = {}
    if args.shared:
        kwargs.update(
            speculative_config=NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=3,
                                                    is_keep_all=True, is_use_oldest=True, is_public_pool=True),
            disable_overlap_scheduler=True,
        )
    prompt = ("Count by writing the numbers 1 2 3 4 5 6 7 8.\n" * 24 if args.shared
              else "The largest planet in our solar system is")
    n = 8 if args.shared else 1
    with LLM(model=str(args.checkpoint), dtype="bfloat16", max_seq_len=2048,
             max_batch_size=8, max_num_tokens=2048, enable_iter_perf_stats=True, return_perf_metrics=True,
             kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.15, enable_block_reuse=True,
                                           use_kv_cache_manager_v2=True), **kwargs) as engine:
        result = engine.generate([prompt], SamplingParams(n=n, max_tokens=24, temperature=0.8,
                                                          seed=103, ignore_eos=args.shared))
        assert len(result[0].outputs) == n and all(o.token_ids for o in result[0].outputs)
        print("OUTPUT", [(len(o.token_ids), o.text[:100]) for o in result[0].outputs], flush=True)
        if args.shared:
            stats = engine.get_stats()
            if not stats and os.environ.get("TLLM_WORKER_USE_SINGLE_PROCESS") == "1":
                # rc5's local worker retains records outside the public stats queue.
                worker = engine._executor
                stats = [worker._stats_serializer(row) for row in worker.fetch_stats()]
            counters = []
            for row in stats:
                if isinstance(row, tuple):
                    row = row[1]
                if hasattr(row, "to_dict"):
                    row = row.to_dict()
                if isinstance(row, str):
                    row = json.loads(row)
                if isinstance(row, dict) and "sharedPrefixAttnStats" in row:
                    counters.append(row["sharedPrefixAttnStats"])
            assert counters, "No shared-prefix counters returned"
            latest = counters[-1]
            print("SHARED_PREFIX", json.dumps(latest), flush=True)
            assert latest["sharedRequestSteps"] > 0, "Zero measured shared-prefix steps"


if __name__ == "__main__":
    main()
