# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Time stock TensorRT-LLM on LongTraceRL batch 0 using a saved vLLM flash run.

Pass the historical flash results directory and a new output directory.
Use the rc5 launcher with mpirun -n 2 for TP2. For diagnostics use
--profile-decode to run eight full prompts, eight answers each, exactly
512 tokens per answer, and collect sparse iteration statistics.
"""
import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from transformers import AutoTokenizer
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig


async def collect_batch(engine, keys, inputs, params, directory, diagnostics):
    """Use the same native submissions as LLM.generate and observe finished groups."""
    async def receive(index, future):
        return index, await future

    started = time.monotonic()
    tasks = [asyncio.create_task(receive(i, engine.generate_async(
        ids, sampling_params=p, cache_salt=key, streaming=False)))
        for i, (key, ids, p) in enumerate(zip(keys, inputs, params, strict=True))]
    last_completion = 0.0
    completed = 0
    total_tokens = 0
    with ((directory / "completions.jsonl").open("x") as log,
          (directory / "outputs.jsonl").open("x") as output):
        pending = set(tasks)
        next_stats = started + 2
        while pending:
            timeout = max(0, next_stats - time.monotonic()) if diagnostics else None
            ready, pending = await asyncio.wait(pending, timeout=timeout,
                                                return_when=asyncio.FIRST_COMPLETED)
            for task in ready:
                i, result = task.result()
                last_completion = time.monotonic() - started
                assert len(result.outputs) == params[i].n
                lengths = [len(o.token_ids) for o in result.outputs]
                reasons = [str(o.finish_reason) for o in result.outputs]
                for j, sample in enumerate(result.outputs):
                    if params[i].ignore_eos:
                        assert lengths[j] == params[i].max_tokens
                    print(json.dumps(dict(id=keys[i], sample_index=j,
                                          token_ids=list(sample.token_ids),
                                          finish_reason=reasons[j])), file=output)
                output.flush()
                total_tokens += sum(lengths)
                record = dict(seconds=last_completion, id=keys[i], submitted_index=i,
                              output_lengths=lengths, finish_reasons=reasons)
                print(json.dumps(record), file=log, flush=True)
                completed += 1
                print(f"Finished {completed} of {len(tasks)} groups; "
                      f"{keys[i]} returned {sum(lengths)} tokens", flush=True)
            if diagnostics and (time.monotonic() >= next_stats or not pending):
                with (directory / "iterations.jsonl").open("a") as stats:
                    for row in engine.get_stats(timeout=0):
                        print(json.dumps(row), file=stats)
                next_stats = time.monotonic() + 2
    return total_tokens, last_completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared", action="store_true", help="Enable single-token shared prefix")
    parser.add_argument("--smoke", action="store_true", help="Check dispatch after warmup and exit")
    parser.add_argument("--profile-decode", action="store_true", help="Fixed-work decode diagnostic")
    parser.add_argument("--observe", action="store_true", help="Sample iteration stats during natural generation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    m = json.loads((args.reference / "manifest.json").read_text())
    timing = json.loads((args.reference / "batch_000001.timing.json").read_text())
    source = Path(m["input_folder"]) / "batch_000001.jsonl"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == timing["input_sha256"]
    model = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + m["model"].replace("/", "--")) / "snapshots" / m["revision"]
    tok = AutoTokenizer.from_pretrained(model)
    keys, inputs, params = [], [], []
    with (args.reference / "batch_000001.jsonl").open() as stream:
        reference = {(r["id"], r["sample_index"]): (r["sample_seed"], r["prompt_tokens"])
                     for line in stream if (r := json.loads(line))}
    for line in source.read_text().splitlines():
        r = json.loads(line)
        key = r["id"]
        ids = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True, return_dict=False)
        assert tok.get_vocab()["<think>"] in ids[-8:]
        seed = reference[key, 0][0]
        for i in range(8):
            assert reference[key, i] == (seed + i, len(ids))
        inputs.append(ids)
        keys.append(key)
        params.append(SamplingParams(n=8, temperature=m["temperature"], top_p=m["top_p"], top_k=0,
                                     seed=seed, max_tokens=m["max_tokens"], detokenize=False,
                                     stop_token_ids=m["stop_token_ids"]))
    assert len(keys) == 32 and len(set(keys)) == 32
    if args.shared:
        from tensorrt_llm._torch.attention.backends.fmha import sampling_shared_prefix
        assert sampling_shared_prefix.MIN_Q_LEN == 1
        assert os.environ["TLLM_FMHA_LIBS"] == "+sampling_shared_prefix"
    else:
        assert not os.environ.get("TLLM_FMHA_LIBS")
    if args.profile_decode:
        keys, inputs = keys[:8], inputs[:8]
        params = [SamplingParams(n=8, temperature=p.temperature, top_p=p.top_p,
                                 top_k=0, seed=p.seed, max_tokens=512, ignore_eos=True,
                                 stop_token_ids=[], detokenize=False) for p in params[:8]]
    (args.output / "settings.json").write_text(json.dumps(dict(reference_manifest=m, backend="TRTLLM", kv_limit_tokens=1262112,
        source_sha256=timing["input_sha256"], speculative=False, shared=args.shared, smoke=args.smoke,
        profile_decode=args.profile_decode, prompts=len(keys), answer_cap=params[0].max_tokens,
        max_groups=os.environ.get("TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS"),
        profiler_window=os.environ.get("TLLM_PROFILE_START_STOP")), indent=2))
    with LLM(model=str(model), dtype="bfloat16", tensor_parallel_size=2, max_batch_size=256,
             enable_iter_perf_stats=args.smoke or args.profile_decode or args.observe,
             iter_perf_stats_interval=8 if args.profile_decode else 64 if args.observe else 1,
             return_perf_metrics=args.smoke or args.profile_decode or args.observe,
             max_num_tokens=8192, max_seq_len=m["max_model_len"], enable_chunked_prefill=True,
             kv_cache_config=KvCacheConfig(tokens_per_block=16, max_tokens=1262112,
                                           free_gpu_memory_fraction=0.95, enable_block_reuse=True)) as engine:
        warm = engine.generate([71]*4096, SamplingParams(n=8, temperature=1.0, top_p=1.0, top_k=0, max_tokens=8, ignore_eos=True, seed=103),
                               cache_salt="warmup", use_tqdm=False)
        assert [len(o.token_ids) for o in warm.outputs] == [8]*8
        if args.smoke:
            assert args.shared
            engine.get_stats()
            outputs = engine.generate(inputs[0][:8192], SamplingParams(
                n=8, temperature=1.0, top_p=1.0, top_k=0, max_tokens=32,
                seed=params[0].seed, ignore_eos=True, detokenize=False),
                cache_salt="shared-smoke", use_tqdm=False)
            assert [len(o.token_ids) for o in outputs.outputs] == [32] * 8
            records = engine.get_stats()
            counters = [row["sharedPrefixAttnStats"] for row in records if "sharedPrefixAttnStats" in row]
            (args.output / "dispatch.json").write_text(json.dumps(counters, indent=2))
            assert counters and counters[-1]["sharedRequestSteps"] > 0, "No shared dispatch evidence"
            print("SMOKE PASSED", counters[-1], flush=True)
            return
        if args.profile_decode or args.observe:
            engine.get_stats(timeout=0)
        print("START measured batch", flush=True)
        total, seconds = asyncio.run(collect_batch(
            engine, keys, inputs, params, args.output, args.profile_decode or args.observe))
        summary = dict(seconds=seconds, answers=len(keys)*8, output_tokens=total, output_tokens_per_second=total/seconds)
        (args.output / "timing.json").write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)


if __name__ == "__main__":
    main()
