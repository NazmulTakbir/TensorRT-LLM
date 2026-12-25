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
Use CUDA_VISIBLE_DEVICES=2,3 and launch the driver once with mpirun -n 1.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from transformers import AutoTokenizer
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared", action="store_true", help="Enable single-token shared prefix")
    parser.add_argument("--smoke", action="store_true", help="Check dispatch after warmup and exit")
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
    (args.output / "settings.json").write_text(json.dumps(dict(reference_manifest=m, backend="TRTLLM", kv_limit_tokens=1262112,
        source_sha256=timing["input_sha256"], speculative=False, shared=args.shared, smoke=args.smoke), indent=2))
    with LLM(model=str(model), dtype="bfloat16", tensor_parallel_size=2, max_batch_size=256,
             enable_iter_perf_stats=args.smoke, return_perf_metrics=args.smoke,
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
        print("START measured batch", flush=True)
        start = time.monotonic()
        results = engine.generate(inputs, params, cache_salt=keys)
        seconds = time.monotonic() - start
        total = 0
        with (args.output / "outputs.jsonl").open("x") as out:
            assert len(results) == 32
            for key, result in zip(keys, results):
                assert len(result.outputs) == 8
                for i, sample in enumerate(result.outputs):
                    ids = list(sample.token_ids)
                    total += len(ids)
                    out.write(json.dumps(dict(id=key, sample_index=i, token_ids=ids, finish_reason=str(sample.finish_reason))) + "\n")
        summary = dict(seconds=seconds, answers=256, output_tokens=total, output_tokens_per_second=total/seconds)
        (args.output / "timing.json").write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)


if __name__ == "__main__":
    main()
