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

"""Compare rc5 shared-prefix attention and suffix speculation on a prepared TP2 batch."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REVISIONS = {
    "Qwen/Qwen3-4B-Thinking-2507": "768f209d9ea81521153ed38c47d515654e938aea",
    "THU-KEG/LongTraceRL-4B": "3a120724a791112fafede5badd4eb73bfda93b98",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "144afc2f379b542fdd4e85a1fcd5e1f79112d95d",
    "THU-KEG/LongTraceRL-30B": "88c56e67a7a18544bf90a155772a62b3bebd377b",
}
SAMPLES = 8
ROOT = Path(__file__).resolve().parents[1]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Prepared LongTraceRL or LongRLVR JSONL")
    parser.add_argument("output", type=Path, nargs="?", help="New results directory")
    parser.add_argument("--model", choices=REVISIONS, default="Qwen/Qwen3-4B-Thinking-2507")
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--max-groups", type=int, help="Shared groups per step (rc5 default 8)")
    attention.add_argument("--native", action="store_true", help="Use default attention libraries")
    parser.add_argument(
        "--drafts", default="auto", help="auto (default), 0 (off), or a fixed depth"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check inputs and configuration on CPU")
    mode.add_argument("--smoke", action="store_true", help="Check dispatch with two short prompts")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_groups is not None and args.max_groups < 1:
        parser.error("--max-groups must be positive")
    if args.drafts != "auto":
        if not args.drafts.isdecimal():
            parser.error("--drafts must be auto or a nonnegative integer")
        args.drafts = int(args.drafts)
    if not args.batch.is_file():
        parser.error(f"Missing batch {args.batch}")
    if not args.check and (args.output is None or args.output.exists()):
        parser.error("Supply a new output directory")
    return args


def _launch(args: argparse.Namespace) -> None:
    # Both the MPI workers and the driver must see the same settings before import.
    for key in list(os.environ):
        if key == "TLLM_FMHA_LIBS" or key.startswith(
            ("TLLM_SAMPLING_SHARED_PREFIX_", "TLLM_FLASH_ATTN4_GENERATION_")
        ):
            del os.environ[key]
    if not args.native:
        os.environ["TLLM_FMHA_LIBS"] = "+sampling_shared_prefix,+flash_attn4_generation"
        if args.max_groups is not None:
            os.environ["TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS"] = str(args.max_groups)
        if args.drafts in (0, 1, 2):
            os.environ["TLLM_SAMPLING_SHARED_PREFIX_ALLOW_SHORT_QUERIES"] = "1"
    if args.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return
    process = subprocess.run(
        [
            "mpirun",
            "-n",
            "2",
            "--oversubscribe",
            "trtllm-llmapi-launch",
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            *sys.argv[1:],
        ],
        check=False,
    )
    if process.returncode:
        raise SystemExit(process.returncode)
    # A worker can fail at shutdown after the leader has saved its measurements.
    timing = args.output / "timing.json"
    (args.output / "timing.pending.json").rename(timing)
    print("RESULT", timing.read_text())


def _inputs(batch: Path, model: Path, smoke: bool) -> tuple[dict, list, list, list]:
    from transformers import AutoTokenizer

    manifest = json.loads((batch.parent / "manifest.json").read_text())
    namespace = manifest["dataset"]
    cap, context = {"LongTraceRL": (32000, 262144), "LongRLVR": (4096, 131072)}[
        namespace.split("/")[0]
    ]
    source = batch.read_bytes()
    rows = [json.loads(line) for line in source.splitlines()]
    keys = [row["id"] for row in rows]
    if (
        len(keys) != manifest["batch_size"]
        or len(set(keys)) != len(keys)
        or not all(key.startswith(namespace + "/") for key in keys)
    ):
        raise ValueError(f"Expected a complete batch of distinct prompts from {namespace}")
    if smoke:
        rows, keys = rows[:2], keys[:2]
        cap, context = 48, 4096
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    think = tokenizer.get_vocab()["<think>"]
    inputs, seeds = [], []
    digest = hashlib.sha256()
    for row, key in zip(rows, keys, strict=True):
        tokens = tokenizer.apply_chat_template(
            row["messages"],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=True,
        )
        if smoke:
            tokens = tokens[-2048:]
        if think not in tokens[-8:] or len(tokens) + cap > context:
            raise ValueError(f"Unexpected thinking template or prompt length for {key}")
        seed = int.from_bytes(hashlib.sha256(f"103:{key}".encode()).digest()[:7], "big")
        digest.update(json.dumps([key, seed, tokens], separators=(",", ":")).encode())
        inputs.append(tokens)
        seeds.append(seed)
    workload = dict(
        source=str(batch.resolve()),
        input_sha256=hashlib.sha256(source).hexdigest(),
        prompt_and_seed_sha256=digest.hexdigest(),
        prompts=len(inputs),
        n=SAMPLES,
        prompt_tokens=sum(map(len, inputs)),
        cap=cap,
        max_model_len=context,
    )
    return workload, keys, inputs, seeds


def _save(
    output: Path,
    keys: list[str],
    results: list,
    seconds: float,
    stats: list,
    warmup: dict,
    args: argparse.Namespace,
) -> None:
    total = drafted = accepted = 0
    with (output / "outputs.jsonl").open("x") as stream:
        for key, result in zip(keys, results, strict=True):
            if len(result.outputs) != SAMPLES:
                raise RuntimeError(f"Incomplete group {key}")
            for sample in result.outputs:
                tokens = list(sample.token_ids)
                if not tokens or (args.smoke and len(tokens) != 48):
                    raise RuntimeError(f"Unexpected response length for {key}")
                total += len(tokens)
                spec = sample.request_perf_metrics.speculative_decoding
                drafted += spec.total_draft_tokens
                accepted += spec.total_accepted_draft_tokens
                record = dict(
                    id=key,
                    sample_index=sample.index,
                    total_tokens=len(tokens),
                    token_ids=tokens,
                    finish_reason=str(sample.finish_reason),
                )
                print(json.dumps(record, separators=(",", ":")), file=stream)
    with (output / "iterations.jsonl").open("x") as stream:
        for row in stats:
            print(json.dumps(row, separators=(",", ":")), file=stream)
    last = next(
        (
            row["sharedPrefixAttnStats"]
            for row in reversed(stats)
            if row.get("sharedPrefixAttnStats")
        ),
        {},
    )
    sharing = {key: value - warmup.get(key, 0) for key, value in last.items()}
    if not args.native and sharing.get("sharedRequestSteps", 0) <= 0:
        raise RuntimeError("No measured shared attention. Inspect iterations.jsonl.")
    if (args.drafts == 0) != (drafted == 0):
        raise RuntimeError("Draft counters disagree with the requested policy")
    metrics = dict(
        seconds=seconds,
        answers=len(keys) * SAMPLES,
        output_tokens=total,
        output_tokens_per_second=total / seconds,
        draft_tokens=drafted,
        accepted_tokens=accepted,
        sharing=sharing,
        warmup_sharing=warmup,
        smoke=args.smoke,
    )
    (output / "timing.pending.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main() -> None:
    args = _arguments()
    if not args.worker:
        _launch(args)
        if not args.check:
            return

    from tensorrt_llm import LLM, SamplingParams, __version__
    from tensorrt_llm._torch.attention.backends import trtllm
    from tensorrt_llm._torch.attention.backends.fmha import sampling_shared_prefix as lib
    from tensorrt_llm._torch.speculative import suggest_spec_config
    from tensorrt_llm.llmapi import AutoDecodingConfig, KvCacheConfig, SADecodingConfig

    for module in (trtllm, lib):
        if not Path(module.__file__).resolve().is_relative_to(ROOT):
            raise RuntimeError("Run via local-benchmark/with_rc5.sh to load this checkout")
    lib.check_env()
    revision = REVISIONS[args.model]
    model = (
        Path(os.environ["HF_HUB_CACHE"])
        / ("models--" + args.model.replace("/", "--"))
        / "snapshots"
        / revision
    )
    workload, keys, inputs, seeds = _inputs(args.batch, model, args.smoke)
    eos = json.loads((model / "generation_config.json").read_text())["eos_token_id"]
    params = [
        SamplingParams(
            n=SAMPLES,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            seed=seed,
            max_tokens=workload["cap"],
            stop_token_ids=eos,
            ignore_eos=args.smoke,
            detokenize=False,
            return_perf_metrics=True,
        )
        for seed in seeds
    ]
    spec = None
    if args.drafts == "auto":
        spec = AutoDecodingConfig()
    elif args.drafts:
        spec = SADecodingConfig(
            max_draft_len=args.drafts, max_matching_ngram_size=5, enable_global_pool=True
        )
    kv = KvCacheConfig(
        tokens_per_block=16,
        free_gpu_memory_fraction=0.95,
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
    )
    engine_args = dict(
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_batch_size=16 if args.smoke else 256,
        max_num_tokens=8192,
        max_seq_len=workload["max_model_len"],
        enable_chunked_prefill=True,
        enable_iter_perf_stats=True,
        iter_perf_stats_interval=1 if args.smoke else 16,
        return_perf_metrics=True,
    )
    resolved = suggest_spec_config(engine_args["max_batch_size"]) if args.drafts == "auto" else spec
    settings = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        version=__version__,
        devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        tune_nccl_symmetric=os.getenv("TRTLLM_AR_TUNE_NCCL_SYMMETRIC", "1"),
        smoke=args.smoke,
        model=args.model,
        revision=revision,
        workload=workload,
        engine=engine_args,
        libs=os.getenv("TLLM_FMHA_LIBS"),
        drafts=args.drafts,
        kv=kv.model_dump(mode="json"),
        max_groups=None
        if args.native
        else int(os.getenv(lib.MAX_GROUPS_ENV, lib.DEFAULT_MAX_GROUPS)),
        allow_short_queries=os.getenv(lib.SHORT_QUERIES_ENV) == "1",
        resolved_spec=resolved.model_dump(mode="json") if resolved else None,
    )
    print(json.dumps(settings, indent=2))
    if args.check:
        return

    args.output.mkdir(parents=True, exist_ok=False)
    with LLM(
        model=str(model), kv_cache_config=kv, speculative_config=spec, **engine_args
    ) as engine:
        print("ENGINE READY")
        settings["kv_capacity"] = engine.get_kv_cache_capacity()
        (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        warmup = SamplingParams(
            n=SAMPLES,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            seed=103,
            max_tokens=16 if args.smoke else 128,
            ignore_eos=True,
            detokenize=False,
        )
        engine.generate(inputs[:2], warmup, cache_salt="warmup", use_tqdm=False)
        before = engine.get_stats(timeout=1)
        warm = before[-1].get("sharedPrefixAttnStats", {}) if before else {}
        if not args.native and not warm:
            raise RuntimeError("Missing shared attention counters after warmup")
        print("START measured batch")
        start = time.monotonic()
        results = engine.generate(inputs, params, cache_salt=keys, use_tqdm=False)
        seconds = time.monotonic() - start
        stats = engine.get_stats(timeout=1)
    _save(args.output, keys, results, seconds, stats, warm, args)


if __name__ == "__main__":
    main()
