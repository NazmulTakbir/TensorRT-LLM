<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# Qwen LongTraceRL batch 0 on TensorRT-LLM

The workload uses Qwen3-30B-A3B-Thinking-2507 on two H100 NVLs, eight samples for each of 32 full LongTraceRL prompts, BF16, natural stopping and a 32,000-token cap. TensorRT-LLM runs its PyTorch executor with TP2, chunked prefill, KV block reuse and the native sampler. Both arms use 16-token pages, up to 256 rows, 8,192 scheduled tokens per iteration and a 1,262,112-token KV pool limit. These capacity choices reproduce the earlier comparison. The release default page size is 32. Per-prompt cache salts allow siblings to reuse pages within their prompt. Both TensorRT-LLM arms use the same salts.

## What the baseline measures

Stock uses TensorRT-LLM's native attention dispatch. The shared arm enables the sampling shared-prefix library and changes its minimum query length from four to one. Both generate one new token per active row per decode step. NVIDIA documents the released prototype for linear speculative decoding with at least three draft tokens. A number from the modified arm describes this ordinary-decode adaptation. Some steps, including mixed prefill/decode, still use regular attention. The 32-group setting limits how many groups can use the shared prefix call in a step. Output length is controlled separately by the sampler. [Release feature guide](../docs/source/features/sampling-shared-prefix-attention.md) · [Planner and dispatch](../tensorrt_llm/_torch/attention/backends/fmha/sampling_shared_prefix.py)

The native synchronous batch method enqueues every prompt with `generate_async(..., streaming=False)` and waits on the futures in submission order. A progress bar at 1/32 tells us only that the first submitted group has returned. A later group may already be done. The updated driver submits the same groups in the same order and consumes group completions as they arrive. Each line in `completions.jsonl` contains the prompt ID and submission index, elapsed seconds, eight lengths and eight finish reasons. Seeing a group complete means all eight answers have returned. [Native batch API](../tensorrt_llm/llmapi/llm.py) · [Benchmark driver](qwen_longtrace.py)

## Measurements and correctness finding

| TP2 diagnostic, first eight full prompts | Stock | Shared, 32-group limit |
|---|---:|---:|
| Generated tokens, 64 answers × 512 | 32,768 | 32,768 |
| Measured batch wall time, including prefill | 110.50 s | 83.48 s |
| Median GPU forward, 64 active decode rows | 91.63 ms | 31.24 ms |

The medians use 46 sampled decode-only iterations in each arm, omitting iterations 260–312 around profiling. Both arms completed with clean MPI exits. The five-step trace of rank 0 contains 240 stock MHA launches (48 layers × 5), averaging 78.34 ms per model step in total. In the shared trace the two FA4 kernels together took 17.40 ms per model step. Gather, merge, private-table refresh and the KV writer together added about 0.48 ms. This steady, graph-captured shape gave a real attention speedup. The shorter test uses forced lengths and does not validate EOS behavior on natural generation. Raw files are in the workspace's `runs/qwen30-diag-8x8-512-{stock,shared}` directories.

In the instrumented 32-prompt natural rerun, iterations 320, 384, 448 and 512 each had 88 decode rows, no prefill, 169 cumulative planner calls and 287 cumulative shared request-steps. The counters undercount steady decoding. Full preparation normally calls the FMHA planner. The incremental path for unchanged requests advances the KV lengths and can refresh block offsets without calling that planner. The default graph buckets in this configuration include 64 and 128, with padding disabled. Width 88 is eager. During CUDA graph replay the recorded device table builder runs again. On an eager call the shared library decides to rebuild the private tail table only when its plan step advances. The unchanged step can therefore leave the old private length in place, which also selects the wrong KV write slot. [Incremental input preparation](../tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py) · [Metadata update](../tensorrt_llm/_torch/attention/backends/trtllm.py) · [Tail-table refresh](../tensorrt_llm/_torch/attention/backends/fmha/sampling_shared_prefix.py)

On the affected revision, the GPU reproducer wrote value 1, then value 2 across two successive decode steps. An explicit replan gave [1, 2] in consecutive slots on all 40 eager rows. Incremental preparation gave [2, 0] on every row. The second token overwrote the first. The observed full-batch rerun stopped after this finding. Its iteration logs are in `runs/qwen30-shared-single-g32-observed`. Both interrupted natural runs lack a completed shared batch and a final cap-hit count. [Two-step reproducer](check_eager_tail.py)

### Local repair and verification

The incremental metadata path now calls the same registered FMHA planning hooks as full preparation, after advancing the lengths and refreshing any block offsets. This takes two executable lines of Python. The shared planner already knows how to reuse group metadata when the pages stay put. The hook also lets it advance the private write positions. [Incremental path](../tensorrt_llm/_torch/attention/backends/trtllm.py)

On an H100, all 40 eager rows kept [1, 2] in the expected GPU slots both within a page and when the second token needed a newly allocated page. Six focused tests passed, covering Qwen-shaped single-token attention, CUDA graph replay and dispatch statistics. The installed rc5 environment includes this Python repair. The timing table above predates the repair. The full natural-generation results follow below. [GPU check log](../../logs/qwen30-diag-eager-tail-boundary-fixed.log) · [Focused test log](../../logs/qwen30-diag-steady-fixed-tests.log)

```bash
source env-rc5.sh
CUDA_VISIBLE_DEVICES=2 TLLM_FMHA_LIBS=+sampling_shared_prefix \
  conda-env/bin/python TensorRT-LLM-rc5/local-benchmark/check_eager_tail.py
```

## Full batch after the repair

The repaired shared arm finished all 32 groups on GPUs 0 and 1 with TP2, the one-token gate and a 32-group limit. The measured interval starts after engine startup and warmup and includes the batch’s prefill and decode. Percentiles below use linear interpolation across the 256 answer lengths.

| Engine | Measured seconds | Output tokens | Tokens/s | Median length | P95 length | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| TensorRT-LLM shared, repaired | 1,470.57 | 778,551 | 529.4 | 2,614.5 | 6,478 | 10,112 |
| TensorRT-LLM stock | 1,714.79 | 740,658 | 431.9 | 2,569.5 | 6,320 | 10,450 |
| vLLM shared split-KV | 1,049.06 | 764,487 | 728.7 | 2,487 | 6,557 | 9,856 |
| vLLM FlashAttention | 1,506.22 | 736,622 | 489.1 | 2,434.5 | 5,948 | 9,693 |
| vLLM independent split-KV | 1,948.80 | 767,803 | 394.0 | 2,450.5 | 6,654 | 10,015 |

On this batch vLLM shared split-KV gave 1.86× the end-to-end speed of independent split-KV and 1.44× that of vLLM FlashAttention. The TensorRT-LLM single-token shared adaptation gave 1.17× the speed of stock TensorRT-LLM. All five arms returned 256 naturally stopped answers. [vLLM independent split-KV timing](../../../vllm-0.31.0/RL-Datasets/responses_sibling_decode/qwen30-a3b-thinking/LongTraceRL/cap_32000/independent/samples_8/batches_32/batch_000001.timing.json)

The 256 shared TensorRT-LLM outputs all contained a closing thinking marker and ended with a configured stop token. Zero hit the cap or triggered the repeated-suffix heuristic. Its measured time was 244.22 seconds shorter than stock TensorRT-LLM and 421.51 seconds longer than vLLM shared. These are single runs using natural stopping and the respective engines’ original CUDA graph settings. The comparisons include scheduling and graph coverage. The full run did not separately time the repaired planner. [Shared timing](../../runs/qwen30-tp2-shared-g32-fixed/timing.json) · [Output checks](../../runs/qwen30-tp2-shared-g32-fixed/rollout-check.json) · [Stock timing](../../runs/qwen30-stock-batch0/timing.json) · [vLLM shared timing](../../../vllm-0.31.0/RL-Datasets/responses_sibling_decode/qwen30-a3b-thinking/LongTraceRL/cap_32000/samples_8/batches_32/batch_000001.timing.json) · [vLLM FlashAttention timing](../../../vllm-0.31.0/RL-Datasets/systems-benchmark/runs/qwen30-longtrace-refill-YrX7OGEU/flash/batch_000001.timing.json)

## Private splits on the full batch

With one-token sharing enabled and a 32-group limit, setting `TLLM_FLASH_ATTN4_GENERATION_SPLITS=8` raised throughput from 529.4 to 566.4 output tokens/s and reduced measured batch time from 24m31s to 21m31s. The second run generated 731,463 tokens, 6.05% fewer. Both runs produced 256 naturally stopped answers. [Eight-split configuration](../../runs/qwen30-private8-6zKuKx/overrides.txt) · [Timing](../../runs/qwen30-private8-6zKuKx/batch/timing.json)

### Archived survivor-routing trial

An experimental adapter moved a last sibling’s full prompt pages to the prefix kernel. On top of eight private splits it yielded 564.1 tokens/s in 22m34s for 763,892 tokens. It ran on GPUs 2–3, while the eight-split comparison ran on GPUs 0–1. The adapter was removed after this trial. The recorded patch, output checks and dispatch counters are preserved with the run. [Source patch](../../runs/qwen30-survivor-private8-d57gtG/routing.patch) · [Timing](../../runs/qwen30-survivor-private8-d57gtG/batch/timing.json) · [Counters](../../runs/qwen30-survivor-private8-d57gtG/trace-summary.json) · [Outputs check](../../runs/qwen30-survivor-private8-d57gtG/batch/rollout-check.json)

## Reproducing the diagnostics

The earlier 32-group natural run was interrupted after 50m37s of measured generation. Its synchronous result collection had reported the first seven groups in submission order. Only settings and progress were persisted. The replacement driver flushes all eight token-ID arrays and finish reasons to `outputs.jsonl` on group completion. For natural generation, `--observe` enables a statistics record every 64 iterations, with no per-token streaming. Run `check_rollouts.py --partial` on its directory to inspect saved answers even while other prompts are decoding.

Start in the benchmark workspace, one directory above this checkout. Both arms use the same GPU pair, one arm at a time. The diagnostic uses the first eight full prompts, with EOS ignored to force exactly 512 generated tokens per sample. It saves sampled statistics every eight iterations, captures a small kernel trace and times the shared-prefix host planner. The host timer surrounds the planner, including any staging wait inside it. CPU and GPU can overlap, so their times cannot be added to estimate makespan.

```bash
source env-rc5.sh
export CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=2
ref=../vllm-0.31.0/RL-Datasets/systems-benchmark/runs/qwen30-longtrace-refill-YrX7OGEU/flash
for arm in stock shared; do
  out=runs/qwen30-diag-8x8-512-$arm
  export TLLM_PROFILE_START_STOP=280-285 TLLM_TORCH_PROFILE_TRACE="$PWD/$out/step.json"
  opts=()
  unset TLLM_FMHA_LIBS TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS TLLM_DIAG_TIME_PREFIX_PLANNER
  if [[ "$arm" == shared ]]; then
    export TLLM_FMHA_LIBS=+sampling_shared_prefix TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS=32
    export TLLM_DIAG_TIME_PREFIX_PLANNER=1
    opts+=(--shared)
  fi
  timeout -k 20s 12m mpirun -n 2 --oversubscribe conda-env/bin/trtllm-llmapi-launch \
    "$CONDA_PREFIX/bin/python" -u TensorRT-LLM-rc5/local-benchmark/qwen_longtrace.py \
    "$ref" "$out" --profile-decode "${opts[@]}" >"logs/qwen30-diag-8x8-512-$arm.log" 2>&1
done
```

Use a new output directory for each repeat. The installed wheel must contain the same Python module as the checkout for the one-token gate and optional planner timer to take effect. Check the natural rollouts independently with the command below. It checks every expected prompt/sample pair, the stop token and closing thinking marker, a repeated 8-gram suffix heuristic, and literal presence of the released reference answer after the thinking marker. This last metric can miss correct paraphrases or count an answer that mentions multiple candidates.

```bash
conda-env/bin/python TensorRT-LLM-rc5/local-benchmark/check_rollouts.py \
  runs/qwen30-stock-batch0 runs/qwen30-shared-single-g32-batch0
```
