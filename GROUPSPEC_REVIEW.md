<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GroupSpec review guide for TensorRT-LLM

The question for this branch is how rc5 performs when we change the number of
prompt families it can share in one step and the number of tokens it drafts per
answer. The benchmark uses TensorRT-LLM's own page grouping, FlashAttention-4
kernels, suffix matching and verification. The only new attention capability is
opting into grouping with fewer than three drafts.

## Start at the setup commit

`d4314fac70` is the NVIDIA rc5 source. `ae3624b77a` disables upstream workflows
in this fork. `adc9680ad3` adds the [H100 setup and smoke tests](local-benchmark/README.md).
`GroupSpec` starts directly at that setup commit. The earlier experiments,
profiling code and private-tail investigations remain on `trtllm-rc5`.

Run these from this repository. Read each section below and open the corresponding
diff with `git show` before continuing.

```bash
git log --reverse --oneline adc9680ad3..GroupSpec
git diff --stat adc9680ad3..GroupSpec
git diff adc9680ad3..GroupSpec -- tensorrt_llm
```

### 1. Run local attention code with the rc5 wheel

```bash
git show 7ca31bd82d
```

Start with [with_rc5.sh](local-benchmark/with_rc5.sh). The H100 installation uses
compiled rc5 binaries from the wheel. Its installed Python files can retain
earlier experimental edits even after a Git checkout. The launcher makes a
temporary symlink view of the wheel, points the two attention modules at this
checkout, and gives the same import path to the driver and the MPI workers.
It removes the view on exit and leaves the installed package untouched.

The script uses the existing parent workspace with `env-rc5.sh`, `conda-env`,
the CUDA toolkit and the cached checkpoints. Use the wrapper for every command
below, including tests. On this host, `../env-rc5.sh` links to the setup script
in this checkout. The parent location matters because it sets the workspace root.

### 2. Allow grouped decode with fewer than three drafts

```bash
git show 29aa9ec806
```

Read [the rc5 feature guide](docs/source/features/sampling-shared-prefix-attention.md)
first. Then follow these three changes.

1. In [sampling_shared_prefix.py](tensorrt_llm/_torch/attention/backends/fmha/sampling_shared_prefix.py),
   find `_sampling_q_len` and `_plan_sampling_step`. Each answer contributes
   one current query plus K speculative queries. Stock rc5 requires at least
   **four query positions**, so K must be at least **three**. The default stays
   intact. Setting `TLLM_SAMPLING_SHARED_PREFIX_ALLOW_SHORT_QUERIES=1`
   also admits one, two or three positions. A reported length of zero still
   means the batch is ineligible, for example when rows have different widths.
2. In [trtllm.py](tensorrt_llm/_torch/attention/backends/trtllm.py), find
   `prepare_steady_gen_step`. With speculation off, consecutive steps can
   reuse attention metadata. The next private KV write advances even if the
   physical page stays the same. Refreshing cached plans after the metadata
   advances keeps consecutive writes in distinct positions. Changing only
   the query threshold would leave this case incorrect.
3. In [the attention tests](tests/unittest/_torch/attention/test_sampling_shared_prefix_fmha.py),
   read `test_short_queries_require_opt_in_and_uniform_rows` and
   `test_incremental_decode_advances_the_shared_plan`. The suite also checks
   attention against a dense reference and covers KV writes and graph replay.

The upstream group cap already has an environment variable,
`TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS`. In `_StepBuffers.create`, the
effective sharing capacity is at most half the generation rows, since each
group needs at least two rows. An additional placeholder holds unshared rows.
The existing planner keeps the groups that save the most page reads when the
cap binds. The other answers still decode.

### 3. Benchmark TP2 group caps and draft depths

```bash
git show 42fe31d56e
```

Read [groupspec.py](local-benchmark/groupspec.py) in execution order.

- `_arguments` and `_launch` set the attention libraries and caps before any
  rc5 import. They clear inherited shared-prefix and FA4 generation overrides
  so one run cannot silently change the next. The parent launches two ranks.
- `_inputs` checks the dataset manifest, tokenizes the prompts with the pinned
  model's thinking template and derives each seed from its prompt ID.
  The token-and-seed digest lets you check the same workload across runs.
- `main` selects the speculative policy, enables KV cache manager V2 and block
  reuse, and warms up with a separate cache salt. The measured call submits
  all prompts, each with its own salt and eight answers. Its wall time includes
  prefill and decode. Model loading, warmup and saving results are outside it.
- `_save` validates the answer count, checks the draft counters and subtracts
  warmup from the cumulative sharing counters. The parent publishes
  `timing.json` only after MPI exits successfully.

### 4. Document the GroupSpec benchmark and review order

This guide is the final documentation commit. To inspect the original version
even after more changes land, use the first commit that added this file.

```bash
git log --diff-filter=A --oneline -- GROUPSPEC_REVIEW.md
```

## Which runs answer which question?

The runner defaults to **rc5's optional grouped attention with AUTO speculation**.
It explicitly enables `+sampling_shared_prefix,+flash_attn4_generation` as in
the upstream instructions. A bare TensorRT-LLM engine leaves those optional
libraries and speculation off. Use `--native --drafts 0` for that reference.

| Question | Arguments after the output path | What changes |
|---|---|---|
| Native attention, speculation off | `--native --drafts 0` | Ordinary rc5 attention and block reuse |
| Native attention, AUTO | `--native --drafts auto` | rc5 picks the speculative policy |
| Stock grouped configuration | No extra arguments | Default cap of 8 groups and AUTO |
| Raise just the cap under AUTO | `--max-groups 32` | Up to 32 sharing groups per step |
| Isolate the cap under sustained drafting | `--max-groups 8 --drafts 3` vs `--max-groups 32 --drafts 3` | Same draft setting, different cap |
| Sweep draft depth | `--max-groups 32 --drafts K` | Use K of 0, 1, 2, 3 or 4 |
| Check intermediate or higher caps | `--max-groups 16` or `--max-groups 64` | Independent of draft depth |

**AUTO and fixed 3 answer different questions.** With this runner's 256 request
slots, [the rc5 heuristic](tensorrt_llm/_torch/speculative/auto_heuristic.py)
selects suffix-array drafting with a maximum of three drafts, a maximum matching
n-gram of five and a global pool. Its [runtime schedule](tensorrt_llm/_torch/speculative/utils.py)
turns off drafts above 32 concurrent requests. On those steps the stock
four-position minimum also prevents grouped attention. At 32 concurrent
answers from four full families, even the default eight-group cap is sufficient.
That is why the fixed-3 comparison is useful alongside AUTO.

For a positive integer K the runner uses rc5's `SADecodingConfig` with
`max_draft_len=K`, the same matching settings and no AUTO concurrency cutoff.
K controls the configured depth. The number accepted can be smaller. K of
zero disables speculation. **Label grouped K of 0, 1 or 2 as the short-query
extension** in results. Grouped AUTO, 3 and 4 keep the stock query threshold.
The runner leaves rc5's profitability check, uniform row requirement, page
grouping and fallback for mixed prefill/decode steps in place.

## Run on the H100 host

Use Bash in the existing checkout. The example selects the first LongTraceRL
batch, which uses a one-based filename on disk. Each measurement needs a new
output directory. The launcher creates it.

```bash
cd /srv/m2/ntakbir/LLM-Inference/ICML2027/tensorrtllm-bench/TensorRT-LLM-rc5
run=(local-benchmark/with_rc5.sh local-benchmark/groupspec.py)
data=../../vllm-0.31.0/RL-Datasets
batch="$data/LongTraceRL/batches_32/batch_000001.jsonl"
export CUDA_VISIBLE_DEVICES=0,1
mkdir -p ../runs
out=$(mktemp -d ../runs/groupspec.XXXXXXXX)
```

Check the workload on CPU before reserving GPUs. This prints the model
revision, prompt and seed digest, effective group cap and speculative config.
The optional smoke command runs two short prompts on two GPUs with 16 request
slots and 48 output tokens per answer. It checks dispatch and completion.
Exclude smoke timings from throughput comparisons.

```bash
"${run[@]}" "$batch" --check
"${run[@]}" "$batch" --check --max-groups 32 --drafts 2
"${run[@]}" "$batch" "$out/smoke" --smoke --max-groups 32 --drafts 2
```

These commands run full batches serially on the same GPU pair. Choose the
NCCL setting once for the entire series as described under shutdown below.

```bash
(
  set -e
  "${run[@]}" "$batch" "$out/g8-auto"
  "${run[@]}" "$batch" "$out/g32-auto" --max-groups 32
  "${run[@]}" "$batch" "$out/g8-d3" --max-groups 8 --drafts 3
  for k in 0 1 2 3 4; do
    "${run[@]}" "$batch" "$out/g32-d$k" --max-groups 32 --drafts "$k"
  done
)
```

To change models, append `--model` and a checkpoint ID to a command. The
runner pins the locally cached revisions of the following checkpoints.

| Size | Thinking checkpoint | Trained checkpoint |
|---|---|---|
| 4B | `Qwen/Qwen3-4B-Thinking-2507` (default) | `THU-KEG/LongTraceRL-4B` |
| 30B MoE | `Qwen/Qwen3-30B-A3B-Thinking-2507` | `THU-KEG/LongTraceRL-30B` |

The 27B hybrid is outside the rc5 prototype's supported head dimensions.
For a different prepared batch, change the input path. Both the JSONL and its
sibling `manifest.json` are required. No previous inference outputs are needed.

```bash
"${run[@]}" "$data/LongTraceRL/batches_64/batch_000001.jsonl" \
  --check --max-groups 64 --drafts 3 --model Qwen/Qwen3-30B-A3B-Thinking-2507
"${run[@]}" "$data/LongRLVR/qwen2.5-7b/batches_32/batch_000001.jsonl" --check
```

A cap of 64 on a 32-prompt batch still has at most 32 prompt families to
share. The cap also influences the reserved prefix buffers, so unused capacity
can have a cost. Even on a 64-prompt batch the engine keeps 256 concurrent
request slots. The number of live families depends on admission, free KV
pages and how many siblings have finished.

## Read the results

Full runs use TP2, BF16, eight answers per prompt, 8,192 tokens per scheduler
step, chunked prefill, 16-token KV pages and a free-memory fraction of 0.95.
That fraction sizes the pool. It does not reproduce vLLM's 2% admission
watermark. Sampling uses temperature 1, top-p 1 and top-k 0. Answers stop
naturally at EOS or the output limit. LongTraceRL uses a 32,000-token output
limit and 262,144-token context. LongRLVR uses 4,096 and 131,072 respectively.

| File | What to inspect |
|---|---|
| `settings.json` | Commit, checkpoint, prompt and seed hashes, group cap, short-query flag, effective speculation settings and reported KV capacity |
| `outputs.jsonl` | Prompt ID, sample index, token IDs, length and finish reason for each answer |
| `iterations.jsonl` | Runtime samples taken every 16 iterations in a full run, every iteration in a smoke test |
| `timing.json` | Measured wall time, output tokens, tokens/s, draft and acceptance totals, and sharing counters |

Compare `output_tokens_per_second` alongside wall time and total tokens.
The prompts and seeds can match exactly while output lengths differ.
`sharedRequestSteps` counts individual answers that used shared attention in a
decode step. Divide it by `requestSteps` to estimate sharing coverage.
The sharing counters are sampled, so their last record can miss the final
few steps. A gap between `shareableRequestSteps` and `sharedRequestSteps`
can reflect the group cap or the profitability check.

### Shutdown and result validity

Accept a run only when the command exits successfully and `timing.json` exists.
If MPI fails after generation, `timing.pending.json` stays unpublished.
A failed worker can leave complete-looking token outputs.

One local zero-draft TP2 smoke test hit a segmentation fault during NCCL
window cleanup after generating all 16 answers. Both a repeat with stock
settings and a run with the following [rc5 all-reduce tuner option](tensorrt_llm/_torch/custom_ops/torch_custom_ops.py)
exited cleanly. The failure was intermittent. Neither run establishes a fix.

```bash
export TRTLLM_AR_TUNE_NCCL_SYMMETRIC=0
```

The launcher leaves this setting at the rc5 default unless you set it.
The option removes symmetric NCCL from the all-reduce tuning candidates and
can change available KV memory. If you use it, set it for every run in the
comparison, record that choice and compare the reported capacities. Use
`unset TRTLLM_AR_TUNE_NCCL_SYMMETRIC` to restore the default.

### Recheck the attention changes

```bash
CUDA_VISIBLE_DEVICES=0 LLM_MODELS_ROOT=/srv/u2/ntakbir/HuggingFace/cache/hub \
  local-benchmark/with_rc5.sh -m pytest -q -p no:cacheprovider \
  tests/unittest/_torch/attention/test_sampling_shared_prefix_fmha.py -k 'not e2e'
```

The focused suite omits the separate EAGLE model runs. Use the TP2 smoke
command above to exercise the suffix-based benchmark itself.

On this H100 host, 45 focused tests passed. TP2 smoke runs with the 4B
Thinking checkpoint confirmed sharing under grouped AUTO, fixed depth 2 and
zero drafts. Each used two prompt families, so these checks establish dispatch
only. A separate host-side planner check with 256 synthetic rows exercised
caps of 8, 16, 32 and 64 at depths 0 through 4. The full 32-prompt LongTraceRL
input check reproduced the earlier 3,292,510 prompt tokens and seed digest.
These are preparation checks. Full-batch throughput still needs measurement.
