# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check saved LongTraceRL batch outputs for stopping and answer degeneration.

Run with the rc5 Python environment, passing one or more natural-generation run
directories from qwen_longtrace.py. The reference-answer check is a literal
substring in the final answer, not the official LongTraceRL reward.
"""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def check(directory, model_cache, partial):
    settings = json.loads((directory / "settings.json").read_text())
    manifest = settings["reference_manifest"]
    model_dir = "models--" + manifest["model"].replace("/", "--")
    tok = Tokenizer.from_file(str(model_cache / model_dir / "snapshots"
                                  / manifest["revision"] / "tokenizer.json"))
    prompts = Path(manifest["input_folder"]) / "batch_000001.jsonl"
    questions = {r["id"]: r["answer"] for line in prompts.open() if (r := json.loads(line))}
    cap = manifest["max_tokens"]
    seen = set()
    lengths = []
    reasons = Counter()
    stops = ended_thinking = matched = repetitive = 0
    examples = []
    with (directory / "outputs.jsonl").open() as stream:
        for line in stream:
            if partial and not line.endswith("\n"):
                break
            r = json.loads(line)
            key = r["id"], r["sample_index"]
            assert key not in seen
            seen.add(key)
            ids = r["token_ids"]
            lengths.append(len(ids))
            reasons[r["finish_reason"]] += 1
            stops += ids[-1] in manifest["stop_token_ids"]
            answer = tok.decode(ids, skip_special_tokens=False)
            has_end = "</think>" in answer
            ended_thinking += has_end
            final = answer.rsplit("</think>", 1)[-1] if has_end else ""
            target = normalize(questions[r["id"]])
            matched += bool(target) and f" {target} " in f" {normalize(final)} "
            suffix = ids[-256:]
            grams = {tuple(suffix[i:i+8]) for i in range(len(suffix)-7)}
            repetitive += len(suffix) == 256 and len(grams) < (len(suffix)-7)/2
            examples.append((len(ids), r["id"], r["sample_index"], final[-450:]))
    expected = {(k, s) for k in questions for s in range(manifest["samples_per_prompt"])}
    assert seen <= expected
    if not partial:
        assert seen == expected
    print(json.dumps(dict(run=directory.name, answers=len(seen), expected=len(expected), total=sum(lengths),
                          median=statistics.median(lengths) if lengths else None, max=max(lengths, default=None),
                          p95=sorted(lengths)[(95*len(lengths)+99)//100-1] if lengths else None,
                          at_cap=sum(n >= cap for n in lengths), reasons=reasons,
                          last_token_is_stop=stops, closed_thinking=ended_thinking,
                          gold_in_final=matched, repetitive_last_256=repetitive,
                          longest_examples=sorted(examples, reverse=True)[:2]), indent=2))


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--partial", action="store_true", help="Summarize only answers saved so far")
    args = parser.parse_args()
    for directory in args.runs:
        check(directory, Path(os.environ["HF_HUB_CACHE"]), args.partial)
