#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run Python with the rc5 binaries and this checkout's two attention modules.
set -eo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
unset PYTHONPATH VIRTUAL_ENV
source "$repo/../env-rc5.sh"
uv=${UV:-$(command -v uv || echo /srv/u2/ntakbir/Anaconda/anaconda3/envs/vllm-0.21.0/bin/uv)}
site="$CONDA_PREFIX/lib/python3.12/site-packages"
view=$(mktemp -d "$TMPDIR/groupspec.XXXXXXXX")
trap 'rm -rf -- "$view"' EXIT
mkdir -p "$view/.venv/bin"
ln -s "$CONDA_PREFIX/bin/python" "$view/.venv/bin/python"
ln -s "$site/triton_kernels" "$view/triton_kernels"
cp -as "$site/tensorrt_llm" "$view/"
backends=tensorrt_llm/_torch/attention/backends
for module in trtllm.py fmha/sampling_shared_prefix.py; do
    ln -sf "$repo/$backends/$module" "$view/$backends/$module"
done

# The MPI workers import from the same view, even when launched in the source tree.
export PYTHONPATH="$view" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
"$uv" run --no-project --offline --python "$view/.venv/bin/python" -- \
    "$view/.venv/bin/python" -u "$@"
