# Stock TensorRT-LLM on the H100 node

The working directory is a sibling of the vLLM checkout. All benchmark-specific files, the Conda environment, CUDA toolkit, compatibility libraries and logs live here. The package is NVIDIA’s Linux wheel. The source checkout is for reading the matching implementation, documentation and tests.

## Release choice

Use v1.4.0rc5, commit d4314fac700084dddd87118c0570dc5732df2e1e. The rc5 tag includes NVIDIA’s n-sample shared-prefix attention prototype and targets CUDA 13.4. This H100 NVL node has driver 570.133.20. NVIDIA supports its CUDA 13.4 forward-compatibility package on R570. The rc7 release requires CUDA 13.5 and the corresponding compatibility package does not cover R570. The machine-wide driver and toolkit remain under administrator control. [Compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)

## Repeat the installation

Run the following from a new sibling directory on Linux x86-64. The examples assume the same local Conda and uv installations as this host. The base environment is recorded in conda-linux-64.lock and the installed Python package versions in rc5-python.lock. Keep env-rc5.sh and smoke_rc5.py beside the environment. The env script sets paths for this host’s model cache and Conda installation.

```bash
mkdir -p artifacts logs tmp cache
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v1.4.0rc5 https://github.com/NVIDIA/TensorRT-LLM.git TensorRT-LLM-rc5
source /srv/u2/ntakbir/Anaconda/anaconda3/etc/profile.d/conda.sh
conda create -y --prefix "$PWD/conda-env" --file conda-linux-64.lock
source env-rc5.sh
curl -fL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-4_615.71.10-1ubuntu1_amd64.deb -o artifacts/cuda-compat-13-4.deb
echo 'f62ed0d30d8939bba3a7b55727e3fd70d657ae4973fa2875e775068a2c305f30  artifacts/cuda-compat-13-4.deb' | sha256sum -c -
dpkg-deb -x artifacts/cuda-compat-13-4.deb cuda-compat-13-4
curl -fL https://developer.download.nvidia.com/compute/cuda/13.4.1/local_installers/cuda_13.4.1_linux.run -o artifacts/cuda_13.4.1_linux.run
echo '0a7ffad0f0d2f12592fe333dd3be580e  artifacts/cuda_13.4.1_linux.run' | md5sum -c -
sh artifacts/cuda_13.4.1_linux.run --silent --toolkit --toolkitpath="$PWD/cuda-13.4" --tmpdir="$PWD/tmp" --defaultroot="$PWD/cuda-13.4"
UV=/srv/u2/ntakbir/Anaconda/anaconda3/envs/vllm-0.21.0/bin/uv
export UV_CACHE_DIR="$PWD/cache/uv"
"$UV" pip install --python "$CONDA_PREFIX/bin/python" --index https://download.pytorch.org/whl/cu132 --default-index https://pypi.org/simple 'torch==2.14.0+cu132' 'torchvision==0.29.2+cu132'
"$UV" pip install --python "$CONDA_PREFIX/bin/python" 'https://pypi.nvidia.com/tensorrt-llm/tensorrt_llm-1.4.0rc5-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=2f88306234a922264113f230c8d131b01e476ed184703b503b5fe88201715142' 'torch==2.14.0+cu132' 'torchvision==0.29.2+cu132' pytest
```

## Smoke tests

Use one available H100. The first command generates one answer. The second requests eight samples of one prompt using BF16, block reuse, cache manager V2, linear n-gram speculation and the documented attention flags. It checks that the iteration statistics actually contain a positive sharedRequestSteps count. The count measures samples using shared attention in a decode step. KV page reuse and eight successful completions alone do not establish grouped attention ran. The released prototype requires at least three draft tokens per step and targets decode-only steps. This matters for comparisons with ordinary single-token rollout decoding. [NVIDIA feature guide](TensorRT-LLM-rc5/docs/source/features/sampling-shared-prefix-attention.md)

```bash
source env-rc5.sh
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2
models=("$HF_HUB_CACHE"/models--THU-KEG--LongTraceRL-4B/snapshots/*)
conda-env/bin/python -u smoke_rc5.py "${models[0]}" >logs/rc5-stock-smoke.log 2>&1
conda-env/bin/python -u smoke_rc5.py "${models[0]}" --shared >logs/rc5-shared-smoke.log 2>&1
```

## Local verification and personal Git repository

On the H100 NVL, the TP1 stock worker produced 24 tokens with the installed rc5 wheel. Use `export TLLM_WORKER_USE_SINGLE_PROCESS=1` before running the smoke commands. The eight-sample test produced eight 24-token completions. The TP1 public stats queue was empty. Reading the same run’s worker records directly confirmed 51 shared request-steps out of 52 total, with all 51 eligible request-steps using shared-prefix attention. This result used linear n-gram speculation. The smoke test reads the stock worker records when the TP1 public queue is empty. NVIDIA’s separate shared-prefix CUDA graph replay test passed against eager and dense reference attention.

The personal repository preserves NVIDIA history through rc5 commit d4314fac700084dddd87118c0570dc5732df2e1e. Upstream Git LFS pointers are retained. Clone with GIT_LFS_SKIP_SMUDGE=1 for wheel-based benchmarking. Use the NVIDIA wheel for compiled binaries. To reproduce the workspace layout from the personal checkout, copy the files in local-benchmark/ to the parent workspace directory before following the installation instructions. The local logs, environment and model weights are machine-specific.
