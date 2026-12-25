# Source from Bash to use the isolated rc5 setup.
trt_bench_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /srv/u2/ntakbir/Anaconda/anaconda3/etc/profile.d/conda.sh
conda activate "$trt_bench_root/conda-env"
export CUDA_HOME="$trt_bench_root/cuda-13.4"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$trt_bench_root/cuda-compat-13-4/usr/local/cuda-13.4/compat:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$trt_bench_root/tmp"
export TRTLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$trt_bench_root/cache"
export FLASHINFER_WORKSPACE_BASE="$trt_bench_root/cache/flashinfer"
export CUDA_CACHE_PATH="$trt_bench_root/cache/cuda"
export HF_HUB_CACHE=/srv/u2/ntakbir/HuggingFace/cache/hub
export TORCH_EXTENSIONS_DIR="$trt_bench_root/cache/torch-extensions"
