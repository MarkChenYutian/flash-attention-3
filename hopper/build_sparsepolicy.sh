#!/bin/bash
# Builds the FlashAttention-3 kernels SparsePolicy uses, in place (hopper/flash_attn_3/_C*.so): bf16, head dims 64, 96
# and 128 (policy widths 256-1024 with 8 heads; 32 is padded to 64), forward and backward, fixed-length batches, on
# Hopper (sm_90a) only. Everything else (fp16, fp8, varlen, paged / appended KV, split KV, local, softcap, pack GQA,
# clusters, other head dims, sm80) is left out, which cuts the compile to a few minutes.
#
#   git submodule update --init --recursive thirdparty/flash-attention-3   # with csrc/cutlass
#   module load cuda/13.2/13.2.1    # a CUDA >= 13.0 toolkit (its nvcc and CCCL), matching torch's build
#   bash thirdparty/flash-attention-3/hopper/build_sparsepolicy.sh
#
# Then put hopper/ on PYTHONPATH (flash_attn_interface). Needs a Hopper GPU to run.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-12} NVCC_THREADS=${NVCC_THREADS:-2}
for f in SPLIT PAGEDKV APPENDKV LOCAL SOFTCAP PACKGQA FP16 FP8 VARLEN CLUSTER HDIM192 HDIM256 SM80 HDIMDIFF64 HDIMDIFF192; do
    export FLASH_ATTENTION_DISABLE_$f=TRUE
done
python setup.py build_ext --inplace
