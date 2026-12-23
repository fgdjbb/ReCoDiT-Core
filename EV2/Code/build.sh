#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
op=Models/DINO-d84a491d41898b3befd8294d1cf2614661fc0953/models/dino/ops
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0} MAX_JOBS=2
sed -i -e 's@THC/THCAtomics.cuh@ATen/cuda/Atomic.cuh@g' -e 's/AT_DISPATCH_FLOATING_TYPES(value.type(),/AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),/g' "$op/src/cuda/ms_deform_attn_cuda.cu"
cd "$op"
python -B setup.py build_ext --inplace
