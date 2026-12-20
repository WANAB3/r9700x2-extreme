#!/usr/bin/env bash
# Launch Meta Muse Glimmer 1.5 30B (IQ8R or IQ4R-V4 + Official DFlash-2 + alesha-pro Refusal Projection)
# on 2x AMD Radeon AI PRO R9700 (TP=2, 100% VRAM-resident, BF16 KV cache)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1}"
export RADIANCE_HOME="${RADIANCE_HOME:-$DIR/build/radiance_home}"
# Prevent Linux 6.17 kcompactd0 / KFD SVM userptr queue-eviction stalls (2-3.5s) on all-VRAM R9700 runs
export HSA_USERPTR_FOR_PAGED_MEM="${HSA_USERPTR_FOR_PAGED_MEM:-0}"
export HSA_SVM_FOR_PAGED_MEM="${HSA_SVM_FOR_PAGED_MEM:-0}"
export HSA_USE_SVM="${HSA_USE_SVM:-0}"

for PYVER in python3.12 python3.14; do
  if [ -d "$HOME/Strata/.venv/lib/$PYVER/site-packages/_rocm_sdk_core" ]; then
    ROCM_BASE="$HOME/Strata/.venv/lib/$PYVER/site-packages"
    export LD_LIBRARY_PATH="$ROCM_BASE/_rocm_sdk_core/lib:$ROCM_BASE/_rocm_sdk_devel/lib:$ROCM_BASE/_rocm_sdk_devel/lib/host-math/lib:$ROCM_BASE/_rocm_sdk_libraries_gfx120X_all/lib:$RADIANCE_HOME/kernels:${LD_LIBRARY_PATH:-}"
    break
  fi
done

QUANT="${MUSE_QUANT:-iq8r}"
if [ "${1:-}" = "--iq4r" ] || [ "${1:-}" = "iq4r" ]; then
  QUANT="iq4r"
  shift
elif [ "${1:-}" = "--iq8r" ] || [ "${1:-}" = "iq8r" ]; then
  QUANT="iq8r"
  shift
fi

if [ $# -ge 1 ]; then
  exec "$DIR/build/bin/radiance" --config "$1"
fi

if [ "$QUANT" = "iq4r" ] || [ "$QUANT" = "iq4r-v4" ]; then
  DEFAULT_MODEL="$HOME/models/rad/muse-glimmer-1.5-30b-iq4r-v4-df2.rad"
  BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq4r-v4.yaml"
  PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq4r-v4-df2.rad"
else
  DEFAULT_MODEL="$HOME/models/rad/muse-glimmer-1.5-30b-iq8r-v4-df2.rad"
  BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq8r.yaml"
  PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad"
fi

MODEL_PATH="${MUSE_MODEL:-$DEFAULT_MODEL}"
CVEC_PATH="${MUSE_CVEC:-$HOME/models/Muse-Glimmer-1.5-30B-refusal-direction/Muse-Glimmer-1.5-30B-refusal-direction.gguf}"
PORT="${PORT:-8080}"
MAX_LEN="${MAX_MODEL_LEN:-262144}"
MAX_SEQS="${MAX_NUM_SEQS:-2}"
RUNTIME_CFG="${TMPDIR:-/tmp}/r9700-x2-muse-glimmer15-${QUANT}-runtime.yaml"

sed -e "s|$PLACEHOLDER|$MODEL_PATH|" \
    -e "s|/path/to/Muse-Glimmer-1.5-30B-refusal-direction.gguf|$CVEC_PATH|" \
    -e "s|port: 8080|port: $PORT|" \
    -e "s|max-model-len: 262144|max-model-len: $MAX_LEN|" \
    -e "s|max-num-seqs: 2|max-num-seqs: $MAX_SEQS|" \
    "$BASE_CFG" > "$RUNTIME_CFG"

if [ -z "${RADIANCE_API_KEY:-}" ]; then
  sed -i "/api-key-env:/d" "$RUNTIME_CFG"
fi
if [ "${MUSE_UNCENSORED:-1}" = "0" ] || [ ! -f "$CVEC_PATH" ]; then
  sed -i "/control-vector:/d;/control-vector-file:/d" "$RUNTIME_CFG"
fi

exec "$DIR/build/bin/radiance" --config "$RUNTIME_CFG"
