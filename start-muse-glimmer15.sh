#!/usr/bin/env bash
# Launch Meta Muse Glimmer 1.5 30B (Pre-built .rad repo: https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8)
#   --monster / --fast   : DIRECT_LUT4 Ultra v2 (4.19 bpw, 21.74 GiB) + I8-Head + QSA-R8 v2 + LUT4-DFlash-2 (365.4 tok/s avg / 320.5 @ 1M, 2.79M BF16 KV tok)
#   (default)            : IQ5R-V4-MCKP (5.45 bpw, 26.51 GiB) + BF16-Head + QSA-R8 v2 + DFlash-2 (KLD 0.00827, PPL +0.35%, 2.34M BF16 KV tok)
#   --iq4r-i8head-qsa-r8 : IQ4R-V4-MCKP (4.65 bpw, 22.94 GiB) + I8-Head + QSA-R8 v2 + DFlash-2 (KLD 0.01520, PPL +0.64%, 2.70M BF16 KV tok)
#   Also supports: --iq4r-qsa-r8 (24.17 GiB), --hybrid-lossless (BF16x12 + QSA-R8 v2, 46.90 GiB), Stock BF16x12 / IQ8R-V4-Plus / MCKP, and Dense IQ4R-V4 / IQ8R-V4
# on 2x AMD Radeon AI PRO R9700 (TP=2, 100% VRAM-resident, BF16 KV cache, Dual-Engine P2P SDMA)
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

QUANT="${MUSE_QUANT:-hybrid-iq5r-qsa-r8}"
case "${1:-}" in
  --hybrid-iq5r-qsa-r8|hybrid-iq5r-qsa-r8|--iq5r-qsa-r8|iq5r-qsa-r8|--qsa-r8|qsa-r8|--hybrid|hybrid) QUANT="hybrid-iq5r-qsa-r8"; shift ;;
  --hybrid-lut4-qsa-r8|hybrid-lut4-qsa-r8|--lut4-qsa-r8|lut4-qsa-r8|--fast|fast|--monster|monster) QUANT="hybrid-lut4-qsa-r8"; shift ;;
  --hybrid-iq4r-i8head-qsa-r8|hybrid-iq4r-i8head-qsa-r8|--iq4r-i8head-qsa-r8|iq4r-i8head-qsa-r8) QUANT="hybrid-iq4r-i8head-qsa-r8"; shift ;;
  --hybrid-iq4r-qsa-r8|hybrid-iq4r-qsa-r8|--iq4r-qsa-r8|iq4r-qsa-r8|--qsa-r8-fast|qsa-r8-fast) QUANT="hybrid-iq4r-qsa-r8"; shift ;;
  --hybrid-iq4r-qsa|hybrid-iq4r-qsa|--qsa|qsa|--qsa-r4|qsa-r4) QUANT="hybrid-iq4r-qsa"; shift ;;
  --hybrid-bf16x12-qsa|hybrid-bf16x12-qsa|--hybrid-lossless|hybrid-lossless) QUANT="hybrid-bf16x12-qsa"; shift ;;
  --bf16x12|bf16x12|lossless|--lossless) QUANT="bf16x12"; shift ;;
  --iq8r-plus|iq8r-plus|--iq8r-v4-plus|iq8r-v4-plus) QUANT="iq8r-v4-plus"; shift ;;
  --iq6r|iq6r|--iq6r-mckp|iq6r-mckp|--iq6r-v4-mckp|iq6r-v4-mckp) QUANT="iq6r-v4-mckp"; shift ;;
  --iq5r|iq5r|--iq5r-mckp|iq5r-mckp|--iq5r-v4-mckp|iq5r-v4-mckp) QUANT="iq5r-v4-mckp"; shift ;;
  --iq4r-mckp|iq4r-mckp|--iq4r-v4-mckp|iq4r-v4-mckp) QUANT="iq4r-v4-mckp"; shift ;;
  --iq4r|iq4r|--iq4r-v4|iq4r-v4) QUANT="iq4r"; shift ;;
  --iq8r|iq8r|--iq8r-v4|iq8r-v4) QUANT="iq8r"; shift ;;
esac

if [ $# -ge 1 ]; then
  exec "$DIR/build/bin/radiance" --config "$1"
fi

DEFAULT_MAX_LEN="262144"
DEFAULT_MAX_SEQS="2"

case "$QUANT" in
  hybrid-iq5r-qsa-r8)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq5r-v4-mckp-qsa-r8.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad"
    DEFAULT_MAX_LEN="1048576"
    DEFAULT_MAX_SEQS="16"
    ;;
  hybrid-lut4-qsa-r8)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-lut4-ultra-i8head-qsa-r8.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad"
    DEFAULT_MAX_LEN="1048576"
    DEFAULT_MAX_SEQS="16"
    ;;
  hybrid-iq4r-i8head-qsa-r8)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad"
    DEFAULT_MAX_LEN="1048576"
    DEFAULT_MAX_SEQS="16"
    ;;
  hybrid-iq4r-qsa-r8)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-r8v2-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa-r8.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-r8v2-df2.rad"
    DEFAULT_MAX_LEN="1048576"
    DEFAULT_MAX_SEQS="16"
    ;;
  hybrid-iq4r-qsa)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-df2.rad"
    DEFAULT_MAX_LEN="1048576"
    DEFAULT_MAX_SEQS="16"
    ;;
  hybrid-bf16x12-qsa)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-r8v2-df2.rad"
    if [ -f "$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-bf16x12-qsa-r8.yaml" ]; then
      BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-bf16x12-qsa-r8.yaml"
      PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-r8v2-df2.rad"
    else
      BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-hybrid-supreme-bf16x12-qsa.yaml"
      PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-df2.rad"
    fi
    ;;
  bf16x12)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-bf16x12-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-bf16x12.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-bf16x12-df2.rad"
    ;;
  iq8r-v4-plus)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-iq8r-v4-plus-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq8r-v4-plus.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq8r-v4-plus-df2.rad"
    ;;
  iq6r-v4-mckp|iq6r-mckp|iq6r)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-iq6r-v4-mckp-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq6r-v4-mckp.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq6r-v4-mckp-df2.rad"
    ;;
  iq5r-v4-mckp|iq5r-mckp|iq5r)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-iq5r-v4-mckp-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq5r-v4-mckp.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq5r-v4-mckp-df2.rad"
    ;;
  iq4r-v4-mckp|iq4r-mckp)
    DEFAULT_MODEL="/mnt/hdd20t/models/muse15-quant/rad/muse-glimmer-1.5-30b-iq4r-v4-mckp-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq4r-v4-mckp.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq4r-v4-mckp-df2.rad"
    ;;
  iq4r|iq4r-v4)
    DEFAULT_MODEL="$HOME/models/rad/muse-glimmer-1.5-30b-iq4r-v4-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq4r-v4.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq4r-v4-df2.rad"
    ;;
  *)
    DEFAULT_MODEL="$HOME/models/rad/muse-glimmer-1.5-30b-iq8r-v4-df2.rad"
    BASE_CFG="$DIR/configs/r9700-x2-muse-glimmer15-iq8r.yaml"
    PLACEHOLDER="/path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad"
    ;;
esac

if [ -z "${MUSE_MODEL:-}" ] && [ ! -f "$DEFAULT_MODEL" ]; then
  _BASE_RAD="$(basename "$DEFAULT_MODEL")"
  for _CAND in \
    "$DIR/muse15-hybrid-supreme-qsa-r8/radiance/$_BASE_RAD" \
    "$DIR/muse15-hybrid-supreme-qsa-r8/$_BASE_RAD" \
    "$HOME/models/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8/radiance/$_BASE_RAD" \
    "$HOME/models/radiance/$_BASE_RAD" \
    "$HOME/models/rad/$_BASE_RAD"; do
    if [ -f "$_CAND" ]; then
      DEFAULT_MODEL="$_CAND"
      break
    fi
  done
fi
MODEL_PATH="${MUSE_MODEL:-$DEFAULT_MODEL}"
CVEC_PATH="${MUSE_CVEC:-$HOME/models/Muse-Glimmer-1.5-30B-refusal-direction/Muse-Glimmer-1.5-30B-refusal-direction.gguf}"
PORT="${PORT:-8080}"
MAX_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAX_LEN}"
MAX_SEQS="${MAX_NUM_SEQS:-$DEFAULT_MAX_SEQS}"
RUNTIME_CFG="${TMPDIR:-/tmp}/r9700-x2-muse-glimmer15-${QUANT}-runtime.yaml"

sed -e "s|$PLACEHOLDER|$MODEL_PATH|" \
    -e "s|/path/to/Muse-Glimmer-1.5-30B-refusal-direction.gguf|$CVEC_PATH|" \
    -e "s|port: 8080|port: $PORT|" \
    -e "s|max-model-len: [0-9][0-9]*|max-model-len: $MAX_LEN|" \
    -e "s|max-num-seqs: [0-9][0-9]*|max-num-seqs: $MAX_SEQS|" \
    "$BASE_CFG" > "$RUNTIME_CFG"

if [ -z "${RADIANCE_API_KEY:-}" ]; then
  sed -i "/api-key-env:/d" "$RUNTIME_CFG"
fi
if [ "${MUSE_UNCENSORED:-1}" = "0" ] || [ ! -f "$CVEC_PATH" ]; then
  sed -i "/control-vector:/d;/control-vector-file:/d" "$RUNTIME_CFG"
fi

exec "$DIR/build/bin/radiance" --config "$RUNTIME_CFG"
