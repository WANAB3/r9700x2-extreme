#!/usr/bin/env bash
# Launch Mistral 5 Nano (OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored, 95.2B / A6.7B)
# on 2x AMD Radeon AI PRO R9700 (TP=2, 100% VRAM-resident, Zero-Degradation Hessian GPTQ+CD1)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1}"
export RADIANCE_HOME="${RADIANCE_HOME:-$DIR/build/radiance_home}"

if [ -d /home/wana/Strata/.venv/lib/python3.14/site-packages/_rocm_sdk_core ]; then
  ROCM_BASE=/home/wana/Strata/.venv/lib/python3.14/site-packages
  export LD_LIBRARY_PATH="$ROCM_BASE/_rocm_sdk_core/lib:$ROCM_BASE/_rocm_sdk_devel/lib:$ROCM_BASE/_rocm_sdk_libraries_gfx120X_all/lib:$RADIANCE_HOME/kernels:${LD_LIBRARY_PATH:-}"
fi

if [ $# -ge 1 ]; then
  exec "$DIR/build/bin/radiance" --config "$1"
fi

MODEL_PATH="${NEMOCHONK_MODEL:-/home/wana/models/nemochonk-95b-uncensored-i8g128.rad}"
CHAT_TMPL="${NEMOCHONK_CHAT_TEMPLATE:-/mnt/hdd20t/models/nemochonk-nano-95b-uncensored/rad_src/chat_template.jinja}"
PORT="${PORT:-8080}"
RUNTIME_CFG="${TMPDIR:-/tmp}/r9700-x2-nemochonk-runtime.yaml"

sed -e "s|/path/to/nemochonk-95b-uncensored-i8g128.rad|$MODEL_PATH|" \
    -e "s|port: 8080|port: $PORT|" \
    "$DIR/configs/r9700-x2-nemochonk-uncensored-lossless.yaml" > "$RUNTIME_CFG"

if [ -z "${RADIANCE_API_KEY:-}" ]; then
  sed -i "/api-key-env:/d" "$RUNTIME_CFG"
fi
if [ -f "$CHAT_TMPL" ]; then
  sed -i "s|# override-chat-template: /path/to/chat_template.jinja|override-chat-template: $CHAT_TMPL|" "$RUNTIME_CFG"
fi

exec "$DIR/build/bin/radiance" --config "$RUNTIME_CFG"
