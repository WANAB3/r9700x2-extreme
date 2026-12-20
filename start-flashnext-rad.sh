#!/usr/bin/env bash
# Launch Radiance v2.9.0 serving Qwen3.8-Flash-Next Uncensored IQR-V4 (2x R9700, TP=2)
# Usage: ./start-flashnext-rad.sh [--lv 0|1|2] [config.yaml]
#   --lv 0 (default): Strictly lossless (exact wire, bf16 KV, f32 state, exact verify, QSA top-k 512,
#                     zero-CPU GPU ahead-sample RADIANCE_AHEAD_SAMPLE=1)
#   --lv 1:           Mild loss / balanced decode+prefill (wht6, bf16, tol=0.45+ent, QSA=256, MoE prune 7/9)
#   --lv 2:           Moderate loss / max decode+prefill (wht6, bf16, tol=0.65+ent, QSA=128, MoE prune 6/8)
# Env overrides: FLASHNEXT_MODEL, FLASHNEXT_EXPERT_PROFILE, PORT, RADIANCE_LV, RADIANCE_AHEAD_SAMPLE,
#                RADIANCE_MTP_TREE, RADIANCE_VERIFY_TOL, RADIANCE_VERIFY_ENTROPY, RADIANCE_QSA_TOPK,
#                RADIANCE_MOE_PRUNE, RADIANCE_MTP_MOE_TOPK, RADIANCE_DRAFT_HEAD_VOCAB, RADIANCE_LV_KV
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if journalctl -k -b --no-pager 2>/dev/null | grep -Fq "device lost from bus"; then
  echo "ERROR: GPU lost from bus in this boot; reboot host first." >&2
  exit 3
fi

LV="${RADIANCE_LV:-0}"
BASE_CFG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --lv)
      [ $# -ge 2 ] || { echo "ERROR: --lv requires 0, 1, or 2" >&2; exit 2; }
      LV="$2"; shift 2 ;;
    --lv=*)
      LV="${1#--lv=}"; shift ;;
    -h|--help)
      echo "Usage: $0 [--lv 0|1|2] [config.yaml]" >&2; exit 0 ;;
    -*)
      echo "ERROR: unknown option: $1" >&2; exit 2 ;;
    *)
      [ -z "$BASE_CFG" ] || { echo "ERROR: unexpected extra argument: $1" >&2; exit 2; }
      BASE_CFG="$1"; shift ;;
  esac
done

case "$LV" in
  0|1|2) ;;
  *) echo "ERROR: invalid --lv '$LV' (must be 0, 1, or 2)" >&2; exit 2 ;;
esac

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1}"
export RADIANCE_HOME="${RADIANCE_HOME:-$DIR/build/radiance_home}"
export RADIANCE_HEAT_LAYER_FLOOR="${RADIANCE_HEAT_LAYER_FLOOR:-0}"

if [ -d /home/wana/Strata/.venv/lib/python3.14/site-packages/_rocm_sdk_core ]; then
  ROCM_BASE=/home/wana/Strata/.venv/lib/python3.14/site-packages
  export LD_LIBRARY_PATH="$RADIANCE_HOME/kernels:$ROCM_BASE/_rocm_sdk_devel/lib:$ROCM_BASE/_rocm_sdk_core/lib:$ROCM_BASE/_rocm_sdk_libraries_gfx120X_all/lib:${LD_LIBRARY_PATH:-}"
else
  export LD_LIBRARY_PATH="$RADIANCE_HOME/kernels:${LD_LIBRARY_PATH:-}"
fi

BASE_CFG="${BASE_CFG:-$DIR/configs/r9700-x2-flashnext-lossless.yaml}"
if [ ! -f "$BASE_CFG" ]; then
  echo "ERROR: config file not found: $BASE_CFG" >&2
  exit 2
fi

WORK_CFG="$BASE_CFG"
if grep -Fq "/path/to/qwen3.8-next-flash-uncensored-iqr-v4.rad" "$BASE_CFG"; then
  MODEL_PATH="${FLASHNEXT_MODEL:-/home/wana/models/rad/qwen3.8-next-flash-uncensored-iqr-v4.rad}"
  PORT="${PORT:-8080}"
  WORK_CFG="${TMPDIR:-/tmp}/r9700-x2-flashnext-runtime.yaml"
  sed -e "s|/path/to/qwen3.8-next-flash-uncensored-iqr-v4.rad|$MODEL_PATH|" \
      -e "s|port: 8080|port: $PORT|" \
      "$BASE_CFG" > "$WORK_CFG"
  if [ -n "${FLASHNEXT_EXPERT_PROFILE:-}" ] && [ -f "$FLASHNEXT_EXPERT_PROFILE" ]; then
    sed -i -e "s|# expert-profile: /path/to/flashnext-expert-stats.json|expert-profile: $FLASHNEXT_EXPERT_PROFILE|" \
           -e "s|# expert-pin-top: 0.95|expert-pin-top: 0.95|" "$WORK_CFG"
  fi
  if [ -z "${RADIANCE_API_KEY:-}" ]; then
    sed -i "/api-key-env:/d" "$WORK_CFG"
  fi
fi

gen_derived_yaml() {
  local src="$1" dst="$2" wire="$3" kv="$4" dstop="$5" dgstop="$6"
  local tmp="${dst}.tmp.$$"
  python3 - "$src" "$tmp" "$wire" "$kv" "$dstop" "$dgstop" << "PYEOF"
import re, sys
src, dst, wire, kv, dstop, dgstop = sys.argv[1:7]
with open(src, "r", encoding="utf-8") as f:
    text = f.read()
def repl(t, key, val):
    pat = re.compile(rf"^(\s*{re.escape(key)}:\s*).*$", re.MULTILINE)
    out, n = pat.subn(rf"\g<1>{val}", t, count=1)
    if n != 1:
        raise RuntimeError(f"failed to patch {key} in {src} (matches={n})")
    return out
text = repl(text, "tp-wire", wire)
text = repl(text, "kv-cache-dtype", kv)
if dstop:
    text = repl(text, "draft-depth-stop", dstop)
if dgstop:
    text = repl(text, "draft-depth-stop-greedy", dgstop)
with open(dst, "w", encoding="utf-8") as f:
    f.write(text)
PYEOF
  mv -f "$tmp" "$dst"
}

if [ "$LV" = "0" ]; then
  unset RADIANCE_VERIFY_TOL RADIANCE_VERIFY_ENTROPY RADIANCE_QSA_TOPK RADIANCE_MOE_PRUNE RADIANCE_MTP_MOE_TOPK RADIANCE_DRAFT_HEAD_VOCAB || true
  export RADIANCE_MTP_TREE="${RADIANCE_MTP_TREE:-rheo:w=2,b=8,d=2,bq=0.20,fq=0.55}"
  export RADIANCE_AHEAD_SAMPLE="${RADIANCE_AHEAD_SAMPLE:-1}"
  CFG="$WORK_CFG"
  echo "start-flashnext-rad.sh: lv=0 (lossless) cfg=$CFG tp-wire=exact kv=bf16 ahead_sample=$RADIANCE_AHEAD_SAMPLE mtp_tree=$RADIANCE_MTP_TREE" >&2
elif [ "$LV" = "1" ]; then
  unset RADIANCE_AHEAD_SAMPLE || true
  export RADIANCE_VERIFY_TOL="${RADIANCE_VERIFY_TOL:-0.45}"
  export RADIANCE_VERIFY_ENTROPY="${RADIANCE_VERIFY_ENTROPY:-1}"
  export RADIANCE_QSA_TOPK="${RADIANCE_QSA_TOPK:-256}"
  export RADIANCE_DRAFT_HEAD_VOCAB="${RADIANCE_DRAFT_HEAD_VOCAB:-bal:49152}"
  export RADIANCE_MTP_MOE_TOPK="${RADIANCE_MTP_MOE_TOPK:-6}"
  export RADIANCE_MOE_PRUNE="${RADIANCE_MOE_PRUNE:-7,9,0.02,0.095}"
  KV_LV="${RADIANCE_LV_KV:-bf16}"
  QSA_EXACT=$(( RADIANCE_QSA_TOPK * 4 + 3 ))
  export RADIANCE_MTP_TREE="${RADIANCE_MTP_TREE:-rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=${QSA_EXACT}}"
  CFG="${TMPDIR:-/tmp}/flashnext-uncensored-lv1.yaml"
  gen_derived_yaml "$WORK_CFG" "$CFG" "wht6" "$KV_LV" "0.58" "0.58"
  echo "start-flashnext-rad.sh: lv=1 (balanced) cfg=$CFG tp-wire=wht6 kv=$KV_LV tol=$RADIANCE_VERIFY_TOL qsa=$RADIANCE_QSA_TOPK prune=$RADIANCE_MOE_PRUNE mtp_tree=$RADIANCE_MTP_TREE" >&2
else
  unset RADIANCE_AHEAD_SAMPLE || true
  export RADIANCE_VERIFY_TOL="${RADIANCE_VERIFY_TOL:-0.65}"
  export RADIANCE_VERIFY_ENTROPY="${RADIANCE_VERIFY_ENTROPY:-1}"
  export RADIANCE_QSA_TOPK="${RADIANCE_QSA_TOPK:-128}"
  export RADIANCE_DRAFT_HEAD_VOCAB="${RADIANCE_DRAFT_HEAD_VOCAB:-bal:32768}"
  export RADIANCE_MTP_MOE_TOPK="${RADIANCE_MTP_MOE_TOPK:-5}"
  export RADIANCE_MOE_PRUNE="${RADIANCE_MOE_PRUNE:-6,8,0.025,0.12}"
  KV_LV="${RADIANCE_LV_KV:-bf16}"
  QSA_EXACT=$(( RADIANCE_QSA_TOPK * 4 + 3 ))
  export RADIANCE_MTP_TREE="${RADIANCE_MTP_TREE:-rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=${QSA_EXACT}}"
  CFG="${TMPDIR:-/tmp}/flashnext-uncensored-lv2.yaml"
  gen_derived_yaml "$WORK_CFG" "$CFG" "wht6" "$KV_LV" "0.42" "0.42"
  echo "start-flashnext-rad.sh: lv=2 (speed) cfg=$CFG tp-wire=wht6 kv=$KV_LV tol=$RADIANCE_VERIFY_TOL qsa=$RADIANCE_QSA_TOPK prune=$RADIANCE_MOE_PRUNE mtp_tree=$RADIANCE_MTP_TREE" >&2
fi

exec "$DIR/build/bin/radiance" --config "$CFG"
