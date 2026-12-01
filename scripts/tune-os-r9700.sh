#!/usr/bin/env bash
# Lossless Linux OS tuning for 2x AMD Radeon AI PRO R9700 (PCI 0x1002:0x7551) + Radiance
# Safe 24/7 defaults (no GPU undervolting, never touches AMD iGPU, fully reversible via --revert).
#
# Usage:
#   sudo ./scripts/tune-os-r9700.sh [--user USERNAME] [--gpu-mode compute|fabric|high]
#   sudo ./scripts/tune-os-r9700.sh --revert
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "ERROR: Please run with sudo: sudo $0 $*" >&2
  exit 1
fi

TARGET_USER="${SUDO_USER:-$(logname 2>/dev/null || echo root)}"
GPU_MODE="compute"
REVERT=0
APPLY_ONLY=0
TTM_GIB=100

while [ $# -gt 0 ]; do
  case "$1" in
    --user)       TARGET_USER="${2:?}"; shift 2 ;;
    --gpu-mode)   GPU_MODE="${2:?}"; shift 2 ;;
    --ttm-gib)    TTM_GIB="${2:?}"; shift 2 ;;
    --apply-only) APPLY_ONLY=1; shift ;;
    --revert)     REVERT=1; shift ;;
    -h|--help)    sed -n '2,8p' "$0"; exit 0 ;;
    *)            echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ "$GPU_MODE" != "compute" ] && [ "$GPU_MODE" != "fabric" ] && [ "$GPU_MODE" != "high" ] && [ "$GPU_MODE" != "auto" ]; then
  echo "ERROR: --gpu-mode must be compute, fabric, high, or auto" >&2
  exit 2
fi

SCRIPT_PATH="$(readlink -f "$0")"

apply_runtime() {
  local mode="$1" gov="$2" epp="$3" aspm="$4"
  for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -w "$f" ] && echo "$gov" > "$f"
  done
  for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    [ -w "$f" ] && echo "$epp" > "$f"
  done
  if [ -w /sys/module/pcie_aspm/parameters/policy ]; then
    echo "$aspm" > /sys/module/pcie_aspm/parameters/policy || true
  fi
  # Match ONLY discrete Radeon AI PRO R9700 (PCI 0x1002:0x7551); never touch integrated GPU
  for card in /sys/class/drm/card[0-9]; do
    [ -r "$card/device/vendor" ] && [ -r "$card/device/device" ] || continue
    [ "$(cat "$card/device/vendor" 2>/dev/null || true)" = "0x1002" ] || continue
    [ "$(cat "$card/device/device" 2>/dev/null || true)" = "0x7551" ] || continue
    local lvl="$card/device/power_dpm_force_performance_level"
    local prof="$card/device/pp_power_profile_mode"
    # Reset to auto first so any prior 'high' sclk cap (2350 MHz on gfx1201) is cleared cleanly
    echo "auto" > "$lvl" 2>/dev/null || true
    if [ "$mode" = "compute" ]; then
      echo "manual" > "$lvl"
      echo "5" > "$prof"
    elif [ "$mode" = "fabric" ]; then
      # Stock-voltage max fabric/memory/SoC DPM lock (fclk=2400, socclk=1476, mclk=1258) with unlocked sclk (~3.16-3.20 GHz).
      # Note: draws ~56 W/card idle and shares the 300 W PPT cap with sclk (~1.5-2.8 tok/s slower sustained than --gpu-mode compute).
      echo "manual" > "$lvl"
      echo "5" > "$prof"
      for tbl in pp_dpm_fclk pp_dpm_socclk pp_dpm_mclk; do
        if [ -w "$card/device/$tbl" ]; then
          local top_idx
          top_idx="$(awk -F: '/^[[:space:]]*[0-9]+:/{idx=$1} END{gsub(/[^0-9]/,"",idx); print idx}' "$card/device/$tbl")"
          [ -n "$top_idx" ] && echo "$top_idx" > "$card/device/$tbl" || true
        fi
      done
    elif [ "$mode" = "high" ]; then
      # WARNING: on gfx1201 (R9700) 'high' caps sclk at ~2320 MHz (disables 2.9+ GHz boost, ~14% slower).
      # Prefer --gpu-mode fabric or --gpu-mode compute instead.
      echo "high" > "$lvl"
    else
      echo "auto" > "$lvl"
      echo "0" > "$prof" 2>/dev/null || true
    fi
  done
}

if [ "$APPLY_ONLY" -eq 1 ]; then
  apply_runtime "$GPU_MODE" "performance" "performance" "performance"
  exit 0
fi

if [ "$REVERT" -eq 1 ]; then
  echo "[tune-os-r9700] Reverting OS tuning to defaults..."
  systemctl disable --now r9700-perf-tune.service 2>/dev/null || true
  systemctl disable --now r9700-dma-latency.service 2>/dev/null || true
  rm -f /etc/systemd/system/r9700-perf-tune.service         /etc/systemd/system/r9700-dma-latency.service         /etc/sysctl.d/99-r9700-llm.conf         /etc/security/limits.d/99-radiance.conf         /etc/systemd/user.conf.d/99-radiance-memlock.conf         /etc/systemd/system/user@.service.d/99-radiance-memlock.conf         /etc/modprobe.d/99-amdgpu-ttm.conf
  sysctl -w vm.swappiness=60 vm.vfs_cache_pressure=100 kernel.sched_autogroup_enabled=1 >/dev/null
  apply_runtime "auto" "powersave" "balance_performance" "default"
  systemctl daemon-reload
  echo "[tune-os-r9700] Reverted cleanly."
  exit 0
fi

echo "[tune-os-r9700] Applying lossless tuning (user=${TARGET_USER}, gpu-mode=${GPU_MODE}, ttm=${TTM_GIB} GiB)..."

cat > /etc/sysctl.d/99-r9700-llm.conf <<'EOF'
vm.swappiness = 1
vm.vfs_cache_pressure = 50
kernel.numa_balancing = 0
kernel.sched_autogroup_enabled = 0
EOF
sysctl --system >/dev/null

# Unlimited RLIMIT_MEMLOCK so Radiance can mlock pinned expert host pool + RAM n-grams
cat > /etc/security/limits.d/99-radiance.conf <<EOF
${TARGET_USER} soft memlock unlimited
${TARGET_USER} hard memlock unlimited
EOF

mkdir -p /etc/systemd/user.conf.d /etc/systemd/system/user@.service.d
cat > /etc/systemd/user.conf.d/99-radiance-memlock.conf <<'EOF'
[Manager]
DefaultLimitMEMLOCK=infinity
EOF
cat > /etc/systemd/system/user@.service.d/99-radiance-memlock.conf <<'EOF'
[Service]
LimitMEMLOCK=infinity
EOF

# Raise amdgpu TTM pinned host RAM limit (default is 50% of RAM; takes effect after reboot)
TTM_PAGES=$(( TTM_GIB * 262144 ))
cat > /etc/modprobe.d/99-amdgpu-ttm.conf <<EOF
options ttm pages_limit=${TTM_PAGES}
EOF

# Hold /dev/cpu_dma_latency=0 for ~1 us GPU interrupt wakeup (no busy-spin power waste)
cat > /etc/systemd/system/r9700-dma-latency.service <<'EOF'
[Unit]
Description=Hold /dev/cpu_dma_latency=0 for low-latency GPU interrupt wakeup
After=multi-user.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 -c "import os, struct, signal; fd = os.open('/dev/cpu_dma_latency', os.O_WRONLY); os.write(fd, struct.pack('<i', 0)); signal.pause()"
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

# Run after power-profiles-daemon (if installed) so desktop power profiles don't reset CPU EPP
cat > /etc/systemd/system/r9700-perf-tune.service <<EOF
[Unit]
Description=R9700 + CPU performance governor and PCIe ASPM performance (${GPU_MODE})
After=multi-user.target power-profiles-daemon.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=${SCRIPT_PATH} --apply-only --gpu-mode ${GPU_MODE}

[Install]
WantedBy=multi-user.target
EOF

apply_runtime "$GPU_MODE" "performance" "performance" "performance"
systemctl daemon-reload
systemctl enable r9700-perf-tune.service >/dev/null
systemctl enable --now r9700-dma-latency.service >/dev/null
echo "[tune-os-r9700] Done! Reboot once if TTM pages_limit was newly raised."
