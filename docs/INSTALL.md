# Install, Build & OS Tuning

[← Back to README](../README.md) · **English** | [日本語](ja/INSTALL.md)

Build `r9700x2-extreme` (Radiance `v2.9.0` base) once for **AMD RDNA4 (`gfx1201`, Radeon AI PRO R9700)**. All five supported model stacks share the same `build/bin/radiance`, `build/bin/rad-convert`, and `libr4d` kernel plugin.

---

## 1. Prerequisites

| Component | Requirement | Notes |
|---|---|---|
| **GPU** | 1× or 2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each) | PCIe Gen5 x8/x8 on CPU lanes recommended for `TP=2` P2P |
| **UEFI / BIOS** | **Above 4G Decoding: ON**, **Resizable BAR: ON**, **CSM: OFF** | Required for direct VRAM argument writes and large-BAR P2P |
| **OS & Driver** | Linux with ROCm (`hipcc` + `amdgpu` kernel driver supporting `gfx1201`) | See [Bare-Metal Rig Setup](PREPARING_YOUR_RIG.md) for a full Arch Linux walkthrough |
| **Build Tools** | `cmake >= 3.21`, `ninja`, C++20 compiler (`gcc`/`clang`), `git` | Python 3 is used by launcher scripts (`start-*.sh`) |
| **Host RAM** | 64–128 GiB DDR5 | 128 GiB recommended for `Flash-Next` (1×/2×), `DeepSeek-V4.1` (`UD-IQ1_S`/`UD-IQ1_M`), and `Qwen4-35B` 20B n-gram table |
| **NVMe SSD** | PCIe Gen5 NVMe (optional) | Only needed for disk-backed Engram in `DeepSeek-V4.1` |

---

## 2. Clone & Build from Source

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# Configure and build for RDNA4 (gfx1201)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"
```

> **Tip:** Leaving `-DRAD_GPU_TARGETS` unset auto-detects installed ROCm GPUs on the build machine. Passing `-DRAD_GPU_TARGETS=gfx1201` compiles only RDNA4 (`libr4d` + `libgeneric`) for fastest build times.

<details>
<summary><b>Build options &amp; running the test suite</b></summary>

<br>

The bundled helper script [`build.sh`](../build.sh) wraps configure, build, and fast CTest checks:

```bash
./build.sh              # auto-detect GPUs, build, and run fast CTests
./build.sh -c           # clean rebuild
./build.sh --no-hip     # host-only build (no ROCm required)
```

Verify the compiled binaries and RDNA4 device kernels on 2× R9700:

```bash
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
ctest --test-dir build -L '^fast$' -j8 --output-on-failure
```

</details>

---

## 3. Optional Lossless Linux OS Tuning

[`scripts/tune-os-r9700.sh`](../scripts/tune-os-r9700.sh) applies safe, 24/7, strictly-lossless Linux settings (CPU `performance` governor/EPP, PCIe ASPM off, TTM pinned-memory headroom, and discrete R9700 DPM mode — **no GPU undervolting**, never touches integrated AMD iGPUs, fully reversible).

```bash
# Apply recommended 24/7 COMPUTE DPM profile
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# Revert all changes at any time
sudo ./scripts/tune-os-r9700.sh --revert
```

### GPU DPM Mode Comparison on Radeon AI PRO R9700 (`gfx1201`)

| `--gpu-mode` | Behavior on R9700 | Recommendation |
|---|---|---|
| **`compute`** | Sets `COMPUTE` power profile with full dynamic SCLK boost under 300 W PPT + low idle power | **Recommended** (fastest sustained decode & prefill) |
| **`fabric`** | Locks stock `fclk=2400` / `socclk=1476` / `mclk=1258` with dynamic SCLK (`~56 W/card` idle) | Optional (~1.5 tok/s slower when PPT-limited) |
| **`high`** | SMU caps SCLK at ~2,320 MHz, disabling 2.9+ GHz boost (**~14% slower**) | **Not recommended on R9700** |

### Optional NVMe Low-Latency Tuning (for DeepSeek-V4.1 Disk Engram)

Disabling NVMe APST autonomous power state transitions eliminates latency spikes when reading the 103 GiB disk-backed Engram table:

```bash
echo 0  | sudo tee /sys/module/nvme_core/parameters/default_ps_max_latency_us
echo on | sudo tee /sys/class/nvme/nvme*/power/control
```

---

## 4. Docker

Pre-configured container builds and ROCm passthrough details live in [`docs/DOCKER.md`](DOCKER.md) and [`Dockerfile`](../Dockerfile).

---

## 5. Connecting Clients (OpenAI-Compatible API)

Once any model is running (default `http://127.0.0.1:8080` or `0.0.0.0:8080`), query it via standard OpenAI `/v1/chat/completions` and `/v1/models` endpoints:

```bash
curl -s http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer ${RADIANCE_API_KEY}" | jq .

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${RADIANCE_API_KEY}" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128
  }'
```

---

## 6. Troubleshooting

<details>
<summary><b>Common issues &amp; quick checks</b></summary>

<br>

- **Set visible GPUs explicitly on systems with an AMD iGPU:**
  Always export `HIP_VISIBLE_DEVICES=0,1` and `ROCR_VISIBLE_DEVICES=0,1` (or `0` for `TP=1`) so Radiance targets only the discrete R9700 cards.
- **Keep `RADIANCE_HOME` pointed at your build's kernel directory:**
  Export `RADIANCE_HOME="$PWD/build/radiance_home"` (and ensure `$RADIANCE_HOME/kernels` is discoverable if running outside the repo root).
- **`GPU lost from bus` in kernel logs:**
  If `journalctl -k -b | grep "device lost from bus"` matches, reboot the host before restarting `radiance` (the bundled `start-flashnext-rad.sh` checks this automatically).
- **Do not leak Flash-Next `Lv 1` / `Lv 2` environment variables into other models:**
  Run `Qwen4-35B-A3B-FP8`, `NemoChonk`, `Muse Glimmer 1.5`, and `DeepSeek-V4.1` in a clean shell without `RADIANCE_VERIFY_TOL`, `RADIANCE_MOE_PRUNE`, or `RADIANCE_QSA_TOPK`.

</details>

---

## Next Step: Choose a Model Guide

- [Qwen3.8-Flash-Next (2× / 1× R9700 + `Lv 0/1/2`) →](models/FLASH_NEXT.md)
- [Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored (64K & 1M) →](models/NEMOCHONK.md)
- [Meta Muse Glimmer 1.5 30B Uncensored + DFlash-2 →](models/MUSE_GLIMMER.md)
- [DeepSeek-V4.1-Flash-1214 Unbound v2 (`UD-IQ1_S` / `UD-IQ1_M`) →](models/DEEPSEEK_V41.md)
- [Qwen4-35B-A3B-FP8 →](models/QWEN4_35B.md)
