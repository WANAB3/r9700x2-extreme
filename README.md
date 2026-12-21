<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/r9700x2-lockup-dark.svg">
    <img src="docs/media/r9700x2-lockup-light.svg" alt="r9700x2-extreme" width="380">
  </picture>
</p>

<h3 align="center">Strictly-lossless RDNA4 (gfx1201) inference at extreme speed.</h3>
<p align="center">Unified Radiance v2.9.0 engine tuned for 2× and 1× AMD Radeon AI PRO R9700.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#optimizations">Optimizations</a> ·
  <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://codeberg.org/StillDeadcode/radiance"><img src="https://img.shields.io/badge/Radiance-v2.9.0-E11D48?style=flat-square" alt="Radiance v2.9.0"></a>
  <img src="https://img.shields.io/badge/GPU-RDNA4%20gfx1201-F97316?style=flat-square" alt="RDNA4 gfx1201">
  <img src="https://img.shields.io/badge/Quality-100%25%20Lossless%20Default-10B981?style=flat-square" alt="100% Lossless Default">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563EB?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="README.ja.md">日本語</a></sub></p>

---

**Five model stacks. One unified `mod/r9700-extreme` branch (`Radiance v2.9.0`). Zero quality degradation by default.**
Every default profile runs with `tp-wire: exact`, unquantized `bf16` KV cache, exact speculative verification, and bit-verified parity (`5/5` greedy SHA-256 on Flash-Next, `10/10` on DeepSeek-V4.1, `0.9957` PPL ratio vs pure BF16 on NemoChonk).

### At a Glance (2× R9700, TP=2, Lossless Default)

| Model | Size / Residency | Peak Decode | 16K Cold Prefill | Context | Guide |
|---|---|---:|---:|---:|---|
| **Qwen3.8-Flash-Next** (`IQR-V4`) | `113.3 GiB` (VRAM + RAM) | **`355.9 tok/s`** (`616.6` edit) | **`9,288 tok/s`** | 200K–1M | [Guide →](docs/models/FLASH_NEXT.md) |
| **NemoChonk-95B-A7B** (`GPTQ+CD1`) | `53.4 GiB` (**100% VRAM**) | **`215.6 tok/s`** (`513.3` edit) | **`8,367 tok/s`** | **64K / 1M** | [Guide →](docs/models/NEMOCHONK.md) |
| **Muse Glimmer 1.5 30B** (`QSA` + `DFlash-2`) | `24.2 / 22.4 / 34.2 GiB` (**100% VRAM**) | **`317.5 / 278.0 tok/s`** (`B=16` **`913.7`**, **`234.3` @ 1M**) | **`5,547 tok/s`** (**`5,822`** @ 8K, **`4,638` @ 1M**) | **1M / 262K** | [Guide →](docs/models/MUSE_GLIMMER.md) |
| **DeepSeek-V4.1-Flash-1214** (`Unbound v2`) | `233 / 250 GB` (VRAM + RAM + NVMe) | **`120.8 tok/s`** (`159.5` peak) | **`5,740 tok/s`** | 16K–128K | [Guide →](docs/models/DEEPSEEK_V41.md) |
| **Qwen4-35B-A3B-FP8** | Native FP8 + 20B RAM N-gram | Native MTP (`d=1..9`) | Exact TP=2 | 128K | [Guide →](docs/models/QWEN4_35B.md) |

> Measured on 2× AMD Radeon AI PRO R9700 (`COMPUTE` DPM, no undervolt) · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · PCIe Gen5 x8/x8. Flash-Next also supports **1× R9700 (`TP=1`) AVX-512 Hybrid MoE** (`148.3 tok/s`).

<a id="models"></a>

## Models

Click any model below to expand its key benchmarks, conversion/launch commands, and link to its dedicated guide.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b> &nbsp;·&nbsp; <code>355.9 tok/s</code> decode · <code>9,288 tok/s</code> prefill · 2× &amp; 1× R9700</summary>

<br>

113.32 GiB `IQR-V4` MoE with GDN + QSA sparse attention and native serial MTP tree drafting. Runs strictly lossless (`Lv 0`) on **2× R9700 (`TP=2`)** or **1× R9700 (`TP=1` AVX-512 hybrid MoE)**, plus opt-in `Lv 1` / `Lv 2` speed presets reaching `393.7 tok/s` greedy and `10,048 tok/s` prefill.

| Setup / Workload | Stock 2.4.0 | `r9700x2-extreme` (`Lv 0`, Lossless) | `Lv 2` (Opt-in) |
|---|---:|---:|---:|
| 2× R9700 Greedy avg (`T=0.0`, code / prose / jp) | `286.4 tok/s` | **`355.9 tok/s`** *(v2.9 unified: `345.6`)* | **`393.7 tok/s`** |
| 2× R9700 Prod20 (`T=0.6, p=0.95, k=20`) | `~293.0 tok/s` | **`345.1 tok/s`** *(v2.9 unified: `339.5`)* | **`383.7 tok/s`** |
| 2× R9700 Verbatim code / JSON edit (`T=0.0`) | `541.1 tok/s` | **`616.6 tok/s`** *(v2.9 unified: `605.1`)* | **`693.2 tok/s`** |
| 2× R9700 16K / 32K cold prefill | `7,988 / 7,945` | **`9,288 / 9,255 tok/s`** *(v2.9: `9,074 / 9,052`)* | **`10,048 / 9,996`** |
| 1× R9700 (`TP=1`) AVX-512 Hybrid MoE | — | **`148.3 tok/s`** sampled / **`142.5`** greedy | — |

**Quick launch (2× R9700, `Lv 0` strictly lossless):**

```bash
# Using the launcher script (supports --lv 0 | 1 | 2)
FLASHNEXT_MODEL=/path/to/qwen3.8-next-flash-uncensored-iqr-v4.rad \
  ./start-flashnext-rad.sh --lv 0

# Or directly via radiance (edit model path in configs/r9700-x2-flashnext-lossless.yaml)
export RADIANCE_API_KEY="change-me" HIP_VISIBLE_DEVICES=0,1 RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

**[Full Flash-Next Guide (v2.9 verification, Lv 1 / Lv 2 table, 1× R9700 TP=1 setup) →](docs/models/FLASH_NEXT.md)**

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored</b> &nbsp;·&nbsp; 100% VRAM · 64K–1M ctx · <code>215.6 tok/s</code> BetterBench</summary>

<br>

`95.2B` total / `A6.7B` active hybrid architecture (Wide Residual + 32 GDP `r=3` + 8 NoPE Sparse MQA DSA + 28 OCP MXFP4 512-expert Latent Shortcut MoE + bundled MoE-MTP). Baked to **`53.44 GiB`** with pure-BF16 RADGRAM2 Hessian `GPTQ+CD1` (**PPL `11.5074` vs BF16 `11.5572` — ratio `0.9957`, zero degradation**), **100% VRAM-resident** with `0 B` host offload at both 64K and 1M BF16 context.

| Workload / Metric (2× R9700, TP=2, Lossless) | Baseline / Reference | `r9700x2-extreme` (`v2.9.0`) | Note |
|---|---:|---:|---|
| Official BetterBench `B=1` (`T=0.7`, direct / thinking) | — | **`215.6 / 208.5 tok/s`** | `file_edit 269.9`, `json 267.0` |
| Verbatim code / JSON edit (`T=0.0`, 420 tok) | `128.2 tok/s` (`spec=0`) | **`503.5–513.3 tok/s`** | **`4.00×`** (`2/2` SHA-256 exact) |
| Cold Prefill `16K / 32K / 64K` (BetterBench) | `4,200 tok/s` (initial) | **`8,258 / 8,122 / 7,695 tok/s`** | Raw 16K **`8,367.2 tok/s`** |
| 1M Context Scaling (`16K -> 1,010,267 tok`) | — | **`182.6 -> 27.7 tok/s`** | 100% passkey recall · QSA-DSA **`7.47×`** |
| Quality vs pure BF16 (`12,862` tok holdout) | PPL `11.5572` | **PPL `11.5074`** (`KLD 0.00367`) | Top-1 `93.5%` · `29/29` GPU tests |

**Convert & launch (64K default, or pass `configs/r9700-x2-nemochonk-1m-lossless.yaml` for 1M):**

```bash
# 1. Import HF checkpoint -> master .rad, then bake 53.44 GiB GPTQ+CD1 container
./build/bin/rad-convert --input /path/to/NemoChonk-Nano-95B-A7B-Uncensored --output /path/to/nemochonk-bf16-master.rad
CALIB=/path/to/radgram2_dir ./build/bin/rad-convert \
  --input /path/to/nemochonk-bf16-master.rad \
  --recipe data/recipes/mistral5-i8g128-bf16x12-gptq.recipe \
  --output /path/to/nemochonk-95b-uncensored-i8g128.rad

# 2. Launch (100% VRAM-resident, 64K BF16 KV)
NEMOCHONK_MODEL=/path/to/nemochonk-95b-uncensored-i8g128.rad ./start-nemochonk.sh
```

**[Full NemoChonk Guide (BetterBench breakdown, 1M depth sweep, QSA-DSA kernels) →](docs/models/NEMOCHONK.md)**

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B Uncensored + QSA + DFlash-2</b> &nbsp;·&nbsp; 100% VRAM <b>1M BF16 KV</b> · <code>234.3 tok/s</code> @ 1M · <code>913.7 tok/s</code> @ B=16 · <code>317.5 / 278.0 tok/s</code> B=1 · <code>5,822 tok/s</code> prefill</summary>

<br>

Dense 30B with replicated 5-layer block-diffusion drafter (`DFlash-2` `repl_layers=true`, adaptive `15/23`-node `B=1` & `M<=64` multi-sequence tree verify + 23-token Online Suffix + GPU-autonomous `AHEAD_SAMPLE`), **TP=2 Half-Range 128-CU BF16 WMMA QSA sparse indexing** (`tamanekokoro` QSA on 13 full-attn layers + `39/52` SWA-2048 layers -> **`2,359,680`–`2,435,736` unquantized BF16 tokens 100% in VRAM** with `0 B` wasted VRAM at `max-num-seqs: 8–16`!), and verified capability & zero-refusal uncensoring (`33,350`-tok PPL `+0.63%` vs Stock BF16, `HumanEval 98.78%`, `GSM8K 96.0%`, `MATH-500 93.0%`, `0.00%` XSTest/JBB policy refusal, `98.65%` AdvBench-520 compliance).

| Workload / Metric (`TP=2` exact, `bf16` KV, 100% VRAM) | `Hybrid Supreme IQ4R-V4-MCKP + QSA` (`24.18 GiB`, **1M ctx**) | `IQ4R-V4-DF2` (`22.36 GiB`, 262K) | `IQ8R-V4-DF2` (`34.22 GiB`, 262K) |
|---|---:|---:|---:|
| **BetterBench Weighted Combined (`B=1`, `T=0.7`)** | **`278.0 tok/s`** (Greedy **`365.4–368.3`**, `635.8 GB/s` BF16 `lm_head`) | **`317.5 tok/s`** (`20.5 ms` p99) | **`221.6 tok/s`** (`29.2 ms` p99) |
| `json` / `file_edit` / `math` / `code` (`B=1`, `T=0.7`) | **`455.2 / 444.1 / 401.9 / 305.3 tok/s`** (Greedy `file_edit` **`471.8`**, `code` **`315.0`**) | **`454.9 / 520.4 / 432.7 / 337.9`** | **`342.9 / 333.3 / 308.6 / 236.8`** |
| Cold Prefill `2K / 8K / 16K` (Dual-Engine 0-CU SDMA) | **`5,131 / 5,822 / 5,247 tok/s`** (`1M` Cold PF **`4,503–4,638 tok/s`**) | **`4,690 / 5,695 / 5,547 tok/s`** | **`4,584 / 5,274 / 5,202 tok/s`** |
| **Wave-3 `1M` Sweep (`32K -> 128K -> 500K -> 1M`, `B=1`)** | **`239.2 -> 222.5 -> 206.3 -> 234.3 tok/s`** (`T=0.7`; `T=0` @ 1M **`170.6 tok/s`**; 1M turn TTFT **`547 ms`**) | — (262K dense) | — (262K dense) |
| **Full-VRAM Concurrency (`B=4 / 8 / 16`, `0 B` wasted)** | **`586.3 / 722.3 / 913.7 tok/s`** stream (`476.8 / 557.7 / 753.3` wall) | — | — |
| **All-`1M` Concurrency (`1M全員`: Shared `B=16` / Indep `1M×2`)** | Shared `B=16`: **`747.6 tok/s`** (`506.6` wall) · Unshared `1M×2`: **`280.6 tok/s`** (`222.7` wall) | — | — |
| **`7900-XTX` 3-Task Suite (`code` / `en` / `tech`, `T=0`)** | **`362.1 / 128.8 / 176.9 tok/s`** (Combined **`229.2 tok/s` = `1.93×`** vs 7900 XTX `118.5`) | — | — |

**Quick launch (2× R9700, 100% VRAM-resident, Full-VRAM `max-num-seqs: 16` + 1M BF16 KV default):**

```bash
./start-muse-glimmer15.sh          # Flagship: Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2 (1M BF16 KV, 2.36M VRAM tokens)
./start-muse-glimmer15.sh --iq4r   # Dense IQ4R-V4-DF2 (262K BF16 KV, 520+ tok/s file_edit)
./start-muse-glimmer15.sh --iq8r   # Dense IQ8R-V4-DF2 (262K BF16 KV, 8-bit CalibFull GPTQ)
```

**[Full Muse Glimmer 1.5 Guide (Wave-3 1M sweep, `B=1..16` & `1M全員` concurrency guide, 9 OSS capability + 1,230-prompt refusal audits) →](docs/models/MUSE_GLIMMER.md)**

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Unbound v2</b> &nbsp;·&nbsp; <code>120.8 tok/s</code> sampled · <code>113.4 tok/s</code> greedy · <code>5,740 tok/s</code> prefill</summary>

<br>

Supports both **`UD-IQ1_S`** (`233 GB`) and **`UD-IQ1_M`** (`250 GB`, lossless `IQ2_XS`/`IQ2_S` RDNA4 WMMA, zero disk spill on 128 GiB RAM) with disk-backed Gen5 NVMe Engram, `5.8 GiB` DDR5 `RowCache`, in-place GPU Dual-RTN Unbound v2 patching (`0 B` extra disk), and temperature-aware DSpark cutoff (`10/10` SHA-256 bit-identical vs `spec=0`).

| Workload (2× R9700, TP=2, Lossless) | `v2.9.0` Baseline | `UD-IQ1_S` (Wave 6 / Wave 7 Unbound v2) | `UD-IQ1_M` (`IQ2_XS/S`) |
|---|---:|---:|---:|
| W5 Prod20 (`T=0.6, p=0.95`, 5 tasks × 4 seeds) | — | **`120.77 / 120.38 tok/s`** (`math 148.2`, peak **`159.5`**) | **`99.15 tok/s`** |
| W5 Greedy (`T=0.0`, 256 tok, 5 tasks) | `67.29 tok/s` | **`110.04 / 113.42 tok/s`** (**`+68.6%`**) | **`87.63 tok/s`** |
| 16K Unique Cold Prefill (`EV-100000` exact) | — | **`5,739.9 tok/s`** (`2.79 s` TTFT) | **`2,856.0 tok/s`** |
| Parity & Numerical Integrity | baseline | **`10/10` SHA-256** · `4/4` DET4 `0.000000` logprob diff | `6/6` cold↔warm SHA-256 |

**Quick launch (edit `model:` in `configs/r9700-x2-ds41-uncensored-lossless.yaml`):**

```bash
export RADIANCE_API_KEY="change-me" HIP_VISIBLE_DEVICES=0,1 RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_DS41_STEP_TRIM=6 RADIANCE_PLACE_SHADOW=1 RADIANCE_TURNOVER_SLOTS=1 RADIANCE_TURNOVER_FLOOR=0
export RADIANCE_SCRATCH_RESERVE_MIB=16 RADIANCE_HEAT_PROFILE_PRIOR=8 RADIANCE_HEAT_MOVES=3
export RADIANCE_HEAT_HYST=2.80 RADIANCE_HEAT_MIN_GAIN=5.50 RADIANCE_HEAT_DECAY=0.9970
export RADIANCE_HEAT_PREFILL_MOVES=16 RADIANCE_HEAT_CREDIT_CAP=2048 RADIANCE_LEND_PROFILE=0 RADIANCE_LEND_SKIP_DRAFT=1
export RADIANCE_DSPARK_AUTO_TEMP=1 RADIANCE_DSPARK_CUTOFF_MIN=1 RADIANCE_DSPARK_WALK_FORM=1
./build/bin/radiance --config configs/r9700-x2-ds41-uncensored-lossless.yaml
```

**[Full DeepSeek-V4.1 Guide (Wave 1–7 optimizations, UD-IQ1_M settings, NVMe APST tuning) →](docs/models/DEEPSEEK_V41.md)**

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B-FP8</b> &nbsp;·&nbsp; Native FP8 · 20B Host-RAM N-gram · Native MTP</summary>

<br>

Serves the official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) checkpoint natively with `tp=2`, `tp-wire: exact`, BF16 KV cache, FP32 recurrent state, 4-token GQA8 pages, host-RAM 20B n-gram table, and native adaptive MTP (`d=1..9`). Optional `132.6 MiB` U2 draft-only vocabulary projection available without altering target logits.

```bash
# 1. Convert official FP8 snapshot (do not reuse Flash-Next recipes or presets)
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9

# 2. Edit model: in configs/r9700-x2-qwen4-35b-fp8.yaml, then launch
export RADIANCE_API_KEY="change-me" HIP_VISIBLE_DEVICES=0,1
./build/bin/radiance --config configs/r9700-x2-qwen4-35b-fp8.yaml
```

**[Full Qwen4-35B-A3B-FP8 Guide (conversion, optional U2 draft head, YAML details) →](docs/models/QWEN4_35B.md)**

</details>

<a id="install"></a>

## Install & Build

Build once for `gfx1201` (AMD Radeon AI PRO R9700) — all five models share the same binary and `libr4d` kernel library.

<details open>
<summary><b>Quick build &amp; optional Linux OS tuning</b></summary>

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# Configure and build for RDNA4 (gfx1201)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# Optional: strictly-lossless Linux OS tuning (COMPUTE DPM, no GPU undervolt, reversible via --revert)
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute
```

> **Prerequisites:** Linux with ROCm (`hipcc` + `amdgpu` driver for `gfx1201`), CMake `>= 3.21`, Ninja, C++20 compiler, and Resizable BAR enabled in UEFI.

</details>

[Full Install & Build Guide](docs/INSTALL.md) · [Bare-Metal Rig Setup (BIOS / Arch / P2P)](docs/PREPARING_YOUR_RIG.md) · [Docker](docs/DOCKER.md)

<a id="hardware"></a>

## Hardware & Requirements

| Setup | Recommended Specs | Supported Models |
|---|---|---|
| **2× Radeon AI PRO R9700** (`TP=2`, `64 GiB` VRAM) | PCIe Gen5 x8/x8 + ReBAR ON · 128 GiB DDR5 · Gen5 NVMe (for DS41 Engram) | **All 5 models** (`NemoChonk` & `Muse Glimmer 1.5` 100% VRAM-resident) |
| **1× Radeon AI PRO R9700** (`TP=1`, `32 GiB` VRAM) | AVX-512 CPU (e.g. Ryzen 9 9950X3D) · 128 GiB DDR5 · ReBAR ON | **Qwen3.8-Flash-Next** Hybrid MoE (`148.3 tok/s`) · **Muse Glimmer 1.5** (`IQ4R-V4`) |
| **OS & Power Tuning** | `sudo ./scripts/tune-os-r9700.sh --gpu-mode compute` *(never `--gpu-mode high` on R9700)* | Reversible via `--revert` · 0 GPU undervolt |

<a id="optimizations"></a>

## Key Optimizations

<details>
<summary><b>What makes <code>r9700x2-extreme</code> faster on RDNA4 (<code>gfx1201</code>) — zero quality loss</b></summary>

<br>

- **RDNA4 Prefill & TTFT Kernels**: Zero-spill `W=1, KPF=2` QSA sparse prefill (`r4dchain_attn_sparse_prefill_ghq`, `2.33×`), PF4 `hc_read` with pre-swizzled `udec` + WHT int8 epilogue (`RT=64` / `RT=32`), zero-spill `gdn_chunk_scan` (`1.25×`), fused `gdn_gated_rmsnorm_had_quant_i8g` (`1.47×`), 4-stream `ar_hc_write`, multi-block `gather_inv` (`3.31×`), LDS-only barriers across `mtp_prefill` / `gemm_bf16_nt` / `qsa_select`, and `early_push_prefill` (`27.9–30.2 ms` warm short TTFT).
- **RDNA4 Decode & `r4dchain`**: Direct-to-LDS `TrellisMad` streaming (`iqr_m16` / `moe_iqr`), `VS=2` vectorized GDN conv-recurrent decode (0 token-loop barriers), zero-spill router scatter & paged attention, register-cached 2-rank exact AR, and zero-MALL-flush `SCOPE_SYS` blits.
- **GPU-Autonomous Speculative Pipeline**: Zero-scratch (`0 B` spill) `RADIANCE_AHEAD_SAMPLE=1` chains `ADV_TRUNK -> Verify -> ADV_SAMPLE_PREP -> Sampler::run_burst -> ADV_ACCEPT` on GPU with zero CPU sampler staging, plus zero-sync tail-grafted RheoSampling MTP trees and streak-gated 2×-lookahead suffix drafting.
- **Zero-CU Hardware SDMA P2P & Small-Payload Decode P2P (`TP=2` PCIe Gen5 x8/x8)**: `rad_aql_p2p_sdma_rsag_*` offloads 2-shot Reduce-Scatter + INT8+Scale All-Gather onto `HSA_AMD_SDMA_ENGINE_0` + AQL 2-signal hardware `barrier2` (`55.34 GB/s` full-duplex = `87.8%` of PCIe Gen5 x8 limit, `0` CUs / `0.0%` compute contention, `RADIANCE_P2P_SDMA=1` default, `4/4` even+odd-`M` SHA-256 0-ULP parity), while decode P2P unlocks `THR=512 + r4dchain`, `while_wait` gain/refusal-vector preload, LDS-only `sumsq`/`cvec` barriers, small-payload `ar_setup` block sizing (`-29%` standalone 1-shot AR, `-12.4%` full-model `ar_rmsnorm_had_quant_i8g` to `26.3 µs/call`), and an upstream `r4d_ar_seq.h` `drain=4` global-store drain fix.
- **Muse Glimmer 1.5 (1M QSA + MCKP) & NemoChonk Long-Context**: 128-CU BF16 WMMA `qsa_score_mx` + `qsa_tree_prep` in-tree ancestor scoring + 128-CU Split-and-Merge `qsa_select_tree` (`tree_vpg=18`, 0-to-1M DFlash-2 tree verify at **`200.2 tok/s` @ 1M BF16 KV**), 2D-grid `logits_gemm_wide_ch_kernel` reaching **`635.8 GB/s` (`99.3%` GDDR6)** on untouched BF16 `lm_head`, Dual-Engine (`ENGINE_0` + `ENGINE_1`) 256-slot 0-CU P2P SDMA (`5,822 tok/s` 8K / `4,373 tok/s` 1M cold prefill), band-pass adaptive `15/23`-node DFlash-2 tree + `AHEAD_SAMPLE` + 23-token Online Suffix + turn-end KV/draft snapshots (`74–150 ms` multi-turn TTFT up to 500K), `558.9 GB/s` 0-ULP `kTrellisMad` hoist, and NemoChonk hierarchical QSA-DSA (`7.47×` 512K decode tree).
- **DeepSeek-V4.1 Waves 1–7**: Exact-integer BF16 WMMA (`IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`Q5_K`/`Q6_K`, `1,039,170/1,039,170` PASS), TP=2 `gg_split`, cooperative-LDS MoE prefill, `TAIL_CONE` exact causal pruning, `5.8 GiB` DDR5 Engram `RowCache`, in-place GPU Dual-RTN Unbound v2 patcher, and temperature-aware DSpark cutoff.
- **1× R9700 AVX-512 Hybrid MoE**: Parallel split of host-RAM cold experts across PCIe (`25%`) + AVX-512 CPU pool (`75%`, `libr4d/r4d_moe_cpu_hybrid.cpp`) + `R4D_MOE_IQR_NOSTRADDLE`.

</details>

<a id="docs"></a>

## Documentation & Benchmarks

| Topic | English | 日本語 |
|---|---|---|
| **Install, Build & OS Tuning** | [`docs/INSTALL.md`](docs/INSTALL.md) | [`docs/ja/INSTALL.md`](docs/ja/INSTALL.md) |
| **Qwen3.8-Flash-Next** (2× / 1× R9700 + `Lv 0/1/2`) | [`docs/models/FLASH_NEXT.md`](docs/models/FLASH_NEXT.md) | [`docs/ja/models/FLASH_NEXT.md`](docs/ja/models/FLASH_NEXT.md) |
| **Mistral 5 Nano / NemoChonk-95B** (64K & 1M) | [`docs/models/NEMOCHONK.md`](docs/models/NEMOCHONK.md) | [`docs/ja/models/NEMOCHONK.md`](docs/ja/models/NEMOCHONK.md) |
| **Meta Muse Glimmer 1.5 30B + DFlash-2** | [`docs/models/MUSE_GLIMMER.md`](docs/models/MUSE_GLIMMER.md) | [`docs/ja/models/MUSE_GLIMMER.md`](docs/ja/models/MUSE_GLIMMER.md) |
| **DeepSeek-V4.1-Flash-1214 Unbound v2** | [`docs/models/DEEPSEEK_V41.md`](docs/models/DEEPSEEK_V41.md) | [`docs/ja/models/DEEPSEEK_V41.md`](docs/ja/models/DEEPSEEK_V41.md) |
| **Qwen4-35B-A3B-FP8** | [`docs/models/QWEN4_35B.md`](docs/models/QWEN4_35B.md) | [`docs/ja/models/QWEN4_35B.md`](docs/ja/models/QWEN4_35B.md) |
| **Round-by-Round Logs & Roofline Proof** | [`docs/R9700_BENCHMARKS.md`](docs/R9700_BENCHMARKS.md) | — |
| **Upstream Radiance Reference Docs** | [`docs/`](docs/) | — |

> **Historical Milestone Tags:** `v2.5-fn-freeze` (legacy `v2.5.0` Flash-Next branch) · `v2.9-ds41-freeze` (DeepSeek-V4.1 Wave 6 snapshot).

## License & Attribution

Based on **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)** (`v2.9.0`), licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) (Copyright 2026 Deadcode and the radiance contributors).
