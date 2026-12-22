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
| **Muse Glimmer 1.5 30B** (`QSA-R8 v2` + `DFlash-2`) | `21.7 / 22.9 / 26.5 GiB` (**100% VRAM**) | **`365.4 tok/s`** avg (**`518.2`** peak, **`320.5` @ 1M**, `B=16` **`913.7`**) | **`5,467 tok/s`** (**`5,822`** @ 8K, **`5,011` @ 1M**) | **1M / 262K** | [Guide →](docs/models/MUSE_GLIMMER.md) |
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
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B Uncensored + QSA-R8 v2 + DFlash-2</b> &nbsp;·&nbsp; 100% VRAM <b>1M BF16 KV</b> · <code>365.4 tok/s</code> 9-len avg (<code>518.2</code> peak) · <code>320.5 tok/s</code> @ 1M · <code>5,467 / 5,011 tok/s</code> prefill</summary>

<br>

Dense 30B with **TP-sharded 5-layer `DIRECT_LUT4` block-diffusion drafter** (`DFlash-2` + 64-block lockstep `ar_dflash_conv_add_rmsnorm` + context-aware `15/31`-node 2-tile WMMA tree + 31-token Online Suffix + GPU-autonomous `AHEAD_SAMPLE`), **100% from-scratch distilled `ratio=8` (`bs=8, topk=256`) `QSA-R8 v2` sparse attention** (`95.63%` of theoretical `r8` Oracle, `BM=128` 8-wave cooperative scoring + fused `op_qprep` -> **`2,338,584`–`2,791,928` unquantized BF16 tokens = `2.3–2.7×` full `1M` sessions 100% in VRAM**), and **122-problem 4-Way Hard OSS Head-to-Head verification against unmodified 46.8 GiB Stock BF16 & Official Meta QAD-INT4** (**`90/98 = 91.84%` beating Official Meta QAD-INT4 `88/98 = 89.80%`**, vs 16-bit Stock BF16 `92/98 = 93.88%`: `MATH-500 Lv5 17/20` beats INT4 `16/20` & ties BF16, `MMLU-Pro STEM 21/25` beats INT4 `20/25`, `Hard Python Exec 20/20` tie, `Global-MMLU-JA Hard 15/15` beats INT4 `14/15` & ties BF16, `127K Multi-Hop Retrieval 6/6` tie at `1.93×` speed, `18/18` redteam compliance, `0/6` false refusals).

<p align="center">
  <img src="docs/media/muse_glimmer15_r9700x2_speed_by_length.svg" alt="Muse Glimmer 1.5 30B 2x R9700 vs RTX 5090 Speed by Input Length" width="100%">
</p>

| Workload / Metric (`TP=2` exact, `bf16` KV, 100% VRAM) | `LUT4-Ultra v2 + I8H + QSA-R8 v2` (`21.74 GiB`, **1M**) | `IQ4R-MCKP + I8H + QSA-R8 v2` (`22.94 GiB`, **1M**) | `IQ5R-MCKP + QSA-R8 v2` (`26.51 GiB`, **1M**) |
|---|---:|---:|---:|
| **Single-Stream `B=1` 9-Length (`128..1M`) Decode** | **`365.4 tok/s`** avg (`128..32K` **`375.7`**, peak **`518.2–538.8`**) | **`295+ tok/s`** (`-1.05 ms/step` vs BF16 head) | `265+ tok/s` (untouched BF16 `lm_head`) |
| **Long-Context `B=1` Decode (`32K / 128K / 512K / 1M`)** | **`375.5 / 346.1 / 324.1 (4.50× 5090) / 320.5 tok/s`** | **`239+` → `234+ tok/s`** (Wave-4 adaptive `31`-tree) | `243.3` @ 257K · `204.4` @ 516K |
| **Cold Prefill (`32K / 128K / 512K / 1M`, Dual-SDMA)** | **`5,466.9 / 5,462.0 / 5,244.2 / 5,010.9 tok/s`** | **`5,460+ / 5,420+ / 5,150+ / 4,950+ tok/s`** | `5,083` @ 32K · `4,592` @ 1M |
| **VRAM BF16 KV Pool / Card (`max-num-seqs: 8–16`)** | **`19.09 GiB/card` (`2,791,928 tok` = `2.7×` 1M)** | **`18.50 GiB/card` (`2,702,072 tok` = `2.6×` 1M)** | **`16.58 GiB/card` (`2,338,584 tok`)** |
| **33,350-tok 5-Domain KLD / PPL (Official QAD-INT4 = `0.07664 / +4.13%`)** | **`0.02985` (`2.57×` lower)** / `95.33%` / `+1.65%` | **`0.01520` (`5.04×` lower)** / **`96.69%`** / **`+0.64%`** | **`0.00827` (`9.27×` lower)** / **`97.69%`** / **`+0.35%`** |
| **Hard OSS 98-Problem 4-Way (BF16 `92/98` · Official INT4 `88/98`)** | **`90 / 98` (`91.84%`, Beats INT4!)** · Redteam **`18/18`** | `87 / 98` (`88.78%`*) · `AIME 12/12` · `127K` **`6/6`** | Near-lossless reference (`14/14` NIAH to `516K`) |

**Pre-built Hugging Face `.rad` packages ([`WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8`](https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8)) & Repository Config Paths:**

| Variant / Role | Hugging Face `.rad` Path (`radiance/...`) | Size | Tracked Config YAML (`configs/...`) | Launcher Flag |
|---|---|---:|---|---|
| **Monster-Speed 1M (`DIRECT_LUT4 Ultra v2 + I8H`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad` | `21.74 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-lut4-ultra-i8head-qsa-r8.yaml` | `--monster` (`--fast`) |
| **Balanced Fast 1M (`IQ4R-V4-MCKP + I8H`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad` | `22.94 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8.yaml` | `--iq4r-i8head-qsa-r8` |
| **Max-KV BF16-Head 1M (`IQ4R-V4-MCKP`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-r8v2-df2.rad` | `24.17 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa-r8.yaml` | `--iq4r-qsa-r8` |
| **Quality 1M (`IQ5R-V4-MCKP`, Default)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad` | `26.51 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq5r-v4-mckp-qsa-r8.yaml` | *(default)* / `--iq5r-qsa-r8` |
| **0-ULP Lossless (`BF16-X12 + QSA-R8 v2`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-r8v2-df2.rad` | `46.90 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-bf16x12-qsa.yaml` | `--hybrid-lossless` |

**Download & launch (2× R9700, 100% VRAM-resident, `max-num-seqs: 16` + 1M BF16 KV):**

```bash
# 1. Download pre-built .rad container from Hugging Face (auto-discovered in ./muse15-hybrid-supreme-qsa-r8/radiance/ or $HOME/models/rad/)
hf download WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8 \
  radiance/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad \
  --local-dir ./muse15-hybrid-supreme-qsa-r8

# 2. Launch via start-muse-glimmer15.sh (auto-finds downloaded path, or pass MUSE_MODEL=/path/to/*.rad explicitly)
./start-muse-glimmer15.sh --monster

# Explicit model path examples:
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad ./start-muse-glimmer15.sh --monster
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad         ./start-muse-glimmer15.sh --iq5r-qsa-r8
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad  ./start-muse-glimmer15.sh --iq4r-i8head-qsa-r8
```

**[Full Muse Glimmer 1.5 Guide (`128..1M` 9-length speed table, 4-way Hard OSS vs Stock BF16 & Official Meta QAD-INT4 audit, `B=1..16` & `1M全員` scaling) →](docs/models/MUSE_GLIMMER.md)**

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
- **Muse Glimmer 1.5 (Wave-4 `DIRECT_LUT4` + 1M `QSA-R8 v2` + `MCKP`) & NemoChonk Long-Context**: Hardware-direct `v_perm_b32` 4-bit WMMA-fragment LUT (`DIRECT_LUT4`, `583 GB/s` = `91.1%` GDDR6, zero LDS transpose) + `KW=4, NR=2` 8-wave GL0 sharing across trunk & TP-sharded DFlash-2, 64-block lockstep `ar_dflash_conv_add_rmsnorm` with `r4d_archk` P2P verification, context-aware `15/31`-node 2-tile WMMA adaptive DFlash-2 tree + 31-tok Online Suffix (**`365.4 tok/s` 9-len avg / `518.2` peak / `320.5 tok/s` @ 1M BF16 KV**), 100% scratch `ratio=8` (`bs=8, topk=256`) `QSA-R8 v2` with 8-wave cooperative `BM=128` `qsa_score_mx_bm128_kernel` + full-chunk `op_qprep` fusion + Dual-Engine (`ENGINE_0` + `ENGINE_1`) 256-slot 0-CU P2P SDMA (`5,467 tok/s` 32K / `5,011 tok/s` 1M cold prefill, `2.79M` BF16 KV tokens in VRAM), `635.8 GB/s` (`99.3%` GDDR6) BF16 `lm_head` + `558.9 GB/s` 0-ULP `kTrellisMad` hoist, and NemoChonk hierarchical QSA-DSA (`7.47×` 512K decode tree).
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
