# Qwen3.8-Flash-Next (`IQR-V4`, 113.32 GiB)

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/FLASH_NEXT.md)

Strictly-lossless RDNA4 (`gfx1201`) inference for **Qwen3.8-Flash-Next IQR-V4 (`113.32 GiB`)** on both **2× AMD Radeon AI PRO R9700 (`TP=2`)** and **1× R9700 (`TP=1`) AVX-512 Hybrid MoE**, plus optional opt-in speed presets (`Lv 1` / `Lv 2`).

---

## Benchmarks

### 2× R9700 (`TP=2`, Strictly-Lossless Default `Lv 0`)

Test rig: 2× Radeon AI PRO R9700 (`COMPUTE` DPM, no undervolt) · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`.

| Workload | Stock Radiance 2.4.0 | `r9700x2-extreme` (`Lv 0`, Lossless) | Gain |
|---|---:|---:|---:|
| Greedy avg (`T=0.0`, code / prose / jp) | `286.4 tok/s` | **`355.9 tok/s`** (`505.8 / 302.4 / 259.5`) | **`+69.5 tok/s` (+24.3%)** |
| Prod avg (`T=0.6, p=0.95, k=20`, 20-seed) | `~293.0 tok/s` | **`345.1 tok/s`** (`495.7 / 277.8 / 261.9`) | **`+52.1 tok/s` (+17.8%)** |
| Verbatim code / JSON edit (`T=0.0`) | `541.1 tok/s` | **`616.6 tok/s`** (`615.6 / 617.6`) | **`+75.5 tok/s` (+14.0%)** |
| 16K / 32K prefill (`ttft_bench` cold) | `7,988 / 7,945 tok/s` | **`9,288 / 9,255 tok/s`** (`1.80 s / 3.61 s` TTFT; `r6_bench` `9,096 / 9,093`) | **`+1,300 / +1,310 tok/s` (+16.3% / +16.5%)** |
| Short 49-tok / 16K warm-prefix / 4K TTFT | `50.0 / 335.5 / 508.9 ms` | **`42.0 ms` cold (`29.9–30.2 ms` warm, `27.9 ms` @ 37 tok) / `286.3 ms` / `450.5 ms`** (`9,177 tok/s`) | **`-8.0 / -49.2 / -58.4 ms`** |
| Quality loss vs stock IQR-V4 | baseline | **0.00%** (`5/5` bit-identical greedy SHA-256) | Lossless |

> **Unified `v2.9.0` Verification (`reasoning-effort: medium`, `--expert-pin-top 0.95`, `RADIANCE_AHEAD_SAMPLE=1`):** **`5/5` bit-identical greedy SHA-256** vs `v2.5.0` (`v2.5-fn-freeze`), achieving **`345.55 tok/s`** Greedy (`492.74 / 287.61 / 256.29`), **`339.54 tok/s`** Prod20 (`487.79 / 272.90 / 257.94`), **`605.07 tok/s`** Verbatim Edit (`603.48 / 606.66`, **`+28.5 tok/s`** vs unpatched `v2.9.0`), **`9,074.0 / 9,052.3 tok/s`** 16K / 32K cold prefill (`1,840.8 ms` best 16K, **`32.0 ms`** short TTFT, **`292.3 ms`** 16K warm-prefix TTFT, `99.78%` VRAM resident hit rate). Zero-scratch (`0 B` spill) GPU-autonomous `RADIANCE_AHEAD_SAMPLE=1` chains `ADV_TRUNK -> Verify -> ADV_SAMPLE_PREP -> Sampler::run_burst -> ADV_ACCEPT` on GPU across **`3,838` pipelined steps** with zero CPU sampler staging, paired with QSA Phase 5A `256 MiB` score-plane tiling (`-137.33 MiB` VRAM/card at 200K, `-1.75 GiB`/card at 1M) and 1M `qsa_local_wide_kernel`.

Full round-by-round logs, roofline proof, and tested rejections: [`docs/R9700_BENCHMARKS.md`](../R9700_BENCHMARKS.md).

---

### 1× R9700 (`TP=1`) Strictly-Lossless AVX-512 Hybrid MoE

1× Radeon AI PRO R9700 (`32 GiB` VRAM, GPU 0 only) · Ryzen 9 9950X3D (AVX-512) · 128 GiB DDR5-5600 · PCIe 5.0 x8 · `tp=1`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `placement=expert_tiered`, `host-pool-mib=42500`, `expert-pin-top=0.35`.

| Workload | `r9700x2-extreme` (`1× R9700`, `Lv 0` Lossless) |
|---|---:|
| General Greedy avg (`T=0.0`) | **`142.5 tok/s`** (`v2.5.0`; `140.5` breakdown: code `157.4` / prose `136.6` / jp `127.6`) |
| General Sampled avg (`T=0.6, p=0.95, k=20`) | **`148.3 tok/s`** (`v2.5.0`; `145.2` breakdown: code `160.4` / jp `129.9`) |
| Verbatim Code / JSON Edit (`T=0.0`, `py_refactor / json_copy`) | **`172.7 tok/s`** (`138.5 / 206.9`) |
| 4K / 16K Prefill | **`1,571 / 2,520 tok/s`** |
| Quality loss vs stock IQR-V4 | **0.00% lossless** (exact BF16 KV, FP32 GDN state, full top-10 MoE, full QSA `qsa=2051`, exact `draft-coupling: on`) |

Cold host-RAM routed experts are split in parallel across GPU PCIe (`25%`) and the AVX-512 CPU thread pool (`75%`, `libr4d/r4d_moe_cpu_hybrid.cpp`) via `RADIANCE_CPU_HYBRID_MOE=2`, `RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25`, `RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25`, paired with `R4D_MOE_IQR_NOSTRADDLE` (default ON for `TP=1`) and `RADIANCE_HEAT_PROFILE_PRIOR=8`.

---

### Optional Speed Presets (`Lv 1` / `Lv 2` — Mild Quality Trade-off)

When slight quality relaxation is acceptable, opt-in `Lv 1` (Balanced) and `Lv 2` (Max Speed) presets stack four decode/prefill levers while keeping default `Lv 0` 100% bit-identical (`5/5` greedy SHA-256).

| Metric | `Lv 0` (Lossless Default) | `Lv 1` (Balanced) | `Lv 2` (Max Speed) |
|---|---:|---:|---:|
| 16K Prefill (`ttft_bench` cold) | `1795.2 ms` (`9,322.5 tok/s`) | **`1694.4 ms`** (`9,877.2 tok/s`) | **`1665.9 ms`** (`10,047.9 tok/s`) |
| 32K Prefill (`ttft_bench` cold) | `3590.6 ms` (`9,289.5 tok/s`) | **`3375.4 ms`** (`9,882.2 tok/s`) | **`3337.4 ms`** (`9,995.6 tok/s`) |
| Greedy avg (`T=0.0`, code / prose / jp) | `358.2 tok/s` (`509.2 / 304.4 / 261.1`) | **`382.5 tok/s`** (`558.5 / 318.3 / 270.6`, **+6.8%**) | **`393.7 tok/s`** (`586.1 / 305.9 / 289.1`, **+9.9%**) |
| Prod20 avg (`T=0.6, p=0.95, k=20`, 20-seed) | `347.1 tok/s` (`498.9 / 279.4 / 263.0`) | **`377.9 tok/s`** (`543.2 / 311.9 / 278.6`, **+8.9%**) | **`383.7 tok/s`** (`557.5 / 297.9 / 295.8`, **+10.6%**) |
| Verbatim Code / JSON Edit (`T=0.0`) | `620.0 tok/s` (`618.9 / 621.0`) | **`672.3 tok/s`** (`661.9 / 682.7`, **+8.4%**) | **`693.2 tok/s`** (`681.8 / 704.7`, **+11.8%**) |
| 32K Post-Prefill Code Decode (`T=0.0`) | `399.9 tok/s` | **`421.4 tok/s`** (**+5.4%**) | **`433.0 tok/s`** (**+8.3%**) |
| Decode Step Period (`d=9`) | `16.17 ms` | **`14.46 ms`** (**-10.6%**) | **`13.56 ms`** (**-16.1%**) |
| Greedy SHA-256 (5 prompts) | **`5/5`** (bit-identical) | `2/5` | `2/5` |
| Python `LRUCache` (no `OrderedDict`, executed) | `EXEC_PASS` | **`EXEC_PASS`** (`522.8 tok/s`) | **`EXEC_PASS`** (`528.4 tok/s`) |
| Arithmetic (`4,500` list / `4,950` tax-incl.) | `PASS` | **`PASS`** (`378.3 tok/s`) | **`PASS`** (`408.0 tok/s`) |
| Japanese explanation quality (`T=0.0` / `T=0.6`) | Natural & accurate | Natural & accurate | Natural & accurate |

<details>
<summary><b>Preset Parameter Reference (<code>Lv 0</code> / <code>Lv 1</code> / <code>Lv 2</code>)</b></summary>

<br>

| Parameter | `Lv 0` (Default, Lossless) | `Lv 1` (Balanced) | `Lv 2` (Max Speed) |
|---|---|---|---|
| `tp-wire` | `exact` | `wht6` | `wht6` |
| `kv-cache-dtype` | `bf16` | `bf16` *(i8 KV is slower on R9700)* | `bf16` |
| `draft-depth-stop` / `draft-depth-stop-greedy` | `0.78 / 0.75` | `0.58 / 0.58` | `0.42 / 0.42` |
| `RADIANCE_VERIFY_TOL` / `RADIANCE_VERIFY_ENTROPY` | unset (`0`) | `0.45` / `1` | `0.65` / `1` |
| `RADIANCE_QSA_TOPK` | `512` (default) | `256` | `128` |
| `RADIANCE_MOE_PRUNE` | unset | `7,9,0.02,0.095` | `6,8,0.025,0.12` |
| `RADIANCE_MTP_MOE_TOPK` | `10` (default) | `6` | `5` |
| `RADIANCE_DRAFT_HEAD_VOCAB` | unset | `bal:49152` (98,304 vocab, 30 MiB/rank) | `bal:32768` (65,536 vocab, 20 MiB/rank) |
| `RADIANCE_MTP_TREE` | `rheo:w=2,b=8,d=2,bq=0.20,fq=0.55` | `rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=1027` | `rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=515` |

</details>

---

## Usage & Launch

### 1. 2× R9700 via Launcher Script (Recommended)

[`start-flashnext-rad.sh`](../../start-flashnext-rad.sh) builds a runtime config from [`configs/r9700-x2-flashnext-lossless.yaml`](../../configs/r9700-x2-flashnext-lossless.yaml) and selects the preset:

```bash
export FLASHNEXT_MODEL=/path/to/qwen3.8-next-flash-uncensored-iqr-v4.rad
export FLASHNEXT_EXPERT_PROFILE=/path/to/flashnext-expert-stats.json   # optional

./start-flashnext-rad.sh --lv 0   # Strictly lossless (default)
./start-flashnext-rad.sh --lv 1   # Balanced speed preset
./start-flashnext-rad.sh --lv 2   # Max speed preset
# Or via env var: RADIANCE_LV=1 ./start-flashnext-rad.sh
```

### 2. 2× R9700 Direct Launch (`radiance --config`)

Edit `model:` in [`configs/r9700-x2-flashnext-lossless.yaml`](../../configs/r9700-x2-flashnext-lossless.yaml), then run:

```bash
# Strictly lossless Lv 0
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_AHEAD_SAMPLE=1
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

<details>
<summary><b>Standalone <code>Lv 1</code> / <code>Lv 2</code> environment variables</b></summary>

<br>

Copy `configs/r9700-x2-flashnext-lossless.yaml`, set `tp-wire: wht6`, set `draft-depth-stop` / `draft-depth-stop-greedy` to `0.58` (`Lv 1`) or `0.42` (`Lv 2`), and export:

```bash
# Example: Lv 1 (Balanced) — unset these vars and restore tp-wire: exact to return to lossless Lv 0
export RADIANCE_VERIFY_TOL=0.45
export RADIANCE_VERIFY_ENTROPY=1
export RADIANCE_QSA_TOPK=256
export RADIANCE_MOE_PRUNE="7,9,0.02,0.095"
export RADIANCE_MTP_MOE_TOPK=6
export RADIANCE_DRAFT_HEAD_VOCAB="bal:49152"
export RADIANCE_MTP_TREE="rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=1027"
./build/bin/radiance --config /path/to/your-lv1.yaml
```

</details>

### 3. Single-GPU (1× R9700, `TP=1`) AVX-512 Hybrid MoE

Edit `model:` and `expert-profile:` in [`configs/r9700-x1-flashnext-lossless.yaml`](../../configs/r9700-x1-flashnext-lossless.yaml), then run on GPU 0 only:

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0
export ROCR_VISIBLE_DEVICES=0
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_XP_DISABLE=1
export RADIANCE_CPU_HYBRID_MOE=2
export RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25
export RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25
export RADIANCE_HEAT_PROFILE_PRIOR=8
export RADIANCE_MTP_TREE="rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=2051"
./build/bin/radiance --config configs/r9700-x1-flashnext-lossless.yaml
```

---

## Key Engine & Kernel Optimizations

<details>
<summary><b>Technical breakdown (zero-degradation core &amp; optional preset levers)</b></summary>

<br>

- **Prefill & TTFT (`gfx1201`)**: Zero-spill `W=1, KPF=2` QSA sparse prefill (`r4dchain_attn_sparse_prefill_ghq`, `2.33×`), PF4 `hc_read` with pre-swizzled `udec` + WHT int8 epilogue (`RT=64` / `RT=32`), zero-spill `gdn_chunk_scan` (`1.25×`), fused `gdn_gated_rmsnorm_had_quant_i8g` (`1.47×`), 4-stream `ar_hc_write`, multi-block `gather_inv` (`3.31×`), LDS-only barriers across `mtp_prefill_gemm_kernel` / `gemm_bf16_nt` / `qsa_select_bf16`, and `early_push_prefill` (streams token #1 immediately after `tok_end_` before adaptive MTP draft wait).
- **Decode & `r4dchain`**: Direct-to-LDS `TrellisMad` streaming (`iqr_m16` / `moe_iqr`), `s_red`/`sN` LDS aliasing in `hc_read_g_down`, `VS=2` vectorized GDN conv-recurrent decode (48 WGs on 64 CUs, 0 token-loop barriers), zero-spill router scatter (`48 B -> 0 B`), zero-LDS `M==1` matvecs (`w2a8`, `mtp_enter`), zero-spill paged attention, register-cached 2-rank exact AR, and zero-MALL-flush `SCOPE_SYS` blits/readbacks.
- **GPU `advance.hip` & Speculative Pipeline**: Chained `ADV_SAMPLE_PREP` (`SamplePrepArgs <= 768 B`), `StepBurstRec` burst recording with EOG/`stop_pos` latching, zero-H2D `Sampler::run_greedy` on MTP draft rounds `rd >= 2`, and `RADIANCE_AHEAD_SAMPLE=1` (`Sampler::run_burst` verify chaining).
- **Opt-in `Lv 1` / `Lv 2` Levers (100% no-op at `Lv 0`)**: Batch-aware singleton MoE pruning (`RADIANCE_MOE_PRUNE`, preserving shared `freq >= 2` experts), drafter-only `top_k` cap (`RADIANCE_MTP_MOE_TOPK`), Infinity-Cache balanced draft shortlist (`RADIANCE_DRAFT_HEAD_VOCAB=bal:<N>`), entropy-aware verification tolerance (`RADIANCE_VERIFY_TOL` + `RADIANCE_VERIFY_ENTROPY=1`), runtime QSA top-k override (`RADIANCE_QSA_TOPK`), and greedy+sampled tail-grafted trees (`gtree=1`).

</details>
