# DeepSeek-V4.1-Flash-1214 Unbound v2 (`UD-IQ1_S` / `UD-IQ1_M`)

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/DEEPSEEK_V41.md)

Strictly-lossless **2× AMD Radeon AI PRO R9700 (`TP=2`, `64 GiB` VRAM)** + **128 GiB DDR5-5600** + **Gen5 NVMe** (103 GiB disk-backed Engram) execution for **DeepSeek-V4.1-Flash-1214**, supporting both **`UD-IQ1_S` (`233 GB`)** and **`UD-IQ1_M` (`250 GB`, lossless `IQ2_XS`/`IQ2_S` RDNA4 WMMA, zero disk spill)**.

---

## Benchmarks (2× R9700, TP=2, Strictly Lossless)

Base settings: `COMPUTE` DPM (no undervolt), `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `placement=expert_tiered`, `dspark-walk=on`.

### Wave 6 Final (`UD-IQ1_S` + Piecrust rank-2 + compact `IQ3_XXS`/`Q5_K` DSpark, Unified 16K)

| Workload | `v2.9.0` Clean Baseline (`4a29f624`) | `r9700x2-extreme` Wave 6 Final | Gain |
|---|---:|---:|---:|
| W5 Prod20 mean (`T=0.6, p=0.95`, 5 tasks × 4 seeds) | — | **`120.77 tok/s`** (`E2E 106.85`, median **`115.05`**, `seed=101` **`125.07`**; edit `149.72`, math `131.38`, jp `116.50`, code `107.34`, prose `98.92`) | **`+14.66 tok/s`** vs Wave 5 (`106.11`) |
| W5 Greedy (`T=0.0`, 256 tok, 5 tasks) | `67.29 tok/s` (`42.8 ms/step`) | **`110.04 tok/s`** (`E2E 96.65`; math `114.42` / edit `112.22` / jp `110.86` / code `110.19` / prose `102.49`) | **`+42.75 tok/s` (+63.5%)** |
| 16K Unique Cold Prefill (`15,998 tok`, `EV-100000` exact) | — | **`5,739.9 tok/s`** (`2.79 s` TTFT; `18K-rep` `20,620 tok` **`3,770.8 tok/s`**, `5.47 s`, `OK`) | Unified 16K config |
| Parity & Numerical Integrity | baseline | **Exact-integer BF16 WMMA** (`1,039,170/1,039,170` PASS) · **`10/10` SHA-256** (W5 `5/5` + W6 `5/5`) · **`4/4` `DET4`** (`0.000000` logprob diff) · `3.83 GiB/card` static VRAM | 100% lossless |

### Wave 7 `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (v2) Upgrade

In-place zero-extra-disk GPU Dual-RTN patcher (`tools/patch_unbound_ds41.hip`, supports both `UD-IQ1_S` and `UD-IQ1_M`) + per-request temperature-aware DSpark cutoff (`RADIANCE_DSPARK_AUTO_TEMP=1`) + `5.8 GiB` DDR5 Engram `RowCache` (`RADIANCE_ENGRAM_CACHE_BITS=23`) + `0 ms` instant post-prefill VRAM arena re-loan:

| Workload (`UD-IQ1_S`, Wave 7 Unbound v2) | Throughput | Notes |
|---|---:|---|
| W5 Greedy (`T=0.0`, 256 tok, 5 tasks) | **`113.42 tok/s`** (`E2E 98.66`) | `math 126.89` / `edit 114.40` / `prose 112.74` / `jp 108.73` / `code 104.35` · **`5/5` SHA-256 vs `spec=0`** |
| W5 Prod20 (`T=0.6, p=0.95`, 5 tasks × 4 seeds) | **`120.38 tok/s`** (`seed=303` **`122.74`**) | `math 148.16` (peak **`159.5 tok/s`**) / `edit 145.17` |
| Unseen 6-Task Warm Greedy (0 overlap) | **`100.64 tok/s`** | `rust 112.01` / `math 110.88` |
| Unbound Official `T=1.0` (5 tasks) | **`75.67 tok/s`** (peak `86.28`) | `0%` refusal · `0%` lecturing · `0%` loops |
| 16K Warm Engram RAM Prefill | **`5,685.3 tok/s`** | `+536 tok/s` post-decode vs cold NVMe |

### `UD-IQ1_M` (`250 GB`, Lossless `IQ2_XS` / `IQ2_S` RDNA4 WMMA, Zero Disk Spill)

MoE weights `+15.8 GiB`, `host-pool-mib: 96000`, `copyless-residents: false`, `6,773` VRAM slots/card (`43.0%` resident, `83.2%` routed hit rate):

| Workload (`UD-IQ1_M`) | Throughput | Verification |
|---|---:|---|
| W5 Prod20 (`T=0.6, p=0.95`) | **`99.15 tok/s`** (`seed=303` `103.50`) | `math 117.1` / `edit 113.4` / `jp 95.2` |
| W5 Greedy (`T=0.0`) / Unseen 6-Task Warm | **`87.63 / 89.19 tok/s`** | `6/6` cold↔warm SHA-256 exact |
| W6 Chat | **`84.40 / 88.18 tok/s`** | Zero SSD spill on 128 GiB RAM |
| 16K Unique Cold Prefill | **`2,856.0 tok/s`** (`5.60 s`) | Without prefill staging ring |

---

## Launch & Configuration

Edit `model:` (and optional `expert-profile:`) in [`configs/r9700-x2-ds41-uncensored-lossless.yaml`](../../configs/r9700-x2-ds41-uncensored-lossless.yaml). All core Wave 1–6 RDNA4 kernels, `gg_split`, `DS41_CHAIN`, `IQ2_XS`/`IQ2_S` WMMA, and DSpark adaptive cutoff are enabled by default.

- **For `UD-IQ1_M`:** set `host-pool-mib: 96000` and `copyless-residents: false` in the YAML so the 140 GiB trunk fits cleanly in 64 GiB VRAM + 96 GiB host RAM without SSD spill.
- **Optional NVMe low-latency tuning (disk-backed Engram):**
  ```bash
  echo 0  | sudo tee /sys/module/nvme_core/parameters/default_ps_max_latency_us
  echo on | sudo tee /sys/class/nvme/nvme*/power/control
  ```

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_DS41_STEP_TRIM=6
export RADIANCE_PLACE_SHADOW=1
export RADIANCE_TURNOVER_SLOTS=1
export RADIANCE_TURNOVER_FLOOR=0
export RADIANCE_SCRATCH_RESERVE_MIB=16
export RADIANCE_HEAT_PROFILE_PRIOR=8
export RADIANCE_HEAT_MOVES=3
export RADIANCE_HEAT_HYST=2.80
export RADIANCE_HEAT_MIN_GAIN=5.50
export RADIANCE_HEAT_DECAY=0.9970
export RADIANCE_HEAT_PREFILL_MOVES=16
export RADIANCE_HEAT_CREDIT_CAP=2048
export RADIANCE_LEND_PROFILE=0
export RADIANCE_LEND_SKIP_DRAFT=1
export RADIANCE_DSPARK_AUTO_TEMP=1
export RADIANCE_DSPARK_CUTOFF_MIN=1
export RADIANCE_DSPARK_WALK_FORM=1
export RADIANCE_ENGRAM_CACHE_BITS=23
./build/bin/radiance --config configs/r9700-x2-ds41-uncensored-lossless.yaml
```

> To fix a single DSpark cutoff instead of automatic per-request temperature scaling, unset `RADIANCE_DSPARK_AUTO_TEMP` and set `RADIANCE_DSPARK_CUTOFF=0.68` and `RADIANCE_DSPARK_CUTOFF_TEMP=1.0` (or `RADIANCE_DSPARK_CUTOFF=0` to disable cutoff).

---

## Wave 1–7 Architecture & Kernel Highlights

<details>
<summary><b>Detailed RDNA4 kernel &amp; scheduler breakdown</b></summary>

<br>

- **Wave 6 Prefill & Decode**: `r4d_ds41_ggml_moe_pf.hip` cooperative-LDS `IQ1_S`/`IQ2_XXS` WMMA + fused SwiGLU; `r4d_ds41_ggml.hip` BF16-staged dense GEMMs w/ fused RoPE/G4/SwiGLU right-sized to `40 MiB` scratch; `r4d_ar_mhc_pcn.hip` 2-rank pipelined `PC2` with replay-safe device counters + `OB_PC2` overlap; `r4d_ds41_sparse.hip` 2-query `index_score_wm_2q` + race-free 2-pass BF16 `index_topk` + fused `attn_sparse_sink_o_f`; `gen_glm.hip` Ozaki 3-term FP32 WMMA; exact causal light-cone pruning `TAIL_CONE` (`CONE_MIN_OUT=768`) + `DSP_TAIL`; KV window lending `kLendKVWin`; 2D hazard tracking `HAZ_2D`; early AQL tape ring; `SCR=0` `mix_split_finish_kernel`.
- **Waves 1–5 Foundation**: TP=2 GGML expert sharding (`gg_split`); exact-integer BF16 WMMA for `Q5_K`/`Q6_K` (`MR=2/4/6/8`) and MoE `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS` (`iqw_moe_sa` + 5-wave `K=1280` `iqw_moe_k5` with half-LDS `M8` & `s_pass[64]`); TP=2 sharding of `engram_kv` / `dspark.fc` / `dspark.markov_w2` + RAM `dspark.markov_w1` (`-120.5 MiB/card` static VRAM); unified `kTrimRouteTable`; `dspark_walk_step` `SINGLE_SEQ` + LDS `form=1`; default-ON `RADIANCE_DS41_CHAIN` (`97.6%` AQL chained); AVX-512 parallel Engram gather (`kParM=16`).
- **Wave 7 Unbound v2**: Zero-extra-disk GPU Dual-RTN patcher (`tools/patch_unbound_ds41.hip`), `RADIANCE_DSPARK_AUTO_TEMP=1`, `5.8 GiB` lazy-paged DDR5 Engram `RowCache` (`RADIANCE_ENGRAM_CACHE_BITS=23`), and instant post-prefill VRAM arena re-loan.

</details>
