# r9700x2-extreme

English | [日本語](README.ja.md)

Unified, strictly-lossless RDNA4 (`gfx1201`) inference engine on **2× AMD Radeon AI PRO R9700 (32 GiB × 2, TP=2)** and **1× R9700 (`TP=1`) AVX-512 hybrid MoE** supporting **Qwen3.8-Flash-Next IQR-V4 (`113.32 GiB`)**, **Qwen4-35B-A3B-FP8**, **Mistral 5 Nano / `NemoChonk-95B-A7B-Uncensored` (`53.44 GiB` 100% VRAM-resident 64K & 1M context)**, **DeepSeek-V4.1-Flash-1214 Unbound v2 (`UD-IQ1_S` 233 GB / `UD-IQ1_M` 250 GB + DSpark)**, and **Meta Muse Glimmer 1.5 30B Uncensored + Official DFlash-2 (`IQ8R-V4-DF2` 33.0 GiB / `IQ4R-V4-DF2` 21.1 GiB, 100% VRAM-resident)** — plus optional opt-in speed presets (`Lv 1` / `Lv 2`) for Flash-Next when mild quality relaxation is acceptable (default `Lv 0` remains 100% strictly lossless).

> **Unified Default Branch (`mod/r9700-extreme`, Radiance `v2.9.0` base)**:
> - Consolidates all five optimized model stacks onto a single Radiance `v2.9.0` codebase with zero quality degradation (`5/5` bit-identical greedy SHA-256 on Flash-Next vs `v2.5.0`, `10/10` on DeepSeek-V4.1, and `0.9957` PPL ratio vs pure BF16 on NemoChonk).
> - Historical milestone tags: `v2.5-fn-freeze` (legacy `v2.5.0` Flash-Next branch) and `v2.9-ds41-freeze` (DeepSeek-V4.1 Wave 6 snapshot).

Based on **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)** (`v2.9.0`), licensed under **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). For general Radiance documentation and other models/GPUs, see upstream or [`docs/`](docs/).

## Benchmarks

2× Radeon AI PRO R9700 (`COMPUTE` DPM, no undervolt) · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`.

| Workload | Stock Radiance 2.4.0 | `r9700x2-extreme` (`Lv 0`, Lossless) | Gain |
|---|---:|---:|---:|
| Greedy avg (`T=0.0`, code / prose / jp) | `286.4 tok/s` | **`355.9 tok/s`** (`505.8 / 302.4 / 259.5`) | **`+69.5 tok/s` (+24.3%)** |
| Prod avg (`T=0.6, p=0.95, k=20`, 20-seed) | `~293.0 tok/s` | **`345.1 tok/s`** (`495.7 / 277.8 / 261.9`) | **`+52.1 tok/s` (+17.8%)** |
| Verbatim code / JSON edit (`T=0.0`) | `541.1 tok/s` | **`616.6 tok/s`** (`615.6 / 617.6`) | **`+75.5 tok/s` (+14.0%)** |
| 16K / 32K prefill (`ttft_bench` cold) | `7,988 / 7,945 tok/s` | **`9,288 / 9,255 tok/s`** (`1.80 s / 3.61 s` TTFT; `r6_bench` `9,096 / 9,093`) | **`+1,300 / +1,310 tok/s` (+16.3% / +16.5%)** |
| Short 49-tok / 16K warm-prefix / 4K TTFT | `50.0 / 335.5 / 508.9 ms` | **`42.0 ms` cold (`29.9–30.2 ms` warm, `27.9 ms` @ 37 tok) / `286.3 ms` / `450.5 ms`** (`9,177 tok/s`) | **`-8.0 / -49.2 / -58.4 ms`** |
| Quality loss vs stock IQR-V4 | baseline | **0.00%** (`5/5` bit-identical greedy SHA-256) | Lossless |

Full round-by-round logs and tested rejections: [`docs/R9700_BENCHMARKS.md`](docs/R9700_BENCHMARKS.md).

> **Unified `v2.9.0` Flash-Next Verification (`reasoning-effort: medium`, `--expert-pin-top 0.95`, `RADIANCE_AHEAD_SAMPLE=1`)**: **`5/5` bit-identical greedy SHA-256** vs `v2.5.0` (`v2.5-fn-freeze`), achieving **`345.55 tok/s`** Greedy (`492.74 / 287.61 / 256.29`), **`339.54 tok/s`** Prod20 (`487.79 / 272.90 / 257.94`), **`605.07 tok/s`** Verbatim Edit (`603.48 / 606.66`, **`+28.5 tok/s`** vs unpatched `v2.9.0`), **`9,074.0 / 9,052.3 tok/s`** 16K / 32K cold prefill (`1,840.8 ms` best 16K, **`32.0 ms`** short TTFT, **`292.3 ms`** 16K warm-prefix TTFT, `99.78%` VRAM resident hit rate). Zero-scratch (`0 B` spill) GPU-autonomous `RADIANCE_AHEAD_SAMPLE=1` chains `ADV_TRUNK -> Verify -> ADV_SAMPLE_PREP -> Sampler::run_burst -> ADV_ACCEPT` on GPU across **`3,838` pipelined steps** with zero CPU sampler staging, paired with QSA Phase 5A `256 MiB` score-plane tiling (`-137.33 MiB` VRAM/card at 200K, `-1.75 GiB`/card at 1M) and 1M `qsa_local_wide_kernel`.

### Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored (2× R9700, TP=2, 100% VRAM-Resident, Zero-Degradation GPTQ+CD1)

2× Radeon AI PRO R9700 (`64 GiB` VRAM, `27.59 GiB/card` static weights + `483 MiB/card` 65,536-ctx BF16 KV, `0 B` host offload) · `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (`95.2B` total / `A6.7B` active: 3-stream Wide Residual, 32 GDP `r=3` blocks, 8 NoPE Sparse MQA + Lightning Indexer DSA blocks, 28 OCP MXFP4 512-expert top-10 Latent Shortcut MoE blocks, 1 bundled MoE-MTP drafter) · [`data/recipes/mistral5-i8g128-bf16x12-gptq.recipe`](data/recipes/mistral5-i8g128-bf16x12-gptq.recipe).

| Workload / Metric | `spec=0` / Pure BF16 Reference | `r9700x2-extreme` (`v2.9.0`, TP=2, Lossless) | Gain / Verification |
|---|---:|---:|---:|
| 16K / 32K Cold Unique Prefill | `4,200 tok/s` (initial) | **`8,367.2 / 7,934.0 tok/s`** (`2.30 s / 4.85 s` TTFT; `7,972.5` @ `spec=0`) | **`~1.99×` faster** (surpasses FN 16K `8,105.6`) |
| Verbatim Code / JSON Edit (`T=0.0`, 420 tok) | `128.20 tok/s` (`spec=0`) | **`503.5–513.3 tok/s`** (`py_refactor 530.9–542.9` / `json_edit 476.6–490.3`) | **`4.00×` faster** (`2/2` bit-identical SHA-256) |
| General Greedy (`T=0.0`, code / prose / jp) | `125.11 tok/s` (`spec=0`) | **`210.2–214.6 tok/s`** (`code 246.9–263.2` / `prose 198.1–205.6` / `jp 186.0–190.6`) | **`+71.5%` faster** (`199.1 tok/s` `[THINK]` mode) |
| General Prod (`T=0.6, p=0.95, k=20`, 7 seeds × 3) | — | **`193.50 tok/s`** (`code 239.72` / `prose 179.89` / `jp 160.87`) | Exact maximal-coupling traversal |
| Held-out Quality vs Pure BF16 Master (`12,862` tok) | BF16 PPL `11.5572` | **PPL `11.5074` (ratio `0.9957`)** · Median KLD **`0.00367`** · Top-1 **`93.50%`** (`math 98.10%`, `ja 97.88%`) | **Zero PPL degradation** · `26/26` GPU unit tests PASS |

#### Official BetterBench (`v26.12.2.2`, `corpus v1.0`, Cold Nonce, `T=0.7, top_p=0.95, top_k=20`)

- **Cold Prefill Sweep (`--prefill`, 100% VRAM-resident `65,536` BF16 KV)**:
  - `2K` (`1,534` tok): TTFT p50 **`204.4 ms`** · **`7,606.9 tok/s`** (`1% low 7,275.7` / `99% 7,662.3`)
  - `8K` (`5,962` tok): TTFT p50 **`742.6 ms`** · **`8,104.4 tok/s`** (`1% low 7,355.6` / `99% 8,130.1`)
  - `16K` (`11,990` tok): TTFT p50 **`1,451.0 ms`** · **`8,258.1 tok/s`** (`1% low 8,251.2` / `99% 8,263.1`)
  - `32K` (`23,730` tok): TTFT p50 **`2,921.6 ms`** · **`8,122.2 tok/s`** (`1% low 8,066.8` / `99% 8,149.6`)
  - `64K` (`47,626` tok): TTFT p50 **`6,194.2 ms`** · **`7,695.1 tok/s`** (`1% low 7,667.8` / `99% 7,697.1`)
- **Single-Stream Decode (`--decode`, 8 categories × 10 measured passes)**:
  - **Direct Answer (`reasoning-effort: none`)**: Weighted Combined Median **`215.6 tok/s`** (`TTFT p50 ≈ 39 ms`, `update p99 ≈ 22.0 ms`) — `file_edit` **`269.9`** (`3.91 tok/upd`) · `json` **`267.0`** (`3.50`) · `math` **`218.9`** (`3.31`) · `summarization` **`218.6`** (`3.24`) · `code` **`215.5`** (`3.27`) · `chat` **`207.5`** (`2.46`) · `reasoning` **`192.5`** (`2.37`) · `prose` **`157.3`** (`1.70`).
  - **Thinking ON (`reasoning-effort: low`)**: Weighted Combined Median **`208.5 tok/s`** (`TTFT p50 ≈ 55 ms`, `update p99 ≈ 21.4 ms`) — `json` **`238.1`** · `file_edit` **`228.3`** · `summarization` **`224.7`** · `math` **`222.1`** · `code` **`214.3`** · `chat` **`189.4`** · `reasoning` **`181.3`** · `prose` **`179.7`**.

#### 1M Context Scaling (`max-model-len: 1048576`, `kv-cache-dtype: bf16`, [`configs/r9700-x2-nemochonk-1m-lossless.yaml`](configs/r9700-x2-nemochonk-1m-lossless.yaml))

100% of all `1,048,576` BF16 KV + DSA Index tokens (`11.25 KiB/tok/card` = `11.28 GiB/card` incl. `32.25 MiB` FP32 GDP state) remain VRAM-resident, dynamically lending up to `10.62 GiB/card` back to routed MoE experts at shorter contexts:
- **Short (`<1K` tok in 1M mode)**: **`192.6 tok/s`** Greedy avg (`code 231.4` / `prose 176.2` / `jp 170.3`), **`385.3 tok/s`** Verbatim Edit.
- **Depth Sweep (`16K -> 1M`, `T=0.0`, 100% exact multi-needle passkey recall at every depth up to `1,010,267` tokens)**:
  - `16K` (`16,441` tok): Band Prefill **`7,886.3 tok/s`** (Cold TTFT `~2.1 s`) · Decode **`182.6 tok/s`** (`acc 60.4%`)
  - `64K` (`65,457` tok): Band Prefill **`7,315.7 tok/s`** (Cold Avg `7,354.2 tok/s`, TTFT `~8.9 s`) · Decode **`148.7 tok/s`** (`acc 54.2%`)
  - `128K` (`131,645` tok): Band Prefill **`5,730.4 tok/s`** (Cold Avg `6,361.8 tok/s`, TTFT `~20.7 s`) · Decode **`120.9 tok/s`** (`acc 52.7%`)
  - `256K` (`264,201` tok): Band Prefill **`4,129.4 tok/s`** (Cold Avg `4,969.4 tok/s`, TTFT `~53.2 s`) · Decode **`90.0 tok/s`** (`acc 58.6%`)
  - `512K` (`529,268` tok): Band Prefill **`2,637.3 tok/s`** (Cold Avg `3,433.2 tok/s`, TTFT `~154.2 s`) · Decode **`58.9 tok/s`** (`acc 59.4%`)
  - `1M` (`1,010,267` tok): Band `[528K..1.01M]` Prefill **`1,481.5 tok/s`** (0→1M Cold Avg **`2,114.5 tok/s`**, TTFT `~477.8 s`) · Decode **`27.7 tok/s`** (`acc 51.4%`)

### Meta Muse Glimmer 1.5 30B Uncensored + Official DFlash-2 (2× R9700, TP=2, 100% VRAM-Resident, CalibFull GPTQ + 15-Node Tree)

2× Radeon AI PRO R9700 (`64 GiB` VRAM, `0 B` host offload, `tp=2`, `tp-wire=exact`, unquantized `bf16` KV cache: GQA `32:2` + `39/52` SWA-2048 uses only `13 KiB/token` total across both GPUs — `1.63 GiB` at 128K, `3.25 GiB` at 256K) · `meta-models/Muse-Glimmer-1.5-30B` + official 5-layer block-diffusion drafter `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`, 15-node best-first speculative tree) + runtime orthogonal refusal projection `alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction` (weights uncorrupted, `0%` refusal, fused into inter-layer `ar_rmsnorm_had_quant_i8g`) · [`data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe`](data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe) (`33.00 GiB`) & [`data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe`](data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe) (`21.13 GiB`).

#### Official BetterBench Single-Stream (`B=1`) Results (`v26.12.2.2`, `corpus v1.0`, cold nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`)

| Workload / Category (`B=1`, `T=0.7`) | `IQ8R-V4-DF2` (`group=128` CalibFull GPTQ, `33.00 GiB`) | `IQ4R-V4-DF2` (MAD-Trellis CalibFull GPTQ, `21.13 GiB`) |
|---|---:|---:|
| **BetterBench Weighted Combined (`B=1`)** | **`214.9 tok/s`** (`28.6 ms` update p99, `103 ms` TTFT p50) | **`317.5 tok/s`** (`20.5 ms` update p99, `111 ms` TTFT p50) |
| `file_edit` | **`283.8 tok/s`** (`7.49 tok/step`) | **`520.4 tok/s`** (`9.23 tok/step`; `--diagnose` **`714 tok/s`**) |
| `math` | **`308.6 tok/s`** (`8.59 tok/step`) | **`432.7 tok/s`** (`8.55 tok/step`) |
| `json` | **`289.9 tok/s`** (`7.37 tok/step`) | **`428.0 tok/s`** (`7.85 tok/step`; `--diagnose` **`648 tok/s`**) |
| `summarization` | **`249.5 tok/s`** (`267.5` @ `medium`) | **`347.9 tok/s`** (`6.82 tok/step`) |
| `code` | **`236.1 tok/s`** (`6.46 tok/step`) | **`337.9 tok/s`** (`6.48 tok/step`) |
| `chat` | **`186.0 tok/s`** (`238.9` @ `medium`) | **`214.5 tok/s`** (`4.24 tok/step`) |
| `prose` / `reasoning` | **`137.1 / 133.5 tok/s`** (`--diagnose` peak **`561 tok/s`**) | **`190.6 / 182.3 tok/s`** (`--diagnose` `404 / 462 tok/s`) |
| Cold Prefill `2K / 8K / 16K` (`--prefill` & `--diagnose`) | **`4,019.6 / 4,529.9 / 4,800.0 tok/s`** (`15/15` 0-ULP 2-lane `rs_ag`) | **`4,448.8 / 4,636.4 / 4,825.3 tok/s`** (`5,010.1` @ 6K HTTP) |

> **Lossless RDNA4 Kernels for Muse Glimmer 1.5 & NemoChonk Long-Context**:
> - **`GQA=16` Fused Decode & 15-Node Speculative Tree Verification**: `r4dchain`-enabled `attn_decode_ghq_h128_gqa16{,w}_bf16kv` and `attn_tree_decode_{,_ghq}_h128_gqa16{,w}_bf16kv` fuse split-KV merge + `sigmoid(gate) * attn_out` + FWHT-128 + INT8 quantization across all 52 sliding (`window=2048`) and full NoPE layers (`481` AQL records/step, `19.4 ms/step` on `IQ4R-V4-DF2`, `27.8 ms/step` on `IQ8R-V4-DF2`).
> - **`int4` + `16 KiB` LDS-Staged 0-ULP Inter-Layer All-Reduce + Dual-RMSNorm + `cvec` + FWHT-128 (`ar_rmsnorm_had_quant_i8g`)**: Register-caches local `x` across PCIe P2P spin-wait, vectorizes uncached fine-grained P2P reads to 128-bit `int4`, stages the row in `16 KiB` LDS through post-norm, residual add, rank-1 orthogonal refusal projection, pre-norm, and FWHT-128 INT8 quantization (`30/30` 2-GPU selftests PASS), paired with 2-shot INT8+Scale All-Gather (`ar_rs_sandwich_quant_ag_i8g_kernel`) and 2-lane ping-pong prefill (`step_pipelined`, `15/15` token-identical).
> - **NemoChonk Hierarchical QSA-DSA (`libr4d/r4d_mistral5.hip`)**: Lossless max-pooled 16-key coarse bound + exact top-2048 Lightning Indexer filter accelerates 512K Decode Tree (`M=6`) by **`7.47×`** (`2.28 -> 0.305 ms/call`, `0/12,288` mismatches) and 512K Prefill by **`2.12×`** (`29/29` device tests PASS).

### DeepSeek-V4.1-Flash-1214 (2× R9700, TP=2, Strictly Lossless)

2× Radeon AI PRO R9700 (`COMPUTE` DPM, no undervolt, 64 GiB VRAM) · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · PCIe Gen5 x8/x8 · Gen5 NVMe (103 GiB disk Engram) · `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `placement=expert_tiered`, `copyless-residents=true`, `dspark-walk=on` (`UD-IQ1_S` + Piecrust rank-2 + compact `IQ3_XXS`/`Q5_K` DSpark, 233 GB total).

| Workload | `v2.9.0` Clean Baseline (`4a29f624`) | `r9700x2-extreme` Wave 6 Final (Unified 16K) | Gain |
|---|---:|---:|---:|
| W5 Prod20 mean (`T=0.6, p=0.95`, 5 tasks × 4 seeds) | — | **`120.77 tok/s`** (`E2E 106.85`, median **`115.05`**, `seed=101` avg **`125.07`**; edit `149.72`, math `131.38`, jp `116.50`, code `107.34`, prose `98.92`) | **`+14.66 tok/s` vs Wave 5 (`106.11`)** |
| W5 Greedy (`T=0.0`, 256 tok, 5 tasks) | `67.29 tok/s` (`42.8 ms/step`) | **`110.04 tok/s`** (`E2E 96.65`; math `114.42` / edit `112.22` / jp `110.86` / code `110.19` / prose `102.49`) | **`+42.75 tok/s` (+63.5%)** |
| 16K Unique Prefill (`15,998 tok`, cold, exact `EV-100000`) | — | **`5,739.9 tok/s`** (`TTFT 2.79 s`; `18K-rep` `20,620 tok` at **`3,770.8 tok/s`**, `5.47 s`, exact `OK`) | **Unified single config** |
| Quality / Numerical Integrity | baseline | **Exact-integer BF16 WMMA** (`1,039,170/1,039,170` PASS incl. `IQ2_XS`/`IQ2_S`) · **`10/10` bit-identical SHA-256** (`5/5` W5 + `5/5` W6) · **`4/4` `DET4` bit-identical 16K** (`0.000000` logprob diff) · `3.83 GiB/card` static VRAM | 100% Lossless |

> **Wave 7 `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (v2) Upgrade** (`tools/patch_unbound_ds41.hip` zero-extra-space in-place GPU Dual-RTN onto `UD-IQ1_S` & `UD-IQ1_M` + `RADIANCE_DSPARK_AUTO_TEMP=1` per-request temperature-calibrated DSpark cutoff + `5.8 GiB` DDR5 Engram `RowCache` `RADIANCE_ENGRAM_CACHE_BITS=23` + `0 ms` instant post-prefill arena re-loan): W5 Greedy jumps to **`113.42 tok/s`** (`E2E 98.66`; `math` **`126.89`** / `edit` **`114.40`** / `prose` **`112.74`** / `jp` `108.73` / `code` `104.35`, **`5/5` bit-identical SHA-256 vs `spec=0`**), W5 Prod20 **`120.38 tok/s`** (`seed=303` **`122.74`**, `math` **`148.16`** [peak **`159.5`**] / `edit` `145.17`), Unseen 6-task Warm Greedy **`100.64 tok/s`** (`rust 112.01 / math 110.88`), Unbound official `T=1.0` **`75.67 tok/s`** (up to `86.28`, `0%` refusal / `0%` lecturing / `0%` loops), and 16K Warm Engram RAM Prefill **`5,685.3 tok/s`** (`+536 tok/s` post-decode).

> **`UD-IQ1_M` (`IQ2_XS` / `IQ2_S` lossless RDNA4 WMMA, zero disk spill)** (`+15.8 GiB` MoE weights vs `UD-IQ1_S`, `host-pool-mib=96000`, `copyless-residents=false`, NVMe Engram): W5 Prod20 **`99.15 tok/s`** (`seed=303` `103.50`, `math 117.1` / `edit 113.4` / `jp 95.2`), W5 Greedy **`87.63 tok/s`**, Unseen 6-task warm Greedy **`89.19 tok/s`** (`6/6` cold↔warm SHA-256 match), W6 Chat **`84.40 / 88.18 tok/s`**, 16K Unique Prefill **`2,856.0 tok/s`** (`5.60 s`, without prefill staging ring); `6,773` VRAM slots/card (`43.0%` resident, `83.2%` routed hits).

### Single-GPU (1× R9700, TP=1) Strictly-Lossless AVX-512 Hybrid MoE

1× Radeon AI PRO R9700 (32 GiB VRAM, GPU 0 only) · Ryzen 9 9950X3D (AVX-512) · 128 GiB DDR5-5600 · PCIe 5.0 x8 · `tp=1`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `placement=expert_tiered`, `host-pool-mib=42500`, `expert-pin-top=0.35`.

| Workload | `r9700x2-extreme` (`1× R9700`, `Lv 0` Lossless) |
|---|---:|
| General Greedy (`T=0.0`) | **`142.5 tok/s`** (`v2.5.0`; code `157.4` / prose `136.6` / jp `127.6` at `140.5` baseline) |
| General Sampled (`T=0.6, p=0.95, k=20`) | **`148.3 tok/s`** (`v2.5.0`; code `160.4` / jp `129.9` at `145.2` baseline) |
| Verbatim Edit Greedy (`T=0.0`, `py_refactor / json_copy`) | **`172.7 tok/s`** (`138.5 / 206.9`) |
| 4K / 16K Prefill | **`1,571 / 2,520 tok/s`** |
| Quality vs stock IQR-V4 | **Strictly lossless** (exact BF16 KV, FP32 GDN state, full top-10 MoE, full QSA `qsa=2051`, exact `draft-coupling: on`) |

Host-resident (PCIe-cold) routed experts are split in parallel between GPU PCIe reads (`25%`) and an AVX-512 CPU thread pool (`75%`, `libr4d/r4d_moe_cpu_hybrid.cpp`) via `RADIANCE_CPU_HYBRID_MOE=2`, `RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25`, and `RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25`, combined with `R4D_MOE_IQR_NOSTRADDLE` (default ON for `TP=1`, eliminating duplicate PCIe expert reads) and `RADIANCE_HEAT_PROFILE_PRIOR=8`.

### Optional Speed Presets (Mild Quality Trade-off: Lv 1 / Lv 2)

When mild quality relaxation is acceptable, opt-in presets `Lv 1` (balanced) and `Lv 2` (max speed) combine four decode/prefill levers on top of the lossless baseline while keeping `Lv 0` 100% bit-identical (`5/5` greedy SHA-256).

| Metric | `Lv 0` (Lossless, default) | `Lv 1` (Balanced) | `Lv 2` (Max Speed) |
|---|---:|---:|---:|
| 16K prefill (`ttft_bench` cold) | `1795.2 ms` (`9,322.5 tok/s`) | **`1694.4 ms`** (`9,877.2 tok/s`) | **`1665.9 ms`** (`10,047.9 tok/s`) |
| 32K prefill (`ttft_bench` cold) | `3590.6 ms` (`9,289.5 tok/s`) | **`3375.4 ms`** (`9,882.2 tok/s`) | **`3337.4 ms`** (`9,995.6 tok/s`) |
| Greedy avg (`T=0.0`, code / prose / jp) | `358.2 tok/s` (`509.2 / 304.4 / 261.1`) | **`382.5 tok/s`** (`558.5 / 318.3 / 270.6`, **+6.8%**) | **`393.7 tok/s`** (`586.1 / 305.9 / 289.1`, **+9.9%**) |
| Prod avg (`T=0.6, p=0.95, k=20`, 20-seed, code / prose / jp) | `347.1 tok/s` (`498.9 / 279.4 / 263.0`) | **`377.9 tok/s`** (`543.2 / 311.9 / 278.6`, **+8.9%**) | **`383.7 tok/s`** (`557.5 / 297.9 / 295.8`, **+10.6%**) |
| Verbatim edit (`T=0.0`, `py_refactor / json_copy`) | `620.0 tok/s` (`618.9 / 621.0`) | **`672.3 tok/s`** (`661.9 / 682.7`, **+8.4%**) | **`693.2 tok/s`** (`681.8 / 704.7`, **+11.8%**) |
| Post-32K code decode (`T=0.0`) | `399.9 tok/s` | **`421.4 tok/s`** (**+5.4%**) | **`433.0 tok/s`** (**+8.3%**) |
| Decode step cycle (`d=9`) | `16.17 ms` | **`14.46 ms`** (**-10.6%**) | **`13.56 ms`** (**-16.1%**) |
| Greedy SHA-256 (`5` prompts) | **`5/5`** (bit-identical) | `2/5` | `2/5` |
| Python `LRUCache` (no `OrderedDict`, executable test) | `EXEC_PASS` | **`EXEC_PASS`** (`522.8 tok/s`) | **`EXEC_PASS`** (`528.4 tok/s`) |
| Step-by-step arithmetic (`4,500 / 4,950`) | `PASS` | **`PASS`** (`378.3 tok/s`) | **`PASS`** (`408.0 tok/s`) |
| Japanese explanations (`T=0.0` & `T=0.6`) | Natural & accurate | Natural & accurate | Natural & accurate |

> Compared against the initial Round 15 presets (Old Lv 1 `greedy 356.3 / prod20 361.6 / edit_g 617.9`; Old Lv 2 `greedy 365.1 / prod20 364.2 / edit_g 614.1`), **New Lv 1** already outperforms Old Lv 2 across every decode workload while preserving quality, and **New Lv 2** reaches **`586.1 tok/s`** code decode, **`704.7 tok/s`** JSON copy, and **`10,047.9 tok/s`** 16K prefill.

#### Preset Parameters

| Parameter | `Lv 0` (Default / Lossless) | `Lv 1` (Balanced) | `Lv 2` (Max Speed) |
|---|---|---|---|
| `tp-wire` | `exact` | `wht6` | `wht6` |
| `kv-cache-dtype` | `bf16` | `bf16` *(note: `i8` KV is slower on R9700)* | `bf16` |
| `draft-depth-stop` / `draft-depth-stop-greedy` | `0.78 / 0.75` | `0.58 / 0.58` | `0.42 / 0.42` |
| `RADIANCE_VERIFY_TOL` / `RADIANCE_VERIFY_ENTROPY` | unset (`0`) | `0.45` / `1` | `0.65` / `1` |
| `RADIANCE_QSA_TOPK` | `512` (default) | `256` | `128` |
| `RADIANCE_MOE_PRUNE` | unset | `7,9,0.02,0.095` | `6,8,0.025,0.12` |
| `RADIANCE_MTP_MOE_TOPK` | `10` (default) | `6` | `5` |
| `RADIANCE_DRAFT_HEAD_VOCAB` | unset | `bal:49152` (98,304 hot tokens, 30 MiB/rank) | `bal:32768` (65,536 hot tokens, 20 MiB/rank) |
| `RADIANCE_MTP_TREE` | `rheo:w=2,b=8,d=2,bq=0.20,fq=0.55` | `rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=1027` | `rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=515` |

## Key Changes

- **RDNA4 (`gfx1201`) prefill & TTFT kernels**: zero-spill `W=1, KPF=2` QSA sparse prefill attention (`r4dchain_attn_sparse_prefill_ghq`) with 8×32-dim V-chunking and fused rotated-int8 epilogue (`2.33×` faster), fused PF4 `hc_read` up-mix + WHT int8 quant (`hc_up_mix_pf4_kernel` with `RT=64` tiling for `rows >= 1024`, pre-swizzled `udec`, `RT=32` down GEMM, `float4` split-K reduce, dead plain `pq`/`ps` elimination), zero-in-loop-spill `gdn_chunk_scan` (`1.25×` faster), fused `gdn_gated_rmsnorm_had_quant_i8g` (`1.47×` faster), tighter `gemm_i8a8` prefill `R4D_WAVES` + streaming `IqrPre::begin`, parallel 4-stream `ar_hc_write` / `K=10` gather / multi-block `gather_inv` (`3.31×` faster), LDS-only barrier + `sched_group_barrier` tuning in `mtp_prefill_gemm_kernel` (`1.22×` faster), `gemm_bf16_nt`, and `qsa_select_bf16` (`-5.0%`), plus early prefill Token #1 sink push upon `tok_end_` before adaptive MTP draft waits (`-8.0 ms` cold / sub-30 ms warm short TTFT).
- **RDNA4 (`gfx1201`) decode kernels & `r4dchain`**: direct-to-LDS streaming `TrellisMad` decode (`iqr_m16` / `moe_iqr`, `0 B` prefill spill), `s_red`/`sN` LDS aliasing in `hc_read_g_down` (`RG>=7`), `VS=2` vectorized GDN conv-recurrent decode (48 WGs on 64 CUs, 0 token-loop barriers), zero-spill router scatter (`sort_place` unroll, `48 B -> 0 B`), zero-LDS `M==1` matvecs (`w2a8`, `mtp_enter`), LDS-only barriers across `hc_read` / `moe_iqr` / `gemm_iqr` / `gemm_i8a8` / `gdn`, zero-spill paged attention, register-cached 2-rank exact AR, and zero-MALL-flush `SCOPE_SYS` blits/readbacks.
- **Speculative decoding**: zero-sync tail-grafted serial MTP tree with exact RheoSampling traversal verification, path-depth tuning (`max=9`), and streak-gated 2×-lookahead suffix drafting.
- **Opt-in speed presets & decode levers (100% no-op at `Lv 0`)**:
  - Batch-aware dynamic singleton MoE expert pruning (`RADIANCE_MOE_PRUNE` in `libr4d/r4d_moe.hip`): keeps shared `freq >= 2` experts at zero extra DRAM cost, drops low-weight tail singletons, and deterministically renormalizes remaining weights identically across TP=2 (zero extra LDS).
  - Zero-target-loss drafter optimizations: drafter-only MoE `top_k` cap (`RADIANCE_MTP_MOE_TOPK` for `M == 1`) + Infinity-Cache-resident cross-rank balanced draft-head vocabulary shortlist (`RADIANCE_DRAFT_HEAD_VOCAB=bal:<N>`).
  - Entropy-aware relaxed speculative verification (`RADIANCE_VERIFY_TOL` + `RADIANCE_VERIFY_ENTROPY=1` in `abi/rad_mtp_traversal.h`, `plugin/spechub/spechub.{h,hip}`, `core/sample/sampler.cpp`): tightens tolerance to `0.50×` on high-confidence tokens (`p1 >= 0.85`, preserving syntax/math/facts) and relaxes only on uncertain positions (`p1 <= 0.60`), paired with a 1-pass `k=2..4` register fastpath in `libr4d/r4d_sample_stages_f32.hip`.
  - Runtime QSA top-k override (`RADIANCE_QSA_TOPK` in `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`) and greedy+sampled tail-grafted MTP tree (`gtree=1`, including the `serial_graft_st_u_` state-reset fix in `core/engine_draft.cpp`).
- **VRAM & runtime**: replicated RAM `token_embd.weight` (eliminates `op_embed_ar` at `0` extra VRAM), startup lent-slot expert prefill by profile share, fast post-prefill arena re-loan, compact decode/MTP batch upload, and direct-to-VRAM PLE gather.
- **DeepSeek-V4.1-Flash-1214 & `v2.9.0` RDNA4 acceleration (Waves 1–6, Unified 16K Decode + Prefill)**: Adds Wave 6 lossless prefill & decode kernels (`r4d_ds41_ggml_moe_pf.hip` cooperative-LDS `IQ1_S`/`IQ2_XXS` WMMA + fused SwiGLU, `r4d_ds41_ggml.hip` BF16-staged dense GEMMs w/ fused RoPE/G4/SwiGLU right-sized to `40 MiB` scratch, `r4d_ar_mhc_pcn.hip` 2-rank pipelined `PC2` with device-resident replay-safe sequence counters + `OB_PC2` overlap, `r4d_ds41_sparse.hip` 2-query `index_score_wm_2q` + race-free 2-pass BF16 `index_topk` + fused `attn_sparse_sink_o_f`, `gen_glm.hip` Ozaki 3-term FP32 WMMA, exact causal light-cone pruning `TAIL_CONE` `CONE_MIN_OUT=768` + `DSP_TAIL`, KV window lending `kLendKVWin`, 2D hazard tracking `HAZ_2D`, early AQL tape ring, `SCR=0` `mix_split_finish_kernel`, and `DSPARK_CUTOFF=0.68 / temp=1.0`), building on Waves 1–5: TP=2 GGML expert sharding (`gg_split`), exact-integer BF16 WMMA kernels for `Q5_K`/`Q6_K` (`MR=2/4/6/8`) and MoE `IQ1_S`/`IQ2_XXS`/`IQ3_XXS` (`iqw_moe_sa` + 5-wave `K=1280` `iqw_moe_k5` with half-LDS `M8` + tight `s_pass[64]`), TP=2 sharding of `engram_kv` / `dspark.fc` / `dspark.markov_w2` plus RAM placement of `dspark.markov_w1` (`-120.5 MiB/card` static VRAM -> extra expert slab slots), `kTrimRouteTable` (`STEP_TRIM=7`) unified across trunk + DSpark, `dspark_walk_step` `SINGLE_SEQ` + LDS-staged `form=1`, fused DSpark & final mHC/AR paths, default-ON `RADIANCE_DS41_CHAIN` (`97.6%` AQL chained), AVX-512 parallel Engram gather (`kParM = 16`), lossless DSpark adaptive cutoff (`tau=0.720, min=1`, `RADIANCE_DSPARK_CUTOFF=0` to opt out), and calm-DMA heat-mover tuning (`MOVES=3, HYST=2.60, MIN_GAIN=5.00, SHADOW=2`).
- **GPU-side `advance.hip` sample-prep & burst (`91fe7626`)**: `ADV_SAMPLE_PREP` chained AQL kernel (`SamplePrepArgs <= 768 B`), `StepBurstRec` burst recording with EOG/`stop_pos` latching, always-on `Sampler::run_greedy` H2D skip on serial MTP draft rounds `rd >= 2`, and opt-in `RADIANCE_AHEAD_SAMPLE=1` (`Sampler::run_burst` zero-H2D verify chaining).
- **Config & OS helper**: ready-to-use lossless configs [`configs/r9700-x2-ds41-uncensored-lossless.yaml`](configs/r9700-x2-ds41-uncensored-lossless.yaml), [`configs/r9700-x2-flashnext-lossless.yaml`](configs/r9700-x2-flashnext-lossless.yaml), and reversible Linux tuner [`scripts/tune-os-r9700.sh`](scripts/tune-os-r9700.sh).

## Quick Start

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# Build for gfx1201 (Radeon AI PRO R9700)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# Optional lossless OS tuning (no GPU undervolt; reversible via --revert)
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# Edit model path in configs/r9700-x2-flashnext-lossless.yaml, then run (Lv 0, strictly lossless):
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

### Switching Speed Presets (`Lv 0` / `Lv 1` / `Lv 2`)

With the local launcher script (when present):

```bash
./start-flashnext-rad.sh --lv 0   # Strictly lossless (default)
./start-flashnext-rad.sh --lv 1   # Balanced speed preset
./start-flashnext-rad.sh --lv 2   # Max speed preset
# Or via environment variable: RADIANCE_LV=1 ./start-flashnext-rad.sh
```

Or standalone with `radiance` directly (copy `configs/r9700-x2-flashnext-lossless.yaml`, set `tp-wire: wht6` and `draft-depth-stop` / `draft-depth-stop-greedy` to `0.58` for `Lv 1` or `0.42` for `Lv 2`, and export the preset env vars):

```bash
# Example: Lv 1 (Balanced) — unset these vars and use tp-wire: exact to return to strictly-lossless Lv 0
export RADIANCE_VERIFY_TOL=0.45
export RADIANCE_VERIFY_ENTROPY=1
export RADIANCE_QSA_TOPK=256
export RADIANCE_MOE_PRUNE="7,9,0.02,0.095"
export RADIANCE_MTP_MOE_TOPK=6
export RADIANCE_DRAFT_HEAD_VOCAB="bal:49152"
export RADIANCE_MTP_TREE="rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=1027"
./build/bin/radiance --config /path/to/your-lv1.yaml
```

### Single-GPU (1× R9700, TP=1) Flash-Next

```bash
# Edit model and expert-profile paths in configs/r9700-x1-flashnext-lossless.yaml, then run (GPU 0 only):
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_XP_DISABLE=1
export RADIANCE_CPU_HYBRID_MOE=2
export RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25
export RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25
export RADIANCE_HEAT_PROFILE_PRIOR=8
export RADIANCE_MTP_TREE="rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=2051"
./build/bin/radiance --config configs/r9700-x1-flashnext-lossless.yaml
```

### Qwen4-35B-A3B-FP8 on two R9700s

Use the official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
snapshot, including its tokenizer assets. Convert it without a Flash-Next recipe: the
individual expert codes and their FP32 block scales, the FP8 n-gram table and its shared
scale, and the native MTP weights are already in the checkpoint. Do not reuse a Flash-Next
drafter, expert profile, or speed preset.

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9
```

The last three size limits are used to check the conversion graph, not as runtime limits.
Set `model:` in [`configs/r9700-x2-qwen4-35b-fp8.yaml`](configs/r9700-x2-qwen4-35b-fp8.yaml)
to the resulting file, set `RADIANCE_API_KEY`, and run `build/bin/radiance --config` with that
YAML in a shell without Flash-Next's `Lv 1` / `Lv 2` environment overrides. It uses the
original FP8 checkpoint as its baseline, an exact TP wire, BF16 KV and FP32 recurrent state.
The GQA8 lookup uses four-token pages; the 20B-parameter n-gram table is placed in host RAM.

To compare a smaller **draft-only** vocabulary projection without changing the target,
repeat the conversion above with `--recipe data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe`,
`--reuse "$HOME/models/rad/qwen4-35b-a3b-fp8.rad"` and a **different** output file.
This adds one 132.6 MiB U2 projection. The shortlist is rescored with the original BF16
head; the target still verifies the proposal. Leave `RADIANCE_DRAFT_HEAD_VOCAB` unset
for the full vocabulary. Compare accepted drafts and end-to-end decode, not just head size.

### DeepSeek-V4.1-Flash-1214 on two R9700s

Supports both **`UD-IQ1_S`** (`233 GB`, `120.77 tok/s` Prod20 / `5,739.9 tok/s` 16K prefill) and **`UD-IQ1_M`** (`250 GB`, lossless `IQ2_XS`/`IQ2_S` RDNA4 WMMA, `99.15 tok/s` Prod20 / `2,856.0 tok/s` 16K prefill, zero disk spill on 128 GiB RAM).

Edit `model:` (and optional `expert-profile:`) in [`configs/r9700-x2-ds41-uncensored-lossless.yaml`](configs/r9700-x2-ds41-uncensored-lossless.yaml), then launch with the calm heat-mover and step-trim tuning (all core Wave 1–6 RDNA4 kernels, `gg_split`, `DS41_CHAIN`, `IQ2_XS`/`IQ2_S` WMMA, and DSpark adaptive cutoff are enabled by default):

- **For `UD-IQ1_M`**: set `host-pool-mib: 96000` and `copyless-residents: false` (so the 140 GiB trunk fits cleanly in 64 GiB VRAM + 96 GiB host RAM without SSD spill).
- **Optional NVMe low-latency tuning (for disk-backed Engram)**: disable NVMe APST power saving (`echo 0 | sudo tee /sys/module/nvme_core/parameters/default_ps_max_latency_us` and `echo on | sudo tee /sys/class/nvme/nvme*/power/control`).

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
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
export RADIANCE_DSPARK_CUTOFF=0.68
export RADIANCE_DSPARK_CUTOFF_TEMP=1.0
export RADIANCE_DSPARK_CUTOFF_MIN=1
export RADIANCE_DSPARK_WALK_FORM=1
./build/bin/radiance --config configs/r9700-x2-ds41-uncensored-lossless.yaml
```

### Mistral 5 Nano (`NemoChonk-95B-A7B-Uncensored`) on two R9700s

```bash
# 1. Import HF checkpoint (BF16 trunk + native OCP MXFP4 routed experts) -> master .rad
./build/bin/rad-convert \
  --input /path/to/NemoChonk-Nano-95B-A7B-Uncensored \
  --output /path/to/nemochonk-95b-uncensored-bf16-master.rad

# 2. Record 119K-token pure-BF16 RADGRAM2 Hessians, then bake the 53.44 GiB lossless GPTQ+CD1 container
CALIB=/path/to/radgram2_dir ./build/bin/rad-convert \
  --input /path/to/nemochonk-95b-uncensored-bf16-master.rad \
  --recipe data/recipes/mistral5-i8g128-bf16x12-gptq.recipe \
  --output /path/to/nemochonk-95b-uncensored-i8g128.rad

# 3. Launch (100% VRAM-resident on 2x R9700 at 64K BF16 context, or pass configs/r9700-x2-nemochonk-1m-lossless.yaml for 1M)
NEMOCHONK_MODEL=/path/to/nemochonk-95b-uncensored-i8g128.rad ./start-nemochonk.sh
```

### Meta Muse Glimmer 1.5 30B Uncensored (`IQ8R-V4-DF2` / `IQ4R-V4-DF2`) on two R9700s

```bash
# 1. Convert IQ4R-V4-DF2 (21.13 GiB) or IQ8R-V4-DF2 (33.00 GiB) using full-width BF16 CalibFull Hessians
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad

# 2. Launch (100% VRAM-resident on 2x R9700, 262K BF16 KV context, runtime refusal projection ON)
./start-muse-glimmer15.sh          # IQ8R-V4-DF2 (default, 8-bit lossless GPTQ)
./start-muse-glimmer15.sh --iq4r   # IQ4R-V4-DF2 (max single-stream speed, 520+ tok/s file_edit)
```

## License & Attribution

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) (Copyright 2026 Deadcode and the radiance contributors, upstream at [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)).
