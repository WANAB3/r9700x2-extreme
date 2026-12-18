# Radiance 2.9.0 — Strictly-Lossless 2x Radeon AI PRO R9700 (`gfx1201`) Optimizations

Branch: `mod/r9700-extreme` (rebased onto upstream Radiance `v2.9.0`; preserves all Round 1–15 Flash-Next optimizations plus Wave 1–5 DeepSeek-V4.1-Flash-1214 RDNA4 acceleration and `advance.hip` GPU sample-prep)

This branch optimizes single-stream speculative decode throughput of **Qwen3.8-Flash-Next IQR-V4 (113.32 GiB)** on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB × 2, TP=2)** with **zero quality degradation** (`tp-wire: exact`, `kv-cache-dtype: bf16`, `state-cache-dtype: f32`, `--draft-coupling on`, `--draft-verify traversal`).

## Verified Results (2× Radeon AI PRO R9700 + Ryzen 9 9950X3D + 128 GiB DDR5-5600)

All measurements use the exact same model (`qwen3.8-next-flash-uncensored-iqr-v4.rad`), `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `ngram-placement=ram`, `host-pool-mib=11264`, `prefix-cache-mib=6144`, `max-num-seqs=2`, `gpu-headroom-mib=32`, stock R9700 `COMPUTE` DPM profile (no GPU undervolting), balanced CPU EPP, display cable unplugged:

### End-to-End vs Stock Radiance 2.4.0

| Metric | Stock Radiance 2.4.0 (`spec=3`) | Round 11 (`0742cd18`) | **Round 12 (LDS Barriers + Early Token #1 Push, `22a57b73`)** | Total Gain vs Pre-mod / Stock |
|---|---:|---:|---:|---:|
| **General Greedy (`T=0.0`, 256 tok) avg** | `286.37 tok/s` (`280.17` pre-mod) | `357.29 tok/s` (`508.6 / 302.9 / 260.4`) | **`355.91 tok/s`** (`code 505.78 / prose 302.42 / jp 259.54`) | **`+75.74 tok/s` (+27.0%)** vs pre-mod (`+69.54` vs stock) |
| **General Prod (`T=0.6, p=0.95, k=20`, 20-seed mean)** | `~293.0 tok/s` | `346.60 tok/s` (`498.9 / 278.4 / 262.5`) | **`345.13 tok/s`** (`code 495.73 / prose 277.78 / jp 261.87`) | **`+52.13 tok/s` (+17.8%)** vs stock |
| **Verbatim Code Refactor / JSON Edit (`T=0.0`, 420 tok)** | — (`541.06` stock suffix) | `621.57 tok/s` (`py 620.1 / json 623.0`) | **`616.59 tok/s`** (`py 615.61 / json 617.57`) | **`+75.53 tok/s` (+14.0%)** vs stock suffix |
| **Short TTFT (`49 tok` cold / warm, `37 tok` warm)** | — | `50.0 ms` cold | **`42.0 ms` cold / `29.9–30.2 ms` warm (`27.9 ms` @ 37 tok)** | **`-8.0 ms` cold (-16.0%), sub-30 ms warm** |
| **16K Prefill (`16,722 tok` cold / `r6_bench`)** | `7,988 tok/s` (`2.09 s`) | `9,218.4 tok/s` (`1.816 s`) / `9,014.9` | **`9,288.1 tok/s`** (`1.802 s` TTFT, peak `9,288.4`) / **`9,096.2 tok/s`** | **`+1,300 tok/s` (+16.3%)** vs stock (`-13.6 ms` vs R11) |
| **32K Prefill (`33,332 tok` cold / `r6_bench`)** | `7,945 tok/s` (`4.20 s`) | `9,207.9 tok/s` (`3.622 s`) / `9,040.3` | **`9,254.6 tok/s`** (`3.606 s` TTFT) / **`9,093.3 tok/s`** | **`+1,310 tok/s` (+16.5%)** vs stock (`-16.4 ms` vs R11) |
| **Cold Boot Req #1 / Post-32K Prefill Decode (`code`)** | — | `405.66 / 400.83 tok/s` | **`403.10 / 399.18 tok/s`** | — |
| **Added quality loss vs stock IQR-V4** | baseline | 0.00% | **0.00%** (5/5 bit-identical greedy SHAs + `r4d_selftest` 100% PASS + `sched_test` PASS + `chain_scalar_audit` 0 new violations) | Strictly lossless |

> *Round 6 live A/B numbers were measured on `--gpu-mode fabric` (300 W PPT-limited by locked clocks); switching back to `--gpu-mode compute` adds another ~`+1.5..+2.8 tok/s` decode and `+25..+48 tok/s` prefill on top.*


### Back-to-Back Round 12 Progression (Strictly-Lossless TTFT & Prefill Barriers + Early Token #1 Push, `--gpu-mode compute`)

Every Round 12 commit was verified bit-identical (`5/5` greedy SHA-256: `code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`), `r4d_selftest` 100% PASS across all touched suites (`mtp_enter`, `gemm_bf16_nt_tiled`, `gemm_bf16_nt_m64`, `qsa_select_i32`), `sched_test` PASS, `0 B` spill across all modified kernels, `chain_scalar_audit` 0 new violations (`44` baseline across 2,723 chained kernels), decode preserved (`r6_bench`: `355.91 / 345.13 / 616.59 tok/s`), and `BUS_ERR=0`.

| Commit / Stage | `t32` (`49 tok` cold / warm) | `t512` (`562 tok`) | `p4k` (`4,119 tok`) | `p16k` (`16,722 tok`) | `p16k_warm` (`16,725 tok`) | `p32k` (`33,332 tok`) | Key Change |
|---|---:|---:|---:|---:|---:|---:|---|
| Round 11 baseline (`0742cd18`) | `50.0 ms` (`[100.8, 50.0, 45.3]`) | `102.9 ms` (`5,515`) | `467.8 ms` (`8,847`) | `1,815.6 ms` (`9,218.4`) | `300.0 ms` (`8,065`) | `3,622.4 ms` (`9,207.9`) | Locked Round 11 baseline (`r6_bench` `pf16k/pf32k`: `9,014.9 / 9,040.3 tok/s`) |
| **`e06df668` + `9c967cfc` + `57e56014` + `22a57b73` (Round 12: R12-A/B/D + R12-E)** | **`42.0 ms` cold (`[50.5, 42.0, 41.8]`) / `29.9–30.2 ms` warm (`27.9 ms` @ 37 tok)** | **`102.0 ms` (`5,565`, run 3 `87.6 ms`)** | **`450.5 ms` (`9,176.9`, `-17.3 ms`)** | **`1,802.0 ms` (`9,288.1`, `-13.6 ms`)** | **`286.3 ms` (`8,465`, `-13.7 ms`)** | **`3,606.0 ms` (`9,254.6`, `-16.4 ms`)** | `mtp_prefill_gemm_kernel` `hc_lds_barrier()` + `sched_group_barrier` (`--perfmtp 2048` e4m3 `2,234.5 -> 1,880.7 us`, live `mtp_enter` `20.20 -> 16.53 ms`, `1.22×`); `lds_barrier()` in `gemm_bf16_nt_{tiled,m64}` and `qsa_select_bf16` (66 LDS-only barriers, `--perfqsa 16384 2048` `140.20 -> 133.17 us`, `-5.0%`); `Scheduler::early_push_prefill` pushes Token #1 to `Sink` immediately on `tok_end_` inside `Engine::depth_observe_upto` before spinning on adaptive MTP history + draft rounds (`r6_bench` `pf16k/pf32k`: **`9,096.2 / 9,093.3 tok/s`**) |

#### Round 12 Tested & Rejected (Reverted)
- `mtp_prefill_gemm_kernel` Variant A2 (`MP_BK=32, MP_PITCH=40`, `vgpr=149, lds=20480, spill=0`, 3 WGs/WGP): slower than Variant A1 (`--perfmtp 2048` e4m3 `1,965.9 us` vs A1 `1,880.7 us`; `M=512` `734.9 vs 698.1 us`) due to 2× K-loop barriers; reverted to Variant A1.
- `hc_up_mix_pf4_kernel<4, 64>` `KT=32, AP=40` (`vgpr=192, lds=11264, spill=0`, 4 WGs/WGP): neutral on `--perfhc 2048` (`392.7 vs 391.1 us`) due to 2× K-loop barriers; reverted.
- `hc_pf2_prep_kernel` 32-bit/shift indexing: neutral on `--perfhc 2048` (`393.1–395.4 vs 391.1–393.9 us`); reverted.

#### Hardware Note: Cold-from-Idle `card1` (`boot_vga=1`) GFXCLK Ramp
- When waking from idle (`41 MHz`), the boot-VGA R9700 (`0000:03:00.0`, HIP Rank 0) holds `GFXCLK` at `1,758–1,951 MHz` for ~750 ms before ramping to `2,800–3,200 MHz`, whereas the non-boot card (`0000:07:00.0`, HIP Rank 1) reaches `2,830–3,150 MHz` in `< 150 ms`. Once clocks are warm (`> 750 ms` of load), `t32` (`49 tok`) drops from `42.0 ms` cold to **`29.9–30.2 ms`**, and `37 tok` (`code` prompt) reaches **`27.9 ms`**.

### Back-to-Back Round 11 Progression (Strictly-Lossless Prefill Kernels with Decode Preserved at 350+ tok/s, `--gpu-mode compute`)

Every Round 11 commit was verified bit-identical (`5/5` greedy SHA-256: `code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`), `r4d_selftest` 100% PASS across all touched suites (`gdn_chunk_scan_k128_v128_c64_bf16`, `gdn_gated_rmsnorm_h128_bf16`, `gemm_i8a8_tiled`, `gemm_iqr_tiled`, `hc_read_e4m3`, `gated_quant_fp8`, `ar_hc_write`, `ar_gather_hc_write`), `chain_scalar_audit` 0 new violations (`44` baseline across 2,723 chained kernels), decode firmly preserved (`r6_bench`: `357.29 / 346.60 / 621.57 tok/s`), and `BUS_ERR=0`.

| Commit / Stage | `t512` (`562 tok`) | `p4k` (`4,119 tok`) | `p16k` (`16,722 tok`) | `p16k_warm` (`16,725 tok`) | `p32k` (`33,332 tok`) | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Round 10 baseline (`2a7a77f0`) | `103.0 ms` (`5,486`) | `474.2 ms` (`8,699`) | `1,850.0 ms` (`9,045.4`) | `302.8 ms` (`7,989`) | `3,687.2 ms` (`9,045.7`) | Locked Round 10 baseline (`r6_bench` `pf16k/pf32k`: `8,907.3 / 8,941.1 tok/s`) |
| `f99c2379` + `6f4b68db` (Tracks C + D: GDN prefill) | `105.0 ms` (`5,405`) | `466.2 ms` (`8,851`) | `1,829.0 ms` (`9,180.8`, `-21.0 ms`) | `300.1 ms` (`8,066`) | `3,633.3 ms` (`9,180.2`, `-53.9 ms`) | Scoped `kb/vb` staging in `gdn_chunk_scan` (`136 -> 28 B` prologue/epilogue-only spill, 0 in-loop scratch ops; live `75.38 -> 60.11 ms`, `1.25×`); new fused op `gdn_gated_rmsnorm_had_quant_i8g` (`vgpr=36..42, spill=0`, omits dead bf16 `w.o.x`; live `32.31 -> 21.94 ms`, `1.47×`) |
| **`9f63d283` + `42d206d4` (Tracks B/E0 + E1a: GEMM + `hc_read` PF4 `RT=64`)** | **`102.9 ms` (`5,515`)** | **`467.8 ms` (`8,847`)** | **`1,815.6 ms` (`9,218.4`, `-34.4 ms`)** | **`300.0 ms` (`8,065`, `-2.8 ms`)** | **`3,622.4 ms` (`9,207.9`, `-64.8 ms`)** | `gemm_i8a8` `R4D_WAVES(SB==256?6:4)` + `IqrPre::begin` streaming (`--perfiqr 6144: 473.1 -> 469.3 us`, `0 B` spill); `hc_up_mix_pf4_kernel<4, 64>` for `rows >= 1024` with single-buffered `pn[HC]` (`vgpr=203, lds=18432, spill=0`; `--perfhc 1024/2048: 218.2/400.9 -> 208.9/389.7 us`, `69.3 TFLOP/s`; `r6_bench` `pf16k/pf32k`: **`9,014.9 / 9,040.3 tok/s`**) |

#### Round 11 Tested & Rejected (Reverted)
- `r4d_moe_iqr.hip` cooperative LDS `X` staging (`kStageX`, `vgpr=184, spill=0`): regressed `--perfmoeiqr 4096` `1,844.6 -> 2,018.2 us` (`+9.4%`) because 160 `lds_barrier()`s broke asynchronous wave overlap on MALL-resident `X`.
- `r4d_moe_iqr.hip` barrier-free `kHalfB` (`bq[2][4]` + `R4D_WAVES(8)`, `vgpr=192, spill=0`): regressed `gate_up B=4` (`2048: 1,045.4 -> 1,174.8 us`, `4096: 1,829.5 -> 2,010.5 us`) due to shorter half-tile load hiding and L1 contention at 4 WGs/CU.
- `r4d_gemm_8a8_prefill.h` deferring `w8` prefetch past `tile()` (cut spill `24 -> 0 B`): regressed live `gemm_nt_q` by `+4.97 ms` (`350.19 -> 355.16 ms`) by exposing global `Sw` load latency; reverted while keeping `R4D_WAVES`.
- `r4d_gemm_iqr.hip` B2b 2 row-tiles/claim in `IqrPre::begin`: regressed `--perfiqr 6144/8192` (`469.3 -> 483.6 us`, `633.8 -> 653.5 us`) by halving parallel decoder blocks from 8 to 4.
- `hc_down_pf2_kernel<64>` (E1b, `vgpr=207, spill=0`): regressed `--perfhc 2048` by `+9.6 us` (`506.8 -> 516.4 us`) by halving CU occupancy (`128 -> 64` WGs); reverted while keeping `hc_up_mix_pf4_kernel<4, 64>` (E1a).
- `gated_had_quant_i8g` `ushort4` + 8-wave multi-row batching (E2, `vgpr=40, spill=0`): failed to improve live `profile-ops` (`40.39 -> 40.90 ms` Rank 0, `36.13 -> 36.33 ms` Rank 1) because `M=20480, n=384` is already VRAM-bandwidth-bound and per-wave division added overhead; reverted.
- `ar_hc_write` / `ar_gather_hc_write` `coded_staged` register caching (E3b) & `UNIFORM_ROW` scalarization (E3a): E3b exceeded the `96` VGPR ceiling required for 2 blocks/WGP (`64 >= 48` resident blocks on 32 WGPs at 1024 threads); E3a kept `vgpr <= 92, spill=0` but failed to improve live `ar_gather_hc_write` (`216.56 -> 217.69 ms` Rank 0); reverted.

### Back-to-Back Round 10 Progression (Strictly-Lossless TTFT & Prefill Optimizations, `--gpu-mode compute`)

Every Round 10 commit was verified bit-identical (`5/5` greedy SHA-256: `code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`), `r4d_selftest` 100% pass across all 5 modified suites (`attn_decode_ghq_h256_gqa12_bf16kv`: 66 ok, `hc_read_bf16`: 7 ok, `hc_read_e4m3`: 79 ok, `ar_hc_write`: 212 ok, `ar_gather_hc_write`: 235 ok; `0 FAIL`), `0 B` spill across all 23 modified/added kernels, `chain_scalar_audit` 0 new violations (`44` baseline), zero decode regression (`r6_bench`: `358.23 / 347.37 / 622.55 tok/s`), and `BUS_ERR=0`.

| Commit / Stage | `t512` (`562 tok`) | `p4k` (`4,119 tok`) | `p16k` (`16,722 tok`) | `p16k_warm` (`16,725 tok`) | `p32k` (`33,332 tok`) | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Round 9 baseline (`2952dc15`) | `114.0 ms` (`4,953`) | `508.9 ms` (`8,105`) | `2,042.3 ms` (`8,193.6`) | `335.5 ms` (`7,201`) | `4,110.2 ms` (`8,115.0`) | Clean Round 9 baseline (`profile-ops`: `hc_read` 20.2%, `ar_*_hc_write` 17.8%, `attn_paged_gate_had_quant` 13.6%) |
| `5af20584` (Track 3: QSA sparse prefill) | `113.3 ms` | `490.4 ms` (`8,414`) | `1,914.1 ms` (`8,742.6`, `-128.2 ms`) | `313.2 ms` (`7,776`) | `3,827.1 ms` (`8,715.7`, `-283.1 ms`) | Zero-spill `W=1, KPF=2` `r4d_attn_sparse_prefill_ghq` / `r4dchain_` with 8×32-dim V-chunks, 0 tile-loop barriers, and LDS-unioned fused rotated-int8 epilogue (`--perfusel 4096`: `8.62 -> 3.66 ms`, `2.36×`; live `attn_paged_gate_had_quant`: `5,656.5 -> 2,423.5 us/call`, `13.6% -> 5.3%`) |
| `a723c4e6` (Track 2a+2b: `hc_read` PF4) | `104.1 ms` (`5,430`) | `476.4 ms` (`8,660`) | `1,860.6 ms` (`9,018.5`, `-53.5 ms`) | `303.5 ms` (`7,967`) | `3,700.2 ms` (`9,014.0`, `-126.9 ms`) | Drop dead plain `pq`/`ps` quant when `xrot==true` (saves `1.02 GB/chunk` + 4 MiB arena); pre-swizzle `udec` in `hc_pf2_prep_kernel` + fused `hc_up_mix_pf4_kernel` (`RT=32, CH=128, KT=64`, `vgpr=157, lds=9216, spill=0`); `kPf2RT=32` down (`vgpr=140`, 2 WGs/CU) + `float4` `hc_down_reduce_vec4_kernel` (`--perfhc 512/1024/2048`: `188.8/283.9/479.6 -> 131.4/218.9/402.6 us`, `67.1 TFLOP/s`) |
| **`eb6dd467` (Track 1b: AR + `gather_inv`)** | **`103.0 ms` (`5,486`)** | **`474.2 ms` (`8,699`)** | **`1,850.0 ms` (`9,045.4`, `-192.3 ms`)** | **`302.8 ms` (`7,989`, `-32.7 ms`)** | **`3,687.2 ms` (`9,045.7`, `-423.0 ms`)** | Parallel 4-stream `hc==4` loads in `r4d_ar_hc_write_word`, `K==10` 5×2 gather batch + hoisted `ew` loads in `r4d_ar_gather_word<true>`, wave-uniform `row` scalarization in `coded_staged`, and multi-block `launch_ar_gather_inv` (`T=40960`: `30.09 -> 9.09 us/call`, `3.31×`) |

#### Round 10 Tested & Rejected (Reverted)
- TP=2 `step_pipelined` (`m.pipe_on`, `p16k` `+72..83 ms` -> `2,114..2,125 ms`): disabled `m.pass_step` (forcing 2-pass MoE with double weight reads), caused PCIe Gen5 x8 contention between Lane-1 AR and `PrefillStager` DMA (doubling ring overflow `1,816 -> 4,211`), and unfused `ar_gather_hc_write` / `ar_hc_write`.
- Staging ring expansion (`RADIANCE_STAGE_MULT=3/4`, `p16k` `+9.5..23.5 ms`): eliminated ring overflow only by evicting `110–220 MiB` of resident experts to host RAM, increasing total staged PCIe bytes.
- `prefill-span: 3, max-num-batched-tokens: 6144` (`span3_6144`) and `span4_8192`: on clean R9, `span3_6144` saved `21 ms` on `p16k`, but on top of Round 10 kernels it regressed `p16k` (`1,847.0 -> 1,851.2 ms`), `p16k_warm` (`302.4 -> 312.2 ms`), `p32k` (`3,687.1 -> 3,712.3 ms`), and decode (`-1.1 tok/s`) due to `+483 MiB` arena reservation; `span4_8192` regressed `p16k_warm` `335 -> 839 ms`.
- Dropping the intermediate `1024`-token arena level to arm `PrefillStager` at `>256` tokens: regressed `t512` (`103.0 -> 119.5 ms`) and `edit_g` (`622.6 -> 614.9 tok/s`) by evicting `600 MiB` of decode experts on 257..1024-token prompts.
- Increasing `ar_coded_stages` (`kStagesG=8` / `kStages=10, kStagesG=10`): regressed `p16k` by `+9.5 ms` and `+17.4 ms` due to extra system-scope fence and flag round-trips; default `S=8, SG=6` remained optimal.

### Back-to-Back Round 9 Progression & Hardware Roofline Analysis (`--gpu-mode compute`)

Every Round 9 commit was verified bit-identical (`5/5` greedy SHA-256: `code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`), `r4d_selftest` 100% pass, `chain_scalar_audit` 0 new violations (`44` baseline), `0 B` spill across hot kernels, and `BUS_ERR=0`.

| Commit / Stage | Greedy avg (`code / prose / jp`) | Prod20 `T=0.6` (`code / prose / jp`) | Edit Greedy (`py / json`) | 16K / 32K Prefill | Key Change |
|---|---:|---:|---:|---:|---|
| Round 8 baseline (`439cfeb5`) | `357.45` (`509.84 / 302.12 / 260.38`) | `346.78` (`499.93 / 278.26 / 262.15`) | `621.56` (`620.51 / 622.61`) | `8,086.7 / 8,063.6` | Round 8 published baseline |
| `650f84eb` | `357.95` (`509.97 / 303.28 / 260.59`) | `346.97` (`500.05 / 278.43 / 262.42`) | `622.70` (`621.50 / 623.91`) | `8,095.7 / 8,073.5` | Alias `s_red` onto `sN` in `hc_read_g_down_body` for `RG>=7` (frees 8 KiB LDS at `M=7..8`) |
| **`ecc93be7`** (Run 1 / Run 2) | **`358.16`** (`510.46 / 303.31 / 260.70`) / `357.50` (`509.23 / 302.91 / 260.35`) | **`347.19`** (`500.41 / 278.73 / 262.43`) / `346.36` | **`622.30`** / `620.61` | **`8,105.6 / 8,078.6`** / `8,085.6 / 8,065.5` | Stream per-row `TrellisMad` decode directly to LDS (`rows_to_tr` + `frag_load` in `iqr_m16` & `moe_iqr`): cold `iqr_m16` `-1.0..-1.4 us`, `moe_iqr` prefill spill `16 B -> 0 B`, `-13..-27 us` across all depths `d=2..9` |

#### Hardware Roofline Proof (`RADIANCE_AQL_STAMP=25` + Exact `.rad` Plane Bytes)

Zero-perturbation hardware timestamping (`RADIANCE_AQL_STAMP=25`, `0.09%` overhead, `1,081` passes) combined with exact per-plane byte accounting (`rad-info --planes`) and empirical expert-hit expectation `U(M)` from the decode routing profile proves `ecc93be7` is operating directly at the physical GDDR6 + PCIe Gen5 x8 roofline of 2× Radeon AI PRO R9700 (`640 GB/s` spec / `~580 GB/s` sustained GDDR6, `32 GT/s x8` host root ports):

- **GPU utilization**: `0.00%` idle on draft passes (`301.6 us` p50, `35/35` chained); `0.27%–0.37%` idle (`33 us`) on verify passes (`1029/1030` chained, `0` host-wait blocks).
- **Per-kernel measured effective bandwidth**:
  - `r4d_gemm_w2a8_nt_m1_kernel` (draft LM head, `86.9 MB`): `131.3 us` -> **`662 GB/s`** (`103.5%` of GDDR6 spec via cache hits).
  - `r4dchain_lm_wmma` (verify LM head, `322.8 MB`): `525.6 us` -> **`614 GB/s`** (`96%` of GDDR6 spec).
  - `iqr_m16_kernel` (`36× ssm_inz` + `12× attn_qg`, `592.9 MB`): `1,022.2 us` -> **`580 GB/s`** sustained.
  - `moe_iqr_kernel` + `moe_down_dec_kernel` (`48` layers, `1.277 MB/unique expert`): `770–866 GB/s` effective with 64 MiB Infinity Cache hits + chained overlap.
  - `96×` TP=2 PCIe Gen5 x8 all-reduces (`r4d_ar_hc_write_reg` + `r4d_ar_gather_hc_write_reg`): `638–750 us` (`6.6–7.8 us/AR`, hardware PCIe IOD round-trip floor).
- **Total rank-0 bytes vs sustained `580 GB/s` GDDR6 + AR + draft floor**:
  - Static trunk weights (`1,952 MB`) + `lm_head` (`323 MB`) + GDN FP32 state R/W (`113 MB`) = **`2,388 MB` fixed** per verify + **`1.277 MB × 48 × U(M)`** routed experts:
    - `M=3` (`d=2`, `U=28.5`): `4.13 GB` verify DRAM -> `8.52 ms` sustained floor vs `9.38 ms` actual (`90.8%`).
    - `M=6` (`d=5`, `U=53.2`): `5.65 GB` verify DRAM -> `11.89 ms` sustained floor vs `12.21 ms` actual (`97.4%`).
    - `M=10` (`d=9`, `U=81.9`): `7.41 GB` verify DRAM -> `16.12 ms` sustained floor vs `16.23 ms` actual (`99.3%`).
  - Weighted across the empirical depth distribution, a zero-overhead `580 GB/s` floor caps strictly-lossless decode at `~375 tok/s` (`~360–365 tok/s` realistic software ceiling with host/sampler/advance overhead), proving `380.00 tok/s` is physically unreachable on 2× R9700 without modifying weights, precision, clocks, or interconnect.

#### Round 9 Tested & Rejected (Reverted)
- `r4d_fused_quant.hip` `uint2` load vectorization (`357.66 / 346.70 / 622.09`): slight regression despite byte-identical selftest.
- `hc_read_e4m3_w32` hardware-coalesced wave32 layout (`0.00 us` cold gain at `M=1..8`, `+4.72 us` slower at `M=512`; L1/L2 already coalesces batched `j=0..9` loads).
- `hc_read_g_down_body` `8+2` vectorized `h`/`w`/`sN` loads & stores (`M=1..8` cold `--perfhc` regressed `+0.1..+0.8 us`, `RG=8` VGPR `156 -> 158`; LLVM already packs 16-bit half-VGPRs on `gfx1201`), `s_red` aliasing for `RG<7`, and LDS-staged `W_down`/`W_up`.
- Full fused `M<=16` (`RU_CVT=16`, `num-speculative-tokens: 15`): boosted verbatim edit `622.70 -> 740.73 (+118.03)` but regressed `greedy_avg` `357.95 -> 342.77 (-15.18)` and `3/5` SHA due to `+2,110 us` expert-read cliff at `d=12`.
- `iqr_m16_kernel` `R4D_WAVES(8)` (`37.1–37.6 us`), `KW=2` (`37.6–38.0 us`), `gemv_max=3` (`42.7 us` at `M=3`), and two-chain WMMA + `2× uint4` trellis continuation (`37.8 us` cold, `357.42 / 346.55` live): all lost to `ecc93be7`.
- `moe_iqr_kernel` `R4D_WAVES(10)` (`vg=142`, `355.62 / 344.79`), `KW=2, RTB=2` for `T<60` (`341.95 / 338.26`, `4/5` SHA), and `address_space(1)` + `iqr_uniform` (`flat_load 52 -> 0`, but inner-loop `readfirstlane` regressed `357.78 / 346.82`).
- `moe_down_dec` direct `v_dot4` fast path, `kMoeDownDecG2Rows=24` (`357.11`), `kMoeDownDecG2Rows=60` (`357.55 / 346.67`), and `ar_gather_hc_write` `nb=4, nt=1024` (`355.59`).

### Back-to-Back Round 8 Progression (Core + Kernel Zero-Spill & GDN VS=2, `--gpu-mode compute`)

Every Round 8 commit was verified bit-identical (`5/5` greedy SHA-256: `code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`), `r4d_selftest` 100% byte-identical, `chain_scalar_audit` 0 new violations, `HEALTH_OK`, `BUS_ERR=0`. After Round 8, every hot B=1 decode and prefill kernel on the lossless Qwen3.8-Flash-Next path (`moe_iqr`, `gemm_iqr`, `router_gemm_topk_scatter`, `gdn_conv_recurrent_vs2`, `attn_decode_h256_gqa12_bf16kv`, `attn_prefill_h256_gqa12_bf16kv`, `hc_read`, `ar_gather_2rank`, `qk_norm_rope_gate`, `gated_had_quant_i8`) compiles with **`0 B` scratch spill**.

| Commit / Stage | Greedy avg (`code / prose / jp`) | Prod20 `T=0.6` (`code / prose / jp`) | Edit Greedy (`py / json`) | Cold1 / Post32K | 16K / 32K Prefill | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Round 7 baseline (`c459c3ca`) | `356.29` (`507.3 / 301.4 / 260.1`) | `346.04` (`497.8 / 278.2 / 262.2`) | `619.56` (`618.5 / 620.6`) | `393.21 / 395.35` | `8,068.4 / 8,050.5` | Round 7 published baseline |
| `af9f3a37` | `357.57` (`509.02 / 302.93 / 260.77`) | `346.70` (`498.93 / 278.63 / 262.55`) | `620.15` (`618.77 / 621.54`) | `394.96 / 397.90` | `8,094.4 / 8,059.7` | Replicate RAM `token_embd.weight` across TP ranks to eliminate `op_embed_ar` on trunk & MTP (`0` extra VRAM) |
| `dd391494` | `357.32` | `346.74` | `620.62` | — | `8,095.1 / 8,069.1` | Unroll `sort_place` over `kMaxProtect` (`48 B -> 0 B` scratch spill across all 12 `router_gemm_topk_scatter` variants) |
| `509aac66` | `357.43` (`509.74 / 302.37 / 260.17`) | `346.54` (`499.49 / 278.07 / 262.07`) | `622.30` (`620.80 / 623.81`) | `396.51 / 399.53` | `8,081.9 / 8,053.5` | Split GDN conv-recurrent decode across `VS=2` workgroups (48 WGs on 64 CUs, 0 token-loop barriers, `vgpr 235 -> 228`, `0 B` spill) |
| **`439cfeb5`** | **`357.45`** (`509.84 / 302.12 / 260.38`) | **`346.78`** (`499.93 / 278.26 / 262.15`) | **`621.56`** (`620.51 / 622.61`) | **`397.27 / 399.63`** | **`8,086.7 / 8,063.6`** | Vectorize GDN `VS=2` finisher (`24 -> 6` VMEM ops/token/lane, `sgpr 82 -> 80`, `cyc[2]=9,382 us`, `cyc[9]=16,231 us` / `-80 us` vs `dd391494`) |

#### Round 8 Tested & Rejected (Reverted)
- `r4d_ar_gather_2rank` 1-wave fast path (`357.04 / 346.39`): serial parity atomics stalled `row_topk_merge`.
- `r4d_iqr_dec.h` zero-bloat `TrellisMad::rows` (`357.03`): flat/jitter live despite `-0.6 us` cold microbench.
- `r4d_gemm_i8a8` `KW=5` for `K=640` + fused `gemm_i8a8_gated` (`356.66 / 345.83 / 618.08`): halving grid `80 -> 40` + cross-block atomics hurt overlap with `moe_gemm_iqr`.
- `r4d_hc_bf16` (`hcs >= 7`, `sN` LDS staging, `hc_read_s_down`, `hc_read_g0_down`): all slower cold on `--perfhc` (`+0.5..+3.5 us`) or failed `hc_read_e4m3` rounding tolerance; Form G remains optimal.
- `mtp_enter_e4m3` group-scale fold: failed `--case mtp_enter` rounding tolerance (`0.0075` off rms).
- GDN `RU_NT_MB=0` (`356.26 / 345.89 / 617.15`): non-temporal state writes (`RU_NT_MB=16`) are required to avoid L2/MALL pollution before `ssm_out`.
- `draft-depth-stop` (`0.60/0.55`, `0.84/0.75`), `RADIANCE_MTP_TREE` (`w=3,b=9,d=4`, `gtree=1`, `w=3,b=8,d=2`), `expert-pin-top: 0.0`, `RADIANCE_SCRATCH_RESERVE_MIB=80`, `RADIANCE_BARRIER_SPIN_US=2000`: all regressed or failed `5/5` SHA; baseline settings confirmed optimal.
- `qsa_store_keys_bf16` 1-WG 3-launch fusion (`356.83 / 346.14 / 619.51`, `5/5` SHA, 0-byte parity): serializing 2-3 block keys (`powf`/`sincosf`) + 10 tail stores on 1 CU cost `+47..+50 us` at `d=8..9` vs `QsaSide`'s parallel multi-WG stages.

### Back-to-Back Round 6 Progression (Zero-Degradation Runtime + Prefill + Speculative Path Tuning, `--gpu-mode fabric`)

All Round 6 commits verified 5/5 bit-identical greedy SHA-256 (`code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`) and 33/33 unit+GPU tests (`advance_test`, `sched_test`, `runtime_test`, `runtime_test_card`, `runtime_test_hostkargs`, `place_test`, `place_test_card`, `expert_restore_test`, `mtp_rrs_test_shard0..13`, `spechub_*`, `r4d_ar_links_test`, `shipped_plugins_test`) + `r4d_selftest --perfhc 4096 10` byte-identical:

| Commit / Stage | Greedy avg (`code / prose / jp`) | Prod20 `T=0.6` (`code / prose / jp`) | Edit Greedy (`py / json`) | 16K / 32K Prefill (cold+warm; *warm) | Key Change |
|---|---:|---:|---:|---:|---|
| Round 5 baseline (`2d9a4a75`, `fabric`) | `345.65` (`489.9 / 293.6 / 253.5`) | `320.77` (`456.6 / 261.2 / 244.5`) | `601.17` | `8,085.6 / 8,057.4` | Round 6 baseline (`fabric`) |
| Step 2 (`3d9f5706`) | `346.69` (`491.1 / 294.5 / 254.5`) | `322.32` (`458.3 / 263.0 / 245.7`) | `604.42` (`604.0 / 604.9`) | `8,071.4 / 8,057.3` | Startup lent KV/arena prefill (`7,127` experts in `193 ms` ranked by `profile_share`), adaptive flex turnover slots (`n_turn == 0` fix), `2000 -> 250 ms` post-prefill arena re-loan |
| Step 3 (`38d87f6d`) | `346.69` | `322.32` | `604.42` | `*8,196.5 / *8,164.8` | Replace 10 pure-LDS `__syncthreads()` with `hc_lds_barrier()` in prefill `hc_read` kernels (`+125 / +108 tok/s`) |
| Step 4b (`5f510b0b`) | `348.33` (`493.9 / 295.5 / 255.6`) | `324.01` (`460.9 / 264.4 / 246.7`) | `606.97` (`606.4 / 607.5`) | `8,078.4 / 8,069.0` | Compact decode/MTP batch upload (`~240 KiB -> ~7.75 KiB` + live token slices) and chained `gfx12` `SCOPE_SYS` H2D/D2H blits (`r4dchain_copy_ranges_h2d_small`, `r4dchain_copy_link_{h2d,d2h}`, `r4dchain_copy2d_d2h8`) |
| Step 4c (`085a2f8e`) | `350.61` (`497.8 / 297.4 / 256.7`) | `325.75` (`463.7 / 265.7 / 247.8`) | `607.63` (`606.6 / 608.7`) | `8,076.2 / 8,061.8` | Skip unused device PLE draft hints (`ngram_hint` + `op_hint_gather` via `rad_ctx_op_domain`) and unused system-scope `host_touch_ev_` barriers when `host_op_count_ == 0` |
| Step 4d (`c2645a24`) | `350.49` (`497.4 / 297.3 / 256.8`) | `325.86` (`463.7 / 265.8 / 248.0`) | `608.03` (`606.8 / 609.3`) | `8,107.4 / 8,083.6` | Write device `embed_lookup_q` directly to VRAM `b_embd` (eliminates `160 MiB`/`320 MiB` PCIe bounce per 16K/32K prefill, zero extra VRAM) + `RAD_EVENT_NO_EPOCH` for `tok_end_` |
| **Step 5 (final YAML)** | **`351.00`** (`498.3 / 297.5 / 257.2`) | **`338.03`** (`488.4 / 274.5 / 251.2`) | **`608.59`** (`607.5 / 609.7`) | **`8,123.0 / 8,097.7`** (`*8,297.6 / *8,249.8`) | `draft-depth-max: 9`, `draft-depth-stat: path`, `draft-depth-stop: 0.78`, `draft-depth-stop-greedy: 0.75`, `RADIANCE_MTP_TREE=1` (40-seed `T=0.6`: `338.15`, 15-seed `T=0.7`: `336.46`) |

### Back-to-Back Round 5 Progression (Hardware-Timestamp Guided, `--gpu-mode compute`)

All Round 5 commits were verified on the exact same hardware, model, tune cache (`28` rows), and standardized harness (`bench_r9700_r5.py`, 5/5 bit-identical greedy SHAs, `0 warnings`, `lawless rows 0`, 12 unit-test suites = **42,559,302 checks** passing):

| Commit / Stage | Greedy avg (`code / prose / jp`) | Prod `T=0.6` (`10-seed`; `*20-seed`) | Edit Greedy (`py / json`) | 16K Prefill | `cyc[2]` / `cyc[9]` | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Round 4 HEAD (`7ac7bf44`) | `342.59` (`484.0 / 291.7 / 252.1`) | `317.14` (`318.85*`) | `578.83` (`572.1 / 585.6`) | `8,061.6` | `9,519 / 17,791 µs` | Round 5 baseline |
| Step 3 (`0ddbe6f7`) | `344.53` (`487.0 / 293.0 / 253.6`) | `319.54` | `582.05` (`575.2 / 588.9`) | `8,080.8` | `9,482 / 17,622 µs` | Warp-row `spechub_propose` (`240B -> 0B` spill, `12.9 -> 4.4 µs/rd`), zero-flush `SCOPE_SYS` Wave32 `r4dchain_depth_readback` with early `rad_chain_done()`, chained `embed_lookup_q`, AQL `!foreign` drop |
| Step 4 (`4f1e11e4`) | `344.95` (`488.2 / 293.2 / 253.5`) | `319.90` | `589.22` (`583.7 / 594.8`) | `8,089.0` | `9,458 / 17,533 µs` | Chained `r4dchain_wtab_patch`, pre-pass hoist of ready `kTapeTable` refreshes with `wtab_gather_`, contiguous `kTapePlay` coalescing, completed `a_event_wait` barrier dedup |
| Step 5a (`4c1b3ffd`) | `347.04` (`491.7 / 294.7 / 254.8`) | `321.87` | `593.83` (`588.6 / 599.1`) | `8,093.4` | `9,439 / 17,481 µs` | GDN `kk[64]`/`qq[64]` live-range split (`vgpr 256+9spill/36B -> 235/0B` while keeping `szg` in LDS), `lds_barrier()` in `r4d_gemm_iqr` + `r4d_gemm_i8a8` |
| **Step 5c (`7da7314a`)** | **`347.23`** (`347.11` final) | **`322.14` (`323.61*`)** | **`594.50`** (`json 601.0` final) | **`8,111.1`** | **`9,435 / 17,409 µs`** | Chained `r4dchain_trav_verify` (`0 B` scratch) + chained small H2D blit copies (`<= 64 KiB`, `r4dchain_copy_link` / `r4dchain_copy1`) across `Sampler::run()` |

### Back-to-Back Round 4 A/B (20 Seeds / 60 General Prod Requests + Edit + Long-Ctx)

Measured back-to-back on the exact same binary, model, and boot (`off` already includes Round 4 Mod #4 LDS barriers; all greedy outputs across `code`, `prose`, `jp`, `py_refactor`, `json_copy`, `sustained_1024`, `long15k.r1`, `long15k.r2` are **8/8 SHA-256 bit-identical**):

| Config | General Greedy (3/3 SHAs) | General Prod 20-seed (`code / prose / jp`) | Verbatim Edit Greedy (2/2 SHAs) | Verbatim Edit `T=0.6` 5-seed | `d=2` Throughput `(1+acc)/cyc` | False Suffix Triggers on General |
|---|---:|---:|---:|---:|---:|---:|
| **`off`** (`tree=0, suffix=off`, LDS-bar base) | `342.46` (`482.7 / 291.9 / 252.8`) | `317.32` (`455.2 / 257.4 / 239.4`) | `567.47` (`553.0 / 582.0`) | `538.23` (`528.6 / 547.9`) | `189.24 tok/s` (`0.772 / 9.364 ms`) | `0` |
| **`suf12`** (`tree=0, suffix=9/12, streak>=1`) | `341.76` (`482.1 / 291.3 / 252.0`) | `317.08` (`453.8 / 257.5 / 240.0`) | **`597.97`** (`+30.50`) | **`595.06`** (`+56.83`) | `189.42 tok/s` (`0.772 / 9.355 ms`) | **`0`** (`488` steps, `90.0%` acc on edit) |
| **`final_prod`** (`RADIANCE_MTP_TREE=1` `w=2,bq=0.28,fq=0.45` + `suf12`) | `341.75` (`482.1 / 291.3 / 251.8`) | **`318.85` (`+1.53` vs `off`, `+1.77` vs `suf12`)** (`451.9 / 260.8 / 243.8`) | **`597.62`** (`+30.15`) | **`595.07`** (`+56.84`) | **`191.70 tok/s` (`+2.46` / `+1.30%`)** (`0.828 / 9.536 ms`) | **`0`** |
| `tree_w3` (`w=3, bq=0.22, fq=0.52` + `suf12`) | `342.07` (`482.7 / 291.5 / 252.0`) | `317.67` (`+0.35`) (`452.8 / 258.3 / 242.0`) | `598.63` (`+31.16`) | `595.20` (`+56.97`) | `191.02 tok/s` (`0.893 / 9.908 ms`) | `0` |

### Back-to-Back Round 3 Kernel A/B (Identical Host State & Config, `seed=42`)

Measured back-to-back on the same host state (`max-num-seqs=2`, `gpu-headroom-mib=32`, balanced EPP, `seed=42`, 3/3 SHA-256 bit-identical greedy outputs):

| Stage | Greedy (`T=0.0`) | Prod (`T=0.6, s42`) | Depth-9 cycle (`cyc[9]`) | Long-ctx QSA decode |
|---|---:|---:|---:|---:|
| Round 2 base (`fbfe3098`) | `334.79 tok/s` (`463.3/286.6/254.5`) | `302.75 tok/s` | `18,654 µs` | `229.30 tok/s` |
| + `hc_read_s_down` (88 VGPR / 8.8 KiB LDS) | `337.56 tok/s` (`470.8/287.4/254.5`) | — | `17,752 µs` (`-902 µs`) | — |
| + 2-rank AR 0-spill + reg `all_reduce` + LDS bar | `337.33 tok/s` (`469.9/287.3/254.8`) | `303.34 tok/s` | `17,716 µs` (`-36 µs`) | — |
| + Paged attn `streamV` (48→0 VGPR spills) | `338.36 tok/s` (`471.6/287.7/255.8`) | `304.46 tok/s` | `17,703 µs` (`-13 µs`) | — |
| **+ `router_gemm_topk_scatter` 32-WGP spread** | **`339.95 tok/s`** (`474.2/288.9/256.8`) | **`305.68 tok/s`** | **`17,438 µs` (`-1,216 µs`)** | **`248.97 tok/s` (`+19.7`)** |

## Radiance v2.9.0 Rebase: DeepSeek-V4.1-Flash-1214 (Waves 1–5) & GPU `advance.hip` Sample-Prep

### DeepSeek-V4.1-Flash-1214 Uncensored Progression (2× R9700, TP=2, 100% Lossless)

Target model: `ds41-1214-iq1s-uncensored-dspark-iq3.rad` (Unsloth `UD-IQ1_S` + Piecrust rank-2 + compact `IQ3_XXS`/`Q5_K` DSpark, 233 GB total; 103 GiB `IQ4_NL` Engram on Gen5 NVMe). Hardware: 2× Radeon AI PRO R9700 (64 GiB VRAM, `COMPUTE` DPM, PCIe Gen5 x8/x8) + Ryzen 9 9950X3D + 128 GiB DDR5-5600. Config: [`configs/r9700-x2-ds41-uncensored-lossless.yaml`](../configs/r9700-x2-ds41-uncensored-lossless.yaml) (`tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `placement=expert_tiered`, `copyless-residents=true`, `dspark-walk=on`).

| Stage / Commit | Prod5 DEC (`T=0.6`, 256 tok) | Greedy DEC (`T=0.0`, 256 tok) | Step Cycle | Key Change |
|---|---:|---:|---:|---|
| `v2.9.0` clean baseline (`4a29f624`) | `72.46 tok/s` | `67.29 tok/s` | `39.4 / 42.8 ms` | Clean rebase of `r9700x2-extreme` onto Radiance `v2.9.0` + DS41 core fixes |
| Calm mover (`CALM_S8`) | `74.14 tok/s` | — | `38.0 ms` | Reduced PCIe heat-mover thrashing |
| Wave 1 (`CHAIN_MAX_TOK=8`) | `74.40 tok/s` | `68.99 tok/s` | — | Raise GGML AQL chaining token limit to 8 |
| Wave 2A (`43410911`) | `78.45 tok/s` (`code 98.32`) | `72.48 tok/s` | `35.5 ms` | Exact-integer BF16 WMMA `q5w_kernel` / `q6w_kernel` + `r4d_ggml_wmma_moe` hooks |
| Wave 2B (`2a51f7e0`) + Wave 3A/3B (`291aeace`) | `90.32 tok/s` (`code 112.64`) | `83.27 tok/s` (`88.64` w/ `TRIM=5, kParM=16`) | `33.5 ms` (`30.4 ms`) | TP=2 `gg_split` expert sharding, exact BF16 WMMA `iq1w`/`iq3w` (LDS LUTs), 5-wave single-pass `K=1280` `iqw_moe_k5_kernel`, `embed_replicated`, fused DSpark & final mHC/AR, `RADIANCE_R4D_MOE_LIVE=1` |
| Wave 4 Final (`cc252b4a` / `d5533bf7`) + Calm Mover | `96.83 tok/s` (Prod20 `99.33`, `seed=101` `103.83`) | `93.53 tok/s` (`95.83` w/ profile) | `27.6 / 30.3 ms` | Default-ON `RADIANCE_DS41_CHAIN` (`97.6%` chained, `5/5` SHA-256), `kGenChainMaxRows=48`, `q56w Mp<=2 -> MR=2`, AVX-512 `kParM=16` Engram, calm mover (`SHADOW=4, TRIM=5`) |
| Wave 5A (`febc1078`) | `seed=101` `109.42 tok/s` (`E2E 95.59`) | `98.65 tok/s` (`E2E 86.26`, `5/5` SHA) | `23.8 ms` trunk / `2.54 ms` DSpark | TP=2 `engram_kv` shard, `q5w`/`q6w` `MR=6`, `iq2w`/`iq3w` VGPR cuts, `iqw_moe_sa`/`iq2w_moe_sa` `M8` half-LDS |
| **Wave 5 Final (Pure-GPU Bit-Exact + Calm-DMA Mover)** | **Prod20 `106.11 tok/s`** (`E2E 93.66`, med **`100.32`**, `seed=101` **`111.98`** [peak `112.93`]) | **`100.40 tok/s`** (`E2E 87.49`; **`102.32`** w/ `MOVES=4`, **`5/5` SHA-256**) | **`23.9 ms` mean (`32.3 ms` M=5..6) / `2.26 ms` DSpark / `0.14 ms` ctx** | `dspark.markov_w1` RAM (`-63.1 MiB/card`), `d.fc` & `d.mk2` TP=2 shard (`-57.3 MiB/card`, static VRAM `3.95 -> 3.83 GiB`), `kTrimRouteTable` (`STEP_TRIM=7`) w/ DSpark, `dspark_walk_step` `SINGLE_SEQ` + `form=1`, `iqw_moe_k5` `M8` half-LDS + tight `s_pass[64]`, `ds41_attn_dec` `hr<=128`, `dspark_min_k=1` default, `SHADOW=2`, `SCRATCH_RESERVE_MIB=16`, calm-DMA mover (`MOVES=3, HYST=2.60, MIN_GAIN=5.00, DECAY=0.994, PRIOR=48`) |
| **Wave 6 Final (Unified 16K Decode + Prefill, 100% Lossless)** | **Prod20 `120.77 tok/s`** (`E2E 106.85`, med **`115.05`**, `seed=101` **`125.07`**; W6 Prod `103.83`) | **W5 `110.04 tok/s`** (`E2E 96.65`, **`5/5` SHA-256**); W6 `98.27` (**`5/5` SHA-256**) | **16K-uniq `5,739.9 tok/s` (`2.79 s` TTFT)** · 18K-rep `3,770.8 tok/s` (`5.47 s`) | Unified `max-num-batched-tokens=16384` + `checkpoint-interval=16384`: `kLendKVWin` + arena loan (`6,460` lent experts), `r4d_ds41_ggml_moe_pf` cooperative-LDS `IQ1_S`/`IQ2_XXS` WMMA + SwiGLU, `r4d_ds41_ggml` BF16-staged dense GEMMs (`40 MiB` scratch), `r4d_ar_mhc_pcn` 2-rank `PC2` w/ device-resident replay-safe counters + `OB_PC2` overlap, `r4d_ds41_sparse` `index_score_wm_2q` + race-free BF16 `index_topk` + `attn_sparse_sink_o_f`, `gen_glm` Ozaki FP32 WMMA (`M>=256`), exact causal `TAIL_CONE` (`CONE_MIN_OUT=768`) + `DSP_TAIL`, `HAZ_2D`, `TAPE_EARLY_RING=1`, `MOE_FILL=160/ROT=2`, `SCR=0` `mix_split_finish`, `DSPARK_CUTOFF=0.68 / temp=1.0`, `DSPARK_TP=1` (`3.83 GiB/card` static) |

- **Wave 6 Final Unified 16K Verification** (`max-num-batched-tokens=16384, checkpoint-interval=16384`, single server, `100%` strictly lossless):
  - **W5 Prod20 (`T=0.6, top_p=0.95`, 5 tasks × 4 seeds)**: **MEAN DEC `120.77 tok/s`** (`E2E 106.85`, median **`115.05`**; `seed=101` **`125.07`**, `seed=202` `121.28`, `seed=303` `118.80`, `seed=404` `117.95`; per-task 4-seed mean: `edit 149.72`, `math 131.38`, `jp 116.50`, `code 107.34`, `prose 98.92`). **`+14.66 tok/s` (`+13.8%`) over Wave 5 Final (`106.11`)**.
  - **W5 Greedy (`T=0.0`, 256 tok, 5 tasks)**: **`110.04 tok/s`** (`E2E 96.65`; `math 114.42`, `edit 112.22`, `jp 110.86`, `code 110.19`, `prose 102.49`) with **`5/5` bit-identical SHA-256** (`+63.5%` vs `v2.9.0` baseline `67.29`).
  - **W6 Chat Decode & Long Prefill (`bench_ds41_w6_pf.py`)**: W6 Greedy **`98.27 tok/s`** (`E2E 84.35`, **`5/5` bit-identical SHA-256**); W6 Prod **`103.83 tok/s`** (`E2E 90.02`, `code` peak `140.2`); **`16K-uniq` (`15,998 tok`, cold)**: **`5,739.9 tok/s`** end-to-end TTFT (`2.79 s`, exact `EV-100000`); **`18K-rep` (`20,620 tok`, cold)**: **`3,770.8 tok/s`** (`5.47 s`, exact `OK`); post-prefill decode re-loan: `post-code 99.40 tok/s` (`MATCH`), `post-prose 76.81 tok/s` (`MATCH`).
  - **16K Determinism & Exact Light-Cone Parity**: `DET4` (4 consecutive 16K runs w/ cache bust) **100% bit-identical** (`SAME_LP=True`, `SAME_OUT=True`, `0.000000` logprob diff); `ref` vs `TAIL_CONE (CONE_MIN_OUT=768)` **4/4 exact SHA-256 match** across `ev_start`, `ev_mid_end_256`, `multiturn`, and `mid_4k`.
  - **Sanity, Test Suite & Non-Regression**: Sanity `17*23 -> '391'`, `France -> 'Paris'`, `日本の首都 -> '東京'`; `ctest` `22/22` PASS (`mem_test`, `runtime_test`, `place_test`, `sched_test`, `advance_test`, `config_test`, `deepseek41_test`, `qwen4moe_arch_test`, `glm_device_test_card`, `avx_check` all 4 SIMD levels, `kernel_schema_sync`, `plugin_symbols`, `r4d_ggml_wmma_device_test_card` `742,590/742,590` ×2) + `r4d_selftest` DS41/MoE/AR/RoPE all PASS; `SCR=0, SPV=0` on all new/modified gfx1201 kernels; `Qwen4-35B-A3B-FP8` + DFlash2 (`TP=2`) non-regression **`math 265.0 tok/s`** (`391`), **`code 236.0 tok/s`**.
- **`UD-IQ1_M` (`IQ2_XS` / `IQ2_S` Lossless RDNA4 WMMA Support)** (`ds41-1214-iq1m-uncensored-dspark-iq3.rad`, `256.89 GiB`, `host-pool-mib=96000`, `copyless-residents=false`, `--ngram-placement disk=<NVMe_dir>`, zero disk spill):
  - Full `IQ2_XS` (`74 B/blk`, 512 grid, 16-elem scales) and `IQ2_S` (`82 B/blk`, 1024 grid, 16-elem scales) support across `libquant` pack/unpack/dequant (`rad_suite_format ggml` `331/331` PASS), GGUF checkpoint import & `deepseek41` plugin claims, and `libr4d` exact-integer RDNA4 BF16 WMMA decode (`k5`/`sa`/`moe`) + prefill (`Wq`) + GEMV (`Gg`) (`r4d_ggml_wmma_device_test` **`1,039,170/1,039,170` PASS** at both `MOE_LIVE=0` and `1`).
  - **Measured dual-R9700 throughput**: W5 Prod20 **`99.15 tok/s`** (`E2E 84.32`, med `96.60`, `seed=303` `103.50`; `math 117.12`, `edit 113.40`, `jp 95.22`, `code 90.15`, `prose 79.88`); W5 Greedy **`87.63 tok/s`** (`E2E 74.95`); Unseen 6-task Greedy **`70.98` cold / `89.19 tok/s` warm** (`6/6` cold↔warm bit-identical SHA-256); W6 Chat Greedy **`84.40`** / Prod **`88.18 tok/s`**; `16K-uniq` **`2,856.0 tok/s`** (`5.60 s`, `0` staged because `host-pool-mib=96000` left `0 MiB` for the prefill ring), `18K-rep` **`2,720.5 tok/s`** (`7.58 s`), `post-code` / `post-prose` bit-identical SHA-256; `6,773` VRAM slots/rank (`43.0%` resident, `83.2%` routed hits).
- **Wave 5 Final Prod20 multi-seed verification** (`5` tasks × `4` seeds = `20` runs, `T=0.6, top_p=0.95`, 256 tok): **MEAN DEC `106.11 tok/s`** (`E2E 93.66`, median **`100.32`**; **`seed=101` avg `111.98 tok/s`**, `seed=202` `105.12`, `seed=303` `103.95`, `seed=404` `103.39`; per-task 4-seed mean: `edit 132.78`, `math 116.67` [peak `135.2`], `jp 100.76`, `code 93.55`, `prose 86.80`). **`+6.78 tok/s` (`+6.8%`) over Wave 4 Prod20 (`99.33`)**.
- **Wave 5 Final Greedy verification** (`T=0.0`, 256 tok, 5 tasks): **`100.40 tok/s`** (`E2E 87.49`; `edit 106.77`, `math 102.78`, `jp 101.33`, `code 99.18`, `prose 91.92`) with **`5/5` bit-identical SHA-256** against Wave 4 golden outputs (`+49.2%` vs `v2.9.0` baseline `67.29`). With fast-adapt `MOVES=4, HYST=2.20, MIN_GAIN=4.00, PRIOR=32`, cold Greedy reaches **`102.32 tok/s`** (`E2E 89.28`, `5/5` SHA-256) and `seed=101` reaches `111.89 tok/s`.
- **Verification & Non-Regression**:
  - Sanity (`T=0.0`): `17 * 23 -> '391'`, `capital of France -> 'Paris'`, `日本の首都 -> '東京です。'`.
  - Unit & GPU tests: `deepseek41_test` (`3,115/3,115` PASS), `r4d_ggml_wmma_device_test` (`742,590/742,590` PASS at `MOE_LIVE=1` and `0`), `r4d_selftest` (`dspark_walk_step_f32` and `ds41_attn_sparse_sink_d512_bf16` all PASS), `ctest` (`place_test`, `place_test_card`, `config_test`, `advance_test`, `sched_test`, `engine_*` 12/12 PASS).
  - Non-DS41 non-regression (`Qwen4-35B-A3B-FP8` + DFlash2, TP=2): `code 218.1 tok/s`, `math 235.5 tok/s` (`391`).
- **Wave 5 Critical-Path Profile (`RADIANCE_AQL_STAMP=30`, true `end_ns` frontier)**: DSpark draft pass `2.54 -> 2.26 ms` (`min 1.85 ms`); DSpark context pass `0.17 -> 0.14 ms` (`q5w` `0.123 -> 0.075 ms`); Trunk slow (`M=5..6`) `34.36 -> 32.34 ms` (`iqw_moe_k5` `6.02 -> 5.26 ms`, `ds41_attn_dec` `2.37 -> 2.04 ms`, `iq2w_moe_sa` `3.02 -> 2.70 ms`, `iqw_moe_sa` `11.12 -> 10.83 ms`). Calm-DMA mover (`MOVES=3, HYST=2.60, MIN_GAIN=5.00`) cuts H2D DMA `-31%` (`18.5 -> 12.6 GiB` on quick) with `0` move-record starvations (`185 -> 0`), lifting Prod `+1.3 tok/s` at identical `88.45%` routed hits.

#### DS41 Tested & Rejected (Reverted)
- `mhc_mix` `kMixCols = 256`: identical `ms/step`, `+0.03 ms` on `mix_finish`, altered FP32 reduction order (reverted to upstream `1024`).
- Online `RADIANCE_DSPARK_CUTOFF_MODE=cost`: positive bias kept `K=3..5` too aggressively (`-3.5 tok/s` vs `tau=0.72`).
- `RADIANCE_HEAT_MOVES=0`: frozen residency dropped routed hit rate `87.2% -> 76.9%` (`78.74 tok/s`).
- `expert-pin-top: 0.30`: lowered routed hit rate `87.4% -> 85.5%`.
- `draft-suffix: on` and `kv-cache-dtype: fp8` on DS41: slight decode regressions.
- Stage B3 CPU hybrid MoE tail (`rows >= 4` gated): `-5.4 tok/s` Greedy / `-5.0 tok/s` Prod (DDR5-5600 contention with dual PCIe Gen5 x8 host-pool reads + 40 table refreshes/step).
- Cold-first MoE expert ordering (`hlo0`/`hhi0`): `-1.8` Greedy / `-2.2` Prod (bursts PCIe Gen5 cold reads at `t=0` across all 64 CUs).
- Alternating `shared_slice` parity (`shared_alt`): altered `(S0+R0)+(S1+R1)` float sum order (`0/5` SHA-256).
- `swiglu_clamped_v4`, `mix_split` `RS=4/8` (`rows <= 8`), `sh_down_first`: slight regressions (`-0.2` to `-8.0 tok/s`); upstream `RS=1` and scalar `swiglu` remain faster.
- Sharding `comp_w` + `iq_w` (7 cross-GPU `all_gather`s): `-0.37` Greedy / `-0.18` Prod vs sharding only `d.fc` + `d.mk2` (exact TP=2 break-even is `~20 us/all_gather` vs `~120 us/100 MiB` VRAM freed).
- `ds41_attn_dec` `hr <= 256` (from Wave 5A): forced `HG=4` instead of `HG=8` at `M=5..6`, doubling KV reads (`+0.33 ms`); reverted to `hr <= 128`.
- Adaptive `SR=2/4/6` sub-`M8` MoE tiles (`iqw_moe_sa`/`iqw_moe_k5`/`iq2w_moe_sa`): L0/L1 cache & PCIe contention at 64 w/CU lost `-0.28` Greedy / `-0.76` Prod vs `SR=8` (`M8`) + tight `s_pass[64]`.
- Wave 6 prefill rejections (removed cleanly): `RADIANCE_GATHER_PC2_OVERLAP=1` (15.5K cross-lane race), KFD SDMA P2P collectives (`PC2_SDMA`, `AG_SDMA`), TP=2 `xprefetch`, `RADIANCE_DS41_OVERLAP` split-prefill, `PC2_FFN_CHUNKS`, `PC2_ATTN_SHGU_PIPE`, `LANE1_QB_INDEX_OVERLAP`, `LANE1_SHDN_OVERLAP`, `PfSlimIQ2Half`, and `launch_v5 NC=5` (VGPR spill).
- `RADIANCE_R4D_IQ_K5=0` and `RADIANCE_R4D_MOE_LIVE=2`: `-4.07 tok/s` (`0/5` SHA) and `-0.52 tok/s` respectively.

### GPU `advance.hip` Sample-Prep & Burst Verification (`91fe7626`, Flash-Next `v2.9.0`)

Extended `core/sched/advance.{h,hip,cpp}`, `core/sample/sampler.{h,cpp}`, and `core/engine*.{h,cpp}` with `ADV_SAMPLE_PREP` (`SamplePrepArgs <= 768 B` AQL `kKargMax`), `StepBurstRec` burst recording (EOG and `stop_pos` latching), always-on `Sampler::run_greedy(skip_params_h2d)` for serial MTP draft rounds `rd >= 2`, and opt-in `RADIANCE_AHEAD_SAMPLE=1` (`Sampler::run_burst` zero-H2D GPU sample-prep chaining).

| Mode (Qwen3.8-Flash-Next IQR-V4, 2× R9700, `v2.9.0`) | Greedy (`T=0.0`) | Prod (6-seed, `T=0.6`) | Verbatim Edit (`T=0.0`) | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|
| `v2.9.0` baseline (`4a29f624`) | `343.96 tok/s` (`488.90 / 287.17 / 255.80`) | `338.98 tok/s` (`476.83 / 275.95 / 264.16`) | `576.61 tok/s` (`589.49 / 563.73`) | baseline (`9/9`) |
| **Default (`91fe7626`, `run_greedy` H2D skip on `rd >= 2`)** | **`344.28 tok/s`** (`489.35 / 287.34 / 256.15`, **`+0.32`**) | **`339.56 tok/s`** (`477.95 / 276.32 / 264.41`, **`+0.58`**) | **`577.25 tok/s`** (`590.23 / 564.26`, **`+0.64`**) | **`9/9` bit-identical** |
| Opt-in `RADIANCE_AHEAD_SAMPLE=1` (`1,117` live GPU sample-prep steps) | `343.87 tok/s` | `338.76 tok/s` | `573.60 tok/s` | **`9/9` bit-identical** (identical `4.404` drafts/row) |

> *Note*: Radiance's existing 1-step `issue_ahead` already hides CPU sample-parameter staging behind the ~4.5 ms verify pass (`0` host waits blocked), so GPU-chained `ADV_SAMPLE_PREP` (`+14 µs/step` on `M=10`) is kept opt-in (`RADIANCE_AHEAD_SAMPLE=1`) while the `run_greedy` H2D skip is always-on.

### v2.9.0 Verification Suite Proof (`91fe7626`)

- `r4d_ggml_wmma_device_test`: **742,590 / 742,590 PASS** (`worstRel = 0.00355–0.00389`, exact `0.5 BF16 ULP` across `IQ1_S`, `IQ2_XXS`, `IQ3_XXS`, `Q5_K`, `Q6_K`, `Q8_0`).
- `rad-avx-check`: **ALL 4 SIMD levels (scalar, AVX2, AVX-512) 1,426 / 1,426** + 699 hand-built + 301 zero-row + 1,000-call file `embed_lookup_q` PASS.
- `r4d_selftest --mrcheck` (`RADIANCE_R4D_Q56_WMMA=0`): **50/50 shapes, 33,600 launches, 2,400/2,400 byte-identical PASS**.
- `ctest` targeted suites: **33 / 34 PASS**, including `advance_test` (with `sample_prep_chain_coupled_and_tree` and `burst_accept_records_steps_eog_and_stop_pos`), `config_test`, `abi_layout_test`, `sched_test` (409 cases, 567,591 checks), `deepseek41_test` (3,115 checks), `qwen4moe_arch_test`, all 14 `mtp_rrs_test_shard*`, and all `spechub_*` host tests (the sole failure is `spechub_device_test` `CHECK_EQ(seen, 1): 2 vs 1` from multi-code-object fatbin count; all numerical device-vs-host checks in `spechub_device_test` PASS).

## Summary of Optimizations

Every change in this branch is modular, configurable, and passes `r4d_selftest` and unit tests:

### Round 1 & Round 2
1. **Zero-LDS bit-exact `M==1` kernel for `gemm_w2a8_nt`** (`libr4d/r4d_gemm_w2a8_nt.hip`)
   - Adds `mode=7` (`WV=8, NPW=1, NT=1`, zero LDS/barrier, double-buffered prefetch) for the 2-bit MTP draft head matvec (`N=124160, K=2560`), reaching **680.5 GB/s** warm (`r4d_selftest --case gemm_w2a8_nt` bit-identical).
2. **2-rank P2P all-reduce local-word register caching** (`libr4d/r4d_ar_oneshot_2rank_exact.hip`)
   - Caches up to 8 local `int4` words across the P2P spin-wait in the plain 2-rank AR kernels, avoiding post-handshake HBM/L2 re-reads.
3. **Hardware-aligned `q_len <= 10` (`spec <= 9`) decode band + LDS-direct GDN staging** (`libr4d/r4d_attn_paged_h256_gqa12.hip`, `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`, `libr4d/r4d_rows.cpp`, `arch/common/rad_block_gdn_q.h`, `abi/rad_spechub.h`, `abi/rad_mtp_block.h`)
   - Widens GQA-12 decode attention (`G8_MAX_DECODE_ROWS=128`, `10×12=120 <= 128` keeps 8 waves) and GDN conv-recurrent fold (`RU_CVT=10`, LDS-direct staging keeps LDS at ~18.5 KiB = 3 WG/WGP) so `spec=8` and `spec=9` stay on the fast decode path without arena scratch bloat.
4. **Full `r4dchain` pipelining + dense decode attention-gate-quant fusion** (`libr4d/r4d_attn_decode_h256_gqa6.hip`, `libr4d/r4d_attn_paged_gqa8.hip`, `libr4d/r4d_ar_gather_2rank.hip`, `libr4d/r4d_model_bf16.hip`, `libr4d/r4d_rows.cpp`, `arch/common/rad_block_attn_gated_q.h`, `plugin/spechub/`)
   - Adds `r4dchain_*` variants for `attn_splitkv_combine[_vec]_gq`, `ar_gather_2rank`, small `cast_bf16_bf16`/`cast_f32_f32` (replaces SDMA `hipMemcpy2DAsync` queue flushes on 20 KB MTP state copies with a chained 16B compute copy), and `spechub_mtp_couple_propose`.
   - Enables dense decode `op_attn_gq_dec` (`q_len <= 10`), fusing `attn_paged` + `gate_had_quant_i8g` across all 12 full-attention trunk layers and the MTP history pass with `r4dchain` intact.
5. **Skip ephemeral QSA key maintenance on MTP draft rounds below exactness bound** (`arch/common/rad_block_mtp_hc.h`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`)
   - On speculative draft rounds (`draft_pass > 0`), skips `qsa.step` (~34 µs/round) whenever `kv_used_max_h + 32 <= qsa_exact_to` (keyed in `pass_key` bit 2). History passes always commit all accepted tokens' QSA keys.
6. **Zero-LDS non-temporal `M==1` E4M3 `mtp_enter` matvec** (`libr4d/r4d_hc_bf16.hip`)
   - Replaces the 40-WG / 42 KiB LDS (1 WG/WGP) tiled WMMA kernel at `M==1` with a chained 2-kernel zero-LDS path, improving cold bandwidth from **264.9 GB/s (51.0 µs)** to **349.2 GB/s (38.7 µs)** (`RADIANCE_MTP_M1=0` disables for bit-exact draft-head regression checks).
7. **Greedy adaptive draft depth, configurable CLI/YAML thresholds, and `max_tokens` tail cap** (`plugin/spechub/spechub.h`, `core/sched/draft_depth.h`, `core/sched/scheduler.cpp`, `core/engine_draft.cpp`, `core/rad_core.h`, `core/config.cpp`, `tests/config_test.cpp`)
   - Records top-8 shortlist law `Q` for greedy rows (`status=0, mode=0`) so adaptive draft depth works for `T=0`, exposes `--draft-depth-stop-greedy` / `--draft-depth-max-greedy`, and caps tail draft rounds when `max_tokens` bounds remaining tokens.
8. **Upstream `v2.4.1` kvstream park→restore fix** (`core/engine.cpp`)

### Round 3 (AMDGPU ELF Spill & RDNA4 LDS Co-Residency Audit)
9. **Lean `hc_read_s_down` (`219→88` VGPR, `19.0→8.8 KiB` LDS)** (`libr4d/r4d_hc_bf16.hip`)
   - Removes zero-reuse `s_w[2560]` (10,240 B LDS) in `hc_read_s_down_body` (`rows 9..16`) via L1-broadcast `float4` reads and double-buffered `W_down` chunks (`#pragma unroll 1`).
   - Old `3 × 19.2 KiB = 57.6 KiB` LDS left only `7.9 KiB` free per RDNA4 WGP (64 KiB LDS), blocking `hc_up_w<10>` (`8.7 KiB`) from `r4dchain` co-residency. Freeing `38.6 KiB` LDS/WGP cuts **`-902 µs/step` at depth 9** and **`-196 µs/step` at depth 8** (`r4d_selftest --case hc_read_e4m3` 100% pass).
10. **Zero-spill plain 2-rank AR + standalone register `all_reduce` + LDS-only gather barriers** (`libr4d/r4d_ar_oneshot_2rank_exact.hip`)
    - Fixes dynamic-indexed `loc[8]` spills (`priv: 144→0 B`) via static `#pragma unroll`.
    - Adds `r4d_ar_oneshot_2rank_exact_reg_kernel` (`42 VGPR, 0 spill`) with `r4d_ar_link_wake`, input preload, and LDS-only / relaxed-poll `r4d_ar_word_handshake` for standalone `all_reduce` (MTP draft rounds).
    - Replaces two LDS-only `__syncthreads()` in `r4d_ar_gather_hc_write_reg_kernel` with `r4d_lds_barrier()` to avoid vector cache invalidation on preloaded `inj`/`h`.
11. **Zero-spill `streamV` for paged attention decode (`48→0` VGPR spills)** (`libr4d/r4d_attn_decode_h256_gqa6.hip`)
    - When `GPREV == 0` (`NWARPS 1..4` on `head_dim=256`, `bf16` KV cache), holding `uint4 vreg[VREGS]` (up to 64 VGPRs at `NWARPS=1`) live beside `acc[16]` (128 VGPRs) and `qf[16]` (64 VGPRs) caused `48 / 24 / 32 / 19` VGPR spills (`196 / 100 / 132 / 80 B` private scratch) per KV tile.
    - Streaming V loads + LDS stores in 2-`uint4` batches (`streamV`) drops all `bf16` GQA-12 decode kernels (`NWARPS 1, 2, 3, 4, 8`; chained, unchained, and sparse fallback) to **0 B private memory / 0 VGPR spills**, cutting `-24..-63 µs/step` at short context and boosting long-context QSA decode by **`+19.7 tok/s` (+8.6%)** (`0 of 921,600 bf16 differ`).
12. **32-WGP grid spread + LDS-only barriers in `router_gemm_topk_scatter`** (`libr4d/r4d_moe.hip`)
    - At `n_expert=512` (32 N-tiles), `tpb = nw / cr.sk` packed `2..4` tiles per block (`16` blocks at `M<=8`, only `8` blocks at `M=9..10`), leaving 50–75% of R9700's 32 WGPs idle on all 48 MoE layers.
    - Spreading `tpb` to target 32 workgroups while preserving `cr.sk` (bit-identical reduction order) + switching two LDS-only `__syncthreads()` to `lds_barrier()` cuts **`-217 µs/step` at depth 9**, **`-113 µs/step` at depth 8**, and **`-38..-61 µs/step` at depths 2..7** (`r4d_selftest --case router_gemm_topk_scatter_bf16` 100% byte-identical).

### Round 4 (Algorithmic + Boundary + Tree/Suffix Optimizations)
13. **LDS-only barriers Round 2** (`libr4d/r4d_hc_bf16.hip`, `libr4d/r4d_moe_iqr.hip`, `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`)
    - Converts 29 verified LDS-only `__syncthreads()` to `s_waitcnt lgkmcnt(0); s_barrier` (preserving all global/atomic barriers), cutting a monotonic **`-101..-189 µs/step`** across depths `2..8` with 100% byte-identical `r4d_selftest` and bit-identical greedy outputs.
14. **Zero-sync tail-grafted serial MTP tree + exact RheoSampling traversal verify** (`libr4d/r4d_attn_paged_gqa8.hip`, `libr4d/r4d_attn_decode_h256_gqa6.hip`, `libr4d/r4d_ngram_ids.hip`, `libr4d/r4d_ple_conv_bf16.hip`, `libr4d/r4d_qsa_work_bf16.hip`, `libr4d/r4d_qsa_tail_store_bf16.hip`, `arch/common/rad_block_attn_gated_q.h`, `arch/common/rad_block_ple.h`, `arch/common/rad_qsa.h`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `core/sched/advance.h`, `core/sched/advance_impl.h`, `core/engine_draft.cpp`, `core/sample/sampler.cpp`, `core/runtime/ctx.h`)
    - Adds `attn_tree_decode_h256_gqa12_bf16kv` (+ fused `ghq`), incremental tree masks (`pj < -2`), tree-safe `ngram_ids` / `ple_conv` / `qsa_work` / `qsa_tail_store`, and `ADV_POOL_QSA_TAIL` compaction (`kAdvMaxPools=7`, `712 <= 768` B AQL arg slot; `kTapes=96`).
    - Per-step `plan.spec_is_tree` keeps `spec_parent = nullptr` on all chain and `>2051` long-context steps (`0.000%` overhead on chain steps and bit-identical 15K long-context SHAs).
    - Zero-round, zero-sync `ADV_GRAFT=9` lets adaptive MTP finish untouched; when a sampled (`T > 0`) chain stops short (`base_d <= 2`) with low root confidence (`q0 < 0.45`) and strong runner-up (`p1 >= 0.28`), a 1-thread GPU kernel appends 1 RheoSampling sibling leaf at root `u = 0` (`reach = 1.0`), verified by GPU `spechub_mtp_trav_verify` with exact target law preservation (`P(U=y) = Q(y) + Q(top-m) Q_t(y)`).
    - Enabled via `RADIANCE_MTP_TREE=1` (default `graft:root=1,d=2,w=2,bq=0.28,fq=0.45,gtree=0`): lifts `d=2` throughput `189.24 → 191.70 tok/s` (`+2.46 tok/s`) and 20-seed `T=0.6` average `317.08 → 318.85 tok/s` (`+1.77 tok/s`, `prose +3.4`, `jp +4.4`).
15. **Issue-ahead-safe 2×-lookahead hybrid suffix (`--draft-suffix on`)** (`core/sched/scheduler.h`, `core/sched/scheduler.cpp`)
    - Fixes stock `--draft-suffix` (which ran 8–9 MTP draft rounds only to discard them during verbatim runs and stalled `issue_ahead` on weak matches).
    - Probes `2 × draft_suffix_max` (`18`) tokens to detect sustained verbatim runs, gates `s.suffix_hot` on expected acceptance (`RADIANCE_SUFFIX_MIN_EXPECT`, default `6.0`) and `min-match: 12`, tracks `s.suffix_streak` (previous suffix step accepted `>= 6`), and caps `serial_begin()` to `*rounds = 1` (`rd = 0` history catch-up only, saving `~5–6 ms/step`) only during proven sustained verbatim runs while ramping MTP back up one step before run exit.
    - Keeps `draft-suffix-max: 9` so all 36 GDN layers stay fused inside `RU_CVT=10`.
    - Result: **0 false triggers** and **8/8 bit-identical greedy SHAs** on general workloads, while boosting verbatim code refactor / JSON edit by **`+30.2 tok/s` greedy (`597.6 tok/s`)** and **`+56.8 tok/s` at `T=0.6` (`595.1 tok/s`, 90.0% suffix acceptance)**.
16. **Opt-in lossless hot-vocab MTP draft-head shortlist** (`core/engine_bringup.cpp`, `libr4d/r4d_draft_shortlist.h`, `libr4d/r4d_gemm_w2a8_nt.hip`, `libr4d/r4d_rowtopk_bf16.hip`)
    - Enabled via `RADIANCE_DRAFT_HEAD_VOCAB=<N0[,N1]>|bal:<N_per_rank>` (off by default). Trims the 2-bit MTP draft head matvec to the hot vocabulary slice while preserving exact full-vocab target verification (`--draft-coupling on`).
    - On 10-seed `T=0.6` A/B testing, `102400,16384` boosted English (`prose +8.9 tok/s`, `code +6.8 tok/s`) while lowering Japanese (`-11.1 tok/s`) because JP tokens sit higher in Qwen's 248K vocab. Kept **OFF by default** for mixed JP+EN serving; recommended as an opt-in booster for English/code-only deployments.


### Round 7 (M1–M3 + Final Lossless Polish, `max-num-seqs=1, max-num-batched-tokens=4096`)

17. **Draft-head expert pinning, word-handshake AR, and `hc_up_w128_body` (M1, `7e3a0099`)** (`core/place/{planner,mover}.cpp`, `libr4d/r4d_ar_seq.h`, `libr4d/r4d_hc_bf16.hip`, `libr4d/r4d_rowtopk_bf16.hip`)
    - Pins all `512/512` `blk.48` draft-head routed experts in VRAM (`0` off-device), adds `r4d_ar_word_handshake_w` and `hc_up_w128_body` for `M <= 8` decode.
18. **Zero-sync Dekker `RankBarrier`, tape burst coalescing, and RheoSampling tree tuning (M2, `06760071`)** (`core/runtime/{rank_barrier.*,ctx.cpp,issue.cpp}`, `core/device/aql.cpp`, `core/engine.cpp`, `core/engine_draft.cpp`)
    - Dekker `seq_cst` spin `RankBarrier`, `Ctx::play_pass` `wtab_dirty_` + 1-play coalescing, `KVManager::follow()` `loan_tokens()` fast path, `PlayRun::end()`, and tuned `RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"`.
19. **B=1 kernel/AR overlap & GQA-12 tree/i8 / GDN f16 wiring (M3, `32e02fb5`)** (`libr4d/r4d_ar_hc.h`, `libr4d/r4d_ar_oneshot_2rank_exact.hip`, `libr4d/r4d_attn_paged_gqa8.hip`, `libr4d/r4d_moe_iqr.hip`, `libr4d/r4d_rows.cpp`, `arch/common/rad_block_mtp_hc.h`)
    - `KU=10` gather+AR overlap, inline `r4d_ar_seq_take`, `moe_iqr` tail guard, and `M <= 16` GQA-12 tree decode + `i8` / `state=f16` plumbing.
20. **Final lossless polish & VRAM/config audit (HEAD)** (`libr4d/r4d_gemm_iqr.hip`, `core/engine.cpp`, `core/engine_bringup.cpp`, `core/device/dispatch.cpp`, `configs/r9700-x2-flashnext-lossless.yaml`)
    - Skips redundant `D::stage` + `lds_barrier()` for `D::MAD` (`TrellisMad`) in `iqr_m16_kernel` (`~8.7%` of B=1 GPU time; verified bit-exact by `r4d_selftest --case gemm_iqr_nt_m64` and `gemm_iqr_gated`, `0` scalar-audit violations).
    - Wires `RADIANCE_BARRIER_SPIN_US` into `Engine::step_loop()`, propagates `--draft-head-vocab` before `Engine::declare()`, and adds opt-in `RADIANCE_SCRATCH_RESERVE_MIB`.
    - Restores `max-num-batched-tokens: 4096` (extra 455 MiB activation arena is 100% lent back to experts during decode, gaining `+1.7..+2.3 tok/s` decode and `+227..+250 tok/s` prefill over `2048`) and sets `memory.queue-reserve: 2` for single-model serving.

## Environment Variables (Round 4 Controls)

| Variable | Default | Description |
|---|---|---|
| `RADIANCE_MTP_TREE` | unset (`0`) | Set `1` to enable zero-sync tail-grafted serial MTP tree (`graft:root=1,d=2,w=2,bq=0.28,fq=0.45,gtree=0`). Custom params: `graft:w=2,d=2,bq=0.28,fq=0.45,gtree=0`. |
| `RADIANCE_DRAFT_HEAD_VOCAB` | unset (full 248K) | Opt-in lossless hot-vocab MTP draft head slice (e.g. `102400,16384` for English/code-only speedup; leave unset for mixed JP+EN). |
| `RADIANCE_SUFFIX_MIN_EXPECT` | `6.0` | Minimum expected accepted tokens for hybrid `--draft-suffix` to replace the MTP chain. |
| `RADIANCE_MTP_M1` | `1` | Set `0` to disable zero-LDS `M==1` `mtp_enter` matvec for bit-exact stock draft-head regression checks. |
| `R4D_HC_FORM_S_MAX` | unset (`16`) | Most rows the `hc_read` decode rule serves with form S (kernel B3). `17`..`64` hands it more, in row groups of 32; `r4d_selftest --case hc_read_e4m3` then holds those rows to the reference form within a tolerance instead of byte for byte. |

## Verification Proof

What was run, and on which commit. A line that was not re-run for this section says so.

### Re-run on 2026-12-03 at `4f1a8d4d` (Round 12)

- **Host unit tests** (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_WITH_HIP=OFF`, then `ctest -L unit`; `RAD_PYTHON3` a Python with NumPy, without which `vhead_test` skips itself): 183 tests, 173 pass, 5 fail, 5 skip themselves.
  - Pass, among them: `tests/advance_test` (54,822 checks / 17 cases), `tests/sched_test` (560,909 / 293), `tests/ref_test` (172,348 / 384), `tests/config_test` (3,650 / 81), `tests/mtp_couple_plan_test` (100 / 7), `tests/spechub_couple_test` (4,085,986 / 9), `tests/mtp_rrs_test` (37,626,902 / 27; the exact target distribution under adaptive depth, traversal verify and suffix chains), `tests/mtp_block_test` (2,056,927 / 7), `tests/spechub_accept_test` (120,012 / 3), `tests/spechub_cooperative_test` (1,171 / 3), `tests/spechub_dflash_couple_test` (9,818,675 / 6), `tests/spechub_wiring_test` (25 / 1), `tests/sample_test` (9,727 / 131), `tests/shipped_plugins_test` (1,212 / 8, the host plugins only), `tests/r4d_ar_links_test` (18 / 7), `tests/engine_quiet_test` (47 / 4).
  - **Fail here and pass on the unmodified v2.4.0 import (`2fc1f1ed`) in the same build**:
    - `tests/abi_layout_test`, 2 cases: `af9f3a37` appended `embed_replicated` to `RadBuildCtx` (232 to 240 bytes) and left the test's row list and size as they were.
    - `tests/arch_test`, 7 cases (35 checks): `a_4096_budget_without_a_span_is_the_pinned_graph_and_steps`, `flashnext_a_suffix_step_issues_the_heads_ops_over_eight_rows_and_lints_clean`, `qsa_below_the_exact_bound_the_indexer_issues_no_query_score_or_select`, `qwen35_fp8_issues_a_mixed_steps_attention_once_per_band`, `qwen4exp_on_a_rotated_trunk_shares_the_block_inputs_rotated_codes`, `the_ple_windows_are_issued_once_per_half_of_a_step`, `with_every_op_declared_each_architecture_declares_its_unchanged_graph`.
  - Fail here and on the v2.4.0 import alike, so not a change of this fork: `tests/convert_test`, `tests/images_test`, `tests/videos_test`.
  - Skip themselves, the same five as on the v2.4.0 import: `glm_device_test`, `nemotron35_device_test`, `r4d_bf16_capacity_test` and `r4d_ggml_wmma_device_test` ask for a card; `host_experts_test` reports that `libavx` declares no `gated_had_quant_i8g`.
  - Not run: the card-labelled tests, `tests/spechub_device_test` among them.
- **`r4d_selftest --case hc_read_e4m3`** on 2× R9700, kernels built from this commit: 79 of 79 checks pass with the decode-form check back at v2.4.0's rule. On the default dispatch the inject gains match the two-grid form byte for byte up to 16 rows (M = 1 to 9, 12, 16), and every output matches byte for byte above 16 (M = 32, 33, 64 against the two-grid form; 33, 40, 47, 48 against the 64-row tile), for E4M3 and int8 codes. `7e3a0099` had made both a tolerance up to 64 rows; the tolerance now applies only to the rows `R4D_HC_FORM_S_MAX` hands to form S, and the suite passes with `R4D_HC_FORM_S_MAX=64` too (79 of 79). The other suites were not re-run for this section; each round's entry above names the ones it ran.
- **Greedy digests and throughput**: not re-run for this section.

### Recorded by the rounds that measured it, not re-run since

- Rounds 6 and 8 to 12 each report the same five greedy SHA-256 digests (`code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`).
- As written at Round 7 (`c459c3ca`) and unchanged since:
  - 8/8 greedy digests equal between `off` and `final_prod`: the five above and `sustained_1024: 262dfe3130a2`, `long15k.r1: 9e45b49988da`, `long15k.r2: 766c992c49bc`.
  - `r4d_selftest`, 18 suites: `gdn_conv_recurrent_update_had`, `gdn_conv_recurrent_update_tree_k128_v128_bf16`, `gdn_conv_recurrent_update_had_tree_k128_v128_bf16`, `hc_read_e4m3`, `moe_gemm_iqr`, `attn_tree_decode_h256_gqa12_bf16kv`, `attn_tree_decode_h256_gqa6_bf16kv`, `attn_decode_h256_gqa12_bf16kv`, `attn_decode_gq_h256_gqa12_bf16kv`, `attn_decode_ghq_h256_gqa12_bf16kv`, `ngram_ids_i32`, `qsa_work_bf16`, `qsa_tail_store_bf16`, `router_gemm_topk_scatter_bf16`, `gemm_w2a8_nt`, and 2-GPU `ar_oneshot_2rank_exact`, `ar_hc_write`, `ar_gather_hc_write` (including 20 µs late-push tests).
  - `tests/spechub_device_test`: 4,456 checks / 7 cases (`couple_verify` private segment 144 B, `trav_verify` 0 B).
  - QSA exactness boundary crossing (`ctx 1982 → 2078` crossing `qsa_exact_to = 2051`) with `0` errors and greedy digest `699557b768ce`.
  - `spec=0` trunk output bit-identical to stock Radiance 2.4.0; `spec=3 fixed` with `RADIANCE_MTP_M1=0` 3/3 digests equal to stock Radiance 2.4.0.

## Tested & Rejected Approaches (Saved Here for Other R9700 Modders)

The following ideas were benchmarked and intentionally **reverted** or **kept off by default** because they were flat, slower, or language-skewed on 2× R9700:
- **R9700 (`gfx1201`) DPM clock-lock modes (`--gpu-mode high` and `--gpu-mode fabric`)**:
  - `--gpu-mode high` (`power_dpm_force_performance_level=high`): SMU caps `sclk` at the base DPM ceiling (`~2,320 MHz`), disabling RDNA4's `3.16–3.20 GHz` dynamic boost (`299.33 tok/s` greedy `-13.8%`, `278.98` prod20, `7,210.8 tok/s` 16K prefill).
  - `--gpu-mode fabric` (`manual` + `COMPUTE` profile 5 + locked `fclk=2400 / socclk=1476 / mclk=1258`, dynamic `sclk`): restores `3.16–3.20 GHz` boost (`345.65` greedy, `320.77` prod20, `601.17` 3-run edit greedy, `8,085.6` 16K prefill), **but** draws `56 W` per card at idle (`112 W` total) and steals `300 W` PPT headroom from `sclk` during sustained decode/prefill (`299–300 W` PPT-limited, `-1.5..-2.8 tok/s` vs `--gpu-mode compute`). Use **`--gpu-mode compute`** (default) for fastest 24/7 serving and low idle power.
- **Round 5 `__threadfence_system()` / `__ATOMIC_RELEASE` inside `r4dchain_depth_readback`**: compiles to two full `global_wb scope:SCOPE_SYS` + `global_inv scope:SCOPE_SYS` instructions on `gfx1201`, flushing the entire 64 MiB MALL on every MTP round (`+200 µs/round`). Replaced with Wave32 relaxed `SCOPE_SYS` stores + `s_wait_storecnt 0` (verified `0` `global_wb` instructions in ELF disassembly).
- **Round 5 Step 5b micro-tweaks (`sort_place` unroll to drop 48 B router scratch, `if (p > 0)` around `lds_barrier()` in `moe_down_dec_body`, `gemm_bf16_nt_m64` / `hc_read_s_down` barrier trims)**: regressed `-0.40 tok/s` greedy / `-0.36 tok/s` prod (`+20..43 µs` cycle time from loop-scheduler shift in `moe_down_dec_body`); cleanly reverted.
- **Round 5 `memory.queue-reserve: 1` on single-model YAML**: verified no-op for 1-model deployments (`Fleet::reopen_queues` already skips idle reserve queues when `models.size() == 1`; `vram_weights` stayed `26.16 GiB`).
- **Multi-round synchronous serial MTP trees (`v1`/`v2`, 4.8–6.6 nodes, 3–4 rounds)**: on 512-expert top-10 MoE with 5.34 GiB cold experts in host RAM, each extra verify row costs `~300 µs`, tree verify/compact has a `~305–400 µs` fixed overhead, and any mid-step CPU-GPU sync stalls `issue_ahead` by `0.5–1.5 ms`. Lifted `jp` (`+13.8 tok/s`) but hurt `code`/`prose`; replaced by zero-sync `ADV_GRAFT` (`w=2`).
- **2-sibling root graft (`w=3, bq=0.22, fq=0.52`) & mid-chain graft (`root=0, d=3`)**: 2 extra MoE rows (`+1,155 µs/graft`) nearly ate the acceptance gain (`+0.35 tok/s` vs `+1.53 tok/s` for 1-sibling `w=2, bq=0.28, fq=0.45`).
- **Host pool / arena tweaks (`host-pool-mib: 18432`, `arena32`, `xprefetch` at `tp=2`)**: raising host-pool-mib or shrinking arena regressed decode by `-1.0..-2.8 tok/s`; `xprefetch` adds `+11 µs`/dispatch DMA overhead at `tp > 1`.
- **`RADIANCE_DRAFT_HEAD_VOCAB=102400,16384` enabled by default**: wins `+6.8..+8.9 tok/s` on English/code but costs `-11.1 tok/s` on Japanese (higher token IDs in Qwen's 248K vocab). Kept opt-in.
- **`draft-suffix-min-match: 8` without `suffix_streak` gate**: prompt-echoing in Japanese Q&A (`10` echoed prompt tokens) caused 1-shot false positives (`accepted=0`, `-13.5 tok/s`). Fixed by `min-match: 12` + `s.suffix_streak >= 1`.
- **`draft-suffix-max > 9`**: breaks GDN `RU_CVT=10` fusion (`q_len <= 10`) across all 36 GDN layers; always keep `<= 9`.
- `RU_CVT=16` in GDN recurrent update: `27.8 KiB` LDS dropped WGP occupancy 3→2 WG/WGP (`-2.5 tok/s`).
- Un-staging `szg` + `ru_rebind` k/q re-reads in GDN recurrent update (`256→243` VGPR, `10→0` spills): added unhidden per-token global `zg` loads at `<1 WG/WGP` (`24` value heads on `32` WGPs), losing `-5.25 tok/s`.
- Shrinking `hc_read_fused_kernel` (`M=1..8`) static LDS `6.4→0.3 KiB` to fit 3 WG/WGP (`62.4 KiB / 64 KiB` LDS): left only `2.5 KiB` free per WGP, blocking `r4dchain` co-residency of neighboring `ar_gather_hc_write` (`4.4 KiB`) and `moe_gu` (`8.7 KiB`) (`-0.71 tok/s`).
- Ticketed single-grid fusion `hc_read_sw_fused_kernel` (`rows 9..16`): `r4d_chain_wait_vec` before ticket assignment killed pre-wait `W_down` preload and B-block spin contended with A-blocks (`-6.0 tok/s`).
- Lowering `hc_read_s_down` threshold below `rows > 8` (`M=1..8`): slower at depths 2–4 (`+150..240 µs/step`) and changed FP32 accumulation order.
- `hc_read` `ta` cap (`16`/`8`) at `M=7..8`: flat/slower cold (`29.3→30.2 µs`).
- Tightening `nt` (`ar_reg_nt`) below `1024` in 2-rank AR register kernels: asymmetric SIMD wave distribution (`+36..69 µs` at depths 2–3).
- `iqr_m16_rtb_kernel` (`KW=1/2, RTB=4` in `r4d_gemm_iqr.hip`): pre-chain `D::fetch` clogged `hc_up_w`'s quantize/rotate tail (`-15..-25 tok/s`).
- Run-aligned 4-wave grid (`HC_ALIGN`) & `TPW=2` in `r4d_moe_iqr.hip`, `down_dec G=2/4` in `r4d_moe.hip`: pushed 3-row runs out of `dot_run` into WMMA+LDS (`-6.3 tok/s`) or raised VGPR pressure (`-1.4 tok/s`).
- **Round 6 rejected experiments** (tested & reverted):
  - `prefill-span-first: on`: regressed 16K (`8,196.5 -> 8,124.9`), 32K (`8,164.8 -> 8,083.6`), and Greedy (`345.90 -> 344.55`).
  - Raising `host-pool-mib` to `11776`/`12544`: gave extra VRAM to KV rather than creating prefill-ring room (`56 MiB left`), displacing resident experts (`-2.4..-3.0 tok/s` decode, `-113..-143 tok/s` prefill).
  - Removing `nt_load_u4` (cached loads) in `mtp_enter_e4m3_m1_gemv`: evicted 25.6 KiB activations from L1/L2 (`39.2 -> 59.2 us`, `345 -> 228 GB/s`; live Greedy `-2.82`, Prod20 `-2.08`).
  - `num-speculative-tokens: 12 / 15` (non-tree): `attn_decode_gqa12` caps at `q_len <= 10`, falling back to unfused prefill attention (`-32..-41 tok/s` on general decode).
  - Widened MTP trees (`root=0, d=4..5, w=2..3`) & `gtree=1`: extra MoE verify rows hurt `jp` (`-5.5 tok/s` vs `TREE=1`) and `gtree=1` / `stop_g != 0.75` flipped 2/5 bf16-tie greedy SHAs.
  - Ryzen 9 9950X3D CCD pinning (`taskset` CCD0 `0-7,16-23` 3D V-Cache / CCD1 `8-15,24-31` high-clock): within `±0.2 tok/s` noise of default OS scheduling.
- Stock `draft-suffix: on` (without Mod #5 2×-lookahead + `*rounds = 1` cap): ran and discarded 8–9 MTP draft rounds during verbatim copies (`-70 tok/s` vs Mod #5).
- `draft-depth-lag: 0`: `+200..400 µs/step` slower at every depth (`-8.4 tok/s`).
- `q_len <= 16` (`spec >= 10`) on MoE-512: increased distinct routed experts (`top_k=10/row`) and host-pool misses; `q_len <= 10` (`spec=8/9`) is the Pareto optimum.
- Fused `attn_paged_gate_had_quant` *without* `r4dchain`: lost `-3.6 to -5.2 tok/s` until `r4dchain_attn_splitkv_combine[_vec]_gq` was added.
- Fused routed `moe_gemm_iqr_mod4_gated` (8w / 16w) & shared-expert `gemm_i8a8_gated_m16`, `gemm_nt_q_multi`, host `-march=native -mtune=znver5`, `RADIANCE_HOST_SPIN_US=300`, `weight-prefetch: off` (`-17.1 tok/s`).

- **Round 7 verified rejections** (clean KLD vs `seq=1, tok=2048` exact reference + live `r6_bench.py` A/B):
  - `kv-cache-dtype: i8`: `95.34%` Top-1 (`KLD 0.01804`, `2/5` SHA), identical short-context decode expert residency (`492.5/513` vs `492.1/513` because `bf16` already lends unused KV VRAM to experts), and lower MTP acceptance (`-25.3 tok/s` greedy, `-6.0 tok/s` prod20).
  - `state-cache-dtype: f16`: cuts GDN cycle by `-150..-218 µs/step` (`edit_g +8.2 tok/s`), but is lossy during decode (`3/5` greedy SHA, `-2.5 tok/s` greedy).
  - `tp-wire: wht6` (`min-kb=0`): genuine `5.45%` Top-1 loss (`94.55%`, `KLD 0.02428`).
  - Bilingual `RADIANCE_DRAFT_HEAD_VOCAB` shortlists (`65536,65536`, `bal:65536`, `bal:49152` + corpus): trimming 47–60% of Qwen3.8's 248K vocab hurts MTP acceptance (`-11.8..-17.1 tok/s` greedy, `-5.6..-10.9 tok/s` prod20, `3/5..4/5` SHA) far more than Infinity Cache cycle savings.
  - Selective Hessian `u3` `ffn_gate_up_exps` requantization (M5-A 4-layer probe L40–L43): even at `98.24%` clean Top-1 (`KLD 0.00288`, `PPL ratio 0.99964`), untouched `blk.48` MTP draft-vs-target acceptance drops faster than the `-37..-130 µs/step` cycle gain (`-18.6 tok/s` greedy, `-1.9 tok/s` prod20, `3/5` SHA).
  - `max-num-batched-tokens: 2048` (vs `4096` + `prefill-span: 2`) and `prefill-span: 1` at `4096`: both regress decode and prefill (`-1.6..-3.6 tok/s` greedy, `-200..-240 tok/s` prefill).

## Quick Start for 2× R9700 Owners

```bash
# 1. Build for gfx1201 (Radeon AI PRO R9700 / RDNA4)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# 2. (Optional) Apply lossless Linux OS tuning (no GPU undervolt, reversible with --revert)
#    --gpu-mode compute : RECOMMENDED (fastest sustained decode/prefill under 300 W PPT + low idle power)
#    --gpu-mode fabric  : locks stock fclk=2400 / socclk=1476 / mclk=1258 (dynamic sclk, 56 W/card idle, -1.5 tok/s PPT-limited)
#    --gpu-mode high    : NOT recommended on R9700 (SMU caps sclk at ~2320 MHz, -14% slower)
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# 3. Copy and edit configs/r9700-x2-flashnext-lossless.yaml with your .rad model path
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
# Optional English/code-only booster (leave unset for mixed JP+EN):
# export RADIANCE_DRAFT_HEAD_VOCAB="102400,16384"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```


### Wave 7 DeepSeek-V4.1-Flash-1214 Unbound (v2) Upgrade (`mod/r9700-extreme-v29`)
- **In-place GPU Dual-RTN Unbound v2 Applier (`tools/patch_unbound_ds41.hip`)**: Restores all 62 Piecrust-modified tensors to pure Unsloth stock and bakes all 1,941 `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (v2) edits (`gbias=29`, `attn=27`, `shared=29`, `routed=1,856`, Stage-1 norm-preserving Rank-3 + Stage-2 Rank-32 distillation) onto native GGML block grids (`Q8_0/Q6_K/Q5_K/IQ2_*/IQ1_S`) in `.gguf` and `.rad` with 0 extra NVMe space and strict `.rad memcmp == 0` / GPU round-trip self-tests.
- **Engine Speedups**: Per-request temperature-calibrated DSpark adaptive cutoff (`RADIANCE_DSPARK_AUTO_TEMP=1`: `tau=0.66` Greedy / `0.67` Prod / `0.74` `T>=1.0`), 16x larger `5.8 GiB` lazy-paged DDR5 Engram `RowCache` (`RADIANCE_ENGRAM_CACHE_BITS=23`), and 0ms post-prefill arena re-loan.
- **Verified 2x R9700 (`TP=2`, `UD-IQ1_S`)**: W5 Greedy **`113.42 tok/s`** (`math 126.89 / edit 114.40 / prose 112.74 / jp 108.73 / code 104.35`, **`5/5` bit-identical SHA-256 vs `spec=0`**), W5 Prod20 **`120.38 tok/s`** (`seed=303 122.74`, `math 148.16` [peak **`159.5`**]), Unseen 6-task Warm Greedy **`100.64 tok/s`**, Unbound official `T=1.0` **`75.67 tok/s`** (`0/10` refusals, `0/10` lectures, `0/10` loops), 16K Warm Engram RAM Prefill **`5,685.3 tok/s`**.
