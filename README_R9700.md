# Radiance 2.4.0 — Strictly-Lossless 2x Radeon AI PRO R9700 (`gfx1201`) Optimizations

Branch: `mod/r9700-extreme` (based on `v2.4.0` + `v2.4.1` kvstream park→restore fix)

This branch optimizes single-stream speculative decode throughput of **Qwen3.8-Flash-Next IQR-V4 (113.32 GiB)** on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB × 2, TP=2)** with **zero quality degradation** (`tp-wire: exact`, `kv-cache-dtype: bf16`, `state-cache-dtype: f32`, `--draft-coupling on`).

## Verified Results (2× Radeon AI PRO R9700 + Ryzen 9 9950X3D + 128 GiB DDR5-5600)

All measurements use the exact same model (`qwen3.8-next-flash-uncensored-iqr-v4.rad`), `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `ngram-placement=ram`, `host-pool-mib=11264`, 5-round medians across `code` / `prose` / `jp` (256 tokens each) plus sustained 1024-token and 4K/14K prefill tests:

| Metric | Stock Radiance 2.4.0 (`spec=3`) | `mod/r9700-extreme` (`spec=9, max=8/9`) | Gain |
|---|---:|---:|---:|
| **Greedy (`T=0.0`) avg** | `286.37 tok/s` | **`339.76 tok/s`** (`480.1 / 288.9 / 250.3`) | **`+53.39 tok/s` (+18.6%)** |
| **Prod (`T=0.6, top_p=0.95, top_k=20`) avg** | `~293.0 tok/s` | **`329.07 tok/s`** (`479.0 / 277.0 / 231.1`) | **`+36.1 tok/s` (+12.3%)** |
| **Bench (`T=0.7, top_p=0.95`) avg** | `292.85 tok/s` | **`330.26 tok/s`** (`477.7 / 282.0 / 231.1`) | **`+37.41 tok/s` (+12.8%)** |
| **Sustained 1024-tok (`T=0.0` / `T=0.6`)** | — | **`375.52` / `357.54 tok/s`** | 2.75 s / 2.89 s wall |
| **14K Prefill + Sparse QSA decode** | `~8,100 tok/s` | **`8,170 tok/s` prefill / `229.3 tok/s` decode** | Seamless QSA handoff |
| **Added quality loss vs stock IQR-V4** | baseline | **0.00%** (see Verification below) | Strictly lossless |

> Note: Measured with `power-profiles-daemon` balanced CPU EPP (no GPU undervolting, stock R9700 `COMPUTE` DPM profile). Setting CPU governor/EPP to `performance` adds another ~0.5–1 tok/s.

## Summary of Optimizations

Every change in this branch is modular, configurable, and passes `r4d_selftest` and unit tests:

1. **Zero-LDS bit-exact `M==1` kernel for `gemm_w2a8_nt`** (`libr4d/r4d_gemm_w2a8_nt.hip`)
   - Adds `mode=7` (`WV=8, NPW=1, NT=1`, zero LDS/barrier, double-buffered prefetch) for the 2-bit MTP draft head matvec (`N=124160, K=2560`), reaching **680.5 GB/s** warm (`r4d_selftest --case gemm_w2a8_nt` bit-identical).
2. **2-rank P2P all-reduce local-word register caching** (`libr4d/r4d_ar_oneshot_2rank_exact.hip`)
   - Caches up to 8 local `int4` words in registers across the P2P spin-wait in `r4d_ar_oneshot_2rank_exact_kernel`, `r4d_ar_hc_write_kernel`, and `r4d_ar_gather_hc_write_kernel`, avoiding post-handshake HBM/L2 re-reads (`r4d_selftest` byte-identical).
3. **Hardware-aligned `q_len <= 10` (`spec <= 9`) decode band + LDS-direct GDN staging** (`libr4d/r4d_attn_paged_h256_gqa12.hip`, `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`, `libr4d/r4d_rows.cpp`, `arch/common/rad_block_gdn_q.h`, `abi/rad_spechub.h`, `abi/rad_mtp_block.h`)
   - Widens GQA-12 decode attention (`G8_MAX_DECODE_ROWS=128`, `10×12=120 <= 128` keeps 8 waves) and GDN conv-recurrent fold (`RU_CVT=10`, LDS-direct staging keeps LDS at ~18.5 KiB = 3 WG/WGP) so `spec=8` and `spec=9` stay on the fast decode path without arena scratch bloat.
4. **Full `r4dchain` pipelining + dense decode attention-gate-quant fusion** (`libr4d/r4d_attn_decode_h256_gqa6.hip`, `libr4d/r4d_attn_paged_gqa8.hip`, `libr4d/r4d_ar_gather_2rank.hip`, `libr4d/r4d_model_bf16.hip`, `libr4d/r4d_rows.cpp`, `arch/common/rad_block_attn_gated_q.h`, `plugin/spechub/`)
   - Adds `r4dchain_*` variants for `attn_splitkv_combine[_vec]_gq`, `ar_gather_2rank`, small `cast_bf16_bf16`/`cast_f32_f32` (replaces SDMA `hipMemcpy2DAsync` queue flushes on 20 KB MTP state copies with a chained 16B compute copy), and `spechub_mtp_couple_propose`.
   - Enables dense decode `op_attn_gq_dec` (`q_len <= 10`), fusing `attn_paged` + `gate_had_quant_i8g` across all 12 full-attention trunk layers and the MTP history pass with `r4dchain` intact (`r4d_selftest --case attn_decode_ghq_h256_gqa12_bf16kv` byte-identical).
5. **Skip ephemeral QSA key maintenance on MTP draft rounds below exactness bound** (`arch/common/rad_block_mtp_hc.h`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`)
   - On speculative draft rounds (`draft_pass > 0`), skips `qsa.step` (`qsa_qk` + `qsa_work` + `qsa_block_key` + `qsa_tail_store`, saving ~34 us/round) whenever `kv_used_max_h + 32 <= qsa_exact_to` (keyed in `pass_key` bit 2). History passes (`draft_pass < 0`) always commit all accepted tokens' QSA keys, and sparse mode starts 32 tokens after handoff.
6. **Zero-LDS non-temporal `M==1` E4M3 `mtp_enter` matvec** (`libr4d/r4d_hc_bf16.hip`)
   - Replaces the 40-WG / 42 KiB LDS (1 WG/WGP) tiled WMMA kernel at `M==1` with a chained 2-kernel zero-LDS path (parallel RMSNorm to L2-resident scratch + 160-WG 8-wave non-temporal `uint4` matvec), improving cold bandwidth from **264.9 GB/s (51.0 us)** to **349.2 GB/s (38.7 us)** and cutting **~15 us/round** (~106 us/step at depth 8) in live decode (`r4d_selftest --case mtp_enter` passes all 18 cases; set `RADIANCE_MTP_M1=0` to disable for bit-exact draft-head regression checks).
7. **Greedy adaptive draft depth, configurable CLI/YAML thresholds, and `max_tokens` tail cap** (`plugin/spechub/spechub.h`, `core/sched/draft_depth.h`, `core/sched/scheduler.cpp`, `core/engine_draft.cpp`, `core/rad_core.h`, `core/config.cpp`, `tests/config_test.cpp`)
   - Records top-8 shortlist law `Q` for greedy rows (`status=0, mode=0`) so adaptive draft depth works for `T=0` without altering greedy argmax verification.
   - Exposes `--draft-depth-stop-greedy P` (default `0.75`) and `--draft-depth-max-greedy N` (default `0` = `--draft-depth-max`) so a single server runs stochastic requests at `max=8, stop=0.60` and greedy requests at `max=9, stop=0.75`.
   - Caps tail draft rounds in `Scheduler::serial_begin` when `max_tokens` bounds remaining output tokens.
8. **Upstream `v2.4.1` kvstream park→restore fix** (`core/engine.cpp`)
   - Re-initializes kvstream residency maps and counters on every rank after park→restore.

## Verification Proof

- **Unit tests (100% pass)**:
  - `tests/config_test`: 3,645 checks / 81 cases
  - `tests/mtp_couple_plan_test`: 100 checks / 7 cases
  - `tests/spechub_couple_test`: 100% pass
  - `tests/spechub_device_test`: 4,456 checks / 7 cases (`couple_verify` private segment 144 B, `trav_verify` 0 B)
  - `tests/mtp_rrs_test`: 37,626,911 checks / 27 cases (proves exact target distribution under adaptive depth + traversal verify)
- **`r4d_selftest` (100% byte-identical / pass)**:
  - `gemm_w2a8_nt`, `ar_oneshot_2rank_exact`, `ar_hc_write`, `ar_gather_2rank`, `cast_bf16_bf16`, `attn_decode_h256_gqa12_bf16kv`, `attn_decode_gq_h256_gqa12_bf16kv`, `attn_decode_ghq_h256_gqa12_bf16kv`, `mtp_enter`
- **End-to-end parity**:
  - `spec=0` trunk output is bit-identical to stock.
  - `spec=3 fixed` with `RADIANCE_MTP_M1=0` achieves **3/3 SHA-256 bit-identical** output (`code: b4091360221c`, `prose: eda3064d49e4`, `jp: 071284d4be12`) to stock Radiance 2.4.0.
  - With `RADIANCE_MTP_M1=1` (default), target trunk weights/activations/verify are untouched; only the MTP draft head sums `fc_h`/`fc_e` in FP32 order, which is mathematically exact under `--draft-coupling on` and achieves identical-to-higher draft acceptance (`5.90/8` at depth 8, `7.70/9` at depth 9).

## Tested & Rejected Approaches (Saved Here for Other R9700 Modders)

The following ideas were benchmarked and intentionally **reverted** because they were flat or slower on 2× R9700:
- `RU_CVT=16` in GDN recurrent update: `27.8 KiB` LDS dropped WGP occupancy 3→2 WG/WGP (`-2.5 tok/s`).
- `q_len <= 16` (`spec >= 10`) on MoE-512: each extra verify row increases distinct routed experts (`top_k=10/row`) and host-pool misses; `q_len <= 10` (`spec=8/9`) is the true Pareto optimum.
- Fused `attn_paged_gate_had_quant` *without* `r4dchain`: lost `-3.6 to -5.2 tok/s` until we added `r4dchain_attn_splitkv_combine[_vec]_gq`.
- Fused routed `moe_gemm_iqr_mod4_gated` (8w / 16w) & shared-expert `gemm_i8a8_gated_m16`: higher WGP tail & L1/L2 pressure (`+450 us/step`).
- `gemm_nt_q_multi` for `kp+vp+qg`: `-1.7 tok/s`.
- Host C++ `-march=native -mtune=znver5 -ffp-contract=off`: `-1 to -2.5 tok/s`.
- `RADIANCE_HOST_SPIN_US=300`: `-0.9 tok/s`.
- `weight-prefetch: off`: `-17.1 tok/s`.
- Overwriting the auto-tuned `.tune` cache indiscriminately: hurt short-context split-K (`-20 tok/s`).

## Quick Start for 2× R9700 Owners

```bash
# 1. Build for gfx1201 (Radeon AI PRO R9700 / RDNA4)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# 2. (Optional) Apply lossless Linux OS tuning (no GPU undervolt, reversible with --revert)
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# 3. Copy and edit configs/r9700-x2-flashnext-lossless.yaml with your .rad model path
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```
