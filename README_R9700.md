# Radiance 2.4.0 — Strictly-Lossless 2x Radeon AI PRO R9700 (`gfx1201`) Optimizations

Branch: `mod/r9700-extreme` (based on `v2.4.0` + `v2.4.1` kvstream park→restore fix)

This branch optimizes single-stream speculative decode throughput of **Qwen3.8-Flash-Next IQR-V4 (113.32 GiB)** on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB × 2, TP=2)** with **zero quality degradation** (`tp-wire: exact`, `kv-cache-dtype: bf16`, `state-cache-dtype: f32`, `--draft-coupling on`, `--draft-verify traversal`).

## Verified Results (2× Radeon AI PRO R9700 + Ryzen 9 9950X3D + 128 GiB DDR5-5600)

All measurements use the exact same model (`qwen3.8-next-flash-uncensored-iqr-v4.rad`), `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `ngram-placement=ram`, `host-pool-mib=11264`, `prefix-cache-mib=6144`, `max-num-seqs=2`, `gpu-headroom-mib=32`, stock R9700 `COMPUTE` DPM profile (no GPU undervolting), balanced CPU EPP, display cable unplugged:

### End-to-End vs Stock Radiance 2.4.0

| Metric | Stock Radiance 2.4.0 (`spec=3`) | `mod/r9700-extreme` Round 4 (`spec=9, tree=1, hybrid-suffix=9/12`) | Gain |
|---|---:|---:|---:|
| **General Greedy (`T=0.0`, 256 tok) avg** | `286.37 tok/s` | **`341.75–342.46 tok/s`** (`482.1 / 291.3 / 251.8`) | **`+55.4 tok/s` (+19.3%)** |
| **General Prod (`T=0.6, p=0.95, k=20`, 20-seed mean)** | `~293.0 tok/s` | **`318.85 tok/s`** (`451.9 / 260.8 / 243.8`) | **`+25.9 tok/s` (+8.8%)** |
| **Verbatim Code Refactor / JSON Edit (`T=0.0`, 420 tok)** | — (`567.47` w/o suffix; `541.06` stock suffix) | **`597.62 tok/s`** (`596.7 / 598.5`, peak `616.5` @ `min-match=8`) | **`+30.2 tok/s` (+5.3%)** vs off / **`+56.6 tok/s`** vs stock suffix |
| **Verbatim Code Refactor / JSON Edit (`T=0.6`, 5-seed)** | — (`538.23` w/o suffix) | **`595.07 tok/s`** (`590.2 / 600.0`) | **`+56.84 tok/s` (+10.6%)** |
| **Sustained 1024-tok (`T=0.0` / `T=0.6` 5-seed)** | — | **`293.28` / `298.02 tok/s`** (peak `317.1 tok/s`, `3.54 s` wall) | 100% bit-exact SHA |
| **Long-context (15,040 tok) Prefill + QSA Decode** | `~210 tok/s` decode | **`257.40 tok/s`** (`r1: 270.4 / r2: 244.4`), prefill **`7,492–7,604 tok/s`** (`~2.0 s` TTFT) | Seamless QSA handoff, 2/2 exact SHAs |
| **Added quality loss vs stock IQR-V4** | baseline | **0.00%** (8/8 bit-identical greedy SHAs + exact RheoSampling traversal verify) | Strictly lossless |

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
| Round 2 base (`4d4a831b`) | `334.79 tok/s` (`463.3/286.6/254.5`) | `302.75 tok/s` | `18,654 µs` | `229.30 tok/s` |
| + `hc_read_s_down` (88 VGPR / 8.8 KiB LDS) | `337.56 tok/s` (`470.8/287.4/254.5`) | — | `17,752 µs` (`-902 µs`) | — |
| + 2-rank AR 0-spill + reg `all_reduce` + LDS bar | `337.33 tok/s` (`469.9/287.3/254.8`) | `303.34 tok/s` | `17,716 µs` (`-36 µs`) | — |
| + Paged attn `streamV` (48→0 VGPR spills) | `338.36 tok/s` (`471.6/287.7/255.8`) | `304.46 tok/s` | `17,703 µs` (`-13 µs`) | — |
| **+ `router_gemm_topk_scatter` 32-WGP spread** | **`339.95 tok/s`** (`474.2/288.9/256.8`) | **`305.68 tok/s`** | **`17,438 µs` (`-1,216 µs`)** | **`248.97 tok/s` (`+19.7`)** |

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

## Environment Variables (Round 4 Controls)

| Variable | Default | Description |
|---|---|---|
| `RADIANCE_MTP_TREE` | unset (`0`) | Set `1` to enable zero-sync tail-grafted serial MTP tree (`graft:root=1,d=2,w=2,bq=0.28,fq=0.45,gtree=0`). Custom params: `graft:w=2,d=2,bq=0.28,fq=0.45,gtree=0`. |
| `RADIANCE_DRAFT_HEAD_VOCAB` | unset (full 248K) | Opt-in lossless hot-vocab MTP draft head slice (e.g. `102400,16384` for English/code-only speedup; leave unset for mixed JP+EN). |
| `RADIANCE_SUFFIX_MIN_EXPECT` | `6.0` | Minimum expected accepted tokens for hybrid `--draft-suffix` to replace the MTP chain. |
| `RADIANCE_MTP_M1` | `1` | Set `0` to disable zero-LDS `M==1` `mtp_enter` matvec for bit-exact stock draft-head regression checks. |

## Verification Proof

- **Unit tests (100% pass, 0 failures)**:
  - `tests/advance_test`: 54,822 checks / 17 cases
  - `tests/sched_test`: 560,909 checks / 293 cases
  - `tests/ref_test`: 172,348 checks / 384 cases
  - `tests/config_test`: 3,645 checks / 81 cases
  - `tests/mtp_couple_plan_test`: 100 checks / 7 cases
  - `tests/spechub_couple_test`: 4,085,986 checks / 9 cases
  - `tests/spechub_device_test`: 4,456 checks / 7 cases (`couple_verify` private segment 144 B, `trav_verify` 0 B)
  - `tests/mtp_rrs_test`: 37,626,902 checks / 27 cases (proves exact target distribution under adaptive depth + traversal verify + suffix chains)
  - `tests/mtp_block_test`, `tests/spechub_accept_test`, `tests/spechub_cooperative_test`, `tests/spechub_dflash_couple_test`, `tests/spechub_wiring_test`, `tests/sample_test` (9,727 checks), `tests/shipped_plugins_test` (1,406 checks), `tests/r4d_ar_links_test`, `tests/abi_layout_test`, `tests/engine_quiet_test`
- **`r4d_selftest` (18/18 suites 100% byte-identical / pass)**:
  - `gdn_conv_recurrent_update_had`, `gdn_conv_recurrent_update_tree_k128_v128_bf16`, `gdn_conv_recurrent_update_had_tree_k128_v128_bf16`, `hc_read_e4m3`, `moe_gemm_iqr`, `attn_tree_decode_h256_gqa12_bf16kv`, `attn_tree_decode_h256_gqa6_bf16kv`, `attn_decode_h256_gqa12_bf16kv`, `attn_decode_gq_h256_gqa12_bf16kv`, `attn_decode_ghq_h256_gqa12_bf16kv`, `ngram_ids_i32`, `qsa_work_bf16`, `qsa_tail_store_bf16`, `router_gemm_topk_scatter_bf16`, `gemm_w2a8_nt`, and 2-GPU `ar_oneshot_2rank_exact`, `ar_hc_write`, `ar_gather_hc_write` (including 20 µs late-push tests)
- **End-to-end parity**:
  - **8/8 greedy SHA-256 bit-identical** between `off` and `final_prod` (`code: b4091360221c`, `prose: 75add69e4c64`, `jp: f0c1967a30d5`, `py_refactor: 633a31cf2f3d`, `json_copy: e21dd923840e`, `sustained_1024: 262dfe3130a2`, `long15k.r1: 9e45b49988da`, `long15k.r2: 766c992c49bc`).
  - QSA exactness boundary crossing (`ctx 1982 → 2078` crossing `qsa_exact_to = 2051`) verified with `0` errors and bit-identical greedy SHA (`699557b768ce`).
  - `spec=0` trunk output is bit-identical to stock Radiance 2.4.0; `spec=3 fixed` with `RADIANCE_MTP_M1=0` is 3/3 SHA-256 bit-identical to stock Radiance 2.4.0.

## Tested & Rejected Approaches (Saved Here for Other R9700 Modders)

The following ideas were benchmarked and intentionally **reverted** or **kept off by default** because they were flat, slower, or language-skewed on 2× R9700:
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
- Stock `draft-suffix: on` (without Mod #5 2×-lookahead + `*rounds = 1` cap): ran and discarded 8–9 MTP draft rounds during verbatim copies (`-70 tok/s` vs Mod #5).
- `draft-depth-lag: 0`: `+200..400 µs/step` slower at every depth (`-8.4 tok/s`).
- `q_len <= 16` (`spec >= 10`) on MoE-512: increased distinct routed experts (`top_k=10/row`) and host-pool misses; `q_len <= 10` (`spec=8/9`) is the Pareto optimum.
- Fused `attn_paged_gate_had_quant` *without* `r4dchain`: lost `-3.6 to -5.2 tok/s` until `r4dchain_attn_splitkv_combine[_vec]_gq` was added.
- Fused routed `moe_gemm_iqr_mod4_gated` (8w / 16w) & shared-expert `gemm_i8a8_gated_m16`, `gemm_nt_q_multi`, host `-march=native -mtune=znver5`, `RADIANCE_HOST_SPIN_US=300`, `weight-prefetch: off` (`-17.1 tok/s`).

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
export RADIANCE_MTP_TREE=1
# Optional English/code-only booster (leave unset for mixed JP+EN):
# export RADIANCE_DRAFT_HEAD_VOCAB="102400,16384"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```
