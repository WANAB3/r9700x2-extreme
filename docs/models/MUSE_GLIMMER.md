# Meta Muse Glimmer 1.5 30B Uncensored + QSA + Official DFlash-2 (1M BF16 KV)

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/MUSE_GLIMMER.md)

**100% VRAM-resident** on **2× AMD Radeon AI PRO R9700 (`64 GiB` VRAM, `0 B` host offload)** up to **`1,048,576` (`1M`) unquantized BF16 KV cache** (`7.60 GiB/card` KV carve, leaving **`10.69 GiB/card` free VRAM** even at full 1M context!), pairing the official 5-layer block-diffusion drafter (`DFlash-2`, band-pass adaptive `15/23`-node best-first speculative tree + 23-token Online Suffix + GPU-autonomous `AHEAD_SAMPLE`) with **128-CU BF16 WMMA QSA sparse attention** (`tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer` on all 13 full-attention layers `3,7,...,51`) and zero-refusal orthogonal uncensoring.

- **KV efficiency at 1M context:** GQA `32:2` + `39/52` sliding-window (`SWA-2048`) layers + `13/52` full-attention QSA layers (`budget=2048, block_size=4`) consume only **`7.31 KiB/token` per GPU** (`7.60 GiB/card` for a full `1,048,576`-token BF16 session + `175.5 KiB` QSA tail state).
- **Flagship & CalibFull GPTQ containers:**
  - **`Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2` (`24.18 GiB`, 1M Flagship)**: `5dom_rho1_a20_1p` orthogonal 5-domain curvature-weighted uncensored bake (`0/44` refusal, `Q_prot < 1e-16`, PPL `+0.02%` vs Stock) + Fisher-MCKP `~4.65 bpw` mixed `u4/u5/u6/u7 kTrellisMad` & `i8 group=128` trunk (`attn_k/v` all `i8`) + **untouched BF16 `lm_head`** (`635.8 GB/s` = `99.3%` GDDR6) + native QSA indexer + `group=128` rotated-`i8` DFlash-2 ([recipe](../../data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe), [config](../../configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa.yaml)).
  - **`IQ4R-V4-DF2` (`22.36 GiB`, 262K Dense Speed)**: Computed MAD-Trellis CalibFull GPTQ trunk (`i8` `lm_head`) + `group=128` rotated-`i8` DFlash-2 + runtime orthogonal refusal projection ([recipe](../../data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)).
  - **`IQ8R-V4-DF2` (`34.22 GiB`, 262K Dense 8-bit)**: 8-bit `group=128` FWHT-128 CalibFull GPTQ trunk + `group=128` rotated-`i8` DFlash-2 (`0.63%` Frobenius error) ([recipe](../../data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)).
  - Additional Fisher-MCKP & lossless recipes in [`data/recipes/`](../../data/recipes/) and [`configs/`](../../configs/): `IQ5R-V4-MCKP` (`~5.45 bpw`), `IQ6R-V4-MCKP` (`~6.45 bpw`), `IQ8R-V4-Plus` (`i8 dyn+cd2+ridge` + BF16 `lm_head`), and 0-ULP bit-exact `BF16x12` (`~46.1–46.9 GiB`, with or without QSA).

---

## Benchmarks (2× R9700, TP=2, `tp-wire: exact`, `bf16` KV, Single-Stream `B=1`)

### 1. Official BetterBench (`v26.12.2.2`, `corpus v1.0`, Cold Nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`)

| Workload / Category (`B=1`, `T=0.7`) | `Hybrid Supreme IQ4R-V4-MCKP + QSA` (`24.18 GiB`, **1M ctx**, BF16 `lm_head`) | `IQ4R-V4-DF2` (`22.36 GiB`, 262K, `i8` `lm_head`) | `IQ8R-V4-DF2` (`34.22 GiB`, 262K, 8-bit GPTQ) |
|---|---:|---:|---:|
| **BetterBench Weighted Combined (`B=1`)** | **`274.9 tok/s`** (`271.6` band-pass; Greedy **`368.3 tok/s`**; `+18.0%` vs `232.9` base) | **`317.5 tok/s`** (`20.5 ms` update p99) | **`221.6 tok/s`** (`29.2 ms` p99; 20-pass `214.9`) |
| `file_edit` | **`444.1 tok/s`** (`8.67 tok/upd`; Greedy **`471.8 tok/s`**, `9.56 tok/upd`) | **`520.4 tok/s`** (`9.23 tok/step`; `--diagnose` **`714`**) | **`333.3 tok/s`** (Greedy **`341.7`**) |
| `summarization` | **`419.8 tok/s`** (`9.68 tok/upd`) | **`359.1 tok/s`** (`7.32 tok/step`) | **`249.5 tok/s`** (`267.5` @ `medium`) |
| `math` | **`401.9 tok/s`** (`9.23 tok/upd`) | **`432.7 tok/s`** (`8.55 tok/step`) | **`308.6 tok/s`** (`8.59 tok/step`) |
| `json` | **`390.7 tok/s`** (`8.55 tok/upd`; Greedy **`451.5 tok/s`**, `9.34 tok/upd`) | **`454.9 tok/s`** (Greedy **`483.8`**, short **`581.6`**) | **`342.9 tok/s`** (`7.34–8.55 tok/step`) |
| `code` | **`286.0 tok/s`** (Greedy **`301.3 tok/s`**) | **`337.9 tok/s`** (`6.48 tok/step`) | **`236.8 tok/s`** (Greedy **`244.1`**) |
| `reasoning` / `chat` / `prose` | **`198.6 / 170.5 / 128.0 tok/s`** (`+45.6% / +36.7% / +42.2%` vs base) | **`182.3 / 214.5 / 190.6 tok/s`** | **`133.5 / 186.0 / 139.3 tok/s`** |
| Cold Prefill `2K / 8K / 16K` (Dual-Engine 0-CU SDMA) | **`5,131.0 / 5,822.4 / 5,246.5 tok/s`** (`5,837.2` p99 @ 8K; `+28.1%` vs `4,545.4` base) | **`4,690.3 / 5,694.7 / 5,547.1 tok/s`** | **`4,583.5 / 5,273.8 / 5,201.7 tok/s`** |

### 2. Full `32K → 128K → 500K → 1M` Context Sweep (`Hybrid Supreme IQ4R-V4-MCKP + QSA`, 100% VRAM BF16 KV, `10.69 GiB/card` Free)

Measured with `max-model-len: 1048576`, `kv-cache-dtype: bf16`, `tp-wire: exact`, `prefix-cache-mib: 16384`, `checkpoint-draft-window: true`, `prefix-resume: nearest`, `checkpoint-slots: 24`, `B=1` single-stream (`256`-token decode at each depth; `100%` exact embedded fact recall on Project Aurora `port=19477, quorum=5`):

| Context Depth (`bf16` KV, 100% VRAM) | Cold Prefill (`tok/s` / TTFT) | Multi-Turn Continuation TTFT | Cached Prefix + `~4K` Fresh Prefill | Single-Stream Decode `T=0.7` (`B=1`) | Single-Stream Decode `T=0.0` (`B=1`) |
|---|---:|---:|---:|---:|---:|
| **`32K`** (`32,517`–`36,369` tok) | **`5,464.3 tok/s`** (`5.95 s`) | **`74.3 ms`** (`cached 32,512`, `+36` tok) | **`4,071.0 tok/s`** (`+3,857` tok in `0.95 s`) | **`228.2 tok/s`** (`5.82 tok/upd`) | **`154.7 tok/s`** (`4.13 tok/upd`) |
| **`128K`** (`129,810`–`133,662` tok) | **`5,420.9 tok/s`** (`23.95 s`) | `1,401.5 ms` *(grid fallback `+6,961` tok)* | **`4,564.6 tok/s`** (`+10,782` tok in `2.36 s`) | **`220.0 tok/s`** (`5.82 tok/upd`) | **`182.9 tok/s`** (`5.02 tok/upd`) |
| **`500K`** (`493,626`–`497,478` tok) | **`5,031.8 tok/s`** (`98.10 s`) | **`150.3 ms`** (`cached 493,616`, `+41` tok) | **`3,612.9 tok/s`** (`+3,862` tok in `1.07 s`) | **`167.7 tok/s`** (`5.02 tok/upd`) | **`139.1 tok/s`** (`4.13 tok/upd`) |
| **`1M`** (`992,277`–`996,129` tok) | **`4,373.2 tok/s`** (`226.90 s`) | **`653.0 ms`** (`cached 991,232`, `+1,076` tok) | **`2,514.9 tok/s`** (`+4,897` tok in `1.95 s`) | **`200.2 tok/s`** (`6.92 tok/upd`) | **`136.9 tok/s`** (`4.74 tok/upd`) |

### 3. Direct Comparison vs `jarojarojaro-jaro/7900-xtx` (`Muse-Glimmer-1.5-30B`, Single-Stream `B=1`, `T=0, seed=1, low`)

Identical 3-task `bench.py` prompts and parameters (`temperature=0.0`, `seed=1`, `reasoning_effort="low"`, `max_tokens=8192`), comparing a single RX 7900 XTX (`Q4_K_M`, 32K max tested) against **2× R9700 (`Hybrid Supreme IQ4R-V4-MCKP + QSA`, running with full `1,048,576` BF16 KV pool carved)**:

| Benchmark / Task (`B=1`, `T=0, seed=1, low`) | 1× RX 7900 XTX (`Q4_K_M`, 32K) | 2× R9700 (`IQ4R-V4-MCKP + QSA`, **1M BF16 KV**) | Speedup |
|---|---:|---:|---:|
| `code` — Thread-safe Python LRU cache + TTL + pytest | `196.46 tok/s` (`3,932` tok) | **`337.7–358.9 tok/s`** (`334.0–355.7` eff, `104 ms` TTFT) | **`1.72–1.83×`** |
| `en` — 400-word lighthouse keeper & sunken ship story | `68.11 tok/s` (`732` tok) | **`127.7 tok/s`** (`125.7` eff, `109 ms` TTFT) | **`1.88×`** |
| `tech` — Relational DB B-tree layout / search / splits / delete | `111.11 tok/s` (`2,213` tok) | **`174.7 tok/s`** (`172.6` eff, `109 ms` TTFT) | **`1.57×`** |
| **3-Task Combined (`bench.py` total tokens ÷ wall)** | `118.50 tok/s` (`58.03 s` wall) | **`227.2 tok/s`** pure / **`224.3 tok/s`** eff (**`24.60 s`** wall) | **`1.92×`** (`42%` wall time) |
| **8K Cold Prefill** | `931 tok/s` | **`5,822.4 tok/s`** (`5,837.2` p99) | **`6.25×`** |
| **Long-Context Single-Stream Decode** | `92.7 tok/s` @ **8K** (32K max) | **`200.2 tok/s` (`T=0.7`) / `136.9 tok/s` (`T=0`) @ 1M (`996K`)** | **`2.16×` @ `125×` context** |

---

## Conversion & Launch

### 1. Convert with Full-Width BF16 CalibFull / Fisher-MCKP Hessians

Requires `meta-models/Muse-Glimmer-1.5-30B` (or the uncensored + QSA-merged HF checkpoint), `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`), and (for stock checkpoints without baked orthogonal uncensoring) [`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction).

```bash
# 1M Flagship / Fisher-MCKP ~4.65 bpw + untouched BF16 lm_head + i8 attn_k/v + rotated-i8 DFlash-2
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-df2.rad

# Other available recipes in data/recipes/:
#   museglimmer-1.5-30b-iq4r-v4-df2.recipe       (22.36 GiB, dense speed, i8 lm_head)
#   museglimmer-1.5-30b-iq5r-v4-mckp-df2.recipe  (~5.45 bpw Fisher-MCKP + BF16 lm_head)
#   museglimmer-1.5-30b-iq6r-v4-mckp-df2.recipe  (~6.45 bpw Fisher-MCKP + BF16 lm_head)
#   museglimmer-1.5-30b-iq8r-v4-df2.recipe       (34.22 GiB, 8-bit CalibFull GPTQ)
#   museglimmer-1.5-30b-iq8r-v4-plus-df2.recipe  (8-bit dyn+cd2+ridge + BF16 lm_head)
#   museglimmer-1.5-30b-bf16x12-df2.recipe       (0-ULP bit-exact BF16x12)
```

### 2. Launch on 2× R9700

[`start-muse-glimmer15.sh`](../../start-muse-glimmer15.sh) defaults to the **1M Flagship (`Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2`, `max-model-len: 1048576`, `max-num-seqs: 1`)** and supports all dense and MCKP variants via flags:

```bash
# 1M Flagship: Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2 (1,048,576 BF16 KV in VRAM)
./start-muse-glimmer15.sh

# Dense 262K speed / 8-bit / higher-bpw MCKP / 0-ULP BF16x12 variants:
./start-muse-glimmer15.sh --iq4r             # Dense IQ4R-V4-DF2 (262K, 520+ tok/s file_edit)
./start-muse-glimmer15.sh --iq8r             # Dense IQ8R-V4-DF2 (262K, 8-bit CalibFull GPTQ)
./start-muse-glimmer15.sh --iq4r-mckp        # Stock IQ4R-V4-MCKP + runtime refusal projection
./start-muse-glimmer15.sh --iq5r-mckp        # Stock IQ5R-V4-MCKP (~5.45 bpw)
./start-muse-glimmer15.sh --iq6r-mckp        # Stock IQ6R-V4-MCKP (~6.45 bpw)
./start-muse-glimmer15.sh --iq8r-plus        # Stock IQ8R-V4-Plus (i8 dyn+cd2+ridge + BF16 lm_head)
./start-muse-glimmer15.sh --hybrid-lossless  # Hybrid Supreme BF16x12 0-ULP + QSA
```

<details>
<summary><b>Launcher environment overrides</b></summary>

<br>

| Variable | Default | Purpose |
|---|---|---|
| `MUSE_QUANT` | `hybrid-iq4r-qsa` | `hybrid-iq4r-qsa`, `hybrid-bf16x12-qsa`, `bf16x12`, `iq8r-v4-plus`, `iq6r-v4-mckp`, `iq5r-v4-mckp`, `iq4r-v4-mckp`, `iq4r`, or `iq8r` |
| `MUSE_MODEL` | Per-variant default `.rad` path | Override path to `.rad` container |
| `MUSE_CVEC` | `$HOME/models/.../Muse-Glimmer-1.5-30B-refusal-direction.gguf` | Path to runtime refusal direction GGUF (used by non-baked stock variants) |
| `MUSE_UNCENSORED` | `1` | Set `0` to disable runtime orthogonal refusal projection |
| `MAX_MODEL_LEN` | `1048576` (`hybrid-iq4r-qsa`) / `262144` (others) | Context length (`bf16` KV) |
| `MAX_NUM_SEQS` | `1` (`hybrid-iq4r-qsa`) / `2` (others) | Max concurrent sequences |
| `PORT` | `8080` | HTTP server port |
| `RADIANCE_P2P_SDMA` | `1` | Dual-Engine 0-CU Hardware SDMA 2-shot P2P prefill (`0` falls back to shader P2P) |

</details>

---

## Key Lossless RDNA4 & `core/` Optimizations

- **128-CU BF16 WMMA QSA + In-Tree Ancestor Scoring + 128-CU Split-and-Merge Top-K (0-to-1M Speculative Tree Verify)**: Replaces scalar 16-CU hierarchical `qsa_l2_refine` (`+358 MiB/card` VRAM saved via `plane_rows=512`) with 128-CU BF16 WMMA `qsa_score_mx`, `qsa_tree_prep` (building per-node `tree_kv` and scoring up to 18 virtual ancestor blocks directly into `score[m, b_base + jb]`), and 128-CU Split-and-Merge `qsa_select_tree` (`tree_vpg=18`, emitting negative virtual tree partial page IDs `<= -2` into `attn_tree_decode_ghq_h128_gqa16_bf16kv`), plus `ADV_POOL_QSA_TAIL` partial-block K-tail compaction (`4/4` 0-ULP SHA-256 bit-exact parity).
- **`635.8 GB/s` (`99.3%` GDDR6) 2D-Grid BF16 `lm_head`, BF16 `logit_rerank` & 2+2 `gemm_iqr_multi_tiled`**: Adds 2D-grid `logits_gemm_wide_ch_kernel` (`libr4d/r4d_model_bf16.hip`) for untouched BF16 `lm_head` (`K=6656, N=101024`, saturating `635.8 / 640 GB/s` per card at `M=16`), supports native BF16 target `lm_head` in DFlash-2's `logit_rerank` (`gen_rowtopk_bf16.hip`), fuses `ar_rmsnorm_had_quant_i8g` across QSA layers via `m.b_qsa_in`, and splits mixed-precision MCKP projections (`u4/u5/u6/u7` Q/Gate + `i8` K/V) into 2+2 `multi_tiled` prefill launches.
- **Dual-Engine 0-CU Hardware P2P SDMA (`ENGINE_0` + `ENGINE_1`), 256-Slot Ring & `rad_arch_pass_key`**: `core/device/aql.cpp` probes both RDNA4 hardware DMA engines via `hsa_amd_memory_copy_engine_status`, dispatches Shot-2 `q` (`ENGINE_0`) and `bf16` (`ENGINE_1`) concurrently behind a 2-signal `scale` barrier, stripes 1/2-segment shots across both engines, enlarges `kP2pSdmaRing` from `64` to `256` (`> 208` shots/chunk, eliminating 3 host CPU spin-wait wraps per 8K chunk), and exports `museglimmer::pass_key` (`PREFILL`/`MIXED`/`n_tok >= 256` uncaptured) so 0-CU SDMA stays active across every chunk up to `1M` (`5,822.4 tok/s` @ 8K, `5,031.8 tok/s` @ 500K, `4,373.2 tok/s` @ 1M).
- **Band-Pass Adaptive `15/23`-Node DFlash-2 Tree, Default `AHEAD_SAMPLE`, 23-Token Online Suffix & Sub-150ms Multi-Turn Resume**: Unlocks `draft_depth = 23` with a zero-sync EWMA band-pass (`4.6 <= ema < 6.4` widens to `M=24` / `23` nodes while creative low-acceptance `ema < 4.6` and saturated straight-line `ema >= 6.4` stay in 1 WMMA tile `M=16` / `15` nodes), enables GPU-autonomous `AHEAD_SAMPLE` alongside 23-token `--draft-suffix`, and combines `checkpoint-draft-window: true` + `prefix-resume: nearest` + `checkpoint-slots: 24` to eliminate the `+2,048` draft refill and chunk-grid rewind (`74.3 ms` multi-turn TTFT @ 32K, `150.3 ms` @ 500K).
- **`GQA=16` Fused Decode/Prefill GHQ, `16 KiB` LDS 0-ULP Inter-Layer AR & `558.9 GB/s` `kTrellisMad` Hoist**: `r4dchain`-enabled `attn_{tree_,}decode_ghq_h128_gqa16{,w}_bf16kv` + `attn_prefill_ghq_h128_gqa16{,w}_bf16kv`, 512-thread `ar_rmsnorm_had_quant_i8g` (`26.3 µs/call`, `30/30` 2-GPU selftests PASS), hoisted `kTrellisMad` inner loop (`558.9 GB/s` = `87.3%` GDDR6), and `HSA_USE_SVM=0` anti-`kcompactd0` stall protection.
