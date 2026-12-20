# Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored (`GPTQ+CD1`, 53.44 GiB)

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/NEMOCHONK.md)

**100% VRAM-resident** on **2× AMD Radeon AI PRO R9700 (`64 GiB` VRAM, `0 B` host offload)** at both **64K** and **1M unquantized BF16 context**.
Architecture: `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (`95.2B` total / `A6.7B` active: 3-stream Wide Residual, 32 GDP `r=3` blocks, 8 NoPE Sparse MQA + Lightning Indexer DSA blocks, 28 OCP MXFP4 512-expert top-10 Latent Shortcut MoE blocks, and 1 bundled MoE-MTP drafter), quantized with pure-BF16 RADGRAM2 Hessians via [`data/recipes/mistral5-i8g128-bf16x12-gptq.recipe`](../../data/recipes/mistral5-i8g128-bf16x12-gptq.recipe).

---

## Benchmarks (2× R9700, TP=2, Strictly Lossless)

Static weights: `27.59 GiB/card` (`53.44 GiB` total) + `483 MiB/card` 65,536-ctx BF16 KV (`0 B` host offload).

### Core Throughput & Quality Parity

| Workload / Metric | `spec=0` / Pure BF16 Reference | `r9700x2-extreme` (`v2.9.0`, TP=2, Lossless) | Gain / Verification |
|---|---:|---:|---:|
| 16K / 32K Cold Unique Prefill | `4,200 tok/s` (initial) | **`8,367.2 / 7,934.0 tok/s`** (`2.30 s / 4.85 s` TTFT; `7,972.5` @ `spec=0`) | **`~1.99×` faster** (surpasses FN 16K `8,105.6`) |
| Verbatim Code / JSON Edit (`T=0.0`, 420 tok) | `128.20 tok/s` (`spec=0`) | **`503.5–513.3 tok/s`** (`py_refactor 530.9–542.9` / `json_edit 476.6–490.3`) | **`4.00×` faster** (`2/2` bit-identical SHA-256) |
| General Greedy (`T=0.0`, code / prose / jp) | `125.11 tok/s` (`spec=0`) | **`210.2–214.6 tok/s`** (`code 246.9–263.2` / `prose 198.1–205.6` / `jp 186.0–190.6`) | **`+71.5%` faster** (`199.1 tok/s` `[THINK]` mode) |
| General Prod (`T=0.6, p=0.95, k=20`, 7 seeds × 3) | — | **`193.50 tok/s`** (`code 239.72` / `prose 179.89` / `jp 160.87`) | Exact maximal-coupling traversal |
| Held-out Quality vs Pure BF16 Master (`12,862` tok) | BF16 PPL `11.5572` | **PPL `11.5074` (ratio `0.9957`)** · Median KLD **`0.00367`** · Top-1 **`93.50%`** (`math 98.10%`, `ja 97.88%`) | **Zero PPL degradation** · `29/29` GPU unit tests PASS |

### Official BetterBench (`v26.12.2.2`, `corpus v1.0`, Cold Nonce, `T=0.7, top_p=0.95, top_k=20`)

#### Cold Prefill Sweep (`--prefill`, 65,536-ctx 100% VRAM BF16 KV)

| Context | Tokens | TTFT p50 | Prefill Throughput | `1%` low / `99%` |
|---|---:|---:|---:|---:|
| **2K** | `1,534` | **`204.4 ms`** | **`7,606.9 tok/s`** | `7,275.7 / 7,662.3` |
| **8K** | `5,962` | **`742.6 ms`** | **`8,104.4 tok/s`** | `7,355.6 / 8,130.1` |
| **16K** | `11,990` | **`1,451.0 ms`** | **`8,258.1 tok/s`** | `8,251.2 / 8,263.1` |
| **32K** | `23,730` | **`2,921.6 ms`** | **`8,122.2 tok/s`** | `8,066.8 / 8,149.6` |
| **64K** | `47,626` | **`6,194.2 ms`** | **`7,695.1 tok/s`** | `7,667.8 / 7,697.1` |

#### Single-Stream Decode (`--decode`, 8 Categories × 10 Measured Passes)

| Category | Direct Answer (`reasoning-effort: none`) | Thinking ON (`reasoning-effort: low`) |
|---|---:|---:|
| **Weighted Combined Median** | **`215.6 tok/s`** (`TTFT p50 ≈ 39 ms`, `update p99 ≈ 22.0 ms`) | **`208.5 tok/s`** (`TTFT p50 ≈ 55 ms`, `update p99 ≈ 21.4 ms`) |
| `file_edit` | **`269.9 tok/s`** (`3.91 tok/upd`) | **`228.3 tok/s`** |
| `json` | **`267.0 tok/s`** (`3.50 tok/upd`) | **`238.1 tok/s`** |
| `math` | **`218.9 tok/s`** (`3.31 tok/upd`) | **`222.1 tok/s`** |
| `summarization` | **`218.6 tok/s`** (`3.24 tok/upd`) | **`224.7 tok/s`** |
| `code` | **`215.5 tok/s`** (`3.27 tok/upd`) | **`214.3 tok/s`** |
| `chat` | **`207.5 tok/s`** (`2.46 tok/upd`) | **`189.4 tok/s`** |
| `reasoning` | **`192.5 tok/s`** (`2.37 tok/upd`) | **`181.3 tok/s`** |
| `prose` | **`157.3 tok/s`** (`1.70 tok/upd`) | **`179.7 tok/s`** |

### 1M Context Scaling (`max-model-len: 1048576`, `kv-cache-dtype: bf16`)

Config: [`configs/r9700-x2-nemochonk-1m-lossless.yaml`](../../configs/r9700-x2-nemochonk-1m-lossless.yaml).
100% of all `1,048,576` BF16 KV + DSA Index tokens (`11.25 KiB/tok/card` = `11.28 GiB/card` incl. `32.25 MiB` FP32 GDP state) remain VRAM-resident, dynamically lending up to `10.62 GiB/card` back to routed MoE experts at shorter contexts (`<1K` tok in 1M mode: **`192.6 tok/s`** Greedy avg [`code 231.4 / prose 176.2 / jp 170.3`], **`385.3 tok/s`** Verbatim Edit).

| Depth | Exact Tokens | Band Prefill | Cold Avg Prefill (TTFT) | Decode (`T=0.0`) | Acceptance | Passkey Recall |
|---|---:|---:|---:|---:|---:|---|
| **16K** | `16,441` | **`7,886.3 tok/s`** | `~2.1 s` | **`182.6 tok/s`** | `60.4%` | 100% exact |
| **64K** | `65,457` | **`7,315.7 tok/s`** | `7,354.2 tok/s` (`~8.9 s`) | **`148.7 tok/s`** | `54.2%` | 100% exact |
| **128K** | `131,645` | **`5,730.4 tok/s`** | `6,361.8 tok/s` (`~20.7 s`) | **`120.9 tok/s`** | `52.7%` | 100% exact |
| **256K** | `264,201` | **`4,129.4 tok/s`** | `4,969.4 tok/s` (`~53.2 s`) | **`90.0 tok/s`** | `58.6%` | 100% exact |
| **512K** | `529,268` | **`2,637.3 tok/s`** | `3,433.2 tok/s` (`~154.2 s`) | **`58.9 tok/s`** | `59.4%` | 100% exact |
| **1M** | `1,010,267` | **`1,481.5 tok/s`** (`[528K..1.01M]`) | **`2,114.5 tok/s`** (`~477.8 s`) | **`27.7 tok/s`** | `51.4%` | **100% exact** |

---

## Conversion & Launch

### 1. Convert Checkpoint (Pure-BF16 RADGRAM2 Hessian `GPTQ+CD1`)

```bash
# Step 1: Import HF checkpoint (BF16 trunk + native OCP MXFP4 routed experts) -> master .rad
./build/bin/rad-convert \
  --input /path/to/NemoChonk-Nano-95B-A7B-Uncensored \
  --output /path/to/nemochonk-95b-uncensored-bf16-master.rad

# Step 2: Bake the 53.44 GiB lossless GPTQ+CD1 container using 119K-token pure-BF16 RADGRAM2 Hessians
CALIB=/path/to/radgram2_dir ./build/bin/rad-convert \
  --input /path/to/nemochonk-95b-uncensored-bf16-master.rad \
  --recipe data/recipes/mistral5-i8g128-bf16x12-gptq.recipe \
  --output /path/to/nemochonk-95b-uncensored-i8g128.rad
```

### 2. Launch on 2× R9700

```bash
# Default: 64K BF16 KV context, 100% VRAM-resident (configs/r9700-x2-nemochonk-uncensored-lossless.yaml)
NEMOCHONK_MODEL=/path/to/nemochonk-95b-uncensored-i8g128.rad ./start-nemochonk.sh

# 1M BF16 KV context (edit model: in configs/r9700-x2-nemochonk-1m-lossless.yaml first)
./start-nemochonk.sh configs/r9700-x2-nemochonk-1m-lossless.yaml
```

---

## Key RDNA4 Optimizations

- **Hierarchical QSA-DSA (`libr4d/r4d_mistral5.hip`)**: Lossless 16-key max-pooled coarse upper-bound filter + exact top-2048 Lightning Indexer accelerates 512K Decode Tree (`M=6`) by **`7.47×`** (`2.28 -> 0.305 ms/call`, `0/12,288` mismatches) and 512K Prefill by **`2.12×`** (`29/29` device tests PASS).
- **1M Context Engineering**: Dynamic `kv_used_max_h` DSA span tracking, `256 MiB` tiled score scratch cap, and radix top-k barrier fix keep full 1M context 100% VRAM-resident on 2× 32 GiB cards.
