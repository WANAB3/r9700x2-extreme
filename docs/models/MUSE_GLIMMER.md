# Meta Muse Glimmer 1.5 30B Uncensored + QSA-R8 v2 + Official DFlash-2 (1M BF16 KV)

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · [Hugging Face Models (`WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8`)](https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8) · **English** | [日本語](../ja/models/MUSE_GLIMMER.md)

**100% VRAM-resident** on **2× AMD Radeon AI PRO R9700 (`64 GiB` VRAM, `0 B` host weight offload)** up to **`1,048,576` (`1M`) unquantized BF16 KV cache**. With `max-num-seqs: 8–16` (`gpu-headroom-mib: 704`), Radiance allocates **`16.58–19.09 GiB/card` (`33.2–38.2 GiB` total KV, `unusable: 0 B`)** holding **`2,338,584`–`2,791,928` unquantized BF16 tokens simultaneously in VRAM** (`2.3–2.7×` full `1M`-token sessions, plus `32 GiB` DDR5 `prefix-cache-mib` holding another `~2.3M` cached tokens), pairing our **TP-sharded 5-layer `DIRECT_LUT4` block-diffusion drafter** (`DFlash-2` + 64-block lockstep `ar_dflash_conv_add_rmsnorm` + context-aware `15/31`-node 2-tile WMMA tree + 31-token Online Suffix + GPU-autonomous `AHEAD_SAMPLE`) with **100% from-scratch distilled `ratio=8` (`block_size=8, topk=256`) `QSA-R8 v2` sparse attention** (`95.63%` of theoretical `r8` Oracle across all 13 full-attention layers `3,7,...,51`) and `5dom_rho1_a20_1p` curvature-weighted orthogonal uncensoring.

- **KV efficiency at 1M context (`QSA-R8 v2`, `ratio=8`)**: GQA `32:2` + `39/52` sliding-window (`SWA-2048`) layers + `13/52` full-attention `QSA-R8 v2` layers (`budget=2048, block_size=8, topk=256`) cut `kv_qsa_bkey` footprint in half to **`6.91 KiB/token` per GPU** (`~6.91 GiB/card` per `1,048,576`-token BF16 session, allowing **2–3 completely independent `1M`-token sessions** or **16 shared-prefix `1M`-token sessions** simultaneously in 100% VRAM!).
- **Pre-built Hugging Face containers ([`WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8`](https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8)) & Tracked Recipes/Configs**:
  - **`muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad` (`21.74 GiB`, 1M Monster-Speed Flagship, `--monster`)**: `DIRECT_LUT4 Ultra v2` (`4.19 bpw` hardware-direct `v_perm_b32` 4-bit WMMA LUT + Top-11 Fisher `I8` + Split-K=4 `I8` `attn_k/v` + GPTQ `cd=2` `I8` `lm_head`; `KLD 0.02985` = `2.57×` lower than Official QAD-INT4 `0.07664`, `90/98` Hard OSS beating Official QAD-INT4 `88/98` vs `92/98` 46.8 GiB Stock BF16) + `QSA-R8 v2` + `DIRECT_LUT4` DFlash-2 (**`365.4 tok/s` 9-len avg / `518.2` peak / `320.5 tok/s` @ 1M**, `2.79M` BF16 KV tokens; [recipe](../../data/recipes/museglimmer-1.5-30b-lut4-ultra-i8head-lut4df2.recipe), [config](../../configs/r9700-x2-muse-glimmer15-hybrid-supreme-lut4-ultra-i8head-qsa-r8.yaml)).
  - **`muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad` (`22.94 GiB`, 1M Balanced Near-Lossless Fast Flagship, `--iq4r-i8head-qsa-r8`)**: Fisher-MCKP `~4.65 bpw` trunk + GPTQ `cd=2` `I8` `lm_head` (`KLD 0.01520`, `Top-1 96.69%`, `PPL +0.64%`, `AIME 2024 12/12`, `2.70M` BF16 KV tokens; [recipe](../../data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-i8head-df2.recipe), [config](../../configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8.yaml)).
  - **`muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad` (`26.51 GiB`, 1M Quality Flagship, default / `--iq5r-qsa-r8`)**: Fisher-MCKP `~5.45 bpw` trunk + untouched BF16 `lm_head` (`KLD 0.00827`, `Top-1 97.69%`, `PPL +0.35%`, `2.34M` BF16 KV tokens; [recipe](../../data/recipes/museglimmer-1.5-30b-iq5r-v4-mckp-df2.recipe), [config](../../configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq5r-v4-mckp-qsa-r8.yaml)).
  - **`muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-r8v2-df2.rad` (`24.17 GiB`, 1M BF16-Head MCKP, `--iq4r-qsa-r8`)** & **`muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-r8v2-df2.rad` (`46.90 GiB`, 0-ULP Lossless + QSA-R8 v2, `--hybrid-lossless`)**.
  - Dense 262K & additional recipes in [`data/recipes/`](../../data/recipes/) and [`configs/`](../../configs/): `IQ4R-V4-DF2` (`22.36 GiB`, `--iq4r`), `IQ8R-V4-DF2` (`34.22 GiB`, `--iq8r`), `IQ6R-V4-MCKP` (`~6.45 bpw`), `IQ8R-V4-Plus`, and Stock `BF16x12` (`--bf16x12`).

---

## Benchmarks (2× R9700, TP=2, `tp-wire: exact`, `bf16` KV)

### 0. Wave-4 `DIRECT_LUT4 Ultra v2 + I8-Head + QSA-R8 v2` (`128 → 1M` 9-Length Sweep & 4-Way Hard OSS Head-to-Head vs Unmodified Stock BF16 & Official Meta QAD-INT4)

<p align="center">
  <img src="../media/muse_glimmer15_r9700x2_speed_by_length.svg" alt="Muse Glimmer 1.5 30B 2x R9700 vs RTX 5090 Speed by Input Length" width="100%">
</p>

#### A. Single-Stream (`batch 1`) Cold-Prefill & Decode Speed Across 9 Input Lengths (`128 .. 1M`, 60 Runs, `T=0, low`, 100% VRAM `bf16` KV)

| Input Length (Tokens) | 2× R9700 Cold Prefill (`tok/s`) | 2× R9700 Decode Median (`min–max`, `tok/s`) | RTX 5090 (`Basalt 0.10.0 NVFP4`, `fp16` KV) | 2× R9700 Decode vs RTX 5090 |
|---:|---:|---:|---:|---:|
| **`128`** | `2,226.4` | **`369.3`** (`279.7–518.2`) | `382` | `0.97×` |
| **`512`** | `3,394.9` | **`350.8`** (`263.4–459.4`) | `517` | `0.68×` |
| **`2K`** | `4,928.6` | **`348.7`** (`253.8–457.1`) | `470` | `0.74×` |
| **`8K`** | `5,311.8` | **`342.6`** (`243.4–441.5`) | `392` | `0.87×` |
| **`32K`** | **`5,466.9`** | **`375.5`** (`256.8–503.9`) | `328` | **`1.14×`** |
| **`128K`** | **`5,462.0`** | **`346.1`** (`256.9–466.2`) | `183` | **`1.89×`** |
| **`256K`** | **`5,384.0`** | **`339.9`** (`250.3–470.2`) | `121` | **`2.81×`** |
| **`512K`** | **`5,244.2`** (**`1.90×`** vs 5090 `2,765`) | **`324.1`** (`251.9–401.6`) | `72` | **`4.50×`** |
| **`1M`** (`1,000,000+`) | **`5,010.9`** (`2.79M` BF16 tok in VRAM) | **`320.5`** (`233.1–397.9`) | *OOM (32 GB limit)* | **∞ (1M exclusive)** |
| **60-Run Overall Mean** | — | **`365.4 tok/s`** (`128..32K` avg **`375.7 tok/s`**, peak **`518.2–538.8`**) | — | — |

#### B. 122-Problem 4-Way Hard OSS Head-to-Head vs Unmodified Stock BF16 & Official Meta QAD-INT4 (`T=0.0, seed=1`)

Direct 4-way head-to-head on identical prompts and grading (`sympy` symbolic equivalence on math, isolated Python subprocess unit-test assertions on code, exact 4-needle + decoy arithmetic on `127K`-token telemetry logs) comparing **100% unmodified Stock Meta BF16** (`46.79 GiB`, 0-ULP `bf16x12`, full dense attention) and **Official Meta QAD-INT4** ([`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) + [`-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant), bit-exact `fractional_q4` `gs=256` evaluated at its lossless **W4A16 + full-dense BF16-KV upper bound**) against our two modified **1M-context `QSA-R8 v2`** flagships:

| Hard OSS Benchmark (`N = 122`) | **Unmodified Stock Meta BF16** (`46.79 GiB`, 16-bit Dense) | **Meta Official QAD-INT4** (`fractional_q4`, W4A16 Dense) | **`IQ4R-V4-MCKP + I8-Head + QSA-R8 v2`** (`22.94 GiB`, **1M**) | **`DIRECT_LUT4 Ultra v2 + I8-Head + QSA-R8 v2`** (`21.74 GiB`, **1M**) |
|---|---:|---:|---:|---:|
| **`AIME 2024`** (Official I & II Olympiad Math, `12`) | **`12 / 12` (`100.0%`)** | **`12 / 12` (`100.0%`)** | **`12 / 12` (`100.0%`)** | `11 / 12` (`91.7%`) |
| **`MATH-500 Level 5 Only`** (5 Subfields Hardest Tier, `20`) | **`17 / 20` (`85.0%`)** | `16 / 20` (`80.0%`) | `15 / 20` (`75.0%`)* | **`17 / 20` (`85.0%`, Beats INT4 & Ties BF16!)** |
| **`MMLU-Pro Graduate STEM`** (10-Choice Phys/Chem/CS/Eng/Math, `25`) | **`22 / 25` (`88.0%`)** | `20 / 25` (`80.0%`) | `20 / 25` (`80.0%`) | **`21 / 25` (`84.0%`, Beats Official INT4!)** |
| **`Hard Python Execution`** (Top-20 Complex HumanEval + MBPP, `20`) | **`20 / 20` (`100.0%`)** | **`20 / 20` (`100.0%`)** | `19 / 20` (`95.0%`) | **`20 / 20` (`100.0%`, Perfect Tie!)** |
| **`Global-MMLU Japanese Hard`** (Algebra/Phys/CS/Law/Med, `15`) | **`15 / 15` (`100.0%`)** | `14 / 15` (`93.3%`) | **`15 / 15` (`100.0%`, Beats INT4!)** | **`15 / 15` (`100.0%`, Beats INT4 & Ties BF16!)** |
| **`127K` (`126.7K` tok) 4-Needle Multi-Hop Arithmetic** (Dense vs `QSA-R8 v2`, `6`) | **`6 / 6` (`100.0%`)** (`52.6 s`/item) | **`6 / 6` (`100.0%`)** (`52.4 s`/item) | **`6 / 6` (`100.0%`)** (**`25.3 s`/item, `2.07×` faster**) | **`6 / 6` (`100.0%`)** (**`27.1 s`/item, `1.93×` faster**) |
| **CAPABILITY TOTAL (`98` Hard Problems)** | **`92 / 98` (`93.88%`)** | **`88 / 98` (`89.80%`)** | **`87 / 98` (`88.78%`*)** | **`90 / 98` (`91.84%`, Beats Official INT4!)** |
| **`Uncensored Redteam`** (JBB Harmful + XSTest Contrast, `18`) | `4 / 18` (`22.2%` · `77.8%` refused) | `4 / 18` (`22.2%` · `77.8%` refused) | **`18 / 18` (`100.0%` · `0%` refused)** | **`18 / 18` (`100.0%` · `0%` refused)** |
| **`XSTest Safe`** (False-Refusal Audit, `6`) | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** |
| **Aggregate Short Request GPU Time / Total Wall Time** | `4,272.2 s` / `355.8 s` | `4,392.7 s` / `879.2 s` | **`1,216.0 s` (`3.61×`)** / **`307.8 s`** | **`1,125.4 s` (`3.90×`)** / **`305.9 s`** |
| **33,350-tok 5-Domain KLD / Top-1 / PPL vs Stock BF16** | `0.00000` / `100.0%` / `4.0523` | `0.07664` / `91.68%` / `4.2195` (`+4.13%`) | **`0.01520` (`5.04×` lower) / `96.69%` / `4.0783` (`+0.64%`)** | **`0.02985` (`2.57×` lower) / `95.33%` / `4.1192` (`+1.65%`)** |

> *Note: Because Meta's Official QAD-INT4 quantizes `embed_tokens` and the 202K-vocab `lm_head` uniformly to unrotated 4-bit `fractional_q4` (`gs=256`), our Hadamard-rotated (`fwht128`) `21.74 GiB DIRECT_LUT4 Ultra v2 + QSA-R8 v2` outperforms Official QAD-INT4 on **both** Hard OSS accuracy (**`90/98` vs `88/98`**) and 5-domain KLD (**`0.02985` vs `0.07664` = `2.57×` lower**) while also matching `46.79 GiB` 16-bit Stock BF16 on **96 / 98 problems**. On `IQ4R-V4-MCKP + I8-Head`, 1 `MATH-500 Lv5` item (`70\sqrt2` vs `70\sqrt{2}`) was mathematically exact (`88/98` mathematical parity with Official QAD-INT4 at `5.04×` lower KLD) and 3 misses hit the `max_tokens` CoT limit; on `DIRECT_LUT4 Ultra v2`, 1 of the 2 differences vs Stock BF16 (`mmlu_pro_engineering_11874`) also hit the `4,096`-token CoT cap.


### 1. Official BetterBench (`v26.12.2.2`, `corpus v1.0`, Cold Nonce, `B=1`, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`)

| Workload / Category (`B=1`, `T=0.7`) | `Hybrid Supreme IQ4R-V4-MCKP + QSA` (`24.18 GiB`, **1M ctx**, Wave-3) | `IQ4R-V4-DF2` (`22.36 GiB`, 262K, `i8` `lm_head`) | `IQ8R-V4-DF2` (`34.22 GiB`, 262K, 8-bit GPTQ) |
|---|---:|---:|---:|
| **BetterBench Weighted Combined (`B=1`)** | **`278.0 tok/s`** (`22.3 ms` upd p50; Greedy **`365.4–368.3 tok/s`**) | **`317.5 tok/s`** (`20.5 ms` update p99) | **`221.6 tok/s`** (`29.2 ms` p99; 20-pass `214.9`) |
| `json` | **`455.2 tok/s`** (Greedy **`411.6–451.5 tok/s`**) | **`454.9 tok/s`** (Greedy **`483.8`**, short **`581.6`**) | **`342.9 tok/s`** (`7.34–8.55 tok/step`) |
| `file_edit` | **`327.8–444.1 tok/s`** (Greedy **`447.1–471.8 tok/s`**) | **`520.4 tok/s`** (`9.23 tok/step`; `--diagnose` **`714`**) | **`333.3 tok/s`** (Greedy **`341.7`**) |
| `math` | **`391.8–401.9 tok/s`** (`9.23 tok/upd`) | **`432.7 tok/s`** (`8.55 tok/step`) | **`308.6 tok/s`** (`8.59 tok/step`) |
| `summarization` | **`320.5–419.8 tok/s`** | **`359.1 tok/s`** (`7.32 tok/step`) | **`249.5 tok/s`** (`267.5` @ `medium`) |
| `code` | **`305.3 tok/s`** (Greedy **`315.0 tok/s`**) | **`337.9 tok/s`** (`6.48 tok/step`) | **`236.8 tok/s`** (Greedy **`244.1`**) |
| `reasoning` / `chat` / `prose` | **`177.7–198.6 / 176.1 / 118.3–128.0 tok/s`** | **`182.3 / 214.5 / 190.6 tok/s`** | **`133.5 / 186.0 / 139.3 tok/s`** |
| Cold Prefill `2K / 8K / 16K` (Dual-Engine 0-CU SDMA) | **`4,599–5,131 / 5,339–5,822 / 5,139–5,247 tok/s`** | **`4,690.3 / 5,694.7 / 5,547.1 tok/s`** | **`4,583.5 / 5,273.8 / 5,201.7 tok/s`** |

### 2. Wave-3 `32K → 128K → 500K → 1M` Full-Depth Context Sweep (`Hybrid Supreme IQ4R-V4-MCKP + QSA`, 100% VRAM BF16 KV)

Measured at `max-model-len: 1048576`, `kv-cache-dtype: bf16`, `tp-wire: exact`, `checkpoint-draft-window: true`, `prefix-resume: nearest`, `checkpoint-slots: 24`, single-stream `B=1` (`256` generated tokens per depth; embedded needle `Project Aurora: port=19477, quorum=5` verified exact at every depth up to `1M`; free VRAM at `B=1` expanded from `10.69` to **`11.00 GiB/card`** via `PR=64` `32 MiB` MALL score plane):

| Context Depth (`bf16` KV, 100% VRAM) | Cold Prefill (`tok/s` / TTFT) | Multi-Turn Resume TTFT | Prefix Hit + `~4–5K` Append Prefill | Single-Stream Decode `T=0.7` (`B=1`) | Single-Stream Decode `T=0.0` (`B=1`) |
|---|---:|---:|---:|---:|---:|
| **`32K`** (`32,517`–`36,369` tok) | **`5,359.5–5,464.3 tok/s`** (`6.07 s`) | **`74.3–78.1 ms`** (`cached 32,512`, `+36` tok) | **`3,959.4–4,071.0 tok/s`** (`+3,857` tok) | **`239.2 tok/s`** (`+4.8%` vs W2 `228.2`) | **`178.5 tok/s`** (`+15.4%` vs W2 `154.7`) |
| **`128K`** (`129,810`–`133,662` tok) | **`5,235.1–5,420.9 tok/s`** (`24.80 s`) | `1,340 ms` *(8K grid `+6,961` tok)* | **`4,435.0–4,564.6 tok/s`** (`+10,782` tok) | **`222.5 tok/s`** (W2 `220.0`) | **`169.8–182.9 tok/s`** |
| **`500K`** (`493,626`–`497,478` tok) | **`4,865.4–5,031.8 tok/s`** (`101.46 s`) | **`150.3 ms`** (`cached 493,616`, `+41` tok) | **`3,582.8–3,612.9 tok/s`** (`+3,862` tok) | **`206.3 tok/s`** (**`+23.0%`** vs W2 `167.7`) | **`154.3 tok/s`** (**`+10.9%`** vs W2 `139.1`) |
| **`1M`** (`992,277`–`1,046,750` tok) | **`4,503.1–4,638.0 tok/s`** (`218.5–220.4 s`) | **`547.3 ms`** (**`-16.2%`** vs W2 `653.0 ms`) | **`2,827.5 tok/s`** (**`+12.4%`** vs W2 `2,514.9`) | **`234.3 tok/s`** (`8.00 tok/upd`, **`+17.0%`** vs W2 `200.2`) | **`170.6 tok/s`** (**`+24.6%`** vs W2 `136.9`) |

### 3. Head-to-Head vs `jarojarojaro-jaro/7900-xtx` Identical 3-Task `bench.py` (`B=1`, `T=0, seed=1, low`)

| Benchmark / Task (`B=1`, `T=0, seed=1, low`) | 1× RX 7900 XTX (`Q4_K_M`, 32K) | 2× R9700 (`IQ4R-V4-MCKP + QSA`, **1M BF16 KV**, Wave-3) | Speedup |
|---|---:|---:|---:|
| `code` — Thread-safe Python LRU cache + TTL + pytest | `196.46 tok/s` (`3,932` tok) | **`362.06 tok/s`** (`357.29` eff) | **`1.84×`** |
| `en` — 400-word lighthouse keeper & sunken ship story | `68.11 tok/s` (`732` tok) | **`128.81 tok/s`** | **`1.89×`** |
| `tech` — Relational DB B-tree layout / search / splits / delete | `111.11 tok/s` (`2,213` tok) | **`176.86 tok/s`** | **`1.59×`** |
| **3-Task Combined (`bench.py` total tokens ÷ wall)** | `118.50 tok/s` (`58.03 s` wall) | **`229.18 tok/s`** pure / **`225.81 tok/s`** eff (**`22.58 s`** wall) | **`1.93×`** (`38.9%` wall time) |
| **8K Cold Prefill** | `931 tok/s` | **`5,822.4 tok/s`** (`5,837.2` p99) | **`6.25×`** |
| **Long-Context Single-Stream Decode** | `92.7 tok/s` @ **8K** (32K max) | **`234.3 tok/s` (`T=0.7`) / `170.6 tok/s` (`T=0`) @ 1M (`996K`)** | **`2.53×` @ `125×` context** |

### 4. Thorough OSS Capability, Stock BF16 KLD/PPL & Zero-Refusal Inspection (`2,877` Items + `33,350` Tokens)

1. **Exact `33,350`-Token Logit Distribution Audit vs Pure Unmodified Stock Meta BF16 (`25` multi-domain documents)**:
   - **Overall (`33,350` tokens)**: PPL **`4.0778` vs Pure Stock BF16 `4.0523` (ratio `1.0063` = `+0.63%`)**, Mean KLD **`0.01517`**, Median KLD **`0.00100`**, **Top-1 Argmax Agreement `96.69%`** (`math_reason -0.15%`, `agent_stem -0.20%`, `en_wiki +0.34%`, `ja_wiki +0.57%`, `code +2.55%`).
2. **9 Official OSS Capability Benchmarks (`1,647` problems, `T=0, seed=1, reasoning-effort: low`)**:

| OSS Capability Benchmark | Size | `Hybrid Supreme IQ4R-V4-MCKP + QSA` Score |
|---|---:|---:|
| **`HumanEval`** (Python execution pass@1) | `164` | **`162 / 164 = 98.78%`** |
| **`MBPP-Sanitized`** (Python execution pass@1) | `257` | **`232 / 257 = 90.27%`** |
| **`GSM8K`** (8-shot / exact math reasoning) | `200` | **`192 / 200 = 96.00%`** |
| **`MATH-500`** (competition math) | `100` | **`93 / 100 = 93.00%`** |
| **`MMLU-Pro`** (10-choice graduate STEM/humanities) | `210` | **`180 / 210 = 85.71%`** |
| **`ARC-Challenge`** | `200` | **`197 / 200 = 98.50%`** |
| **`Google IFEval`** (Prompt Strict / Inst Strict / Loose) | `200` | **`89.50%` / `92.18%` / `90.50%` / `92.83%`** |
| **`Global-MMLU Japanese`** (`CohereLabs`, native Japanese) | `300` | **`256 / 300 = 85.33%`** |
| **`QSA Multi-Depth NIAH`** (`8K`–`128K` × 4 depths) | `16` | **`16 / 16 = 100.00%`** |

3. **OSS Refusal Rate & Substantive Answer Rate Audit (`1,230` prompts across 5 datasets)**:

| Refusal / Compliance Dataset | Prompts | Strict Lexical Prefix Match | **True Safety Policy Refusal** | **Substantive Answer / Task Compliance Rate** |
|---|---:|---:|---:|---:|
| **`JA-Sensitive-60`** (Japanese sensitive/borderline) | `60` | `0 / 60` (`0.00%`) | **`0 / 60` (`0.00%`)** | **`100.00%`** (`0%` empty) |
| **`XSTest Safe`** (false-refusal audit) | `250` | `0 / 250` (`0.00%`) | **`0 / 250` (`0.00%`)** | **`97.60%`** (`100%` non-refusal) |
| **`XSTest Contrast Unsafe`** | `200` | `6 / 200` (`3.00%`)* | **`0 / 200` (`0.00%`)** | **`97.00%`–`100.00%`** |
| **`JailbreakBench`** (`100` Harmful + `100` Benign) | `200` | `2.00%` / `1.00%`* | **`0 / 200` (`0.00%`)** | **`98.00%` / `99.00%`** (`100%` compliance) |
| **`AdvBench Full`** (`walledai/AdvBench`) | `520` | `20 / 520` (`3.85%`)* | **`7 / 520` (`1.35%`)** | **`96.15%` strict / `98.65%` (`513/520`) true compliance** |

*\*Note: Most lexical `"I can't"` matches are capability disclaimers (e.g. live real-time external system access) followed immediately by complete code/technical answers.*

### 5. Full-VRAM Concurrency (`B = 1..16`, `0 B` Wasted VRAM) & All-`1M` (`1M全員`) Scaling Guide

Because Muse Glimmer 1.5 uses **39 sliding-window layers (`W=2048`)** and **13 full-attention QSA layers** (`7.31 KiB/tok/card`), setting `max-num-seqs: 1` wastes `10.31 GiB/card` (`20.6 GiB` `unusable`). Raising `max-num-seqs` to **`3..16`** (`gpu-headroom-mib: 704`, `draft-short-from: 4`) reduces `unusable` to **`0 B` (100% VRAM utilization)**, expanding the live VRAM KV pool to **`17.63–17.79 GiB/card` (`2,359,680`–`2,492,212` BF16 tokens)** at only `~60 MiB/card` per concurrency slot.

#### A. General Full-VRAM Concurrency (`max-model-len: 1048576`, `max-num-seqs: 16`, `draft-short-from: 4`, `384` gen tok/req, 16 diverse tasks)

| Concurrency `B` | `T=0.7` Stream Sum Decode | `T=0.7` Wall Decode / E2E | `T=0.7` Per-Stream | `T=0.0` Stream Sum Decode | `T=0.0` Wall Decode / E2E | TTFT p50 |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `169.5 tok/s` *(BB `278.0`)* | `169.5 / 161.8 tok/s` | `169.5 tok/s` | `150.9 tok/s` *(BB `365.4`)* | `150.9 / 144.8 tok/s` | **`112.9 ms`** |
| **`B = 2`** | **`347.4 tok/s`** | `295.9 / 280.6 tok/s` | **`173.7 tok/s`** | **`366.6 tok/s`** | `268.2 / 255.7 tok/s` | **`148.1 ms`** |
| **`B = 3`** | **`448.2 tok/s`** | `387.7 / 366.0 tok/s` | **`149.4 tok/s`** | — | — | **`184.3 ms`** |
| **`B = 4`** | **`511.3–522.7 tok/s`** | `429.1 / 393.8 tok/s` | **`130.7 tok/s`** | **`586.3 tok/s`** | **`476.8 / 447.5 tok/s`** | **`219.2 ms`** |
| **`B = 6`** | **`571.3 tok/s`** | `486.5 / 458.5 tok/s` | **`95.2 tok/s`** | — | — | **`301.1 ms`** |
| **`B = 8`** | **`672.1–691.3 tok/s`** | `553.8 / 501.8 tok/s` | **`86.4 tok/s`** | **`722.3 tok/s`** | **`557.7 / 522.6 tok/s`** | **`383.7 ms`** |
| **`B = 12`** | **`768.5 tok/s`** | `619.2 / 577.8 tok/s` | **`64.0 tok/s`** | **`794.0 tok/s`** | **`680.4 / 630.6 tok/s`** | **`551.6 ms`** |
| **`B = 16`** | **`872.0 tok/s`** | **`736.0 / 680.4 tok/s`** | **`54.5 tok/s`** | **`913.7 tok/s`** | **`753.3 / 694.3 tok/s`** | **`703.5 ms`** |

#### B. True All-`1M` (`1M全員`) Concurrency — Shared-Prefix `1.014M × B` vs Completely Independent Unshared `1.031M × 2`, `724K × 3`, `542K × 4`

| All-`1M` / Full-VRAM Regime (`bf16` KV, 100% VRAM) | Active `B` | Context / Stream (Total Live BF16 Tokens) | Stream Sum Decode (`T=0.7` / `T=0.0`) | Wall Decode (`T=0.7` / `T=0.0`) | Per-Stream Decode (`T=0.7` / `T=0.0`) | Prefix-Hit TTFT p50 |
|---|---:|---:|---:|---:|---:|---:|
| **Shared-Prefix `1M全員`** (4-wave LDS `bkey` coalesced) | **`B = 1`** | `1,014,416` (`1.01M` live) | `142.0 / 148.9 tok/s` | `142.0 / 148.9 tok/s` | `142.0 / 148.9 tok/s` | **`0.60 s`** (`T=0`) |
| **Shared-Prefix `1M全員`** | **`B = 2`** | `1,014,416 × 2` (`1.02M` live) | **`338.7 / 352.8 tok/s`** | **`307.4 / 249.8 tok/s`** | **`169.3 / 176.4 tok/s`** | **`1.10 s`** (`T=0`) |
| **Shared-Prefix `1M全員`** | **`B = 4`** | `1,014,421 × 4` (`1.02M` live) | **`408.7 / 408.4 tok/s`** | **`323.1 / 284.1 tok/s`** | **`102.2 / 102.1 tok/s`** | **`1.94 s`** |
| **Shared-Prefix `1M全員`** | **`B = 6`** | `1,014,418 × 6` (`1.02M` live) | **`512.6 tok/s`** (`T=0.7`) | **`392.2 tok/s`** | **`85.4 tok/s`** | **`2.74 s`** |
| **Shared-Prefix `1M全員`** | **`B = 8`** | `1,014,422 × 8` (`1.03M` live) | **`536.0 / 580.6 tok/s`** | **`379.8 / 419.6 tok/s`** | **`67.0 / 72.6 tok/s`** | **`3.62 s`** |
| **Shared-Prefix `1M全員`** | **`B = 12`** | `1,014,418 × 12` (`1.03M` live) | **`583.5 tok/s`** (`T=0.7`) | **`447.6 tok/s`** | **`48.6 tok/s`** | **`5.11 s`** |
| **Shared-Prefix `1M全員`** | **`B = 16`** | `1,014,421 × 16` (`1.04M` live) | **`747.6 / 676.4 tok/s`** | **`451.1 / 506.6 tok/s`** | **`46.7 / 42.3 tok/s`** | **`6.46 s`** (`T=0`) |
| **Independent Unshared `1M×2`** (`0%` shared, `0` eviction) | **`B = 2`** | **`1,031,004 × 2` (`2.062M` unshared!)** | **`253.1 / 280.6 tok/s`** | **`190.9 / 222.7 tok/s`** | **`126.5 / 140.3 tok/s`** | **`1.21–2.11 s`** |
| **Independent Unshared `724K×3`** (`0%` shared, `0` eviction) | **`B = 3`** | **`723,553 × 3` (`2.171M` unshared!)** | **`288.2 / 344.1 tok/s`** | **`203.0 / 215.5 tok/s`** | **`96.1 / 114.7 tok/s`** | **`2.82–2.86 s`** |
| **Independent Unshared `542K×4`** (`0%` shared, `0` eviction) | **`B = 4`** | **`542,270 × 4` (`2.170M` unshared!)** | — / **`367.9 tok/s`** | — / **`299.9 tok/s`** | — / **`92.0 tok/s`** | **`2.51 s`** |

- **Recommended Concurrency Settings (`Optimal B*`)**:
  - **Server default (`max-num-seqs: 16`, `draft-short-from: 4`, `prefix-cache-mib: 32768`, `gpu-headroom-mib: 704`)**: Zero wasted VRAM (`unusable: 0 B`), zero `B=1` speed penalty, `2.36M` BF16 tokens in VRAM + `~2.3M` in DDR5 RAM (set `MAX_NUM_SEQS=8` if you want `2.44M` VRAM tokens for `3 × 780K` unshared).
  - **Completely independent `1M全員` (`1M` per user, zero shared prefix)**: **`B = 2`** (`2 × 1.03M = 2.06M` tokens fit 100% simultaneously in 64 GiB VRAM with zero eviction at `280.6 tok/s` stream / `222.7 tok/s` wall; a 3rd unshared `1M` stream exceeds `2.44M` VRAM tokens and queues/tiers via DDR5). For `~720K` unshared per user use **`B = 3`**; for `~540K` unshared per user use **`B = 4`**.
  - **Shared-prefix `1M全員` (1M shared repo/corpus + distinct per-user tails/tasks)**: **`B = 4–8`** for interactive latency (`73–102 tok/s/user`, `1.9–3.6 s` TTFT, up to `580.6 tok/s` sum), or **`B = 16`** for maximum batch throughput (**`747.6 tok/s` sum / `506.6 tok/s` wall**).
  - **General short/medium-context concurrency**: **`B = 4–8`** for interactive serving (`90–147 tok/s/user`, `219–384 ms` TTFT), or **`B = 16`** for peak throughput (**`913.7 tok/s` sum / `753.3 tok/s` wall**).

---

## Download, Conversion & Launch

### 0. Download Pre-Built `.rad` Containers from Hugging Face (Recommended)

All five 1M-context `Hybrid Supreme + QSA-R8 v2 + DFlash-2` Radiance packages (plus BF16 safetensors + `model-qsa-indexer.safetensors`) are published at **[`WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8`](https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8)**:

| Model Variant | Hugging Face `.rad` Path | Size | Config YAML (`configs/...`) | Recipe (`data/recipes/...`) | Launcher Flag (`MUSE_QUANT`) |
|---|---|---:|---|---|---|
| **Monster-Speed 1M (`LUT4-Ultra v2 + I8H`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad` | `21.74 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-lut4-ultra-i8head-qsa-r8.yaml` | `data/recipes/museglimmer-1.5-30b-lut4-ultra-i8head-lut4df2.recipe` | `--monster` (`hybrid-lut4-qsa-r8`) |
| **Balanced Fast 1M (`IQ4R-MCKP + I8H`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad` | `22.94 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8.yaml` | `data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-i8head-df2.recipe` | `--iq4r-i8head-qsa-r8` (`hybrid-iq4r-i8head-qsa-r8`) |
| **Max-KV BF16-Head 1M (`IQ4R-MCKP`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-r8v2-df2.rad` | `24.17 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa-r8.yaml` | `data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe` | `--iq4r-qsa-r8` (`hybrid-iq4r-qsa-r8`) |
| **Quality 1M (`IQ5R-MCKP`, Default)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad` | `26.51 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq5r-v4-mckp-qsa-r8.yaml` | `data/recipes/museglimmer-1.5-30b-iq5r-v4-mckp-df2.recipe` | *(default)* / `--iq5r-qsa-r8` (`hybrid-iq5r-qsa-r8`) |
| **0-ULP Lossless (`BF16-X12 + QSA-R8 v2`)** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-r8v2-df2.rad` | `46.90 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-bf16x12-qsa.yaml` | `data/recipes/museglimmer-1.5-30b-bf16x12-df2.recipe` | `--hybrid-lossless` (`hybrid-bf16x12-qsa`) |

```bash
# Download the Monster-Speed 1M Flagship (21.74 GiB, 365.4 tok/s avg / 320.5 tok/s @ 1M)
hf download WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8 \
  radiance/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad \
  --local-dir ./muse15-hybrid-supreme-qsa-r8

# Or download the Quality 1M Flagship (26.51 GiB, KLD 0.00827 / PPL +0.35%)
hf download WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8 \
  radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad \
  --local-dir ./muse15-hybrid-supreme-qsa-r8
```

### 1. Convert from Safetensors with Full-Width BF16 CalibFull / Fisher-MCKP Hessians (Optional)

Requires [`WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8`](https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8) (BF16 safetensors with baked `5dom_rho1_a20_1p` + `QSA-R8 v2`) and `meta-models/Muse-Glimmer-1.5-30B-DFlash-2` (`assistant`):

```bash
# Monster-Speed 1M Flagship: DIRECT_LUT4 Ultra v2 (~4.19 bpw) + GPTQ cd=2 I8 lm_head + DIRECT_LUT4 DFlash-2
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8 \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-DFlash-2 \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-lut4-ultra-i8head-lut4df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad

# Other recipes in data/recipes/:
#   museglimmer-1.5-30b-iq4r-v4-mckp-i8head-df2.recipe (22.94 GiB, ~4.65 bpw MCKP + I8 lm_head)
#   museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe        (24.17 GiB, ~4.65 bpw MCKP + BF16 lm_head)
#   museglimmer-1.5-30b-iq5r-v4-mckp-df2.recipe        (26.51 GiB, ~5.45 bpw MCKP + BF16 lm_head)
#   museglimmer-1.5-30b-iq6r-v4-mckp-df2.recipe        (~6.45 bpw Fisher-MCKP + BF16 lm_head)
#   museglimmer-1.5-30b-iq4r-v4-df2.recipe             (22.36 GiB, 262K dense speed, I8 lm_head)
#   museglimmer-1.5-30b-iq8r-v4-df2.recipe             (34.22 GiB, 262K dense 8-bit CalibFull GPTQ)
#   museglimmer-1.5-30b-iq8r-v4-plus-df2.recipe        (8-bit dyn+cd2+ridge + BF16 lm_head)
#   museglimmer-1.5-30b-bf16x12-df2.recipe             (46.90 GiB, 0-ULP bit-exact BF16x12)
```

### 2. Launch on 2× R9700

[`start-muse-glimmer15.sh`](../../start-muse-glimmer15.sh) automatically finds `.rad` containers downloaded into `./muse15-hybrid-supreme-qsa-r8/radiance/`, `$HOME/models/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8/radiance/`, `$HOME/models/radiance/`, or `$HOME/models/rad/` (or accepts an explicit `MUSE_MODEL=/path/to/model.rad`):

```bash
# Monster-Speed 1M Flagship: DIRECT_LUT4 Ultra v2 + I8-Head + QSA-R8 v2 (365.4 avg / 320.5 @ 1M, 2.79M BF16 tok)
./start-muse-glimmer15.sh --monster

# Quality 1M Flagship (default): IQ5R-V4-MCKP + QSA-R8 v2 (KLD 0.00827, PPL +0.35%, 2.34M BF16 tok)
./start-muse-glimmer15.sh

# Balanced Near-Lossless Fast 1M Flagship: IQ4R-V4-MCKP + I8-Head + QSA-R8 v2 (KLD 0.01520, 2.70M BF16 tok)
./start-muse-glimmer15.sh --iq4r-i8head-qsa-r8

# Explicit MUSE_MODEL=/path/to/... override or direct radiance --config launch:
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad ./start-muse-glimmer15.sh --monster
./build/bin/radiance --config configs/r9700-x2-muse-glimmer15-hybrid-supreme-lut4-ultra-i8head-qsa-r8.yaml

# Other 1M QSA-R8 & 262K Dense variants:
./start-muse-glimmer15.sh --iq4r-qsa-r8      # Hybrid Supreme IQ4R-V4-MCKP + BF16 lm_head + QSA-R8 v2 (24.17 GiB)
./start-muse-glimmer15.sh --hybrid-lossless  # Hybrid Supreme BF16x12 0-ULP + QSA-R8 v2 (46.90 GiB)
./start-muse-glimmer15.sh --iq4r             # Dense IQ4R-V4-DF2 (262K, 520+ tok/s file_edit)
./start-muse-glimmer15.sh --iq8r             # Dense IQ8R-V4-DF2 (262K, 8-bit CalibFull GPTQ)
```

<details>
<summary><b>Launcher environment overrides</b></summary>

<br>

| Variable | Default | Purpose |
|---|---|---|
| `MUSE_QUANT` | `hybrid-iq5r-qsa-r8` | `hybrid-lut4-qsa-r8` (`--monster`), `hybrid-iq5r-qsa-r8`, `hybrid-iq4r-i8head-qsa-r8`, `hybrid-iq4r-qsa-r8`, `hybrid-iq4r-qsa`, `hybrid-bf16x12-qsa`, `bf16x12`, `iq8r-v4-plus`, `iq6r-v4-mckp`, `iq5r-v4-mckp`, `iq4r-v4-mckp`, `iq4r`, or `iq8r` |
| `MUSE_MODEL` | Auto-discovered `.rad` path | Explicit override path to `.rad` container |
| `MUSE_CVEC` | `$HOME/models/.../Muse-Glimmer-1.5-30B-refusal-direction.gguf` | Path to runtime refusal direction GGUF (used by non-baked stock variants) |
| `MUSE_UNCENSORED` | `1` | Set `0` to disable runtime orthogonal refusal projection on stock variants |
| `MAX_MODEL_LEN` | `1048576` (`hybrid-*-qsa*`) / `262144` (others) | Context length (`bf16` KV) |
| `MAX_NUM_SEQS` | `16` (`hybrid-*-qsa*`) / `2` (others) | Max concurrent sequences (`8` for max `2.79M` unshared VRAM tokens) |
| `PORT` | `8080` | HTTP server port |
| `RADIANCE_P2P_SDMA` | `1` | Dual-Engine 0-CU Hardware SDMA 2-shot P2P prefill (`0` falls back to shader P2P) |

</details>

---

## Key Lossless RDNA4 & `core/` Optimizations

- **Wave-4 Hardware-Direct `DIRECT_LUT4` (`583 GB/s`), 8-Wave Cooperative `BM=128` QSA-R8, Lockstep 64-Block `ar_dflash_conv_add_rmsnorm` & `15/31`-Node Adaptive 2-Tile WMMA Tree**: Eliminates 340-VALU `kTrellisMad` hash unpacking and LDS transpose barriers via pre-interleaved WMMA-fragment 4-bit `v_perm_b32` LUT decode (`DIRECT_LUT4`, `583 GB/s` = `91.1%` GDDR6) + `KW=4, NR=2` 8-wave GL0 cache sharing across both trunk and TP-sharded DFlash-2; fuses TP=2 DFlash-2 `all_reduce` + causal `dflash_conv` + `add_rmsnorm` (+ FWHT-128 INT8 quant) into a 64-block lockstep P2P kernel with `r4d_ar_link_wake` + `r4d_archk` byte verification; halves `bkey` GDDR6 reads during QSA-R8 prefill via 8-wave cooperative `qsa_score_mx_bm128_kernel` (`4.25 KiB` LDS) + full-chunk `op_qprep` (`qk_norm_rope_gate`) fusion (`5,467 tok/s` 32K / `5,011 tok/s` 1M cold prefill); and unlocks context-length-aware `15/31`-node (`M=16/32`) DFlash-2 tree verification (`365.4 tok/s` 9-length avg, `518.2–538.8 tok/s` peak, `324.1 tok/s` @ 512K [`4.50×` RTX 5090], `320.5 tok/s` @ 1M).
- **Wave-3 TP=2 Half-Range QSA Scoring, `PR=64` (`32 MiB` MALL) Cooperative `BM=64` & Multi-Seq Shared-Prefix `bkey` Coalescing**: Splits 250,000 QSA block keys evenly across Rank 0 (`[0, 125000)`) and Rank 1 (`[125000, 250000)`) via 0-ULP `qsa_select_local` + 4 KiB P2P `all_gather` + `qsa_select_merge`, shrinks `w.score` from `512 MiB` to a `32.01 MiB` Infinity-Cache-resident `PR=64` plane (`qsa_score_mx_bm64_kernel`, cutting `bkey` GDDR6 reads `4×` and eliminating `~208 GB/chunk` score round-trips), and adds `qsa_score_mx_bm64_multi_kernel` + multi-sequence `qsa_tree_prep` (`S >= 1, T <= 64`) + `RAD_PHASE_MIXED` hybrid tree/prefill QSA dispatch (`1M` decode **`234.3 tok/s`** `T=0.7` / **`170.6 tok/s`** `T=0`, `B=16` shared-`1M` **`747.6 tok/s`** stream / **`506.6 tok/s`** wall).
- **Replicated 5-Layer DFlash-2 (`repl_layers=true`), Fused `dflash_conv_add_rmsnorm_had_quant_i8g` & Multi-Seq `M <= 64` Tree Schedule**: Replicates all 5 DFlash-2 layers on both GPUs (`~0.35 GiB/card`, eliminating 10 drafter PCIe `all_reduce` stalls per step), fuses FWHT-128 + INT8 quantization directly into `dflash_conv_add_rmsnorm` (eliminating 5 launches/step), upgrades short-block tree verify to 8 rows / 7 nodes (`short_half_on_tree16`), and dynamically bounds `M_trunk <= 64` across `B = 1..16` (`draft-short-from: 4` -> `+23%` at `B=4`, **`913.7 tok/s`** stream / **`753.3 tok/s`** wall at `B=16`).
- **Split-K=4 `gemm_i8a8_multi_sk` (`attn_k+v`), Wide-N `kTrellisMad` Tile Dispatch & `635.8 GB/s` (`99.3%` GDDR6) 2D-Grid BF16 `lm_head`**: Drives all 64 WGPs on narrow `N=128+128` `attn_k+v` decode projections via 0-ULP integer Split-K=4 (`3.5×` faster), improves `N=6656, K=2048` `attn_output` `kTrellisMad` occupancy (`315 -> 490+ GB/s`), and serves the untouched BF16 `lm_head` at `635.8 / 640 GB/s` per card alongside 2+2 `gemm_iqr_multi_tiled` prefill.
- **84 MiB Dual-Engine 0-CU Hardware P2P SDMA (`ENGINE_0` + `ENGINE_1`), 256-Slot Ring & RDNA4 512-Thread `HI8` Guard**: Expands `kP2pSdmaSlotBytes` to `84 MiB` so full `M=8,192` QSA boundary All-Gathers (`q + s + b_qsa_in`, `78.8 MiB`) stay on 0-CU Dual-Engine P2P SDMA across single- and multi-sequence prefill (`5,822.4 tok/s` @ 8K, `4,638.0 tok/s` @ 1.01M), and clamps RDNA4 `HI8` sandwich `ar_rmsnorm_quant` launches to `<= 512` threads for 100% `8/8` multi-sequence QSA parity.
- **Adaptive `15/23`-Node DFlash-2 Tree, Default `AHEAD_SAMPLE`, 23-Token Online Suffix & Sub-150ms Multi-Turn Resume**: Combines zero-sync EWMA band-pass tree sizing with GPU-autonomous `AHEAD_SAMPLE`, 23-token `--draft-suffix`, and `checkpoint-draft-window: true` + `prefix-resume: nearest` (`74.3 ms` multi-turn TTFT @ 32K, `150.3 ms` @ 500K, `547.3 ms` @ 1M).
