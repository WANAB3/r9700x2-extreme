# r9700x2-extreme

[English](README.md) | 日本語

**2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2, TP=2）** および **1× R9700（`TP=1`）AVX-512 ハイブリッド MoE** 向けに、**Qwen3.8-Flash-Next IQR-V4（113.32 GiB）**、**Qwen4-35B-A3B-FP8**、**Mistral 5 Nano / `NemoChonk-95B-A7B-Uncensored`（53.44 GiB・100% VRAM 常駐・64K & 1M コンテキスト）**、**DeepSeek-V4.1-Flash-1214 Unbound v2（`UD-IQ1_S` 233 GB / `UD-IQ1_M` 250 GB + DSpark）**、および **Meta Muse Glimmer 1.5 30B Uncensored + 公式 DFlash-2（`IQ8R-V4-DF2` 33.0 GiB / `IQ4R-V4-DF2` 21.1 GiB・100% VRAM 常駐）** を単一コードベースへ全統合し、**完全無劣化**のまま極限まで高速化する RDNA4 最適化フォークです。Flash-Next 向けにはデフォルト（`Lv 0`）を 100% 完全無劣化に維持しつつ、任意スピードプリセット（`Lv 1` / `Lv 2`）も備えています。

> **全統合デフォルトブランチ（`mod/r9700-extreme`、Radiance `v2.9.0` ベース）**:
> - 上記 5 系統のモデル最適化をすべて単一の Radiance `v2.9.0` ブランチへ統合済みです（Flash-Next は `v2.5.0` 比 `5/5` Greedy SHA-256 完全一致、DeepSeek-V4.1 は `10/10` 完全一致、NemoChonk は純粋 BF16 比 PPL 比 `0.9957` で劣化ゼロ）。
> - 過去のスナップショットタグ：`v2.5-fn-freeze`（旧 `v2.5.0` Flash-Next ブランチ）、`v2.9-ds41-freeze`（DeepSeek-V4.1 Wave 6 時点）。

**[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**（`v2.9.0`）をベースとしており、**Apache License 2.0**（[`LICENSE`](LICENSE), [`NOTICE`](NOTICE)）の下で配布されています。Radiance の一般的なドキュメントや他モデル・他 GPU 向け情報については、上流リポジトリまたは [`docs/`](docs/) を参照してください。

## ベンチマーク

2× Radeon AI PRO R9700（`COMPUTE` DPM、無低電圧） · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · `tp=2`、`tp-wire=exact`、`kv-cache-dtype=bf16`、`state-cache-dtype=f32`。

| ワークロード | Stock Radiance 2.4.0 | `r9700x2-extreme`（`Lv 0`, 無劣化） | 向上幅 |
|---|---:|---:|---:|
| Greedy 平均（`T=0.0`, code / prose / jp） | `286.4 tok/s` | **`355.9 tok/s`**（`505.8 / 302.4 / 259.5`） | **`+69.5 tok/s` (+24.3%)** |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 20-seed） | `~293.0 tok/s` | **`345.1 tok/s`**（`495.7 / 277.8 / 261.9`） | **`+52.1 tok/s` (+17.8%)** |
| 反復コード編集 / JSON 編集（`T=0.0`） | `541.1 tok/s` | **`616.6 tok/s`**（`615.6 / 617.6`） | **`+75.5 tok/s` (+14.0%)** |
| 16K / 32K Prefill（`ttft_bench` cold） | `7,988 / 7,945 tok/s` | **`9,288 / 9,255 tok/s`**（TTFT `1.80 s / 3.61 s`；`r6_bench` `9,096 / 9,093`） | **`+1,300 / +1,310 tok/s` (+16.3% / +16.5%)** |
| 短文 49 tok / 16K プリフィックスキャッシュ / 4K TTFT | `50.0 / 335.5 / 508.9 ms` | **`42.0 ms` cold（ウォーム `29.9–30.2 ms`、37 tok `27.9 ms`） / `286.3 ms` / `450.5 ms`**（`9,177 tok/s`） | **`-8.0 / -49.2 / -58.4 ms`** |
| Stock IQR-V4 からの品質劣化 | 基準 | **0.00%**（`5/5` Greedy SHA-256 ビット完全一致） | 完全無劣化 |

ラウンド別の検証ログ・Roofline 物理限界解析・却下した実験の一覧は [`docs/R9700_BENCHMARKS.md`](docs/R9700_BENCHMARKS.md) を参照してください。

> **統合 `v2.9.0` Flash-Next 実機検証結果（`reasoning-effort: medium`, `--expert-pin-top 0.95`, `RADIANCE_AHEAD_SAMPLE=1`）**：`v2.5.0`（`v2.5-fn-freeze`）に対し **`5/5` Greedy SHA-256 ビット完全一致**のまま、Greedy **`345.55 tok/s`**（`492.74 / 287.61 / 256.29`）、Prod20 **`339.54 tok/s`**（`487.79 / 272.90 / 257.94`）、反復コード/JSON 編集 **`605.07 tok/s`**（`603.48 / 606.66`、未改修 `v2.9.0` 比 **`+28.5 tok/s`**）、16K / 32K Cold Prefill **`9,074.0 / 9,052.3 tok/s`**（16K 最速 `1,840.8 ms`、短文 TTFT **`32.0 ms`**、16K ウォームプリフィックス TTFT **`292.3 ms`**、VRAM 常駐ヒット率 `99.78%`）を達成。スクラッチ `0 B` 化した GPU 自律パイプライン `RADIANCE_AHEAD_SAMPLE=1`（`ADV_TRUNK -> Verify -> ADV_SAMPLE_PREP -> Sampler::run_burst -> ADV_ACCEPT`）により **`3,838` ステップが CPU サンプラ介入ゼロ**で実行され、QSA Phase 5A `256 MiB` スコアプレーンタイリング（200K 時に `-137.33 MiB/枚`、1M 時に `-1.75 GiB/枚` の VRAM 削減）および 1M 対応 `qsa_local_wide_kernel` も統合済みです。

### Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored（2× R9700, TP=2, 100% VRAM 常駐, 無劣化 GPTQ+CD1）

2× Radeon AI PRO R9700（計 `64 GiB` VRAM、重み `27.59 GiB/枚` ＋ 65,536 コンテキスト BF16 KV `483 MiB/枚`、ホストオフロード `0 B`） · `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`（総パラメータ `95.2B` / 活性 `A6.7B`: 3 ストリーム Wide Residual、GDP `r=3` × 32 層、NoPE Sparse MQA + Lightning Indexer DSA × 8 層、OCP MXFP4 512 エキスパート top-10 Latent Shortcut MoE × 28 層、同梱 MoE-MTP ドラフター） · [`data/recipes/mistral5-i8g128-bf16x12-gptq.recipe`](data/recipes/mistral5-i8g128-bf16x12-gptq.recipe)。

| ワークロード / 指標 | `spec=0` / 純粋 BF16 基準 | `r9700x2-extreme`（`v2.9.0`, TP=2, 無劣化） | 向上幅 / 検証結果 |
|---|---:|---:|---:|
| 16K / 32K Cold Unique Prefill | `4,200 tok/s`（初期） | **`8,367.2 / 7,934.0 tok/s`**（TTFT `2.30 s / 4.85 s`、`spec=0` 時 `7,972.5`） | **`約 1.99 倍`高速化**（FN 16K `8,105.6` 超え） |
| コード / JSON 編集（`T=0.0`, 420 tok） | `128.20 tok/s`（`spec=0`） | **`503.5–513.3 tok/s`**（`py_refactor 530.9–542.9` / `json_edit 476.6–490.3`） | **`4.00 倍`高速化**（`2/2` SHA-256 完全一致） |
| Greedy 生成平均（`T=0.0`, code / prose / jp） | `125.11 tok/s`（`spec=0`） | **`210.2–214.6 tok/s`**（`code 246.9–263.2` / `prose 198.1–205.6` / `jp 186.0–190.6`） | **`+71.5%` 高速化**（`[THINK]` 推論 `199.1 tok/s`） |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 7×3） | — | **`193.50 tok/s`**（`code 239.72` / `prose 179.89` / `jp 160.87`） | 厳密最大結合トラバーサル検証 |
| ホールドアウト品質検証（純粋 BF16 対比 `12,862` tok） | BF16 PPL `11.5572` | **PPL `11.5074`（比 `0.9957`）** · 中央値 KLD **`0.00367`** · Top-1 一致 **`93.50%`**（数学 `98.10%` / 日本語 `97.88%`） | **PPL 劣化ゼロ** · GPU 単体テスト `26/26 PASS` |

#### 公式 BetterBench 実測（`v26.12.2.2`, `corpus v1.0`, コールド nonce, `T=0.7, top_p=0.95, top_k=20`）

- **Cold Prefill スイープ（`--prefill`、65,536 コンテキスト 100% VRAM 常駐 BF16 KV）**:
  - `2K`（`1,534` tok）: TTFT p50 **`204.4 ms`** · **`7,606.9 tok/s`**（`1% low 7,275.7` / `99% 7,662.3`）
  - `8K`（`5,962` tok）: TTFT p50 **`742.6 ms`** · **`8,104.4 tok/s`**（`1% low 7,355.6` / `99% 8,130.1`）
  - `16K`（`11,990` tok）: TTFT p50 **`1,451.0 ms`** · **`8,258.1 tok/s`**（`1% low 8,251.2` / `99% 8,263.1`）
  - `32K`（`23,730` tok）: TTFT p50 **`2,921.6 ms`** · **`8,122.2 tok/s`**（`1% low 8,066.8` / `99% 8,149.6`）
  - `64K`（`47,626` tok）: TTFT p50 **`6,194.2 ms`** · **`7,695.1 tok/s`**（`1% low 7,667.8` / `99% 7,697.1`）
- **Single-Stream Decode（`--decode`、全 8 カテゴリ × 10 パス計測）**:
  - **直接回答（`reasoning-effort: none`）**: 加重総合中央値 **`215.6 tok/s`**（`TTFT p50 ≈ 39 ms`, `update p99 ≈ 22.0 ms`）— `file_edit` **`269.9`**（`3.91 tok/upd`）· `json` **`267.0`**（`3.50`）· `math` **`218.9`**（`3.31`）· `summarization` **`218.6`**（`3.24`）· `code` **`215.5`**（`3.27`）· `chat` **`207.5`**（`2.46`）· `reasoning` **`192.5`**（`2.37`）· `prose` **`157.3`**（`1.70`）
  - **Thinking 有効（`reasoning-effort: low`）**: 加重総合中央値 **`208.5 tok/s`**（`TTFT p50 ≈ 55 ms`, `update p99 ≈ 21.4 ms`）— `json` **`238.1`** · `file_edit` **`228.3`** · `summarization` **`224.7`** · `math` **`222.1`** · `code` **`214.3`** · `chat` **`189.4`** · `reasoning` **`181.3`** · `prose` **`179.7`**

#### 1M コンテキスト実測（`max-model-len: 1048576`, `kv-cache-dtype: bf16`, [`configs/r9700-x2-nemochonk-1m-lossless.yaml`](configs/r9700-x2-nemochonk-1m-lossless.yaml)）

`1,048,576` トークン分の無劣化 BF16 KV + DSA Index（`11.25 KiB/tok/枚` ＝ FP32 GDP 状態 `32.25 MiB` 込みで `11.28 GiB/枚`）を 100% VRAM 常駐させ、短文時は未使用 KV 枠の最大 `10.62 GiB/枚` を MoE エキスパートへ動的貸与します：
- **1M 設定時の短文（`<1K` tok）**: Greedy 平均 **`192.6 tok/s`**（`code 231.4` / `prose 176.2` / `jp 170.3`）、コード編集 **`385.3 tok/s`**
- **コンテキスト長スイープ（`16K -> 1M`, `T=0.0`、`1,010,267` トークンまで全深度でパスキー完全一致）**:
  - `16K`（`16,441` tok）: 区間 Prefill **`7,886.3 tok/s`**（Cold TTFT `約 2.1 秒`）· Decode **`182.6 tok/s`**（受理率 `60.4%`）
  - `64K`（`65,457` tok）: 区間 Prefill **`7,315.7 tok/s`**（Cold 平均 `7,354.2 tok/s`, TTFT `約 8.9 秒`）· Decode **`148.7 tok/s`**（受理率 `54.2%`）
  - `128K`（`131,645` tok）: 区間 Prefill **`5,730.4 tok/s`**（Cold 平均 `6,361.8 tok/s`, TTFT `約 20.7 秒`）· Decode **`120.9 tok/s`**（受理率 `52.7%`）
  - `256K`（`264,201` tok）: 区間 Prefill **`4,129.4 tok/s`**（Cold 平均 `4,969.4 tok/s`, TTFT `約 53.2 秒`）· Decode **`90.0 tok/s`**（受理率 `58.6%`）
  - `512K`（`529,268` tok）: 区間 Prefill **`2,637.3 tok/s`**（Cold 平均 `3,433.2 tok/s`, TTFT `約 154.2 秒`）· Decode **`58.9 tok/s`**（受理率 `59.4%`）
  - `1M`（`1,010,267` tok）: 区間 `[528K..1.01M]` Prefill **`1,481.5 tok/s`**（0→1M Cold 平均 **`2,114.5 tok/s`**, TTFT `約 477.8 秒`）· Decode **`27.7 tok/s`**（受理率 `51.4%`）

### Meta Muse Glimmer 1.5 30B Uncensored + 公式 DFlash-2（2× R9700, TP=2, 100% VRAM 常駐, CalibFull GPTQ + 15ノード木検証）

2× Radeon AI PRO R9700（計 `64 GiB` VRAM、ホストオフロード `0 B`、`tp=2`、`tp-wire=exact`、非量子化 `bf16` KV キャッシュ：GQA `32:2` ＋ `39/52` 層 SWA-2048 により 2 GPU 合計わずか `13 KiB/token`、128K で `1.63 GiB`・256K で `3.25 GiB`） · `meta-models/Muse-Glimmer-1.5-30B` ＋ 公式 5 層ブロック拡散ドラフター `meta-models/Muse-Glimmer-1.5-30B-assistant`（`DFlash-2`、15ノード最良優先投機ツリー） ＋ 実行時直交拒否方向射影 `alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`（重み無改変・拒否率 `0%`、層間 `ar_rmsnorm_had_quant_i8g` 内へ完全融合） · [`data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe`](data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)（`33.00 GiB`）& [`data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe`](data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)（`21.13 GiB`）。

#### 公式 BetterBench 単一ストリーム（`B=1`）実測（`v26.12.2.2`, `corpus v1.0`, コールド nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`）

| ワークロード / カテゴリ（`B=1`, `T=0.7`） | `IQ8R-V4-DF2`（`group=128` CalibFull GPTQ, `33.00 GiB`） | `IQ4R-V4-DF2`（MAD-Trellis CalibFull GPTQ, `21.13 GiB`） |
|---|---:|---:|
| **BetterBench 加重総合（`B=1` 単一ストリーム）** | **`214.9 tok/s`**（update p99 `28.6 ms`, TTFT p50 `103 ms`） | **`317.5 tok/s`**（update p99 `20.5 ms`, TTFT p50 `111 ms`） |
| `file_edit` | **`283.8 tok/s`**（`7.49 tok/step`） | **`520.4 tok/s`**（`9.23 tok/step`；`--diagnose` **`714 tok/s`**） |
| `math` | **`308.6 tok/s`**（`8.59 tok/step`） | **`432.7 tok/s`**（`8.55 tok/step`） |
| `json` | **`289.9 tok/s`**（`7.37 tok/step`） | **`428.0 tok/s`**（`7.85 tok/step`；`--diagnose` **`648 tok/s`**） |
| `summarization` | **`249.5 tok/s`**（`medium` 時 `267.5`） | **`347.9 tok/s`**（`6.82 tok/step`） |
| `code` | **`236.1 tok/s`**（`6.46 tok/step`） | **`337.9 tok/s`**（`6.48 tok/step`） |
| `chat` | **`186.0 tok/s`**（`medium` 時 `238.9`） | **`214.5 tok/s`**（`4.24 tok/step`） |
| `prose` / `reasoning` | **`137.1 / 133.5 tok/s`**（`--diagnose` ピーク **`561 tok/s`**） | **`190.6 / 182.3 tok/s`**（`--diagnose` `404 / 462 tok/s`） |
| Cold Prefill `2K / 8K / 16K`（`--prefill` & `--diagnose`） | **`4,019.6 / 4,529.9 / 4,800.0 tok/s`**（2レーン `rs_ag` `15/15` 0-ULP 完全一致） | **`4,448.8 / 4,636.4 / 4,825.3 tok/s`**（6K HTTP `5,010.1`） |

> **Muse Glimmer 1.5 & NemoChonk 長文脈向け無劣化 RDNA4 カーネル群**:
> - **`GQA=16` 融合デコード & 15ノード投機ツリー検証**: `r4dchain` 対応の `attn_decode_ghq_h128_gqa16{,w}_bf16kv` および `attn_tree_decode_{,_ghq}_h128_gqa16{,w}_bf16kv` により、全 52 層（SWA `window=2048` 39 層 ＋ Full NoPE 13 層）で Split-KV 結合・`sigmoid(gate) * attn_out`・FWHT-128・INT8 量子化を単一カーネルへ融合（`481` AQL records/step、`IQ4R-V4-DF2` `19.4 ms/step`、`IQ8R-V4-DF2` `27.8 ms/step`）。
> - **`int4` ベクトル化 ＋ `16 KiB` LDS 0-ULP 層間 All-Reduce + Dual-RMSNorm + `cvec` + FWHT-128（`ar_rmsnorm_had_quant_i8g`）**: ローカル `x` のレジスタ保持・Fine-grained P2P 受信の 128-bit `int4` 化・`16 KiB` LDS での post-norm／残差加算／rank-1 拒否方向射影／pre-norm／FWHT-128 INT8 量子化の一括処理により VRAM 往復を最小化（2 GPU セルフテスト `30/30 PASS`）。Prefill では後半 PCIe 転送量を半減する 2-shot INT8+Scale All-Gather（`ar_rs_sandwich_quant_ag_i8g_kernel`）および 2レーンピンポン `step_pipelined`（`15/15` トークン完全一致）を実装。
> - **NemoChonk 階層型 QSA-DSA（`libr4d/r4d_mistral5.hip`）**: 16 キー単位の厳密上界（max-pool）粗選別＋厳密 top-2048 Lightning Indexer により、512K Decode Tree（`M=6`）を **`7.47 倍`**（`2.28 -> 0.305 ms/call`、不一致 `0/12,288`）、512K Prefill を **`2.12 倍`**高速化（実機単体テスト `29/29 PASS`）。

### DeepSeek-V4.1-Flash-1214（2× R9700, TP=2, 完全無劣化）

2× Radeon AI PRO R9700（`COMPUTE` DPM、無低電圧、VRAM 64 GiB）· Ryzen 9 9950X3D · 128 GiB DDR5-5600 · PCIe Gen5 x8/x8 · Gen5 NVMe（103 GiB ディスク Engram）· `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `placement=expert_tiered`, `copyless-residents=true`, `dspark-walk=on`（`UD-IQ1_S` + Piecrust rank-2 + コンパクト `IQ3_XXS`/`Q5_K` DSpark、計 233 GB）。

| ワークロード | `v2.9.0` クリーン基準（`4a29f624`） | `r9700x2-extreme` Wave 6 最終（統一 16K 設定） | 向上幅 |
|---|---:|---:|---:|
| W5 Prod20 平均（`T=0.6, p=0.95`, 5 タスク × 4 シード） | — | **`120.77 tok/s`**（`E2E 106.85`、中央値 **`115.05`**、`seed=101` 平均 **`125.07`**；edit `149.72` / math `131.38` / jp `116.50` / code `107.34` / prose `98.92`） | **Wave 5 (`106.11`) 比 `+14.66 tok/s`** |
| W5 Greedy（`T=0.0`, 256 tok, 5 タスク） | `67.29 tok/s`（`42.8 ms/step`） | **`110.04 tok/s`**（`E2E 96.65`；math `114.42` / edit `112.22` / jp `110.86` / code `110.19` / prose `102.49`） | **`+42.75 tok/s` (+63.5%)** |
| 16K ユニークプレフィル（`15,998 tok`, コールド, `EV-100000` 正答） | — | **`5,739.9 tok/s`**（`TTFT 2.79 秒`；`18K-rep` `20,620 tok` も **`3,770.8 tok/s`**, `5.47 秒`, `OK` 正答） | **単一設定で両立** |
| 品質・数値整合性 | 基準 | **厳密整数 BF16 WMMA**（`IQ2_XS`/`IQ2_S` 含め `1,039,170/1,039,170` PASS）· **`10/10` SHA-256 ビット完全一致**（W5 `5/5` + W6 `5/5`）· **`4/4` `DET4` 16K 完全決定性**（対数確率差 `0.000000`）· 静的 VRAM `3.83 GiB/card` | 100% 完全無劣化 |

> **Wave 7 `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (v2) アップグレード**（`tools/patch_unbound_ds41.hip` による容量追加ゼロのインプレース GPU Dual-RTN 適用［`UD-IQ1_S` / `UD-IQ1_M` 両対応］＋リクエスト温度別 DSpark 最適打ち切り `RADIANCE_DSPARK_AUTO_TEMP=1` ＋ `5.8 GiB` DDR5 Engram `RowCache` `RADIANCE_ENGRAM_CACHE_BITS=23` ＋ Prefill 直後の 0ms 即時 VRAM アリーナ再貸出）: W5 Greedy 平均 **`113.42 tok/s`**（`E2E 98.66`；`math` **`126.89`** / `edit` **`114.40`** / `prose` **`112.74`** / `jp` `108.73` / `code` `104.35`、**`spec=0` と `5/5` SHA-256 ビット完全一致**）、W5 Prod20 平均 **`120.38 tok/s`**（`seed=303` **`122.74`**、`math` 平均 **`148.16`**［ピーク **`159.5 tok/s`**］/ `edit` `145.17`）、未学習 6タスク Warm Greedy **`100.64 tok/s`**（`rust 112.01 / math 110.88`）、Unbound 公式 `T=1.0` 平均 **`75.67 tok/s`**（最大 `86.28`、拒否 `0%`・説教注釈 `0%`・ループ `0%`）、16K Warm Engram RAM プレフィル **`5,685.3 tok/s`**（デコード後 `+536 tok/s`）。

> **`UD-IQ1_M`（`IQ2_XS` / `IQ2_S` 完全無劣化 RDNA4 WMMA・ディスクスピル 0）**（MoE 重み `+15.8 GiB`, `host-pool-mib=96000`, `copyless-residents=false`, NVMe Engram）: W5 Prod20 **`99.15 tok/s`**（`seed=303` `103.50`, `math 117.1` / `edit 113.4` / `jp 95.2`）、W5 Greedy **`87.63 tok/s`**、Unseen 6 タスク warm Greedy **`89.19 tok/s`**（`6/6` cold↔warm SHA-256 一致）、W6 Chat **`84.40 / 88.18 tok/s`**、16K ユニークプレフィル **`2,856.0 tok/s`**（`5.60 秒`、prefill staging ring なし）；`6,773` VRAM スロット/カード（常駐率 `43.0%`、routed hit `83.2%`）。

### 1× R9700（TP=1）完全無劣化 AVX-512 ハイブリッド MoE

1× Radeon AI PRO R9700（32 GiB VRAM、GPU 0 単体）· Ryzen 9 9950X3D（AVX-512）· 128 GiB DDR5-5600 · PCIe 5.0 x8 · `tp=1`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `placement=expert_tiered`, `host-pool-mib=42500`, `expert-pin-top=0.35`。

| ワークロード | `r9700x2-extreme`（`1× R9700`, `Lv 0` 完全無劣化） |
|---|---:|
| 汎用 Greedy 平均（`T=0.0`） | **`142.5 tok/s`**（`v2.5.0`；`140.5` 基準時の内訳 code `157.4` / prose `136.6` / jp `127.6`） |
| 汎用 Sampled 平均（`T=0.6, p=0.95, k=20`） | **`148.3 tok/s`**（`v2.5.0`；`145.2` 基準時の内訳 code `160.4` / jp `129.9`） |
| コード／JSON 編集 Greedy（`T=0.0`, `py_refactor / json_copy`） | **`172.7 tok/s`**（`138.5 / 206.9`） |
| 4K / 16K Prefill | **`1,571 / 2,520 tok/s`** |
| 標準 IQR-V4 に対する品質劣化 | **完全無劣化**（厳密 BF16 KV・FP32 GDN 状態・全 top-10 MoE・全 QSA `qsa=2051`・厳密 `draft-coupling: on`） |

ホスト RAM 側（PCIe コールド）のルーテッドエキスパートを GPU からの PCIe 読み込み（`25%`）と AVX-512 CPU スレッドプール（`75%`、`libr4d/r4d_moe_cpu_hybrid.cpp`）に並列分割（`RADIANCE_CPU_HYBRID_MOE=2`, `RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25`, `RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25`）し、`TP=1` で既定有効の `R4D_MOE_IQR_NOSTRADDLE`（PCIe 越しのエキスパート重複読み込み排除）および `RADIANCE_HEAT_PROFILE_PRIOR=8` と組み合わせて高速化しています。

### 任意スピードプリセット（軽微な劣化許容: Lv 1 / Lv 2）

軽微な品質緩和を許容できる場合、オプトインの `Lv 1`（バランス）および `Lv 2`（最大速度）プリセットにより、4 つのデコード／Prefill 高速化レバーを組み合わせてさらに引き上げられます。デフォルトの `Lv 0` は 100% ビット完全一致（`5/5` Greedy SHA-256）のまま影響を受けません。

| 指標 | `Lv 0`（完全無劣化・デフォルト） | `Lv 1`（バランス） | `Lv 2`（最大速度） |
|---|---:|---:|---:|
| 16K Prefill（`ttft_bench` cold） | `1795.2 ms`（`9,322.5 tok/s`） | **`1694.4 ms`**（`9,877.2 tok/s`） | **`1665.9 ms`**（`10,047.9 tok/s`） |
| 32K Prefill（`ttft_bench` cold） | `3590.6 ms`（`9,289.5 tok/s`） | **`3375.4 ms`**（`9,882.2 tok/s`） | **`3337.4 ms`**（`9,995.6 tok/s`） |
| Greedy 平均（`T=0.0`, code / prose / jp） | `358.2 tok/s`（`509.2 / 304.4 / 261.1`） | **`382.5 tok/s`**（`558.5 / 318.3 / 270.6`, **+6.8%**） | **`393.7 tok/s`**（`586.1 / 305.9 / 289.1`, **+9.9%**） |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 20-seed, code / prose / jp） | `347.1 tok/s`（`498.9 / 279.4 / 263.0`） | **`377.9 tok/s`**（`543.2 / 311.9 / 278.6`, **+8.9%**） | **`383.7 tok/s`**（`557.5 / 297.9 / 295.8`, **+10.6%**） |
| 反復コード編集 / JSON 編集（`T=0.0`, `py_refactor / json_copy`） | `620.0 tok/s`（`618.9 / 621.0`） | **`672.3 tok/s`**（`661.9 / 682.7`, **+8.4%**） | **`693.2 tok/s`**（`681.8 / 704.7`, **+11.8%**） |
| 32K Prefill 直後のコードデコード（`T=0.0`） | `399.9 tok/s` | **`421.4 tok/s`**（**+5.4%**） | **`433.0 tok/s`**（**+8.3%**） |
| デコードステップ周期（`d=9`） | `16.17 ms` | **`14.46 ms`**（**-10.6%**） | **`13.56 ms`**（**-16.1%**） |
| Greedy SHA-256（5 プロンプト） | **`5/5`**（ビット完全一致） | `2/5` | `2/5` |
| Python `LRUCache`（`OrderedDict` 禁止・実行テスト） | `EXEC_PASS` | **`EXEC_PASS`**（`522.8 tok/s`） | **`EXEC_PASS`**（`528.4 tok/s`） |
| 算数計算（定価 `4,500` / 税込 `4,950`） | `PASS` | **`PASS`**（`378.3 tok/s`） | **`PASS`**（`408.0 tok/s`） |
| 日本語解説品質（`T=0.0` / `T=0.6`） | 自然・正確 | 自然・正確 | 自然・正確 |

> 初期版（Round 15: 旧 Lv 1 `greedy 356.3 / prod20 361.6 / edit_g 617.9`、旧 Lv 2 `greedy 365.1 / prod20 364.2 / edit_g 614.1`）と比較すると、**新 Lv 1** は品質を保ったまま旧 Lv 2 をすべてのデコード指標で上回り、**新 Lv 2** はコード **`586.1 tok/s`**・JSON コピー **`704.7 tok/s`**・16K Prefill **`10,047.9 tok/s`** に到達しています。

#### プリセット設定一覧

| パラメータ | `Lv 0`（デフォルト・無劣化） | `Lv 1`（バランス） | `Lv 2`（最大速度） |
|---|---|---|---|
| `tp-wire` | `exact` | `wht6` | `wht6` |
| `kv-cache-dtype` | `bf16` | `bf16` *（R9700 では `i8` KV の方が低速）* | `bf16` |
| `draft-depth-stop` / `draft-depth-stop-greedy` | `0.78 / 0.75` | `0.58 / 0.58` | `0.42 / 0.42` |
| `RADIANCE_VERIFY_TOL` / `RADIANCE_VERIFY_ENTROPY` | 未設定（`0`） | `0.45` / `1` | `0.65` / `1` |
| `RADIANCE_QSA_TOPK` | `512`（デフォルト） | `256` | `128` |
| `RADIANCE_MOE_PRUNE` | 未設定 | `7,9,0.02,0.095` | `6,8,0.025,0.12` |
| `RADIANCE_MTP_MOE_TOPK` | `10`（デフォルト） | `6` | `5` |
| `RADIANCE_DRAFT_HEAD_VOCAB` | 未設定 | `bal:49152`（98,304 語・30 MiB/rank） | `bal:32768`（65,536 語・20 MiB/rank） |
| `RADIANCE_MTP_TREE` | `rheo:w=2,b=8,d=2,bq=0.20,fq=0.55` | `rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=1027` | `rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=515` |

## 主な変更点

- **RDNA4（`gfx1201`）Prefill & TTFT カーネル**: 8×32-dim V チャンク分割・回転 int8 融合エピローグを備えたゼロスピル `W=1, KPF=2` QSA スパース Prefill Attention（`r4dchain_attn_sparse_prefill_ghq`, `2.33×` 高速化）、事前スウィズル `udec`＋WHT int8 量子化融合の PF4 `hc_read`（`rows >= 1024` 向け `RT=64` タイリング `hc_up_mix_pf4_kernel`）・`RT=32` down GEMM・`float4` split-K reduce・未使用プレーン `pq`/`ps` 除去、ループ内スピル 0 化の `gdn_chunk_scan`（`1.25×` 高速化）、融合 op `gdn_gated_rmsnorm_had_quant_i8g`（`1.47×` 高速化）、`gemm_i8a8` Prefill `R4D_WAVES` 最適化・`IqrPre::begin` ストリーミング化、4 ストリーム並列 `ar_hc_write`・`K=10` gather バッチ化・マルチブロック `gather_inv`（`3.31×` 高速化）、`mtp_prefill_gemm_kernel`（`1.22×` 高速化）・`gemm_bf16_nt`・`qsa_select_bf16`（`-5.0%`）の LDS 専用バリア化と `sched_group_barrier` 調整、さらに `tok_end_` 完了直後に adaptive MTP ドラフト待機より先んじて Prefill 先頭トークンを SSE へ即時送出する `early_push_prefill`（短文 TTFT コールド `-8.0 ms` / ウォーム 30 ms 未満）。
- **RDNA4（`gfx1201`）デコードカーネル & `r4dchain`**: `TrellisMad` 復号の直接 LDS ストリーミング（`iqr_m16` / `moe_iqr`、Prefill spill `0 B`）、`hc_read_g_down`（`RG>=7`）での `s_red`/`sN` LDS エイリアシング、`VS=2` ベクトル化 GDN 畳み込み再帰デコード（64 CU 上で 48 WG、トークンループ内バリア 0 回）、ゼロスピル Router scatter（`sort_place` 展開で `48 B -> 0 B`）、ゼロ LDS `M==1` 行列ベクトル積（`w2a8`, `mtp_enter`）、`hc_read` / `moe_iqr` / `gemm_iqr` / `gemm_i8a8` / `gdn` 全体での LDS 専用バリア化、ゼロスピル Paged Attention、レジスタキャッシュ付き 2-rank exact All-Reduce、MALL フラッシュを起こさない `SCOPE_SYS` 転送・リードバック。
- **投機的デコード**: 厳密な RheoSampling 検証を伴うゼロ同期・末尾接ぎ木シリアル MTP ツリー、経路ベースの動的深さ調整（`max=9`）、連続一致ゲート付き 2 倍先読みサフィックスドラフト。
- **オプトイン高速化プリセット & デコードレバー（`Lv 0` では完全無影響）**:
  - バッチ認識・動的 MoE エキスパート枝刈り（`RADIANCE_MOE_PRUNE`, `libr4d/r4d_moe.hip`）: 複数トークンが共有するエキスパート（`freq >= 2`）は追加 DRAM コスト 0 で保持し、低重みの単独テールエキスパートのみ削減・決定的に再正規化（TP=2 ランク間完全一致、追加 LDS 0）。
  - ターゲットモデル無劣化のドラフター専用最適化: ドラフター（`M == 1`）限定の MoE `top_k` 上限（`RADIANCE_MTP_MOE_TOPK`）＋ Infinity Cache 常駐のクロスランク均衡ドラフト語彙ショートリスト（`RADIANCE_DRAFT_HEAD_VOCAB=bal:<N>`）。
  - エントロピー連動の検証許容幅（`RADIANCE_VERIFY_TOL` + `RADIANCE_VERIFY_ENTROPY=1`, `abi/rad_mtp_traversal.h`, `plugin/spechub/spechub.{h,hip}`, `core/sample/sampler.cpp`）: 高確信度トークン（`p1 >= 0.85`：コード構文・数値・固有名詞）では許容幅を `0.50×` に厳格化し、迷いやすい箇所（`p1 <= 0.60`）でのみ緩和。あわせて `libr4d/r4d_sample_stages_f32.hip` に 1 パス `k=2..4` レジスタ高速パスを追加。
  - 実行時 QSA top-k 上書き（`RADIANCE_QSA_TOPK`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`）および Greedy + Sampled 投機ツリー（`gtree=1`、`core/engine_draft.cpp` の `serial_graft_st_u_` 初期化漏れ修正を含む）。
- **VRAM & ランタイム**: ホスト RAM 上の `token_embd.weight` 複製（追加 VRAM 0 で `op_embed_ar` を完全削除）、使用頻度プロファイル順の起動時貸出スロット先読み、Prefill 後の高速なアリーナ再貸出、デコード / MTP バッチ転送の圧縮、PLE gather の直接 VRAM 書き出し。
- **DeepSeek-V4.1-Flash-1214 & `v2.9.0` RDNA4 高速化（Waves 1–6、統一 16K デコード＋プレフィル）**: Wave 6 で無劣化プレフィル＆デコード最適化群を追加（`r4d_ds41_ggml_moe_pf.hip` 協調 LDS `IQ1_S`/`IQ2_XXS` WMMA＋融合 SwiGLU、`r4d_ds41_ggml.hip` `40 MiB` 適正スクラッチ BF16 展開密 GEMM＋融合 RoPE/G4/SwiGLU、`r4d_ar_mhc_pcn.hip` リプレイ安全なデバイス常駐カウンタ付き 2-rank パイプライン `PC2`＋`OB_PC2` オーバーラップ、`r4d_ds41_sparse.hip` 2-query `index_score_wm_2q`＋データレース解消済み 2-pass BF16 `index_topk`＋融合 `attn_sparse_sink_o_f`、`gen_glm.hip` Ozaki 3 項 FP32 WMMA、厳密因果ライトコーン枝刈り `TAIL_CONE`（`CONE_MIN_OUT=768`）＋`DSP_TAIL`、KV ウィンドウ貸出 `kLendKVWin`、2D ハザード追跡 `HAZ_2D`、早期 AQL テープリング、`SCR=0` 化 `mix_split_finish_kernel`、`DSPARK_CUTOFF=0.68 / temp=1.0`）。Waves 1–5 の基盤: TP=2 GGML エキスパート分割（`gg_split`）、`Q5_K`/`Q6_K`（`MR=2/4/6/8`）および MoE `IQ1_S`/`IQ2_XXS`/`IQ3_XXS` 向け厳密整数 BF16 WMMA カーネル（`iqw_moe_sa` ＋ 5-wave `K=1280` `iqw_moe_k5` の半 LDS `M8` & `s_pass[64]` 最適化）、`engram_kv` / `dspark.fc` / `dspark.markov_w2` の TP=2 分割と `dspark.markov_w1` の RAM 配置（静的 VRAM `-120.5 MiB/card` 削減でエキスパートスラブ拡張）、DSpark 込みの `kTrimRouteTable`（`STEP_TRIM=7`）、`dspark_walk_step` の `SINGLE_SEQ`＋LDS `form=1` 化、DSpark・最終 mHC/AR 融合パス、既定有効の `RADIANCE_DS41_CHAIN`（AQL チェーニング率 `97.6%`）、AVX-512 並列 Engram ギャザー（`kParM = 16`）、無劣化 DSpark 動的打ち切り（`tau=0.720, min=1`, `RADIANCE_DSPARK_CUTOFF=0` で無効化可）、および低 DMA ヒートムーバー調整（`MOVES=3, HYST=2.60, MIN_GAIN=5.00, SHADOW=2`）。
- **GPU 側 `advance.hip` サンプル準備 & バースト記録（`91fe7626`）**: AQL チェーン化 `ADV_SAMPLE_PREP` カーネル（`SamplePrepArgs <= 768 B`）、EOG/`stop_pos` ラッチ付き `StepBurstRec` バースト記録、シリアル MTP ドラフト周回 `rd >= 2` 向け標準有効の `Sampler::run_greedy` H2D スキップ、およびオプトインの `RADIANCE_AHEAD_SAMPLE=1`（ゼロ H2D `Sampler::run_burst` 検証チェーニング）。
- **設定 & OS チューニング補助**: 無劣化設定ファイル [`configs/r9700-x2-ds41-uncensored-lossless.yaml`](configs/r9700-x2-ds41-uncensored-lossless.yaml)・[`configs/r9700-x2-flashnext-lossless.yaml`](configs/r9700-x2-flashnext-lossless.yaml) と可逆な Linux OS チューニングスクリプト [`scripts/tune-os-r9700.sh`](scripts/tune-os-r9700.sh) を同梱。

## クイックスタート

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# gfx1201（Radeon AI PRO R9700）向けにビルド
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# 任意：無劣化 Linux OS チューニング（GPU 低電圧なし、--revert で復元可能）
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# configs/r9700-x2-flashnext-lossless.yaml 内のモデルパスを編集して起動（Lv 0・完全無劣化）
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

### スピードプリセットの切り替え（`Lv 0` / `Lv 1` / `Lv 2`）

ローカル起動スクリプトを使う場合:

```bash
./start-flashnext-rad.sh --lv 0   # 完全無劣化（デフォルト）
./start-flashnext-rad.sh --lv 1   # バランス高速化
./start-flashnext-rad.sh --lv 2   # 最大高速化
# または環境変数でも指定可能: RADIANCE_LV=1 ./start-flashnext-rad.sh
```

`radiance` を直接起動する場合（`configs/r9700-x2-flashnext-lossless.yaml` を複製して `tp-wire: wht6`、および `draft-depth-stop` / `draft-depth-stop-greedy` を `Lv 1` は `0.58`、`Lv 2` は `0.42` に変更して環境変数を指定）:

```bash
# 例：Lv 1（バランス）— 以下の環境変数を解除し tp-wire: exact に戻すと完全無劣化の Lv 0 に戻ります
export RADIANCE_VERIFY_TOL=0.45
export RADIANCE_VERIFY_ENTROPY=1
export RADIANCE_QSA_TOPK=256
export RADIANCE_MOE_PRUNE="7,9,0.02,0.095"
export RADIANCE_MTP_MOE_TOPK=6
export RADIANCE_DRAFT_HEAD_VOCAB="bal:49152"
export RADIANCE_MTP_TREE="rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=1027"
./build/bin/radiance --config /path/to/your-lv1.yaml
```

### 1× R9700（TP=1）での Flash-Next 起動

```bash
# configs/r9700-x1-flashnext-lossless.yaml 内の model と expert-profile パスを編集して起動（GPU 0 単体）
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

### 2× R9700 での Qwen4-35B-A3B-FP8

公式スナップショット [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)（トークナイザ一式を含む）を使用します。個別の FP8 エキスパートと FP32 ブロックスケール、共有スケール付き FP8 n-gram テーブル、ネイティブ MTP 重みはチェックポイントにそのまま含まれるため、Flash-Next 用のレシピやドラフター、エキスパートプロファイル、スピードプリセットは流用せずに変換してください。

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9
```

末尾の 3 つのサイズ指定は変換グラフの検証用であり、実行時の上限ではありません。[`configs/r9700-x2-qwen4-35b-fp8.yaml`](configs/r9700-x2-qwen4-35b-fp8.yaml) の `model:` に生成した `.rad` を設定し、`RADIANCE_API_KEY` を設定した上で、Flash-Next の `Lv 1` / `Lv 2` 環境変数が入っていないシェルから `build/bin/radiance --config` で起動してください。元の FP8 チェックポイント・厳密な TP 通信・BF16 KV キャッシュ・FP32 再帰状態を基準に動作し、GQA8 は 4 トークンページ、20B パラメータの n-gram テーブルはホスト RAM に配置されます。

### 2× R9700 での DeepSeek-V4.1-Flash-1214

**`UD-IQ1_S`**（233 GB、Prod20 **`120.77 tok/s`** / 16K プレフィル **`5,739.9 tok/s`**）と **`UD-IQ1_M`**（250 GB、完全無劣化 `IQ2_XS`/`IQ2_S` RDNA4 WMMA、Prod20 **`99.15 tok/s`** / 16K プレフィル **`2,856.0 tok/s`**、128 GiB RAM で SSD スピルなし）の両方に対応しています。

[`configs/r9700-x2-ds41-uncensored-lossless.yaml`](configs/r9700-x2-ds41-uncensored-lossless.yaml) 内の `model:`（および任意の `expert-profile:`）を編集し、Calm ヒートムーバー・ステップトリム環境変数を指定して起動します（Wave 1–6 の RDNA4 カーネル、`gg_split`、`DS41_CHAIN`、`IQ2_XS`/`IQ2_S` WMMA、DSpark 動的打ち切りはすべてデフォルト有効です）:

- **`UD-IQ1_M` を使う場合**：`host-pool-mib: 96000`・`copyless-residents: false` に変更してください（64 GiB VRAM + 96 GiB RAM に SSD スピルなしで収まります）。
- **NVMe 低遅延チューニング（ディスク Engram 向け・任意）**：NVMe の APST 省電力を無効化すると Engram 読み込みレイテンシが安定します（`echo 0 | sudo tee /sys/module/nvme_core/parameters/default_ps_max_latency_us` と `echo on | sudo tee /sys/class/nvme/nvme*/power/control`）。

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

### 2× R9700 での Mistral 5 Nano（`NemoChonk-95B-A7B-Uncensored`）

```bash
# 1. HF チェックポイント（BF16 トランク＋OCP MXFP4 エキスパート）を master .rad に変換
./build/bin/rad-convert \
  --input /path/to/NemoChonk-Nano-95B-A7B-Uncensored \
  --output /path/to/nemochonk-95b-uncensored-bf16-master.rad

# 2. 119K トークンの純粋 BF16 RADGRAM2 ヘシアンから 53.44 GiB 無劣化 GPTQ+CD1 コンテナを生成
CALIB=/path/to/radgram2_dir ./build/bin/rad-convert \
  --input /path/to/nemochonk-95b-uncensored-bf16-master.rad \
  --recipe data/recipes/mistral5-i8g128-bf16x12-gptq.recipe \
  --output /path/to/nemochonk-95b-uncensored-i8g128.rad

# 3. 起動（2× R9700 に 100% VRAM 常駐・64K BF16 コンテキスト。1M の場合は引数に configs/r9700-x2-nemochonk-1m-lossless.yaml を指定）
NEMOCHONK_MODEL=/path/to/nemochonk-95b-uncensored-i8g128.rad ./start-nemochonk.sh
```

### 2× R9700 での Meta Muse Glimmer 1.5 30B Uncensored（`IQ8R-V4-DF2` / `IQ4R-V4-DF2`）

```bash
# 1. 全幅 BF16 CalibFull ヘシアンを用いて IQ8R-V4-DF2（33.00 GiB）または IQ4R-V4-DF2（21.13 GiB）へ変換
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad

# 2. 起動（2x R9700 100% VRAM 常駐・262K BF16 KV・実行時直交拒否方向射影 ON）
./start-muse-glimmer15.sh          # IQ8R-V4-DF2（デフォルト・8-bit 無劣化 GPTQ）
./start-muse-glimmer15.sh --iq4r   # IQ4R-V4-DF2（単一ストリーム最高速・file_edit 520+ tok/s）
```

## ライセンスと謝辞

**Apache License 2.0** の下でライセンスされています — 詳細は [`LICENSE`](LICENSE) および [`NOTICE`](NOTICE)（Copyright 2026 Deadcode and the radiance contributors、上流リポジトリ：[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)）を参照してください。
