# Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored（`GPTQ+CD1`, 53.44 GiB）

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/NEMOCHONK.md) | **日本語**

**2× AMD Radeon AI PRO R9700（計 `64 GiB` VRAM、ホストオフロード `0 B`）** 上で **64K・1M のどちらの非量子化 BF16 コンテキストでも 100% VRAM 常駐**する無劣化構成です。
アーキテクチャは `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`（総 `95.2B` / 活性 `6.7B`：3-stream Wide Residual、32 GDP `r=3` ブロック、8 NoPE Sparse MQA ＋ Lightning Indexer DSA ブロック、28 OCP MXFP4 512 エキスパート top-10 Latent Shortcut MoE ブロック、同梱 MoE-MTP ドラフター）で、純粋 BF16 RADGRAM2 ヘシアンと [`data/recipes/mistral5-i8g128-bf16x12-gptq.recipe`](../../../data/recipes/mistral5-i8g128-bf16x12-gptq.recipe) により変換しています。

---

## ベンチマーク（2× R9700, TP=2, 完全無劣化）

重み `27.59 GiB/枚`（計 `53.44 GiB`）＋ 65,536 コンテキスト BF16 KV `483 MiB/枚`（ホストオフロード `0 B`）。

### コアスループット ＆ 品質整合性

| ワークロード / 指標 | `spec=0` / 純粋 BF16 基準 | `r9700x2-extreme`（`v2.9.0`, TP=2, 無劣化） | 向上幅 / 検証 |
|---|---:|---:|---:|
| 16K / 32K Cold ユニーク Prefill | `4,200 tok/s`（初期値） | **`8,367.2 / 7,934.0 tok/s`**（TTFT `2.30 s / 4.85 s`；`spec=0` 時 `7,972.5`） | **`約 1.99 倍`**（FN 16K `8,105.6` を超過） |
| コード / JSON 編集（`T=0.0`, 420 tok） | `128.20 tok/s`（`spec=0`） | **`503.5–513.3 tok/s`**（`py_refactor 530.9–542.9` / `json_edit 476.6–490.3`） | **`4.00 倍`**（`2/2` SHA-256 完全一致） |
| Greedy 生成平均（`T=0.0`, code / prose / jp） | `125.11 tok/s`（`spec=0`） | **`210.2–214.6 tok/s`**（`code 246.9–263.2` / `prose 198.1–205.6` / `jp 186.0–190.6`） | **`+71.5%`**（`[THINK]` 推論 `199.1 tok/s`） |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 7×3） | — | **`193.50 tok/s`**（`code 239.72` / `prose 179.89` / `jp 160.87`） | 厳密最大結合トラバーサル検証 |
| ホールドアウト品質検証（純粋 BF16 対比 `12,862` tok） | BF16 PPL `11.5572` | **PPL `11.5074`（比 `0.9957`）** · 中央値 KLD **`0.00367`** · Top-1 **`93.50%`**（数学 `98.10%` / 日本語 `97.88%`） | **PPL 劣化ゼロ** · GPU テスト `29/29 PASS` |

### 公式 BetterBench 実測（`v26.12.2.2`, `corpus v1.0`, コールド nonce, `T=0.7, top_p=0.95, top_k=20`）

#### Cold Prefill スイープ（`--prefill`, 65,536 コンテキスト 100% VRAM 常駐 BF16 KV）

| コンテキスト | トークン数 | TTFT p50 | Prefill スループット | `1%` low / `99%` |
|---|---:|---:|---:|---:|
| **2K** | `1,534` | **`204.4 ms`** | **`7,606.9 tok/s`** | `7,275.7 / 7,662.3` |
| **8K** | `5,962` | **`742.6 ms`** | **`8,104.4 tok/s`** | `7,355.6 / 8,130.1` |
| **16K** | `11,990` | **`1,451.0 ms`** | **`8,258.1 tok/s`** | `8,251.2 / 8,263.1` |
| **32K** | `23,730` | **`2,921.6 ms`** | **`8,122.2 tok/s`** | `8,066.8 / 8,149.6` |
| **64K** | `47,626` | **`6,194.2 ms`** | **`7,695.1 tok/s`** | `7,667.8 / 7,697.1` |

#### Single-Stream Decode（`--decode`, 全 8 カテゴリ × 10 パス計測）

| カテゴリ | 直接回答（`reasoning-effort: none`） | Thinking 有効（`reasoning-effort: low`） |
|---|---:|---:|
| **加重総合中央値** | **`215.6 tok/s`**（`TTFT p50 ≈ 39 ms`, `update p99 ≈ 22.0 ms`） | **`208.5 tok/s`**（`TTFT p50 ≈ 55 ms`, `update p99 ≈ 21.4 ms`） |
| `file_edit` | **`269.9 tok/s`**（`3.91 tok/upd`） | **`228.3 tok/s`** |
| `json` | **`267.0 tok/s`**（`3.50 tok/upd`） | **`238.1 tok/s`** |
| `math` | **`218.9 tok/s`**（`3.31 tok/upd`） | **`222.1 tok/s`** |
| `summarization` | **`218.6 tok/s`**（`3.24 tok/upd`） | **`224.7 tok/s`** |
| `code` | **`215.5 tok/s`**（`3.27 tok/upd`） | **`214.3 tok/s`** |
| `chat` | **`207.5 tok/s`**（`2.46 tok/upd`） | **`189.4 tok/s`** |
| `reasoning` | **`192.5 tok/s`**（`2.37 tok/upd`） | **`181.3 tok/s`** |
| `prose` | **`157.3 tok/s`**（`1.70 tok/upd`） | **`179.7 tok/s`** |

### 1M コンテキスト実測（`max-model-len: 1048576`, `kv-cache-dtype: bf16`）

設定ファイル：[`configs/r9700-x2-nemochonk-1m-lossless.yaml`](../../../configs/r9700-x2-nemochonk-1m-lossless.yaml)。
`1,048,576` トークン分の無劣化 BF16 KV ＋ DSA Index（`11.25 KiB/tok/枚` ＝ FP32 GDP 状態 `32.25 MiB` 込みで `11.28 GiB/枚`）を 100% VRAM 常駐させ、短文時は未使用 KV 枠の最大 `10.62 GiB/枚` を MoE エキスパートへ動的貸与します（1M 設定時の短文 `<1K` tok：Greedy 平均 **`192.6 tok/s`** [`code 231.4 / prose 176.2 / jp 170.3`]、コード編集 **`385.3 tok/s`**）。

| 深度 | 実トークン数 | 区間 Prefill | Cold 平均 Prefill（TTFT） | Decode（`T=0.0`） | 受理率 | パスキー正答 |
|---|---:|---:|---:|---:|---:|---|
| **16K** | `16,441` | **`7,886.3 tok/s`** | `約 2.1 秒` | **`182.6 tok/s`** | `60.4%` | 100% 正答 |
| **64K** | `65,457` | **`7,315.7 tok/s`** | `7,354.2 tok/s`（`約 8.9 秒`） | **`148.7 tok/s`** | `54.2%` | 100% 正答 |
| **128K** | `131,645` | **`5,730.4 tok/s`** | `6,361.8 tok/s`（`約 20.7 秒`） | **`120.9 tok/s`** | `52.7%` | 100% 正答 |
| **256K** | `264,201` | **`4,129.4 tok/s`** | `4,969.4 tok/s`（`約 53.2 秒`） | **`90.0 tok/s`** | `58.6%` | 100% 正答 |
| **512K** | `529,268` | **`2,637.3 tok/s`** | `3,433.2 tok/s`（`約 154.2 秒`） | **`58.9 tok/s`** | `59.4%` | 100% 正答 |
| **1M** | `1,010,267` | **`1,481.5 tok/s`**（`[528K..1.01M]`） | **`2,114.5 tok/s`**（`約 477.8 秒`） | **`27.7 tok/s`** | `51.4%` | **100% 正答** |

---

## 変換 ＆ 起動手順

### 1. チェックポイント変換（純粋 BF16 RADGRAM2 ヘシアン `GPTQ+CD1`）

```bash
# Step 1: HF チェックポイント（BF16 トランク＋ネイティブ OCP MXFP4 エキスパート）を master .rad へ変換
./build/bin/rad-convert \
  --input /path/to/NemoChonk-Nano-95B-A7B-Uncensored \
  --output /path/to/nemochonk-95b-uncensored-bf16-master.rad

# Step 2: 119K トークンの純粋 BF16 RADGRAM2 ヘシアンから 53.44 GiB 無劣化 GPTQ+CD1 コンテナを生成
CALIB=/path/to/radgram2_dir ./build/bin/rad-convert \
  --input /path/to/nemochonk-95b-uncensored-bf16-master.rad \
  --recipe data/recipes/mistral5-i8g128-bf16x12-gptq.recipe \
  --output /path/to/nemochonk-95b-uncensored-i8g128.rad
```

### 2. 2× R9700 で起動

```bash
# デフォルト：64K BF16 KV・100% VRAM 常駐（configs/r9700-x2-nemochonk-uncensored-lossless.yaml）
NEMOCHONK_MODEL=/path/to/nemochonk-95b-uncensored-i8g128.rad ./start-nemochonk.sh

# 1M BF16 KV コンテキスト（事前に configs/r9700-x2-nemochonk-1m-lossless.yaml の model: を編集）
./start-nemochonk.sh configs/r9700-x2-nemochonk-1m-lossless.yaml
```

---

## 主な RDNA4 最適化

- **階層型 QSA-DSA（`libr4d/r4d_mistral5.hip`）**: 16 キー単位の厳密上界（max-pool）粗選別 ＋ 厳密 top-2048 Lightning Indexer により、512K Decode Tree（`M=6`）を **`7.47 倍`**（`2.28 -> 0.305 ms/call`、不一致 `0/12,288`）、512K Prefill を **`2.12 倍`**高速化（実機単体テスト `29/29 PASS`）。
- **1M コンテキスト対応**: 動的 `kv_used_max_h` DSA スパン追跡、`256 MiB` スコアスクラッチタイリング、radix top-k バリア修正により、2× 32 GiB カード上で 1M コンテキストを 100% VRAM 常駐させています。
