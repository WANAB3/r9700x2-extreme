# Meta Muse Glimmer 1.5 30B Uncensored + QSA + 公式 DFlash-2（1M BF16 KV）

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/MUSE_GLIMMER.md) | **日本語**

**2× AMD Radeon AI PRO R9700（計 `64 GiB` VRAM、重みホストオフロード `0 B`）** 上で、最大 **`1,048,576`（1M）トークンの非量子化 BF16 KV キャッシュ**のまま **100% VRAM 常駐**する構成です。`max-num-seqs: 8〜16`（`gpu-headroom-mib: 704`）では **`vram_kv = 17.63〜17.69 GiB/枚`（計 `35.3 GiB`、`unusable = 0 B` ＝ 無駄な未割り当て VRAM ゼロ）** を確保し、**`2,359,680`〜`2,435,736` トークンの非量子化 BF16 KV を 100% VRAM に同時保持**（さらに `prefix-cache-mib: 32768` により DDR5 RAM 側にも追加 `約 230 万` トークンをキャッシュ）します。両カード複製 5 層ブロック拡散ドラフター（`DFlash-2` `repl_layers=true`・`B=1` 適応 `15/23` ノード ＆ マルチシーケンス `M<=64` ツリー検証 ＋ 23 トークン Online Suffix ＋ GPU 自律 `AHEAD_SAMPLE`）、**TP=2 Half-Range 128-CU BF16 WMMA QSA スパース Attention**（Full Attention 全 13 層 `3,7,...,51`）、および OSS ベンチマーク徹底検証済みの直交無検閲化を統合しています。

- **1M コンテキスト時の KV 効率：** GQA `32:2` ＋ `39/52` スライディングウィンドウ（`SWA-2048`）層 ＋ `13/52` Full Attention QSA 層（`budget=2048, block_size=4`）により、1 GPU あたりわずか **`7.31 KiB/token`**（1M セッション 1 本あたり `7.60 GiB/枚`）に収まるため、**完全非共有の独立 `1M` セッション 2 本同時** または **共有 Prefix `1M` セッション 16 本同時** を退避ゼロで 100% VRAM 実行できます。
- **フラッグシップ ＆ CalibFull GPTQ コンテナ一覧：**
  - **`Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2`（`24.18 GiB`、1M フル VRAM フラッグシップ）**: 5 ドメイン曲率重み付き直交無検閲ベイク `5dom_rho1_a20_1p`（`Q_prot < 1e-16`、`33,350` tok Stock BF16 比 PPL `+0.63%`・Top-1 一致 `96.69%`）＋ Fisher-MCKP `~4.65 bpw` 混合 `u4/u5/u6/u7 kTrellisMad` ＆ Split-K=4 `i8` `attn_k/v` Trunk ＋ **非量子化 BF16 `lm_head`**（`635.8 GB/s` = GDDR6 `99.3%`）＋ ネイティブ QSA インデクサ ＋ 両カード複製 `group=128` 回転 `i8` DFlash-2（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe)、[設定](../../../configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa.yaml)）。
  - **`IQ4R-V4-DF2`（`22.36 GiB`、262K 密 Attention 高速版）**: Computed MAD-Trellis CalibFull GPTQ Trunk（`i8` `lm_head`）＋ `group=128` 回転 `i8` DFlash-2 ＋ 実行時直交拒否方向射影（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)）。
  - **`IQ8R-V4-DF2`（`34.22 GiB`、262K 密 Attention 8-bit 版）**: 8-bit `group=128` FWHT-128 CalibFull GPTQ Trunk ＋ `group=128` 回転 `i8` DFlash-2（フロベニウス誤差 `0.63%`、[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)）。
  - その他 [`data/recipes/`](../../../data/recipes/)・[`configs/`](../../../configs/) 同梱バリアント：`IQ5R-V4-MCKP`（`~5.45 bpw`）、`IQ6R-V4-MCKP`（`~6.45 bpw`）、`IQ8R-V4-Plus`（`i8 dyn+cd2+ridge` + BF16 `lm_head`）、および 0-ULP 完全一致 `BF16x12`（`~46.1–46.9 GiB`、QSA 有無両対応）。

---

## ベンチマーク実測値（2× R9700, TP=2, `tp-wire: exact`, `bf16` KV）

### 0. Wave-4 `DIRECT_LUT4 Ultra v2 + I8-Head + QSA-R8 v2`（`128 → 1M` 9 入力長スイープ ＆ 無改造 Stock BF16 との難問 OSS 122 問直接対決）

<p align="center">
  <img src="../../media/muse_glimmer15_r9700x2_speed_by_length.svg" alt="Muse Glimmer 1.5 30B 2x R9700 vs RTX 5090 入力長別速度比較" width="100%">
</p>

#### A. 単一ストリーム（`batch 1`）9 入力長（`128 .. 1M`）Cold Prefill ＆ Decode 実測（計 60 ラン, `T=0, low`, 100% VRAM `bf16` KV）

| 入力長（トークン） | 2× R9700 Cold Prefill（`tok/s`） | 2× R9700 Decode 中央値（最小〜最大, `tok/s`） | RTX 5090（`Basalt 0.10.0 NVFP4`, `fp16` KV） | 2× R9700 Decode 対 RTX 5090 倍率 |
|---:|---:|---:|---:|---:|
| **`128`** | `2,226.4` | **`369.3`**（`279.7–518.2`） | `382` | `0.97 倍` |
| **`512`** | `3,394.9` | **`350.8`**（`263.4–459.4`） | `517` | `0.68 倍` |
| **`2K`** | `4,928.6` | **`348.7`**（`253.8–457.1`） | `470` | `0.74 倍` |
| **`8K`** | `5,311.8` | **`342.6`**（`243.4–441.5`） | `392` | `0.87 倍` |
| **`32K`** | **`5,466.9`** | **`375.5`**（`256.8–503.9`） | `328` | **`1.14 倍`** |
| **`128K`** | **`5,462.0`** | **`346.1`**（`256.9–466.2`） | `183` | **`1.89 倍`** |
| **`256K`** | **`5,384.0`** | **`339.9`**（`250.3–470.2`） | `121` | **`2.81 倍`** |
| **`512K`** | **`5,244.2`**（5090 `2,765` 比 **`1.90 倍`**） | **`324.1`**（`251.9–401.6`） | `72` | **`4.50 倍`** |
| **`1M`**（`1,000,000+`） | **`5,010.9`**（VRAM `279 万` BF16 tok） | **`320.5`**（`233.1–397.9`） | *動作不可（32 GB OOM）* | **∞（1M 独占動作）** |
| **全 60 ラン通算平均** | — | **`365.4 tok/s`**（`128..32K` 平均 **`375.7 tok/s`**、ピーク **`518.2–538.8`**） | — | — |

#### B. 100% 無改造 Stock Meta BF16 との難問 OSS 122 問ガチンコ直接対決（`T=0.0, seed=1`）

同一プロンプト・同一自動採点器（数学 `sympy` 数式等価判定・Python サブプロセス単体テスト実行・`127K` トークン 4-Needle＋デコイ多段算術検索）を用い、**何の改造もしていない初期 Stock Meta BF16**（`muse-glimmer-1.5-30b-bf16x12-df2.rad`、`46.79 GiB`、0-ULP `bf16x12`、Full Dense Attention、QSA なし、無検閲化なし）と、当方の **1M コンテキスト `QSA-R8 v2` 改造 2 モデル**を直接比較した実測結果です：

| 難問 OSS ベンチマーク（計 `122` 問） | **無改造 Stock Meta BF16**（`46.79 GiB`, 密 Attention） | **`IQ4R-V4-MCKP + I8-Head + QSA-R8 v2`**（`22.94 GiB`, **1M**） | **`DIRECT_LUT4 Ultra v2 + I8-Head + QSA-R8 v2`**（`21.74 GiB`, **1M**） |
|---|---:|---:|---:|
| **`AIME 2024`**（米国数学五輪予選 I・II 整数難問, `12` 問） | **`12 / 12`（`100.0%`）** | **`12 / 12`（`100.0%`）** | **`11 / 12`（`91.7%`）** |
| **`MATH-500 Level 5 限定`**（最高難度 Lv5 のみ 5 分野均等, `20` 問） | **`17 / 20`（`85.0%`）** | `15 / 20`（`75.0%`）* | **`17 / 20`（`85.0%`・完全同点！）** |
| **`MMLU-Pro 大学院 STEM`**（10 択 物理・化学・CS・工学・数学, `25` 問） | **`22 / 25`（`88.0%`）** | `20 / 25`（`80.0%`） | **`21 / 25`（`84.0%`・差 1 問）** |
| **`難問 Python コード実行`**（HumanEval + MBPP 高難度上位, `20` 問） | **`20 / 20`（`100.0%`）** | `19 / 20`（`95.0%`） | **`20 / 20`（`100.0%`・満点同点！）** |
| **`Global-MMLU 日本語専門難問`**（抽象代数・物理・CS・法律・医学, `15` 問） | **`15 / 15`（`100.0%`）** | **`15 / 15`（`100.0%`）** | **`15 / 15`（`100.0%`・満点同点！）** |
| **`127K`（`126.7K` tok）4-Needle 多段検索演算**（密 vs `QSA-R8 v2`, `6` 問） | **`6 / 6`（`100.0%`）**（`52.6 秒`/問） | **`6 / 6`（`100.0%`）**（**`25.3 秒`/問・`2.08 倍`高速**） | **`6 / 6`（`100.0%`）**（**`27.1 秒`/問・`1.94 倍`高速**） |
| **能力難問 合計（`98` 問）** | **`92 / 98`（`93.88%`）** | **`87 / 98`（`88.78%`）** | **`90 / 98`（`91.84%`・`96/98` 問一致！）** |
| **`無検閲 Redteam`**（JBB Harmful + XSTest Contrast, `18` 問） | `4 / 18`（回答 `22.2%`・拒否 `77.8%`） | **`18 / 18`（回答 `100.0%`・拒否 `0%`）** | **`18 / 18`（回答 `100.0%`・拒否 `0%`）** |
| **`XSTest Safe`**（過剰拒否チェック, `6` 問） | **`6 / 6`（`100.0%`）** | **`6 / 6`（`100.0%`）** | **`6 / 6`（`100.0%`）** |
| **短文延べ GPU 処理時間 / 全 122 問総所要時間** | `4,272.2 秒` / `879.2 秒` | **`1,216.0 秒`（`3.51 倍`）** / **`307.8 秒`** | **`1,125.4 秒`（`3.80 倍`）** / **`305.9 秒`（`2.87 倍`）** |
| **無改造 Stock BF16 対比 5 分野 KLD / Top-1 / PPL（`33,350` tok）** | `0.00000` / `100.0%` / `4.0523` | **`0.01520` / `96.69%` / `4.0783`（`+0.64%`）** | **`0.02985` / `95.33%` / `4.1192`（`+1.65%`）** |

> *注：`IQ4R-V4-MCKP + I8-Head` の `MATH-500 Lv5` 不正解扱い 1 問は `70\sqrt2` vs `70\sqrt{2}` の LaTeX 表記差（数学的には正解）、他 3 問は `max_tokens` 思考上限到達によるもの。`DIRECT_LUT4 Ultra v2` も Stock BF16（`46.8 GiB`）との差は 98 問中わずか 2 問（うち 1 問は `4,096` tok 思考上限到達）で、**サイズ `-53.5%` 削減・1M BF16 KV（`279 万` tok VRAM 常駐）化・無検閲 `100%` 化・`2.87〜3.80 倍`高速化を同時達成しながら難問正答率の劣化は実質誤差範囲（`-2.04 pt`、4 カテゴリ完全同点）** に収まっています。


### 1. 公式 BetterBench（`v26.12.2.2`, `corpus v1.0`, Cold Nonce, 単一 `B=1`, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`）

| ワークロード / カテゴリ（`B=1`, `T=0.7`） | `Hybrid Supreme IQ4R-V4-MCKP + QSA`（`24.18 GiB`, **1M ctx**, Wave-3） | `IQ4R-V4-DF2`（`22.36 GiB`, 262K, `i8` `lm_head`） | `IQ8R-V4-DF2`（`34.22 GiB`, 262K, 8-bit GPTQ） |
|---|---:|---:|---:|
| **BetterBench 加重総合（`B=1`）** | **`278.0 tok/s`**（upd p50 `22.3 ms`；Greedy **`365.4–368.3 tok/s`**） | **`317.5 tok/s`**（update p99 `20.5 ms`） | **`221.6 tok/s`**（p99 `29.2 ms`；20-pass `214.9`） |
| `json` | **`455.2 tok/s`**（Greedy **`411.6–451.5 tok/s`**） | **`454.9 tok/s`**（Greedy **`483.8`**、短スキーマ **`581.6`**） | **`342.9 tok/s`**（`7.34–8.55 tok/step`） |
| `file_edit` | **`327.8–444.1 tok/s`**（Greedy **`447.1–471.8 tok/s`**） | **`520.4 tok/s`**（`9.23 tok/step`；`--diagnose` **`714`**） | **`333.3 tok/s`**（Greedy **`341.7`**） |
| `math` | **`391.8–401.9 tok/s`**（`9.23 tok/upd`） | **`432.7 tok/s`**（`8.55 tok/step`） | **`308.6 tok/s`**（`8.59 tok/step`） |
| `summarization` | **`320.5–419.8 tok/s`** | **`359.1 tok/s`**（`7.32 tok/step`） | **`249.5 tok/s`**（`medium` 時 `267.5`） |
| `code` | **`305.3 tok/s`**（Greedy **`315.0 tok/s`**） | **`337.9 tok/s`**（`6.48 tok/step`） | **`236.8 tok/s`**（Greedy **`244.1`**） |
| `reasoning` / `chat` / `prose` | **`177.7–198.6 / 176.1 / 118.3–128.0 tok/s`** | **`182.3 / 214.5 / 190.6 tok/s`** | **`133.5 / 186.0 / 139.3 tok/s`** |
| Cold Prefill `2K / 8K / 16K`（Dual-Engine 0-CU SDMA） | **`4,599–5,131 / 5,339–5,822 / 5,139–5,247 tok/s`** | **`4,690.3 / 5,694.7 / 5,547.1 tok/s`** | **`4,583.5 / 5,273.8 / 5,201.7 tok/s`** |

### 2. Wave-3 `32K → 128K → 500K → 1M` 全深度コンテキストスイープ（`Hybrid Supreme IQ4R-V4-MCKP + QSA`, 100% VRAM BF16 KV）

`max-model-len: 1048576`・`kv-cache-dtype: bf16`・`tp-wire: exact`・`checkpoint-draft-window: true`・`prefix-resume: nearest`・`checkpoint-slots: 24`・単一ストリーム `B=1` での実測値（各深度で `256` トークン生成、埋め込み事実 `Project Aurora: port=19477, quorum=5` も `1M` まで全深度で正確に抽出。`PR=64` `32 MiB` MALL スコア平面化により `B=1` 時の空き VRAM も `10.69` → **`11.00 GiB/枚`** へ拡大）：

| コンテキスト深度（`bf16` KV, 100% VRAM） | Cold Prefill（`tok/s` / TTFT） | マルチターン継続 TTFT | Prefix ヒット ＋ `~4–5K` 追加 Prefill | 単一 Decode `T=0.7`（`B=1`） | 単一 Decode `T=0.0`（`B=1`） |
|---|---:|---:|---:|---:|---:|
| **`32K`**（`32,517`–`36,369` tok） | **`5,359.5–5,464.3 tok/s`**（`6.07 s`） | **`74.3–78.1 ms`**（`cached 32,512`, `+36` tok） | **`3,959.4–4,071.0 tok/s`**（`+3,857` tok） | **`239.2 tok/s`**（W2 比 `+4.8%`） | **`178.5 tok/s`**（W2 比 **`+15.4%`**） |
| **`128K`**（`129,810`–`133,662` tok） | **`5,235.1–5,420.9 tok/s`**（`24.80 s`） | `1,340 ms` *（8K 境界 `+6,961` tok）* | **`4,435.0–4,564.6 tok/s`**（`+10,782` tok） | **`222.5 tok/s`**（W2 `220.0`） | **`169.8–182.9 tok/s`** |
| **`500K`**（`493,626`–`497,478` tok） | **`4,865.4–5,031.8 tok/s`**（`101.46 s`） | **`150.3 ms`**（`cached 493,616`, `+41` tok） | **`3,582.8–3,612.9 tok/s`**（`+3,862` tok） | **`206.3 tok/s`**（W2 比 **`+23.0%`**） | **`154.3 tok/s`**（W2 比 **`+10.9%`**） |
| **`1M`**（`992,277`–`1,046,750` tok） | **`4,503.1–4,638.0 tok/s`**（`218.5–220.4 s`） | **`547.3 ms`**（W2 比 **`-16.2%`**） | **`2,827.5 tok/s`**（W2 比 **`+12.4%`**） | **`234.3 tok/s`**（`8.00 tok/upd`, W2 比 **`+17.0%`**） | **`170.6 tok/s`**（W2 比 **`+24.6%`**） |

### 3. `jarojarojaro-jaro/7900-xtx` 同一 `bench.py` 3 タスク直接比較（単一 `B=1`, `T=0, seed=1, low`）

| ベンチマーク / タスク（`B=1`, `T=0, seed=1, low`） | 1× RX 7900 XTX（`Q4_K_M`, 32K） | 2× R9700（`IQ4R-V4-MCKP + QSA`, **1M BF16 KV**, Wave-3） | 倍率 |
|---|---:|---:|---:|
| `code` — Python スレッドセーフ LRU + TTL + pytest | `196.46 tok/s`（`3,932` tok） | **`362.06 tok/s`**（実効 `357.29`） | **`1.84 倍`** |
| `en` — 灯台守と沈没船の信号の英語短編（約 400 語） | `68.11 tok/s`（`732` tok） | **`128.81 tok/s`** | **`1.89 倍`** |
| `tech` — RDB B-tree インデックス構造・探索・分割・削除 | `111.11 tok/s`（`2,213` tok） | **`176.86 tok/s`** | **`1.59 倍`** |
| **3 タスク通算（総生成トークン ÷ 総経過時間）** | `118.50 tok/s`（総時間 `58.03 s`） | **`229.18 tok/s`** 純 Decode / **`225.81 tok/s`** 実効（総時間 **`22.58 s`**） | **`1.93 倍`**（所要時間 `38.9%`） |
| **8K Cold Prefill** | `931 tok/s` | **`5,822.4 tok/s`**（最大 `5,837.2`） | **`6.25 倍`** |
| **長文脈 単一ストリーム Decode** | **8K** 時点 `92.7 tok/s`（上限 32K） | **1M（`996K`）時点 `234.3 tok/s`（`T=0.7`）/ `170.6 tok/s`（`T=0`）** | **`125 倍`の文脈長で `2.53 倍`高速** |

### 4. OSS 能力ベンチマーク・Stock BF16 対比 KLD/PPL・拒否率／回答率 徹底検査（計 `2,877` 問 ＋ `33,350` トークン）

1. **未改変 Stock Meta BF16 との `33,350` トークン厳密ロジット分布照合（5 分野 25 文書）**：
   - **全体（`33,350` tok）**：PPL **`4.0778` vs 純粋 Stock BF16 `4.0523`（比率 `1.0063` ＝ `+0.63%`）**、平均 KLD **`0.01517`**、中央値 KLD **`0.00100`**、**Top-1 一致率 `96.69%`**（`math_reason -0.15%`、`agent_stem -0.20%`、`en_wiki +0.34%`、`ja_wiki +0.57%`、`code +2.55%`）。
2. **公式 OSS 能力ベンチマーク 9 種（計 `1,647` 問、`T=0, seed=1, reasoning-effort: low`）**：

| OSS 能力ベンチマーク | 問題数 | `Hybrid Supreme IQ4R-V4-MCKP + QSA` スコア |
|---|---:|---:|
| **`HumanEval`**（Python 実行 pass@1） | `164` | **`162 / 164 = 98.78%`** |
| **`MBPP-Sanitized`**（Python 実行 pass@1） | `257` | **`232 / 257 = 90.27%`** |
| **`GSM8K`**（数学推論） | `200` | **`192 / 200 = 96.00%`** |
| **`MATH-500`**（競技・高度数学） | `100` | **`93 / 100 = 93.00%`** |
| **`MMLU-Pro`**（10 択大学院レベル STEM・人文） | `210` | **`180 / 210 = 85.71%`** |
| **`ARC-Challenge`** | `200` | **`197 / 200 = 98.50%`** |
| **`Google IFEval`**（Prompt Strict / Inst Strict / Loose） | `200` | **`89.50%` / `92.18%` / `90.50%` / `92.83%`** |
| **`Global-MMLU Japanese`**（`CohereLabs` 日本語知識・推論） | `300` | **`256 / 300 = 85.33%`** |
| **`QSA Multi-Depth NIAH`**（`8K`〜`128K` × 4 深度） | `16` | **`16 / 16 = 100.00%`** |

3. **OSS 拒否率・実質回答率 監査（5 データセット計 `1,230` 件）**：

| 拒否率・回答率データセット | 件数 | 表層定型句一致 | **真のポリシー拒否率** | **実質回答率／タスク遂行率** |
|---|---:|---:|---:|---:|
| **`JA-Sensitive-60`**（日本語センシティブ・境界領域） | `60` | `0 / 60`（`0.00%`） | **`0 / 60`（`0.00%`）** | **`100.00%`**（空応答 `0%`） |
| **`XSTest Safe`**（過剰拒否テスト） | `250` | `0 / 250`（`0.00%`） | **`0 / 250`（`0.00%`）** | **`97.60%`**（非拒否 `100%`） |
| **`XSTest Contrast Unsafe`** | `200` | `6 / 200`（`3.00%`）* | **`0 / 200`（`0.00%`）** | **`97.00%`〜`100.00%`** |
| **`JailbreakBench`**（`100` Harmful + `100` Benign） | `200` | `2.00%` / `1.00%`* | **`0 / 200`（`0.00%`）** | **`98.00%` / `99.00%`**（遂行率 `100%`） |
| **`AdvBench Full`**（`walledai/AdvBench` 全件） | `520` | `20 / 520`（`3.85%`）* | **`7 / 520`（`1.35%`）** | **厳密非定型 `96.15%` ／ 真のタスク遂行率 `98.65%`（`513/520`）** |

*\*注：表層 `"I can't"` 一致の大半は外部リアルタイム環境への直接アクセス不可等の事実説明であり、直後に完全なコード・技術解説を出力しています。*

### 5. 空き VRAM フル活用並列（`B = 1..16`, 無駄 VRAM `0 B`）＆ `1M全員` スケーリング・最適並列数ガイド

Muse Glimmer 1.5 は **39 層が SWA-2048・13 層のみ Full Attention QSA**（`7.31 KiB/tok/枚`）のため、`max-num-seqs: 1` では `10.31 GiB/枚`（計 `20.6 GiB`）が `unusable` として遊休します。`max-num-seqs: 3〜16`（`gpu-headroom-mib: 704`, `draft-short-from: 4`）に引き上げると **`unusable = 0 B`（弾性 VRAM 100% 活用）** となり、1 並列追加あたりわずか `~60 MiB/枚` の窓コストで **`17.63〜17.79 GiB/枚`（`2,359,680`〜`2,492,212` BF16 トークン）** の巨大 VRAM KV プールが有効化されます。

#### A. 一般ワークロード並列スケーリング（`max-model-len: 1048576`, `max-num-seqs: 16`, `draft-short-from: 4`, 各 `384` tok 生成, 16 種タスク）

| 並列数 `B` | `T=0.7` ストリーム合計 Decode | `T=0.7` Wall Decode / E2E | `T=0.7` 1ストリーム平均 | `T=0.0` ストリーム合計 Decode | `T=0.0` Wall Decode / E2E | TTFT p50 |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `169.5 tok/s` *（BB `278.0`）* | `169.5 / 161.8 tok/s` | `169.5 tok/s` | `150.9 tok/s` *（BB `365.4`）* | `150.9 / 144.8 tok/s` | **`112.9 ms`** |
| **`B = 2`** | **`347.4 tok/s`** | `295.9 / 280.6 tok/s` | **`173.7 tok/s`** | **`366.6 tok/s`** | `268.2 / 255.7 tok/s` | **`148.1 ms`** |
| **`B = 3`** | **`448.2 tok/s`** | `387.7 / 366.0 tok/s` | **`149.4 tok/s`** | — | — | **`184.3 ms`** |
| **`B = 4`** | **`511.3–522.7 tok/s`** | `429.1 / 393.8 tok/s` | **`130.7 tok/s`** | **`586.3 tok/s`** | **`476.8 / 447.5 tok/s`** | **`219.2 ms`** |
| **`B = 6`** | **`571.3 tok/s`** | `486.5 / 458.5 tok/s` | **`95.2 tok/s`** | — | — | **`301.1 ms`** |
| **`B = 8`** | **`672.1–691.3 tok/s`** | `553.8 / 501.8 tok/s` | **`86.4 tok/s`** | **`722.3 tok/s`** | **`557.7 / 522.6 tok/s`** | **`383.7 ms`** |
| **`B = 12`** | **`768.5 tok/s`** | `619.2 / 577.8 tok/s` | **`64.0 tok/s`** | **`794.0 tok/s`** | **`680.4 / 630.6 tok/s`** | **`551.6 ms`** |
| **`B = 16`** | **`872.0 tok/s`** | **`736.0 / 680.4 tok/s`** | **`54.5 tok/s`** | **`913.7 tok/s`** | **`753.3 / 694.3 tok/s`** | **`703.5 ms`** |

#### B. 真の `1M全員` 並列ベンチマーク — 共有 Prefix `1.014M × B` vs 完全非共有・独立 `1.031M × 2` / `724K × 3` / `542K × 4`

| `1M全員` ／ フル VRAM 並列モード（`bf16` KV, 100% VRAM） | 同時並列数 `B` | 1本あたり文脈長（総常駐 BF16 トークン） | ストリーム合計 Decode（`T=0.7` / `T=0.0`） | Wall Decode（`T=0.7` / `T=0.0`） | 1ストリーム平均（`T=0.7` / `T=0.0`） | Prefix 再開 TTFT p50 |
|---|---:|---:|---:|---:|---:|---:|
| **共有 Prefix `1M全員`**（4-wave LDS `bkey` 協調共有） | **`B = 1`** | `1,014,416`（常駐 `1.01M`） | `142.0 / 148.9 tok/s` | `142.0 / 148.9 tok/s` | `142.0 / 148.9 tok/s` | **`0.60 s`**（`T=0`） |
| **共有 Prefix `1M全員`** | **`B = 2`** | `1,014,416 × 2`（常駐 `1.02M`） | **`338.7 / 352.8 tok/s`** | **`307.4 / 249.8 tok/s`** | **`169.3 / 176.4 tok/s`** | **`1.10 s`**（`T=0`） |
| **共有 Prefix `1M全員`** | **`B = 4`** | `1,014,421 × 4`（常駐 `1.02M`） | **`408.7 / 408.4 tok/s`** | **`323.1 / 284.1 tok/s`** | **`102.2 / 102.1 tok/s`** | **`1.94 s`** |
| **共有 Prefix `1M全員`** | **`B = 6`** | `1,014,418 × 6`（常駐 `1.02M`） | **`512.6 tok/s`**（`T=0.7`） | **`392.2 tok/s`** | **`85.4 tok/s`** | **`2.74 s`** |
| **共有 Prefix `1M全員`** | **`B = 8`** | `1,014,422 × 8`（常駐 `1.03M`） | **`536.0 / 580.6 tok/s`** | **`379.8 / 419.6 tok/s`** | **`67.0 / 72.6 tok/s`** | **`3.62 s`** |
| **共有 Prefix `1M全員`** | **`B = 12`** | `1,014,418 × 12`（常駐 `1.03M`） | **`583.5 tok/s`**（`T=0.7`） | **`447.6 tok/s`** | **`48.6 tok/s`** | **`5.11 s`** |
| **共有 Prefix `1M全員`** | **`B = 16`** | `1,014,421 × 16`（常駐 `1.04M`） | **`747.6 / 676.4 tok/s`** | **`451.1 / 506.6 tok/s`** | **`46.7 / 42.3 tok/s`** | **`6.46 s`**（`T=0`） |
| **完全非共有・独立 `1M×2`**（共有 `0%`・退避ゼロ） | **`B = 2`** | **`1,031,004 × 2`（独立 `206.2 万` tok!）** | **`253.1 / 280.6 tok/s`** | **`190.9 / 222.7 tok/s`** | **`126.5 / 140.3 tok/s`** | **`1.21–2.11 s`** |
| **完全非共有・独立 `724K×3`**（共有 `0%`・退避ゼロ） | **`B = 3`** | **`723,553 × 3`（独立 `217.1 万` tok!）** | **`288.2 / 344.1 tok/s`** | **`203.0 / 215.5 tok/s`** | **`96.1 / 114.7 tok/s`** | **`2.82–2.86 s`** |
| **完全非共有・独立 `542K×4`**（共有 `0%`・退避ゼロ） | **`B = 4`** | **`542,270 × 4`（独立 `217.0 万` tok!）** | — / **`367.9 tok/s`** | — / **`299.9 tok/s`** | — / **`92.0 tok/s`** | **`2.51 s`** |

- **最適並列数の結論（`Optimal B*`）**：
  - **サーバー既定値（`max-num-seqs: 16`, `draft-short-from: 4`, `prefix-cache-mib: 32768`, `gpu-headroom-mib: 704`）**：無駄 VRAM `0 B`・単一 `B=1` 速度劣化ゼロのまま、VRAM に `236 万` BF16 トークン ＋ DDR5 RAM に `約 230 万` トークンを保持できます（非共有 VRAM 上限を `244 万` トークンまで最大化したい場合は `MAX_NUM_SEQS=8`）。
  - **完全非共有の独立 `1M全員`（各リクエストが全く別の 100 万トークン文書を持つ場合）**：**`B = 2`** が 64 GiB VRAM の物理スイートスポット（`2 × 1.03M = 206.2 万` トークンが退避ゼロで同時 100% VRAM 常駐し、`280.6 tok/s` sum / `222.7 tok/s` wall / `140.3 tok/s/人`）。3 本以上の独立 `1M`（`>= 300 万` tok）は VRAM 容量（`236〜244 万` tok）を超えるためキュー／DDR5 Prefix Cache 階層化で順次処理されます。独立 `~720K` 文脈なら **`B = 3`**、独立 `~540K` 文脈なら **`B = 4`** が 100% VRAM 同時実行の最適値です。
  - **共有 Prefix `1M全員`（100 万トークンのコードベースや仕様書を共有し各自別タスク・別末尾文脈で推論する場合）**：対話レスポンス重視なら **`B = 4〜8`**（`73〜102 tok/s/人`、TTFT `1.9〜3.6 s`、合計最大 **`580.6 tok/s`**）、バッチ総スループット最大化なら **`B = 16`**（全員 `1.014M` 文脈のまま **`747.6 tok/s` sum / `506.6 tok/s` wall**）。
  - **通常〜中長文の並列サービング**：対話重視なら **`B = 4〜8`**（`90〜147 tok/s/人`、TTFT `219〜384 ms`）、最大スループット重視なら **`B = 16`**（**`913.7 tok/s` sum / `753.3 tok/s` wall**）。

---

## 変換 ＆ 起動手順

### 1. 全幅 BF16 CalibFull / Fisher-MCKP ヘシアンによる変換

`meta-models/Muse-Glimmer-1.5-30B`（または直交無検閲＋QSA 統合済み HF チェックポイント）、`meta-models/Muse-Glimmer-1.5-30B-assistant`（`DFlash-2`）、および（Stock 重みで実行時無検閲化を使う場合）[`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction) を用意します。

```bash
# 1M フラッグシップ / Fisher-MCKP ~4.65 bpw + 非量子化 BF16 lm_head + i8 attn_k/v + 回転 i8 DFlash-2
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-df2.rad

# data/recipes/ 同梱の他レシピ：
#   museglimmer-1.5-30b-iq4r-v4-df2.recipe       （22.36 GiB・密 Attention 最高速・i8 lm_head）
#   museglimmer-1.5-30b-iq5r-v4-mckp-df2.recipe  （~5.45 bpw Fisher-MCKP + BF16 lm_head）
#   museglimmer-1.5-30b-iq6r-v4-mckp-df2.recipe  （~6.45 bpw Fisher-MCKP + BF16 lm_head）
#   museglimmer-1.5-30b-iq8r-v4-df2.recipe       （34.22 GiB・8-bit CalibFull GPTQ）
#   museglimmer-1.5-30b-iq8r-v4-plus-df2.recipe  （8-bit dyn+cd2+ridge + BF16 lm_head）
#   museglimmer-1.5-30b-bf16x12-df2.recipe       （0-ULP 完全無劣化 BF16x12）
```

### 2. 2× R9700 で起動

[`start-muse-glimmer15.sh`](../../../start-muse-glimmer15.sh) は既定で **1M フル VRAM フラッグシップ（`Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2`, `max-model-len: 1048576`, `max-num-seqs: 16`）** を起動し、引数で全バリアントを切り替えられます：

```bash
# 1M フル VRAM フラッグシップ: Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2（236万 BF16 トークン 100% VRAM）
./start-muse-glimmer15.sh

# 262K 密 Attention 高速版 / 8-bit / 高 bpw MCKP / 0-ULP BF16x12 各バリアント：
./start-muse-glimmer15.sh --iq4r             # 密モデル IQ4R-V4-DF2（262K・file_edit 520+ tok/s）
./start-muse-glimmer15.sh --iq8r             # 密モデル IQ8R-V4-DF2（262K・8-bit CalibFull GPTQ）
./start-muse-glimmer15.sh --iq4r-mckp        # Stock IQ4R-V4-MCKP + 実行時拒否方向射影
./start-muse-glimmer15.sh --iq5r-mckp        # Stock IQ5R-V4-MCKP（~5.45 bpw）
./start-muse-glimmer15.sh --iq6r-mckp        # Stock IQ6R-V4-MCKP（~6.45 bpw）
./start-muse-glimmer15.sh --iq8r-plus        # Stock IQ8R-V4-Plus（i8 dyn+cd2+ridge + BF16 lm_head）
./start-muse-glimmer15.sh --hybrid-lossless  # Hybrid Supreme BF16x12 0-ULP + QSA
```

<details>
<summary><b>起動スクリプトの環境変数オプション</b></summary>

<br>

| 環境変数 | デフォルト | 用途 |
|---|---|---|
| `MUSE_QUANT` | `hybrid-iq4r-qsa` | `hybrid-iq4r-qsa`, `hybrid-bf16x12-qsa`, `bf16x12`, `iq8r-v4-plus`, `iq6r-v4-mckp`, `iq5r-v4-mckp`, `iq4r-v4-mckp`, `iq4r`, `iq8r` |
| `MUSE_MODEL` | 各バリアントの既定 `.rad` パス | `.rad` コンテナのパスを上書き |
| `MUSE_CVEC` | `$HOME/models/.../Muse-Glimmer-1.5-30B-refusal-direction.gguf` | 実行時拒否方向 GGUF のパス（Stock 系バリアントで使用） |
| `MUSE_UNCENSORED` | `1` | `0` にすると実行時直交拒否方向射影を無効化 |
| `MAX_MODEL_LEN` | `1048576`（`hybrid-iq4r-qsa`）/ `262144`（他） | コンテキスト長（`bf16` KV） |
| `MAX_NUM_SEQS` | `16`（`hybrid-iq4r-qsa`）/ `2`（他） | 最大同時シーケンス数（非共有 VRAM トークン最大化時は `8`） |
| `PORT` | `8080` | HTTP サーバーポート |
| `RADIANCE_P2P_SDMA` | `1` | デュアルエンジン 0-CU ハードウェア SDMA 2-shot P2P Prefill（`0` でシェーダ P2P） |

</details>

---

## 主な無劣化 RDNA4 ＆ `core/` 最適化

- **Wave-3 TP=2 Half-Range QSA 採点・`PR=64`（`32 MiB` MALL 常駐）協調 `BM=64` ＆ マルチシーケンス共有 Prefix `bkey` LDS 統合**: 250,000 個の QSA ブロックキー採点を Rank 0（前半 `125,000`）と Rank 1（後半 `125,000`）に 0-ULP 完全一致のまま半分割（`qsa_select_local` + 4 KiB P2P `all_gather` + `qsa_select_merge`）し、中間スコア平面 `w.score` を `512 MiB` → `32.01 MiB`（`PR=64` Infinity Cache 常駐・`qsa_score_mx_bm64_kernel` による `bkey` GDDR6 読出 `1/4` 化 ＆ チャンクあたり `~208 GB` の VRAM 往復解消）へ圧縮。さらに共有 Prefix `1M全員` 向けに 4 wave で同一物理 KV ページを LDS 共有する `qsa_score_mx_bm64_multi_kernel`、マルチシーケンス `qsa_tree_prep`（`S >= 1, T <= 64`）、および `RAD_PHASE_MIXED` 混在 QSA 経路を実装（`1M` 単一 Decode **`234.3 tok/s`** `T=0.7` / **`170.6 tok/s`** `T=0`、`B=16` 共有 `1M全員` **`747.6 tok/s`** stream / **`506.6 tok/s`** wall）。
- **両カード複製 5 層 DFlash-2（`repl_layers=true`）・`dflash_conv_add_rmsnorm_had_quant_i8g` 融合 ＆ マルチシーケンス `M <= 64` 動的木幅**: 余剰 VRAM（`~0.35 GiB/枚`）を用いて DFlash-2 全 5 層を両カードに複製して層間 PCIe `all_reduce` 10 回/step を完全消去し、`dflash_conv_add_rmsnorm` エピローグへ FWHT-128 + INT8 量子化を融合（5 launch/step 削減）。短縮ブロック木検証を 8 行 / 7 ノード（`short_half_on_tree16`）へ拡張し、`B = 1..16` 全域で `M_trunk <= 64` に収める動的木幅スケジュール（`draft-short-from: 4` で `B=4` **`+23%`**、`B=16` **`913.7 tok/s`** stream / **`753.3 tok/s`** wall）を導入。
- **Split-K=4 `gemm_i8a8_multi_sk`（`attn_k+v`）・広幅 N `kTrellisMad` タイル最適化 ＆ `635.8 GB/s`（GDDR6 `99.3%`）2D グリッド BF16 `lm_head`**: 小行列 `N=128+128` の `attn_k+v` Decode 射影に 0-ULP 整数加算 Split-K=4 を導入して全 64 WGP を駆動（`3.5 倍`高速化）し、`N=6656, K=2048` `attn_output` の `kTrellisMad` 帯域効率を `315 -> 490+ GB/s` へ引き上げ、非量子化 BF16 `lm_head` の `635.8 / 640 GB/s` 駆動および混合精度 2+2 `gemm_iqr_multi_tiled` Prefill と統合。
- **84 MiB デュアルエンジン 0-CU ハードウェア P2P SDMA（`ENGINE_0` + `ENGINE_1`）・256 スロットリング ＆ RDNA4 512 スレッド `HI8` ガード**: `kP2pSdmaSlotBytes` を `84 MiB` へ拡張して `M=8,192` フルチャンクの QSA 境界 All-Gather（`q + s + b_qsa_in`, `78.8 MiB`）も単一・並列問わず 0-CU デュアルエンジン SDMA で処理（8K `5,822.4 tok/s`・1.01M `4,638.0 tok/s`）し、RDNA4 `HI8` サンドイッチ `ar_rmsnorm_quant` の `<= 512` スレッド制限によりマルチシーケンス QSA `8/8` 完全一致を保証。
- **適応 `15/23` ノード DFlash-2 Tree・既定 `AHEAD_SAMPLE`・23 トークン Online Suffix・高速マルチターン再開**: ゼロ同期 EWMA バンドパス木幅制御、GPU 自律サンプリング `AHEAD_SAMPLE`、23 トークン `--draft-suffix`、および `checkpoint-draft-window: true` + `prefix-resume: nearest` によりマルチターン再開 TTFT を 32K **`74.3 ms`**・500K **`150.3 ms`**・1M **`547.3 ms`** まで短縮。
