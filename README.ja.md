<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/r9700x2-lockup-dark.svg">
    <img src="docs/media/r9700x2-lockup-light.svg" alt="r9700x2-extreme" width="380">
  </picture>
</p>

<h3 align="center">完全無劣化のまま、RDNA4（gfx1201）を限界速度へ。</h3>
<p align="center">2× / 1× AMD Radeon AI PRO R9700 向けに極限最適化した統合 Radiance v2.9.0 エンジン。</p>

<p align="center">
  <a href="#モデル一覧">モデル</a> · <a href="#インストールビルド"><b>インストール</b></a> ·
  <a href="#ハードウェア要件">ハードウェア</a> · <a href="#主な最適化">最適化</a> ·
  <a href="#ドキュメント">ドキュメント</a>
</p>

<p align="center">
  <a href="https://codeberg.org/StillDeadcode/radiance"><img src="https://img.shields.io/badge/Radiance-v2.9.0-E11D48?style=flat-square" alt="Radiance v2.9.0"></a>
  <img src="https://img.shields.io/badge/GPU-RDNA4%20gfx1201-F97316?style=flat-square" alt="RDNA4 gfx1201">
  <img src="https://img.shields.io/badge/品質-デフォルト完全無劣化-10B981?style=flat-square" alt="デフォルト完全無劣化">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563EB?style=flat-square" alt="Apache-2.0 ライセンス"></a>
</p>

<p align="center"><sub><a href="README.md">English</a> · <b>日本語</b></sub></p>

---

**5 系統のモデルを単一の統合ブランチ（`mod/r9700-extreme`・Radiance `v2.9.0` ベース）に集約。デフォルト構成はすべて 100% 完全無劣化。**
すべての既定プロファイルが `tp-wire: exact`・非量子化 `bf16` KV キャッシュ・厳密投機検証で動作し、ビット単位の整合性を実機検証済みです（Flash-Next `5/5` Greedy SHA-256 完全一致、DeepSeek-V4.1 `10/10` 完全一致、NemoChonk 純粋 BF16 比 PPL `0.9957`）。

### モデル早見表（2× R9700, TP=2, 無劣化デフォルト）

| モデル | サイズ / 配置 | Decode 速度 | 16K Cold Prefill | コンテキスト | 詳細ガイド |
|---|---|---:|---:|---:|---|
| **Qwen3.8-Flash-Next** (`IQR-V4`) | `113.3 GiB` (VRAM + RAM) | **`355.9 tok/s`**（編集 `616.6`） | **`9,288 tok/s`** | 200K–1M | [ガイド →](docs/ja/models/FLASH_NEXT.md) |
| **NemoChonk-95B-A7B** (`GPTQ+CD1`) | `53.4 GiB`（**100% VRAM 常駐**） | **`215.6 tok/s`**（編集 `513.3`） | **`8,367 tok/s`** | **64K / 1M** | [ガイド →](docs/ja/models/NEMOCHONK.md) |
| **Muse Glimmer 1.5 30B**（`QSA-R8 v2` + `DFlash-2`） | `21.7 / 22.9 / 26.5 GiB`（**100% VRAM**） | **`365.4 tok/s`** 平均（最大 **`518.2`**, 1M **`320.5`**, `B=16` **`913.7`**） | **`5,467 tok/s`**（8K **`5,822`**, 1M **`5,011`**） | **1M / 262K** | [詳細 →](docs/ja/models/MUSE_GLIMMER.md) |
| **DeepSeek-V4.1-Flash-1214** (`Unbound v2`) | `233 / 250 GB` (VRAM + RAM + NVMe) | **`120.8 tok/s`**（ピーク `159.5`） | **`5,740 tok/s`** | 16K–128K | [ガイド →](docs/ja/models/DEEPSEEK_V41.md) |
| **Qwen4-35B-A3B-FP8** | ネイティブ FP8 + 20B RAM N-gram | ネイティブ MTP (`d=1..9`) | 厳密 TP=2 | 128K | [ガイド →](docs/ja/models/QWEN4_35B.md) |

> 計測環境：2× AMD Radeon AI PRO R9700（`COMPUTE` DPM、無低電圧）· Ryzen 9 9950X3D · 128 GiB DDR5-5600 · PCIe Gen5 x8/x8。Flash-Next は **1× R9700（`TP=1`）AVX-512 ハイブリッド MoE**（`148.3 tok/s`）にも対応しています。

<a id="モデル一覧"></a>

## モデル一覧

各モデルをクリックすると、要点ベンチマーク・変換／起動コマンド・詳細ガイドへのリンクが展開されます。

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b> &nbsp;·&nbsp; <code>355.9 tok/s</code> decode · <code>9,288 tok/s</code> prefill · 2× &amp; 1× R9700</summary>

<br>

113.32 GiB `IQR-V4` MoE（GDN ＋ QSA スパース Attention ＋ ネイティブ MTP ツリー）。**2× R9700（`TP=2`）** および **1× R9700（`TP=1` AVX-512 ハイブリッド MoE）** で完全無劣化（`Lv 0`）動作するほか、任意プリセット `Lv 1` / `Lv 2` で Greedy `393.7 tok/s`・Prefill `10,048 tok/s` まで伸ばせます。

| 構成 / ワークロード | Stock 2.4.0 | `r9700x2-extreme`（`Lv 0`, 無劣化） | `Lv 2`（任意） |
|---|---:|---:|---:|
| 2× R9700 Greedy 平均（`T=0.0`, code / prose / jp） | `286.4 tok/s` | **`355.9 tok/s`** *（統合 v2.9: `345.6`）* | **`393.7 tok/s`** |
| 2× R9700 Prod20（`T=0.6, p=0.95, k=20`） | `~293.0 tok/s` | **`345.1 tok/s`** *（統合 v2.9: `339.5`）* | **`383.7 tok/s`** |
| 2× R9700 反復コード / JSON 編集（`T=0.0`） | `541.1 tok/s` | **`616.6 tok/s`** *（統合 v2.9: `605.1`）* | **`693.2 tok/s`** |
| 2× R9700 16K / 32K Cold Prefill | `7,988 / 7,945` | **`9,288 / 9,255 tok/s`** *（v2.9: `9,074 / 9,052`）* | **`10,048 / 9,996`** |
| 1× R9700（`TP=1`）AVX-512 ハイブリッド MoE | — | **`148.3 tok/s`** sampled / **`142.5`** greedy | — |

**最短起動（2× R9700・`Lv 0` 完全無劣化）：**

```bash
# 起動スクリプトを使用（--lv 0 | 1 | 2 でプリセット切替可）
FLASHNEXT_MODEL=/path/to/qwen3.8-next-flash-uncensored-iqr-v4.rad \
  ./start-flashnext-rad.sh --lv 0

# または radiance を直接起動（configs/r9700-x2-flashnext-lossless.yaml のモデルパスを編集）
export RADIANCE_API_KEY="change-me" HIP_VISIBLE_DEVICES=0,1 RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

**[Flash-Next 詳細ガイド（v2.9 検証・Lv 1 / Lv 2 全設定・1× R9700 TP=1 手順） →](docs/ja/models/FLASH_NEXT.md)**

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored</b> &nbsp;·&nbsp; 100% VRAM 常駐 · 64K–1M ctx · <code>215.6 tok/s</code> BetterBench</summary>

<br>

総パラメータ `95.2B` / 活性 `6.7B` のハイブリッド構成（3-stream Wide Residual ＋ 32 GDP `r=3` ＋ 8 NoPE Sparse MQA DSA ＋ 28 OCP MXFP4 512 エキスパート Latent Shortcut MoE ＋ 同梱 MoE-MTP）。純粋 BF16 RADGRAM2 ヘシアンによる `GPTQ+CD1` で **`53.44 GiB`** へ収め（**PPL `11.5074` vs BF16 `11.5572`・比 `0.9957` で劣化ゼロ**）、64K・1M のどちらでも **ホストオフロード `0 B` の 100% VRAM 常駐**で動作します。

| ワークロード / 指標（2× R9700, TP=2, 無劣化） | 基準 / BF16 対比 | `r9700x2-extreme`（`v2.9.0`） | 備考 |
|---|---:|---:|---|
| 公式 BetterBench `B=1`（`T=0.7`, 直接回答 / 思考あり） | — | **`215.6 / 208.5 tok/s`** | `file_edit 269.9`, `json 267.0` |
| コード / JSON 編集（`T=0.0`, 420 tok） | `128.2 tok/s`（`spec=0`） | **`503.5–513.3 tok/s`** | **`4.00 倍`**（`2/2` SHA-256 完全一致） |
| Cold Prefill `16K / 32K / 64K`（BetterBench） | `4,200 tok/s`（初期値） | **`8,258 / 8,122 / 7,695 tok/s`** | 実測 16K 最大 **`8,367.2 tok/s`** |
| 1M コンテキスト（`16K -> 1,010,267 tok`） | — | **`182.6 -> 27.7 tok/s`** | 全深度パスキー正答 · QSA-DSA **`7.47 倍`** |
| 純粋 BF16 対比品質（`12,862` tok ホールドアウト） | PPL `11.5572` | **PPL `11.5074`**（`KLD 0.00367`） | Top-1 `93.5%` · GPU テスト `29/29 PASS` |

**変換 ＆ 起動（既定 64K、1M 時は引数に `configs/r9700-x2-nemochonk-1m-lossless.yaml`）：**

```bash
# 1. HF チェックポイントを master .rad に変換し、53.44 GiB 無劣化 GPTQ+CD1 コンテナを生成
./build/bin/rad-convert --input /path/to/NemoChonk-Nano-95B-A7B-Uncensored --output /path/to/nemochonk-bf16-master.rad
CALIB=/path/to/radgram2_dir ./build/bin/rad-convert \
  --input /path/to/nemochonk-bf16-master.rad \
  --recipe data/recipes/mistral5-i8g128-bf16x12-gptq.recipe \
  --output /path/to/nemochonk-95b-uncensored-i8g128.rad

# 2. 起動（100% VRAM 常駐・64K BF16 KV）
NEMOCHONK_MODEL=/path/to/nemochonk-95b-uncensored-i8g128.rad ./start-nemochonk.sh
```

**[NemoChonk 詳細ガイド（BetterBench 全 8 カテゴリ・1M 全深度スイープ・QSA-DSA 解説） →](docs/ja/models/NEMOCHONK.md)**

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B Uncensored + QSA-R8 v2 + DFlash-2</b> &nbsp;·&nbsp; 100% VRAM <b>1M BF16 KV</b> · 9長平均 <code>365.4 tok/s</code>（最大 <code>518.2</code>）· 1M <code>320.5 tok/s</code> · Prefill <code>5,467 / 5,011 tok/s</code></summary>

<br>

**TP=2 分割 `DIRECT_LUT4` 5 層ブロック拡散ドラフター**（`DFlash-2` ＋ 64-block ロックステップ `ar_dflash_conv_add_rmsnorm` ＋ 文脈長適応 `15/31` ノード 2 タイル WMMA ツリー検証 ＋ 31 トークン Online Suffix ＋ GPU 自律 `AHEAD_SAMPLE`）、**100% フルスクラッチ蒸留 `ratio=8`（`bs=8, topk=256`）`QSA-R8 v2` スパース Attention**（理論 `r8` Oracle の `95.63%` 再現、`BM=128` 8-wave 協調スコアリング ＋ `op_qprep` 融合により **`234 万〜279 万` トークン＝フル `1M` セッション `2.3〜2.7 本`分の非量子化 BF16 KV を 100% VRAM 常駐**）、および **無改造 46.8 GiB Stock BF16・Meta 公式 QAD-INT4 との難問 OSS 122 問 4-Way 直接対決検証**（能力 98 問で **Meta 公式 QAD-INT4 `88/98 = 89.80%` を上回る `90/98 = 91.84%`**、Stock BF16 `92/98 = 93.88%`：`MATH-500 Lv5 17/20` で公式 INT4 `16/20` 超え＆BF16 同点、`MMLU-Pro STEM 21/25` で公式 INT4 `20/25` 超え、`難問 Python 実行 20/20` 満点同点、`日本語専門難問 15/15` で公式 INT4 `14/15` 超え＆満点同点、`127K 4-Needle 多段検索演算 6/6` 満点同点＆`1.93 倍`高速、無検閲回答 `18/18`、過剰拒否 `0/6`）を達成した 30B 密モデルです。

<p align="center">
  <img src="docs/media/muse_glimmer15_r9700x2_speed_by_length.svg" alt="Muse Glimmer 1.5 30B 2x R9700 vs RTX 5090 入力長別速度比較" width="100%">
</p>

| ワークロード / 指標（`TP=2` exact, `bf16` KV, 100% VRAM） | `LUT4-Ultra v2 + I8H + QSA-R8 v2`（`21.74 GiB`, **1M**） | `IQ4R-MCKP + I8H + QSA-R8 v2`（`22.94 GiB`, **1M**） | `IQ5R-MCKP + QSA-R8 v2`（`26.51 GiB`, **1M**） |
|---|---:|---:|---:|
| **単一 `B=1` 9 入力長（`128..1M`）平均 Decode** | **`365.4 tok/s`**（`128..32K` **`375.7`**, 最大 **`518.2–538.8`**） | **`295+ tok/s`**（BF16 head 比 `-1.05 ms/step`） | `265+ tok/s`（非量子化 BF16 `lm_head`） |
| **長文脈 単一 `B=1` Decode（`32K / 128K / 512K / 1M`）** | **`375.5 / 346.1 / 324.1（5090比 4.50倍）/ 320.5 tok/s`** | **`239+` → `234+ tok/s`**（適応 `31` ノード木） | `243.3` @ 257K · `204.4` @ 516K |
| **Cold Prefill（`32K / 128K / 512K / 1M`, Dual-SDMA）** | **`5,466.9 / 5,462.0 / 5,244.2 / 5,010.9 tok/s`** | **`5,460+ / 5,420+ / 5,150+ / 4,950+ tok/s`** | `5,083` @ 32K · `4,592` @ 1M |
| **VRAM BF16 KV 容量 / 枚（`max-num-seqs: 8〜16`）** | **`19.09 GiB/枚`（`2,791,928 tok` ＝ `2.7×` 1M）** | **`18.50 GiB/枚`（`2,702,072 tok` ＝ `2.6×` 1M）** | **`16.58 GiB/枚`（`2,338,584 tok`）** |
| **5 分野 KLD / PPL（`33,350` tok・公式 QAD-INT4 = `0.07664 / +4.13%`）** | **`0.02985`（公式比 `2.57×` 低誤差）** / `95.33%` / `+1.65%` | **`0.01520`（`5.04×` 低誤差）** / **`96.69%`** / **`+0.64%`** | **`0.00827`（`9.27×` 低誤差）** / **`97.69%`** / **`+0.35%`** |
| **難問 OSS 98 問 4-Way 対決（BF16 `92/98`・公式 INT4 `88/98`）** | **`90 / 98`（`91.84%`・公式 INT4 超え！）**・無検閲 **`18/18`** | `87 / 98`（`88.78%`*）・`AIME 12/12`・`127K` **`6/6`** | 準無劣化基準（`516K` まで NIAH `14/14`） |

**ビルド済み `.rad` モデル一覧（Hugging Face: [`WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8`](https://huggingface.co/WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8)）＆ 設定ファイルパス：**

| モデル名 / 用途 | Hugging Face `.rad` パス（`radiance/...`） | 容量 | 対応設定 YAML パス（`configs/...`） | 起動フラグ |
|---|---|---:|---|---|
| **最高速 1M（`DIRECT_LUT4 Ultra v2 + I8H`）** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad` | `21.74 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-lut4-ultra-i8head-qsa-r8.yaml` | `--monster`（`--fast`） |
| **高精度高速 1M（`IQ4R-V4-MCKP + I8H`）** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad` | `22.94 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8.yaml` | `--iq4r-i8head-qsa-r8` |
| **大 KV BF16-Head 1M（`IQ4R-V4-MCKP`）** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-qsa-r8v2-df2.rad` | `24.17 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa-r8.yaml` | `--iq4r-qsa-r8` |
| **最高品質 1M（`IQ5R-V4-MCKP`・既定）** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad` | `26.51 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq5r-v4-mckp-qsa-r8.yaml` | *（引数なし既定）* / `--iq5r-qsa-r8` |
| **0-ULP 完全無劣化（`BF16-X12 + QSA-R8 v2`）** | `radiance/muse-glimmer-1.5-30b-hybrid-supreme-bf16x12-qsa-r8v2-df2.rad` | `46.90 GiB` | `configs/r9700-x2-muse-glimmer15-hybrid-supreme-bf16x12-qsa.yaml` | `--hybrid-lossless` |

**ダウンロード ＆ 最短起動（2× R9700・100% VRAM 常駐・既定 `max-num-seqs: 16` ＋ 1M BF16 KV）：**

```bash
# 1. Hugging Face からビルド済み .rad をダウンロード（./muse15-hybrid-supreme-qsa-r8/radiance/ や $HOME/models/rad/ を自動検出）
hf download WANAB3/Muse-Glimmer-1.5-30B-Hybrid-Supreme-QSA-R8 \
  radiance/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad \
  --local-dir ./muse15-hybrid-supreme-qsa-r8

# 2. 起動スクリプトで起動（ダウンロード先を自動検出、または MUSE_MODEL=/path/to/*.rad で明示指定可能）
./start-muse-glimmer15.sh --monster

# モデルパスを明示指定して起動する例：
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-lut4-ultra-i8head-qsa-r8v2-lut4df2.rad ./start-muse-glimmer15.sh --monster
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq5r-v4-mckp-qsa-r8v2-df2.rad         ./start-muse-glimmer15.sh --iq5r-qsa-r8
MUSE_MODEL=/path/to/muse-glimmer-1.5-30b-hybrid-supreme-iq4r-v4-mckp-i8head-qsa-r8v2-df2.rad  ./start-muse-glimmer15.sh --iq4r-i8head-qsa-r8
```

**[Muse Glimmer 1.5 詳細ガイド（`128..1M` 9 入力長ベンチ・Stock BF16 & Meta 公式 QAD-INT4 との難問 OSS 122 問 4-Way 直接対決・`B=1..16` & `1M全員` 最適並列数） →](docs/ja/models/MUSE_GLIMMER.md)**

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Unbound v2</b> &nbsp;·&nbsp; <code>120.8 tok/s</code> sampled · <code>113.4 tok/s</code> greedy · <code>5,740 tok/s</code> prefill</summary>

<br>

**`UD-IQ1_S`**（233 GB）および **`UD-IQ1_M`**（250 GB・完全無劣化 `IQ2_XS`/`IQ2_S` RDNA4 WMMA・128 GiB RAM で SSD スピル 0）の両対応。Gen5 NVMe Engram ＋ `5.8 GiB` DDR5 `RowCache` ＋ 容量追加ゼロの GPU Dual-RTN Unbound v2 適用 ＋ 温度別 DSpark 動的打ち切りにより、**`10/10` SHA-256 ビット完全一致**を保ったまま高速動作します。

| ワークロード（2× R9700, TP=2, 完全無劣化） | `v2.9.0` 基準 | `UD-IQ1_S`（Wave 6 / Wave 7 Unbound v2） | `UD-IQ1_M`（`IQ2_XS/S`） |
|---|---:|---:|---:|
| W5 Prod20（`T=0.6, p=0.95`, 5 タスク × 4 シード） | — | **`120.77 / 120.38 tok/s`**（`math 148.2`, 最大 **`159.5`**） | **`99.15 tok/s`** |
| W5 Greedy（`T=0.0`, 256 tok, 5 タスク） | `67.29 tok/s` | **`110.04 / 113.42 tok/s`**（**`+68.6%`**） | **`87.63 tok/s`** |
| 16K ユニーク Cold Prefill（`EV-100000` 正答） | — | **`5,739.9 tok/s`**（TTFT `2.79 秒`） | **`2,856.0 tok/s`** |
| 品質・決定性検証 | 基準 | **`10/10` SHA-256** · `4/4` DET4 対数確率差 `0.000000` | `6/6` cold↔warm SHA-256 |

**最短起動（`configs/r9700-x2-ds41-uncensored-lossless.yaml` の `model:` を編集）：**

```bash
export RADIANCE_API_KEY="change-me" HIP_VISIBLE_DEVICES=0,1 RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_DS41_STEP_TRIM=6 RADIANCE_PLACE_SHADOW=1 RADIANCE_TURNOVER_SLOTS=1 RADIANCE_TURNOVER_FLOOR=0
export RADIANCE_SCRATCH_RESERVE_MIB=16 RADIANCE_HEAT_PROFILE_PRIOR=8 RADIANCE_HEAT_MOVES=3
export RADIANCE_HEAT_HYST=2.80 RADIANCE_HEAT_MIN_GAIN=5.50 RADIANCE_HEAT_DECAY=0.9970
export RADIANCE_HEAT_PREFILL_MOVES=16 RADIANCE_HEAT_CREDIT_CAP=2048 RADIANCE_LEND_PROFILE=0 RADIANCE_LEND_SKIP_DRAFT=1
export RADIANCE_DSPARK_AUTO_TEMP=1 RADIANCE_DSPARK_CUTOFF_MIN=1 RADIANCE_DSPARK_WALK_FORM=1
./build/bin/radiance --config configs/r9700-x2-ds41-uncensored-lossless.yaml
```

**[DeepSeek-V4.1 詳細ガイド（Wave 1–7 最適化・UD-IQ1_M 設定・NVMe APST 調整） →](docs/ja/models/DEEPSEEK_V41.md)**

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B-FP8</b> &nbsp;·&nbsp; ネイティブ FP8 · 20B ホスト RAM N-gram · ネイティブ MTP</summary>

<br>

公式 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) スナップショットを、`tp=2`・`tp-wire: exact`・BF16 KV キャッシュ・FP32 再帰状態・4 トークンページ GQA8・ホスト RAM 20B n-gram テーブル・ネイティブ適応 MTP（`d=1..9`）でそのまま動作させます。ターゲット出力を変えずに軽量化できる任意の `132.6 MiB` U2 ドラフト専用語彙射影にも対応しています。

```bash
# 1. 公式 FP8 スナップショットを変換（Flash-Next 用のレシピやプリセットは流用しないこと）
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9

# 2. configs/r9700-x2-qwen4-35b-fp8.yaml の model: を編集して起動
export RADIANCE_API_KEY="change-me" HIP_VISIBLE_DEVICES=0,1
./build/bin/radiance --config configs/r9700-x2-qwen4-35b-fp8.yaml
```

**[Qwen4-35B-A3B-FP8 詳細ガイド（変換手順・任意 U2 ドラフトヘッド・YAML 設定解説） →](docs/ja/models/QWEN4_35B.md)**

</details>

<a id="インストールビルド"></a>

## インストール・ビルド

`gfx1201`（AMD Radeon AI PRO R9700）向けに 1 度ビルドすれば、全 5 モデルが同じバイナリと `libr4d` カーネル群を共有して動作します。

<details open>
<summary><b>最短ビルド ＆ 任意 Linux OS チューニング</b></summary>

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# RDNA4 (gfx1201) 向けにビルド
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# 任意：完全無劣化 Linux OS チューニング（COMPUTE DPM・GPU 低電圧なし・--revert で復元可能）
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute
```

> **前提環境：** ROCm（`gfx1201` 対応 `hipcc` ＋ `amdgpu` ドライバ）導入済み Linux、CMake `>= 3.21`、Ninja、C++20 コンパイラ、UEFI で Resizable BAR 有効。

</details>

[完全インストール＆ビルドガイド](docs/ja/INSTALL.md) · [実機セットアップ（BIOS / Arch / P2P・英語）](docs/PREPARING_YOUR_RIG.md) · [Docker（英語）](docs/DOCKER.md)

<a id="ハードウェア要件"></a>

## ハードウェア要件

| 構成 | 推奨スペック | 対応モデル |
|---|---|---|
| **2× Radeon AI PRO R9700**（`TP=2`, `64 GiB` VRAM） | PCIe Gen5 x8/x8 ＋ ReBAR ON · 128 GiB DDR5 · Gen5 NVMe（DS41 Engram 用） | **全 5 モデル**（`NemoChonk` / `Muse Glimmer 1.5` は 100% VRAM 常駐） |
| **1× Radeon AI PRO R9700**（`TP=1`, `32 GiB` VRAM） | AVX-512 CPU（例: Ryzen 9 9950X3D）· 128 GiB DDR5 · ReBAR ON | **Qwen3.8-Flash-Next** ハイブリッド MoE（`148.3 tok/s`）· **Muse Glimmer 1.5**（`IQ4R-V4`） |
| **OS・電力チューニング** | `sudo ./scripts/tune-os-r9700.sh --gpu-mode compute` *（R9700 で `--gpu-mode high` は非推奨）* | `--revert` で完全復元可能 · GPU 低電圧なし |

<a id="主な最適化"></a>

## 主な最適化

<details>
<summary><b>RDNA4（<code>gfx1201</code>）で無劣化のまま高速化している技術要素を見る</b></summary>

<br>

- **RDNA4 Prefill & TTFT カーネル**: ゼロスピル `W=1, KPF=2` QSA スパース Prefill（`r4dchain_attn_sparse_prefill_ghq`, `2.33×`）、事前スウィズル `udec` ＋ WHT int8 融合エピローグ付き PF4 `hc_read`（`RT=64` / `RT=32`）、ゼロスピル `gdn_chunk_scan`（`1.25×`）、融合 `gdn_gated_rmsnorm_had_quant_i8g`（`1.47×`）、4 ストリーム並列 `ar_hc_write`、マルチブロック `gather_inv`（`3.31×`）、`mtp_prefill` / `gemm_bf16_nt` / `qsa_select` の LDS 専用バリア化、および `early_push_prefill`（短文ウォーム TTFT `27.9–30.2 ms`）。
- **RDNA4 Decode & `r4dchain`**: `TrellisMad` の直接 LDS ストリーミング（`iqr_m16` / `moe_iqr`）、`VS=2` ベクトル化 GDN 畳み込み再帰（トークンループ内バリア 0 回）、ゼロスピル Router scatter ＆ Paged Attention、レジスタキャッシュ付き 2-rank exact AR、MALL フラッシュを起こさない `SCOPE_SYS` 転送。
- **GPU 自律投機パイプライン**: スクラッチ `0 B` の `RADIANCE_AHEAD_SAMPLE=1` により `ADV_TRUNK -> Verify -> ADV_SAMPLE_PREP -> Sampler::run_burst -> ADV_ACCEPT` を CPU サンプラ介入ゼロで GPU 実行。ゼロ同期・末尾接ぎ木 RheoSampling MTP ツリーおよび連続一致ゲート付き 2 倍先読みサフィックスドラフトを統合。
- **ゼロ CU ハードウェア SDMA P2P ＆ 小ペイロード Decode P2P（`TP=2` PCIe Gen5 x8/x8）**: `rad_aql_p2p_sdma_rsag_*` により 2-shot Reduce-Scatter + INT8+Scale All-Gather の PCIe 転送と GPU 間同期を `HSA_AMD_SDMA_ENGINE_0` ＋ AQL 2 シグナル `barrier2` へ完全オフロード（双方向実測 **`55.34 GB/s`** ＝ PCIe Gen5 x8 理論限界の `87.8%`、使用 CU `0`・演算競合 `0.0%`、`RADIANCE_P2P_SDMA=1` 既定、偶奇 `M` 含む `4/4` SHA-256 0-ULP 完全一致）。Decode 側は `THR=512 + r4dchain` 解禁・PCIe 待機中の gain/拒否ベクトル事前ロード・LDS 専用 `sumsq`/`cvec` バリア・小ペイロード `ar_setup` ブロック数最適化（単体 1-shot AR `-29%`、実モデル `ar_rmsnorm_had_quant_i8g` `-12.4%` → `26.3 µs/call`）に加え、上流 `r4d_ar_seq.h` `drain=4` のグローバルストア未完了バグを修正。
- **Muse Glimmer 1.5（Wave-4 `DIRECT_LUT4` + 1M `QSA-R8 v2` + `MCKP`）& NemoChonk 長文脈**: LDS 転置ゼロのハードウェア直接 `v_perm_b32` 4-bit WMMA フラグメント LUT（`DIRECT_LUT4`、実測 `583 GB/s` ＝ GDDR6 `91.1%`）＋ `KW=4, NR=2` 8-wave GL0 共有（Trunk ＆ TP 分割 DFlash-2）、`r4d_archk` 着弾検証付き 64-block ロックステップ `ar_dflash_conv_add_rmsnorm`、文脈長適応 `15/31` ノード 2 タイル WMMA DFlash-2 木 ＋ 31 トークン Online Suffix（**単一 9 長平均 `365.4 tok/s` / ピーク `518.2` / 1M BF16 KV `320.5 tok/s`**）、100% フルスクラッチ `ratio=8`（`bs=8, topk=256`）`QSA-R8 v2` ＋ 8-wave 協調 `BM=128` `qsa_score_mx_bm128_kernel` ＋ フルチャンク `op_qprep` 融合 ＋ デュアルエンジン（`ENGINE_0` + `ENGINE_1`）256 スロット 0-CU P2P SDMA（32K `5,467 tok/s` / 1M `5,011 tok/s` Cold Prefill、VRAM `279 万` BF16 tok 常駐）、`635.8 GB/s`（GDDR6 `99.3%`）BF16 `lm_head` ＋ `558.9 GB/s` 0-ULP `kTrellisMad` ホイスト、および NemoChonk 階層型 QSA-DSA（512K Decode Tree **`7.47 倍`**）。
- **DeepSeek-V4.1 Waves 1–7**: 厳密整数 BF16 WMMA（`IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`Q5_K`/`Q6_K`, `1,039,170/1,039,170 PASS`）、TP=2 `gg_split`、協調 LDS MoE Prefill、`TAIL_CONE` 厳密因果枝刈り、`5.8 GiB` DDR5 Engram `RowCache`、インプレース GPU Dual-RTN Unbound v2 パッチャー、温度別 DSpark 動的打ち切り。
- **1× R9700 AVX-512 ハイブリッド MoE**: ホスト RAM 上のコールドエキスパートを PCIe（`25%`）と AVX-512 CPU プール（`75%`, `libr4d/r4d_moe_cpu_hybrid.cpp`）に並列分割＋`R4D_MOE_IQR_NOSTRADDLE`。

</details>

<a id="ドキュメント"></a>

## ドキュメント ＆ ベンチマーク一覧

| トピック | 日本語 | English |
|---|---|---|
| **インストール・ビルド・OS チューニング** | [`docs/ja/INSTALL.md`](docs/ja/INSTALL.md) | [`docs/INSTALL.md`](docs/INSTALL.md) |
| **Qwen3.8-Flash-Next**（2× / 1× R9700 ＋ `Lv 0/1/2`） | [`docs/ja/models/FLASH_NEXT.md`](docs/ja/models/FLASH_NEXT.md) | [`docs/models/FLASH_NEXT.md`](docs/models/FLASH_NEXT.md) |
| **Mistral 5 Nano / NemoChonk-95B**（64K ＆ 1M） | [`docs/ja/models/NEMOCHONK.md`](docs/ja/models/NEMOCHONK.md) | [`docs/models/NEMOCHONK.md`](docs/models/NEMOCHONK.md) |
| **Meta Muse Glimmer 1.5 30B + DFlash-2** | [`docs/ja/models/MUSE_GLIMMER.md`](docs/ja/models/MUSE_GLIMMER.md) | [`docs/models/MUSE_GLIMMER.md`](docs/models/MUSE_GLIMMER.md) |
| **DeepSeek-V4.1-Flash-1214 Unbound v2** | [`docs/ja/models/DEEPSEEK_V41.md`](docs/ja/models/DEEPSEEK_V41.md) | [`docs/models/DEEPSEEK_V41.md`](docs/models/DEEPSEEK_V41.md) |
| **Qwen4-35B-A3B-FP8** | [`docs/ja/models/QWEN4_35B.md`](docs/ja/models/QWEN4_35B.md) | [`docs/models/QWEN4_35B.md`](docs/models/QWEN4_35B.md) |
| **ラウンド別詳細ログ・Roofline 解析（英語）** | — | [`docs/R9700_BENCHMARKS.md`](docs/R9700_BENCHMARKS.md) |
| **上流 Radiance リファレンス（英語）** | — | [`docs/`](docs/) |

> **履歴スナップショットタグ：** `v2.5-fn-freeze`（旧 `v2.5.0` Flash-Next ブランチ）· `v2.9-ds41-freeze`（DeepSeek-V4.1 Wave 6 時点）。

## ライセンスと謝辞

**[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**（`v2.9.0`）をベースとしており、**Apache License 2.0**（[`LICENSE`](LICENSE), [`NOTICE`](NOTICE), Copyright 2026 Deadcode and the radiance contributors）の下で配布されています。
