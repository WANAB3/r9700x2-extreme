# Meta Muse Glimmer 1.5 30B Uncensored + QSA + 公式 DFlash-2（1M BF16 KV）

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/MUSE_GLIMMER.md) | **日本語**

**2× AMD Radeon AI PRO R9700（計 `64 GiB` VRAM、ホストオフロード `0 B`）** 上で、最大 **`1,048,576`（1M）トークンの非量子化 BF16 KV キャッシュ**（KV 領域 `7.60 GiB/枚`・1M フル確保後でも **`10.69 GiB/枚` の空き VRAM**）のまま **100% VRAM 常駐**する構成です。公式 5 層ブロック拡散ドラフター（`DFlash-2`・バンドパス適応 `15/23` ノード投機ツリー ＋ 23 トークン Online Suffix ＋ GPU 自律 `AHEAD_SAMPLE`）と、**128-CU BF16 WMMA QSA スパース Attention**（Full Attention 全 13 層 `3,7,...,51` の `tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer`）、および拒否率ゼロの直交無検閲化を統合しています。

- **1M コンテキストでの圧倒的な KV 効率：** GQA `32:2` ＋ `39/52` 層のスライディングウィンドウ（`SWA-2048`）＋ `13/52` 層の Full Attention QSA（`budget=2048, block_size=4`）により、**1 GPU あたりわずか `7.31 KiB/token`**（`1,048,576` トークン全域の BF16 KV が `7.60 GiB/枚` ＋ QSA 末尾状態 `175.5 KiB` で完結）。
- **1M フラッグシップ ＆ CalibFull GPTQ コンテナ：**
  - **`Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2`（`24.18 GiB`・1M フラッグシップ）**：5 ドメイン曲率重み付き直交無検閲ベイク `5dom_rho1_a20_1p`（拒否 `0/44`, `Q_prot < 1e-16`, Stock 比 PPL `+0.02%`）＋ Fisher-MCKP `~4.65 bpw` 混合 `u4/u5/u6/u7 kTrellisMad` ＆ 全 52 層 `i8` `attn_k/v` ＋ **非量子化 BF16 `lm_head`**（実効 **`635.8 GB/s` = GDDR6 `99.3%`**）＋ ネイティブ QSA ＋ `group=128` 回転 `i8` DFlash-2（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq4r-v4-mckp-df2.recipe)、[設定](../../../configs/r9700-x2-muse-glimmer15-hybrid-supreme-iq4r-v4-mckp-qsa.yaml)）。
  - **`IQ4R-V4-DF2`（`22.36 GiB`・262K 密 Attention 最高速）**：MAD-Trellis CalibFull GPTQ トランク（`i8` `lm_head`）＋ `group=128` 回転 `i8` DFlash-2 ＋ 実行時直交拒否方向射影（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)）。
  - **`IQ8R-V4-DF2`（`34.22 GiB`・262K 密 Attention 8-bit）**：8-bit `group=128` FWHT-128 CalibFull GPTQ トランク ＋ `group=128` 回転 `i8` DFlash-2（相対誤差 `0.63%`）（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)）。
  - その他 [`data/recipes/`](../../../data/recipes/) および [`configs/`](../../../configs/) に `IQ5R-V4-MCKP`（`~5.45 bpw`）、`IQ6R-V4-MCKP`（`~6.45 bpw`）、`IQ8R-V4-Plus`（`i8 dyn+cd2+ridge` + BF16 `lm_head`）、完全 0-ULP `BF16x12`（`~46.1–46.9 GiB`, QSA 有無両対応）を同梱。

---

## ベンチマーク（2× R9700, TP=2, `tp-wire: exact`, `bf16` KV, 単一ストリーム `B=1`）

### 1. 公式 BetterBench 実測（`v26.12.2.2`, `corpus v1.0`, コールド nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`）

| ワークロード / カテゴリ（`B=1`, `T=0.7`） | `Hybrid Supreme IQ4R-V4-MCKP + QSA`（`24.18 GiB`, **1M ctx**, BF16 `lm_head`） | `IQ4R-V4-DF2`（`22.36 GiB`, 262K, `i8` `lm_head`） | `IQ8R-V4-DF2`（`34.22 GiB`, 262K, 8-bit GPTQ） |
|---|---:|---:|---:|
| **BetterBench 加重総合（`B=1` 単一）** | **`274.9 tok/s`**（band-pass `271.6`；Greedy **`368.3 tok/s`**；初期比 `+18.0%`） | **`317.5 tok/s`**（update p99 `20.5 ms`） | **`221.6 tok/s`**（p99 `29.2 ms`；20-pass `214.9`） |
| `file_edit` | **`444.1 tok/s`**（`8.67 tok/upd`；Greedy **`471.8 tok/s`**, `9.56 tok/upd`） | **`520.4 tok/s`**（`9.23 tok/step`；`--diagnose` **`714`**） | **`333.3 tok/s`**（Greedy **`341.7`**） |
| `summarization` | **`419.8 tok/s`**（`9.68 tok/upd`） | **`359.1 tok/s`**（`7.32 tok/step`） | **`249.5 tok/s`**（`medium` 時 `267.5`） |
| `math` | **`401.9 tok/s`**（`9.23 tok/upd`） | **`432.7 tok/s`**（`8.55 tok/step`） | **`308.6 tok/s`**（`8.59 tok/step`） |
| `json` | **`390.7 tok/s`**（`8.55 tok/upd`；Greedy **`451.5 tok/s`**, `9.34 tok/upd`） | **`454.9 tok/s`**（Greedy **`483.8`**、短スキーマ **`581.6`**） | **`342.9 tok/s`**（`7.34–8.55 tok/step`） |
| `code` | **`286.0 tok/s`**（Greedy **`301.3 tok/s`**） | **`337.9 tok/s`**（`6.48 tok/step`） | **`236.8 tok/s`**（Greedy **`244.1`**） |
| `reasoning` / `chat` / `prose` | **`198.6 / 170.5 / 128.0 tok/s`**（初期比 `+45.6% / +36.7% / +42.2%`） | **`182.3 / 214.5 / 190.6 tok/s`** | **`133.5 / 186.0 / 139.3 tok/s`** |
| Cold Prefill `2K / 8K / 16K`（Dual-Engine 0-CU SDMA） | **`5,131.0 / 5,822.4 / 5,246.5 tok/s`**（8K 最大 `5,837.2`；初期比 `+28.1%`） | **`4,690.3 / 5,694.7 / 5,547.1 tok/s`** | **`4,583.5 / 5,273.8 / 5,201.7 tok/s`** |

### 2. `32K → 128K → 500K → 1M` 全深度コンテキストスイープ（`Hybrid Supreme IQ4R-V4-MCKP + QSA`, 100% VRAM BF16 KV, 空き `10.69 GiB/枚`）

`max-model-len: 1048576`・`kv-cache-dtype: bf16`・`tp-wire: exact`・`prefix-cache-mib: 16384`・`checkpoint-draft-window: true`・`prefix-resume: nearest`・`checkpoint-slots: 24`・単一ストリーム `B=1` での実測値（各深度で `256` トークン生成、埋め込み事実 `Project Aurora: port=19477, quorum=5` も全深度で正確に抽出）：

| コンテキスト深度（`bf16` KV, 100% VRAM） | Cold Prefill（`tok/s` / TTFT） | マルチターン継続 TTFT | Prefix ヒット ＋ `~4K` 追加 Prefill | 単一 Decode `T=0.7`（`B=1`） | 単一 Decode `T=0.0`（`B=1`） |
|---|---:|---:|---:|---:|---:|
| **`32K`**（`32,517`–`36,369` tok） | **`5,464.3 tok/s`**（`5.95 s`） | **`74.3 ms`**（`cached 32,512`, `+36` tok） | **`4,071.0 tok/s`**（`+3,857` tok / `0.95 s`） | **`228.2 tok/s`**（`5.82 tok/upd`） | **`154.7 tok/s`**（`4.13 tok/upd`） |
| **`128K`**（`129,810`–`133,662` tok） | **`5,420.9 tok/s`**（`23.95 s`） | `1,401.5 ms` *（8K 境界 `+6,961` tok）* | **`4,564.6 tok/s`**（`+10,782` tok / `2.36 s`） | **`220.0 tok/s`**（`5.82 tok/upd`） | **`182.9 tok/s`**（`5.02 tok/upd`） |
| **`500K`**（`493,626`–`497,478` tok） | **`5,031.8 tok/s`**（`98.10 s`） | **`150.3 ms`**（`cached 493,616`, `+41` tok） | **`3,612.9 tok/s`**（`+3,862` tok / `1.07 s`） | **`167.7 tok/s`**（`5.02 tok/upd`） | **`139.1 tok/s`**（`4.13 tok/upd`） |
| **`1M`**（`992,277`–`996,129` tok） | **`4,373.2 tok/s`**（`226.90 s`） | **`653.0 ms`**（`cached 991,232`, `+1,076` tok） | **`2,514.9 tok/s`**（`+4,897` tok / `1.95 s`） | **`200.2 tok/s`**（`6.92 tok/upd`） | **`136.9 tok/s`**（`4.74 tok/upd`） |

### 3. `jarojarojaro-jaro/7900-xtx` 同一 `bench.py` 3 タスク直接比較（単一 `B=1`, `T=0, seed=1, low`）

公開ベンチマークと同じ 3 プロンプト・同一パラメータ（`temperature=0.0`, `seed=1`, `reasoning_effort="low"`, `max_tokens=8192`）で、1× RX 7900 XTX（`Q4_K_M`, 最大 32K）と **2× R9700（`Hybrid Supreme IQ4R-V4-MCKP + QSA`, `1,048,576` BF16 KV フル確保状態）** を比較した結果です：

| ベンチマーク / タスク（`B=1`, `T=0, seed=1, low`） | 1× RX 7900 XTX（`Q4_K_M`, 32K） | 2× R9700（`IQ4R-V4-MCKP + QSA`, **1M BF16 KV**） | 倍率 |
|---|---:|---:|---:|
| `code` — Python スレッドセーフ LRU + TTL + pytest | `196.46 tok/s`（`3,932` tok） | **`337.7–358.9 tok/s`**（実効 `334.0–355.7`, TTFT `104 ms`） | **`1.72–1.83 倍`** |
| `en` — 灯台守と沈没船の信号の英語短編（約 400 語） | `68.11 tok/s`（`732` tok） | **`127.7 tok/s`**（実効 `125.7`, TTFT `109 ms`） | **`1.88 倍`** |
| `tech` — RDB B-tree インデックス構造・探索・分割・削除 | `111.11 tok/s`（`2,213` tok） | **`174.7 tok/s`**（実効 `172.6`, TTFT `109 ms`） | **`1.57 倍`** |
| **3 タスク通算（総生成トークン ÷ 総経過時間）** | `118.50 tok/s`（総時間 `58.03 s`） | **`227.2 tok/s`** 純 Decode / **`224.3 tok/s`** 実効（総時間 **`24.60 s`**） | **`1.92 倍`**（所要時間 `42%`） |
| **8K Cold Prefill** | `931 tok/s` | **`5,822.4 tok/s`**（最大 `5,837.2`） | **`6.25 倍`** |
| **長文脈 単一ストリーム Decode** | **8K** 時点 `92.7 tok/s`（上限 32K） | **1M（`996K`）時点 `200.2 tok/s`（`T=0.7`）/ `136.9 tok/s`（`T=0`）** | **`125 倍`の文脈長で `2.16 倍`高速** |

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

[`start-muse-glimmer15.sh`](../../../start-muse-glimmer15.sh) は既定で **1M フラッグシップ（`Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2`, `max-model-len: 1048576`, `max-num-seqs: 1`）** を起動し、引数で全バリアントを切り替えられます：

```bash
# 1M フラッグシップ: Hybrid Supreme IQ4R-V4-MCKP + QSA + DFlash-2（1,048,576 BF16 KV 100% VRAM）
./start-muse-glimmer15.sh

# 262K 密 Attention 最高速 / 8-bit / 高ビット MCKP / 0-ULP BF16x12 バリアント：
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
| `MAX_NUM_SEQS` | `1`（`hybrid-iq4r-qsa`）/ `2`（他） | 最大同時シーケンス数 |
| `PORT` | `8080` | HTTP サーバーポート |
| `RADIANCE_P2P_SDMA` | `1` | デュアルエンジン 0-CU ハードウェア SDMA 2-shot P2P Prefill（`0` でシェーダ P2P） |

</details>

---

## 主な無劣化 RDNA4 ＆ `core/` 最適化

- **128-CU BF16 WMMA QSA ＋ 木内祖先ブロック直接採点 ＋ 128-CU Split-and-Merge Top-K（0〜1M 全域投機ツリー検証）**: 16 CU スカラー実行だった階層型 `qsa_l2_refine` を廃止（`plane_rows=512` 化で `+358 MiB/枚` の VRAM を追加解放）し、128-CU BF16 WMMA `qsa_score_mx`、各ノードの `tree_kv` 構築と最大 18 個の仮想祖先ブロック採点を一括実行する `qsa_tree_prep`、および負の仮想ページ ID（`<= -2`）を `attn_tree_decode_ghq_h128_gqa16_bf16kv` へ直接渡す 128-CU Split-and-Merge `qsa_select_tree`（`tree_vpg=18`）＋ `ADV_POOL_QSA_TAIL` 部分ブロック K-tail 圧縮へ置換（`4/4` 0-ULP SHA-256 ビット完全一致）。
- **`635.8 GB/s`（GDDR6 物理帯域 `99.3%`）2D グリッド BF16 `lm_head`・BF16 `logit_rerank`・2+2 `gemm_iqr_multi_tiled`**: 非量子化 BF16 `lm_head`（`K=6656, N=101024`）向けに 2D グリッド `logits_gemm_wide_ch_kernel`（`libr4d/r4d_model_bf16.hip`）を実装して `M=16` で `635.8 / 640 GB/s`（物理限界の `99.3%`）を達成。さらに DFlash-2 の `logit_rerank`（`gen_rowtopk_bf16.hip`）の BF16 `lm_head` ネイティブ対応、`m.b_qsa_in` による QSA 層の `ar_rmsnorm_had_quant_i8g` 完全融合、および混合精度 MCKP 射影（`u4/u5/u6/u7` Q/Gate ＋ `i8` K/V）の 2+2 `multi_tiled` Prefill 結合を統合。
- **デュアルエンジン 0-CU ハードウェア P2P SDMA（`ENGINE_0` + `ENGINE_1`）・256 スロットリング・`rad_arch_pass_key`**: `core/device/aql.cpp` で RDNA4 の両 SDMA エンジンを検出し、Shot-2 の `q`（`ENGINE_0`）と `bf16`（`ENGINE_1`）を 2 シグナル `scale` バリア下で同時 DMA 転送、1/2 セグメント転送も両エンジンへストライプ分散。リング長を `64 -> 256`（52 層 208 shots 超）へ拡張してチャンク内のホスト CPU スピン待ち折り返しをゼロ化し、`museglimmer::pass_key` で Prefill/Mixed パスを非キャプチャ維持することで 1M 全域で 0-CU ハードウェア SDMA を常時稼働（8K `5,822.4 tok/s`・500K `5,031.8 tok/s`・1M `4,373.2 tok/s`）。
- **バンドパス適応 `15/23` ノード DFlash-2 Tree・既定 `AHEAD_SAMPLE`・23 トークン Online Suffix・150ms 以下マルチターン再開**: `draft_depth = 23` を解禁し、ゼロ同期 EWMA バンドパス（中分岐 `4.6 <= ema < 6.4` のみ `M=24` / `23` ノードへ拡張し、低受理率 `ema < 4.6` の創作散文と高確信 `ema >= 6.4` の一本道は 1 WMMA タイル `M=16` / `15` ノードを維持）を導入。`--draft-suffix`（最大 23 トークン一括検証）と共存する GPU 自律サンプリング `AHEAD_SAMPLE` を既定 ON にし、`checkpoint-draft-window: true` + `prefix-resume: nearest` + `checkpoint-slots: 24` により `+2,048` ドラフト再計算と 8K 境界巻き戻しを解消（マルチターン再開 TTFT が 32K で **`74.3 ms`**、500K で **`150.3 ms`**）。
- **`GQA=16` 融合 Decode/Prefill GHQ・`16 KiB` LDS 0-ULP 層間 AR・`558.9 GB/s` `kTrellisMad` ホイスト**: `r4dchain` 対応 `attn_{tree_,}decode_ghq_h128_gqa16{,w}_bf16kv` ＋ `attn_prefill_ghq_h128_gqa16{,w}_bf16kv`、512 スレッド版 `ar_rmsnorm_had_quant_i8g`（`26.3 µs/call`・2 GPU テスト `30/30 PASS`）、K ループ定数をホイストした `kTrellisMad`（`558.9 GB/s` = GDDR6 `87.3%`）、および Linux 6.17 `kcompactd0` ストールを防ぐ `HSA_USE_SVM=0` を統合。
