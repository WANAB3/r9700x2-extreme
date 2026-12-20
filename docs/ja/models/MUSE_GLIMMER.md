# Meta Muse Glimmer 1.5 30B Uncensored + 公式 DFlash-2

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/MUSE_GLIMMER.md) | **日本語**

**2× AMD Radeon AI PRO R9700（計 `64 GiB` VRAM、ホストオフロード `0 B`）** 上で **262K 非量子化 BF16 KV キャッシュ**のまま **100% VRAM 常駐**する構成です。公式 5 層ブロック拡散ドラフター（`DFlash-2`・15 ノード最良優先投機ツリー）と、重みを無改変のまま拒否率 `0%` を実現する**実行時直交拒否方向射影**（`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`・層間 `ar_rmsnorm_had_quant_i8g` へ完全融合）を組み合わせています。

- **圧倒的な KV 効率：** GQA `32:2` ＋ `39/52` 層のスライディングウィンドウ（`SWA-2048`）により、**2 GPU 合計わずか `13 KiB/token`**（128K で `1.63 GiB`、256K で `3.25 GiB`）。
- **2 種類の CalibFull GPTQ コンテナ：**
  - **`IQ8R-V4-DF2`（`34.22 GiB`）**：8-bit `group=128` FWHT-128 CalibFull GPTQ トランク ＋ `group=128` 回転 `i8` DFlash-2（相対誤差 `0.63%`）＋ `u2` 粗ヘッド／厳密 `i8` 再ランク（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)）。
  - **`IQ4R-V4-DF2`（`22.36 GiB`）**：単一ストリーム最高速向けの MAD-Trellis CalibFull GPTQ トランク ＋ `group=128` 回転 `i8` DFlash-2 ＋ Online Suffix × DFlash-2 ハイブリッド投機（[レシピ](../../../data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)）。

---

## ベンチマーク（2× R9700, TP=2, 単一ストリーム `B=1`）

### 公式 BetterBench 実測（`v26.12.2.2`, `corpus v1.0`, コールド nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`）

| ワークロード / カテゴリ（`B=1`, `T=0.7`） | `IQ8R-V4-DF2`（`34.22 GiB`, 8-bit GPTQ） | `IQ4R-V4-DF2`（`22.36 GiB`, MAD-Trellis GPTQ） |
|---|---:|---:|
| **BetterBench 加重総合（`B=1` 単一ストリーム）** | **`214.9 tok/s`**（update p99 `28.6 ms`, TTFT p50 `103 ms`） | **`317.5 tok/s`**（update p99 `20.5 ms`, TTFT p50 `111 ms`） |
| `file_edit` | **`284.0 tok/s`**（`8.22 tok/step`；Greedy **`341.7 tok/s`**） | **`520.4 tok/s`**（`9.23 tok/step`；`--diagnose` **`714 tok/s`**） |
| `math` | **`308.6 tok/s`**（`8.59 tok/step`） | **`432.7 tok/s`**（`8.55 tok/step`） |
| `json` | **`315.5 tok/s`**（`8.55 tok/step`） | **`451.7 tok/s`**（`8.82 tok/step`；Greedy **`477.6 tok/s`**、`--diagnose` **`648 tok/s`**） |
| `summarization` | **`249.5 tok/s`**（`medium` 時 `267.5`） | **`359.1 tok/s`**（`7.32 tok/step`） |
| `code` | **`236.1 tok/s`**（`6.46 tok/step`） | **`337.9 tok/s`**（`6.48 tok/step`） |
| `chat` | **`186.0 tok/s`**（`medium` 時 `238.9`） | **`214.5 tok/s`**（`4.24 tok/step`） |
| `prose` / `reasoning` | **`139.3 / 133.5 tok/s`**（`--diagnose` ピーク **`561 tok/s`**） | **`190.6 / 182.3 tok/s`**（`--diagnose` `404 / 462 tok/s`） |
| Cold Prefill `2K / 8K / 16K`（`--prefill` & `--diagnose`） | **`4,375.8 / 4,810.5 / 4,800.0 tok/s`**（2 レーン `rs_ag` `15/15` 0-ULP 一致） | **`4,586.4 / 5,130.3 / 5,121.0 tok/s`**（トレリス展開共有＋QKVG 結合＋Prefill GHQ 融合） |

---

## 変換 ＆ 起動手順

### 1. 全幅 BF16 CalibFull ヘシアンによる変換

`meta-models/Muse-Glimmer-1.5-30B`、`meta-models/Muse-Glimmer-1.5-30B-assistant`（`DFlash-2`）、および（無検閲化する場合）[`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction) を用意します。

```bash
# IQ8R-V4-DF2（34.22 GiB・8-bit 無劣化 CalibFull GPTQ）
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad

# IQ4R-V4-DF2（22.36 GiB・単一ストリーム最高速）の場合は --recipe を
#   data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe に変更
```

### 2. 2× R9700 で起動

[`start-muse-glimmer15.sh`](../../../start-muse-glimmer15.sh) は [`configs/r9700-x2-muse-glimmer15-iq8r.yaml`](../../../configs/r9700-x2-muse-glimmer15-iq8r.yaml) および [`configs/r9700-x2-muse-glimmer15-iq4r-v4.yaml`](../../../configs/r9700-x2-muse-glimmer15-iq4r-v4.yaml) から実行時設定を自動生成して起動します：

```bash
# IQ8R-V4-DF2（デフォルト・8-bit CalibFull GPTQ）
./start-muse-glimmer15.sh

# IQ4R-V4-DF2（単一ストリーム最高速・file_edit 520+ tok/s）
./start-muse-glimmer15.sh --iq4r
```

<details>
<summary><b>起動スクリプトの環境変数オプション</b></summary>

<br>

| 環境変数 | デフォルト | 用途 |
|---|---|---|
| `MUSE_QUANT` | `iq8r` | `iq8r` または `iq4r`（`--iq8r` / `--iq4r` と同等） |
| `MUSE_MODEL` | `$HOME/models/rad/muse-glimmer-1.5-30b-*.rad` | `.rad` コンテナのパス |
| `MUSE_CVEC` | `$HOME/models/.../Muse-Glimmer-1.5-30B-refusal-direction.gguf` | 拒否方向 GGUF のパス |
| `MUSE_UNCENSORED` | `1` | `0` にすると実行時直交拒否方向射影を無効化 |
| `MAX_MODEL_LEN` | `262144` | コンテキスト長（`bf16` KV） |
| `MAX_NUM_SEQS` | `2` | 最大同時シーケンス数 |
| `PORT` | `8080` | HTTP サーバーポート |

</details>

---

## 主な無劣化 RDNA4 カーネル

- **`GQA=16` 融合デコード ＆ 15 ノード投機ツリー検証**: `r4dchain` 対応の `attn_decode_ghq_h128_gqa16{,w}_bf16kv` および `attn_tree_decode_{,_ghq}_h128_gqa16{,w}_bf16kv` により、全 52 層（SWA `window=2048` 39 層 ＋ Full NoPE 13 層）で Split-KV 結合・`sigmoid(gate) * attn_out`・FWHT-128・INT8 量子化を単一カーネルへ融合（`481` AQL records/step、`IQ4R-V4-DF2` `19.4 ms/step`、`IQ8R-V4-DF2` `27.8 ms/step`）。
- **`int4` ＋ `16 KiB` LDS 0-ULP 層間 All-Reduce + Dual-RMSNorm + `cvec` + FWHT-128（`ar_rmsnorm_had_quant_i8g`）**: ローカル `x` のレジスタ保持・Fine-grained P2P 受信の 128-bit `int4` 化・`16 KiB` LDS での post-norm／残差加算／rank-1 拒否方向射影／pre-norm／FWHT-128 INT8 量子化の一括処理（2 GPU セルフテスト `30/30 PASS`）。
- **2-Shot INT8+Scale All-Gather ＆ 2 レーン並列 Prefill**: `ar_rs_sandwich_quant_ag_i8g_kernel` で後半 PCIe 転送量を半減し、2 レーンピンポン `step_pipelined` と組み合わせて `15/15` トークン 0-ULP 完全一致を実現。

- **`558.9 GB/s`（GDDR6 物理帯域 `87.3%`）0-ULP `kTrellisMad` ホイスト・レジスタハンドシェイク P2P AR・Prefill トレリス展開共有・Online Suffix × DFlash-2 ハイブリッド投機**: K ループ内の剰余演算と MAD 定数ロードをホイスト（`19968×6656` `M=16` Cold で `558.9 GB/s` に到達）、`attn_prefill_ghq_h128_gqa16{,w}_bf16kv` 融合＋4 射影結合 `gemm_iqr_multi_tiled`＋2 スロット展開キャッシュ、DFlash-2 全層の `group=128` 回転 `i8` 化（`M<=64` `op_ckv_multi`/`op_qkv_multi`＋`op_gug`）、無劣化 Online Suffix × DFlash-2 木接ぎ木（`draft-suffix: on`、`9/9` SHA-256 完全一致）、および Linux 6.17 `kcompactd0` / KFD SVM ストールを根絶する `HSA_USE_SVM=0` 既定化を統合。
