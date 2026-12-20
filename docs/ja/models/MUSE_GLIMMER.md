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
| **BetterBench 加重総合（`B=1` 単一ストリーム）** | **`221.6 tok/s`**（update p99 `29.2 ms`, TTFT p50 `99 ms`；20-pass `214.9`） | **`317.5 tok/s`**（update p99 `20.5 ms`, TTFT p50 `111 ms`） |
| `file_edit` | **`333.3 tok/s`**（`9.10 tok/step`；Greedy **`341.7 tok/s`**） | **`520.4 tok/s`**（`9.23 tok/step`；`--diagnose` **`714 tok/s`**） |
| `math` | **`308.6 tok/s`**（`8.59 tok/step`） | **`432.7 tok/s`**（`8.55 tok/step`） |
| `json` | **`342.9 tok/s`**（`7.34–8.55 tok/step`） | **`454.9 tok/s`**（`9.14 tok/step`；Greedy **`483.8 tok/s`**、短スキーマ **`581.6 tok/s`**） |
| `summarization` | **`249.5 tok/s`**（`medium` 時 `267.5`） | **`359.1 tok/s`**（`7.32 tok/step`） |
| `code` | **`236.8 tok/s`**（`6.68 tok/step`；Greedy **`244.1 tok/s`**） | **`337.9 tok/s`**（`6.48 tok/step`） |
| `chat` | **`186.0 tok/s`**（`medium` 時 `238.9`） | **`214.5 tok/s`**（`4.24 tok/step`） |
| `prose` / `reasoning` | **`139.3 / 133.5 tok/s`**（`--diagnose` ピーク **`561 tok/s`**） | **`190.6 / 182.3 tok/s`**（`--diagnose` `404 / 462 tok/s`） |
| Cold Prefill `2K / 8K / 16K`（`RADIANCE_P2P_SDMA=1`, 0-CU SDMA） | **`4,583.5 / 5,273.8 / 5,201.7 tok/s`**（8K `+9.6%` vs シェーダ P2P `4,963.4`） | **`4,690.3 / 5,694.7 / 5,547.1 tok/s`**（8K `+11.0%` vs SDMA 導入前 `5,130.3`） |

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
| `RADIANCE_P2P_SDMA` | `1` | ゼロ CU ハードウェア SDMA 2-shot P2P Prefill（`0` でシェーダ P2P へフォールバック） |

</details>

---

## 主な無劣化 RDNA4 カーネル

- **`GQA=16` 融合デコード ＆ 15 ノード投機ツリー検証**: `r4dchain` 対応の `attn_decode_ghq_h128_gqa16{,w}_bf16kv` および `attn_tree_decode_{,_ghq}_h128_gqa16{,w}_bf16kv` により、全 52 層（SWA `window=2048` 39 層 ＋ Full NoPE 13 層）で Split-KV 結合・`sigmoid(gate) * attn_out`・FWHT-128・INT8 量子化を単一カーネルへ融合（`481` AQL records/step、`IQ4R-V4-DF2` `19.4 ms/step`、`IQ8R-V4-DF2` `27.8 ms/step`）。
- **`int4` ＋ `16 KiB` LDS 0-ULP 層間 All-Reduce + Dual-RMSNorm + `cvec` + FWHT-128（`ar_rmsnorm_had_quant_i8g`）**: ローカル `x` のレジスタ保持・Fine-grained P2P 受信の 128-bit `int4` 化・`16 KiB` LDS での post-norm／残差加算／rank-1 拒否方向射影／pre-norm／FWHT-128 INT8 量子化の一括処理（2 GPU セルフテスト `30/30 PASS`）。
- **ゼロ CU ハードウェア SDMA 2-Shot P2P エンジン ＆ 2 レーン並列 Prefill（`RADIANCE_P2P_SDMA=1`）**: `rad_aql_p2p_sdma_rsag_begin`/`end`（`core/device/aql.cpp`, `libr4d/r4d_fused_quant.hip`）により、Reduce-Scatter（`x[peer_r0..]`）と INT8+Scale All-Gather（`q`, `res`, `s`）の PCIe 転送をすべて `HSA_AMD_SDMA_ENGINE_0`（双方向実測 **`55.34 GB/s`** ＝ PCIe Gen5 x8 理論限界の `87.8%`、使用 CU `0`・同時演算の速度低下 `0.0%`）と AQL 2 シグナル `barrier2` パケットへオフロード（偶奇 `M` 含む Greedy `4/4` SHA-256 0-ULP 完全一致、8K/16K Cold Prefill で `IQ4R-V4-DF2` `5,695 / 5,547 tok/s`・`IQ8R-V4-DF2` `5,274 / 5,202 tok/s` に到達）。
- **小ペイロード Decode P2P 高速化（`THR=512 + r4dchain`）**: 512 スレッド版 `ar_rmsnorm_had_quant_i8g` での `r4dchain` 解禁、PCIe `while_wait()` 中の RMSNorm gain＋拒否ベクトル事前ロード、層あたり 6 回の `__syncthreads()` を有効 reduction wave のみの LDS バリアへ置換、2-rank 小ペイロード `all_reduce` ブロック数の自動最適化（単体 `M=16` 1-shot AR `-29%`、実モデル `ar_rmsnorm_had_quant_i8g` `-12.4%` → `26.3 µs/call`）、および上流 `r4d_ar_seq.h` `drain=4` のグローバルストア未完了バグ修正を統合。

- **`558.9 GB/s`（GDDR6 物理帯域 `87.3%`）0-ULP `kTrellisMad` ホイスト・レジスタハンドシェイク P2P AR・Prefill トレリス展開共有・Online Suffix × DFlash-2 ハイブリッド投機**: K ループ内の剰余演算と MAD 定数ロードをホイスト（`19968×6656` `M=16` Cold で `558.9 GB/s` に到達）、`attn_prefill_ghq_h128_gqa16{,w}_bf16kv` 融合＋4 射影結合 `gemm_iqr_multi_tiled`＋2 スロット展開キャッシュ、DFlash-2 全層の `group=128` 回転 `i8` 化（`M<=64` `op_ckv_multi`/`op_qkv_multi`＋`op_gug`）、無劣化 Online Suffix × DFlash-2 木接ぎ木（`draft-suffix: on`、`9/9` SHA-256 完全一致）、および Linux 6.17 `kcompactd0` / KFD SVM ストールを根絶する `HSA_USE_SVM=0` 既定化を統合。
