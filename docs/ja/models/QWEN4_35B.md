# Qwen4-35B-A3B-FP8（2× R9700, TP=2, 完全無劣化）

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/QWEN4_35B.md) | **日本語**

公式スナップショット [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) を **2× AMD Radeon AI PRO R9700（`TP=2`）** 上でそのまま動作させるガイドです。厳密 TP 通信（`tp-wire: exact`）、非量子化 BF16 KV キャッシュ、FP32 再帰状態、4 トークンページ GQA8、ホスト RAM 上の 20B パラメータ n-gram テーブル、およびネイティブ適応 MTP ドラフト（`d=1..9`）を使用します。

---

## 1. 公式 FP8 チェックポイントの変換

[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)（トークナイザ一式を含む）をダウンロードします。個別の FP8 エキスパートと FP32 ブロックスケール、共有スケール付き FP8 n-gram テーブル、ネイティブ MTP 重みはチェックポイントに含まれているため、**Flash-Next 用のレシピは使わずに**そのまま変換してください。

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9
```

> **補足：** `--max-tok 64 --max-ctx 4096 --max-spec 9` は変換グラフの検証用であり、実行時の上限ではありません（実行時 YAML は最大 `131,072` コンテキストに対応）。

---

## 2. 任意：軽量なドラフト専用語彙射影（`U2`）の比較

ターゲットモデルの出力分布を一切変えずにドラフト側だけ軽量な語彙ヘッドを比較したい場合は、[`data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe`](../../../data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe) と `--reuse` を指定して**別ファイル**へ出力します：

```bash
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  --recipe data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe \
  --reuse "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8-draft-u2.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9
```

これにより `132.6 MiB` の U2 射影が 1 つ追加されます。ショートリストは元の BF16 ヘッドで再スコアされ、ターゲットが厳密に検証します。全語彙ドラフトのため `RADIANCE_DRAFT_HEAD_VOCAB` は未設定のままにし、ヘッドサイズだけでなく受理ドラフト数と E2E デコード速度を比較してください。

---

## 3. 2× R9700 で起動

[`configs/r9700-x2-qwen4-35b-fp8.yaml`](../../../configs/r9700-x2-qwen4-35b-fp8.yaml) の `model:` に生成した `.rad` を設定し、**Flash-Next の `Lv 1` / `Lv 2` 環境変数やドラフター・エキスパートプロファイルが入っていないクリーンなシェル**から起動します：

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/radiance --config configs/r9700-x2-qwen4-35b-fp8.yaml
```

### デフォルト設定サマリ（`configs/r9700-x2-qwen4-35b-fp8.yaml`）

| 設定キー | 値 | 役割 |
|---|---|---|
| `host` / `port` | `127.0.0.1:8186` | Flash-Next（`8080`）と別ポートでループバック待受 |
| `tp` / `tp-wire` | `2` / `exact` | 厳密な 2-rank TP All-Reduce |
| `kv-cache-dtype` / `state-cache-dtype` | `bf16` / `f32` | 完全無劣化の KV キャッシュ・再帰状態 |
| `placement` / `ngram-placement` | `all_vram` / `ram` | モデル重みは VRAM、20B n-gram テーブルはホスト RAM |
| `max-model-len` | `131072` | 128K コンテキスト |
| `num-speculative-tokens` / `draft-depth` | `9` / `adaptive`（`1..9`） | ネイティブ MTP ＋ `draft-coupling: on` ＋ `traversal` 検証 |

> 上流のアーキテクチャ詳細は [`docs/QWEN4-35B.md`](../../QWEN4-35B.md)（英語）も参照してください。
