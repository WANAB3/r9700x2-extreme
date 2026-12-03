# r9700x2-extreme

[English](README.md) | 日本語

**2× AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB × 2, TP=2）** 上で **Qwen3.8-Flash-Next IQR-V4（113.32 GiB）** のシングルストリーム投機的デコードを**完全無劣化**のまま極限まで高速化する最適化フォークです。

**[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**（`v2.4.0` + `v2.4.1` kvstream 修正）をベースとしており、**Apache License 2.0**（[`LICENSE`](LICENSE), [`NOTICE`](NOTICE)）の下で配布されています。Radiance の一般的なドキュメントや他モデル・他 GPU 向け情報については、上流リポジトリまたは [`docs/`](docs/) を参照してください。

## ベンチマーク

2× Radeon AI PRO R9700（`COMPUTE` DPM、無低電圧） · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · `tp=2`、`tp-wire=exact`、`kv-cache-dtype=bf16`、`state-cache-dtype=f32`。

| ワークロード | Stock Radiance 2.4.0 | `r9700x2-extreme` | 向上幅 |
|---|---:|---:|---:|
| Greedy 平均（`T=0.0`, code / prose / jp） | `286.4 tok/s` | **`355.9 tok/s`**（`505.8 / 302.4 / 259.5`） | **`+69.5 tok/s` (+24.3%)** |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 20-seed） | `~293.0 tok/s` | **`345.1 tok/s`**（`495.7 / 277.8 / 261.9`） | **`+52.1 tok/s` (+17.8%)** |
| 反復コード編集 / JSON 編集（`T=0.0`） | `541.1 tok/s` | **`616.6 tok/s`**（`615.6 / 617.6`） | **`+75.5 tok/s` (+14.0%)** |
| 16K / 32K Prefill（`ttft_bench` cold） | `7,988 / 7,945 tok/s` | **`9,288 / 9,255 tok/s`**（TTFT `1.80 s / 3.61 s`；`r6_bench` `9,096 / 9,093`） | **`+1,300 / +1,310 tok/s` (+16.3% / +16.5%)** |
| 短文 49 tok / 16K プリフィックスキャッシュ / 4K TTFT | `50.0 / 335.5 / 508.9 ms` | **`42.0 ms` cold（ウォーム `29.9–30.2 ms`、37 tok `27.9 ms`） / `286.3 ms` / `450.5 ms`**（`9,177 tok/s`） | **`-8.0 / -49.2 / -58.4 ms`** |
| Stock IQR-V4 からの品質劣化 | 基準 | **0.00%**（`5/5` Greedy SHA-256 ビット完全一致） | 完全無劣化 |

ラウンド別の検証ログ・Roofline 物理限界解析・却下した実験の一覧は [`docs/R9700_BENCHMARKS.md`](docs/R9700_BENCHMARKS.md) を参照してください。

## 主な変更点

- **RDNA4（`gfx1201`）Prefill & TTFT カーネル**: 8×32-dim V チャンク分割・回転 int8 融合エピローグを備えたゼロスピル `W=1, KPF=2` QSA スパース Prefill Attention（`r4dchain_attn_sparse_prefill_ghq`, `2.33×` 高速化）、事前スウィズル `udec`＋WHT int8 量子化融合の PF4 `hc_read`（`rows >= 1024` 向け `RT=64` タイリング `hc_up_mix_pf4_kernel`）・`RT=32` down GEMM・`float4` split-K reduce・未使用プレーン `pq`/`ps` 除去、ループ内スピル 0 化の `gdn_chunk_scan`（`1.25×` 高速化）、融合 op `gdn_gated_rmsnorm_had_quant_i8g`（`1.47×` 高速化）、`gemm_i8a8` Prefill `R4D_WAVES` 最適化・`IqrPre::begin` ストリーミング化、4 ストリーム並列 `ar_hc_write`・`K=10` gather バッチ化・マルチブロック `gather_inv`（`3.31×` 高速化）、`mtp_prefill_gemm_kernel`（`1.22×` 高速化）・`gemm_bf16_nt`・`qsa_select_bf16`（`-5.0%`）の LDS 専用バリア化と `sched_group_barrier` 調整、さらに `tok_end_` 完了直後に adaptive MTP ドラフト待機より先んじて Prefill 先頭トークンを SSE へ即時送出する `early_push_prefill`（短文 TTFT コールド `-8.0 ms` / ウォーム 30 ms 未満）。
- **RDNA4（`gfx1201`）デコードカーネル & `r4dchain`**: `TrellisMad` 復号の直接 LDS ストリーミング（`iqr_m16` / `moe_iqr`、Prefill spill `0 B`）、`hc_read_g_down`（`RG>=7`）での `s_red`/`sN` LDS エイリアシング、`VS=2` ベクトル化 GDN 畳み込み再帰デコード（64 CU 上で 48 WG、トークンループ内バリア 0 回）、ゼロスピル Router scatter（`sort_place` 展開で `48 B -> 0 B`）、ゼロ LDS `M==1` 行列ベクトル積（`w2a8`, `mtp_enter`）、`hc_read` / `moe_iqr` / `gemm_iqr` / `gemm_i8a8` / `gdn` 全体での LDS 専用バリア化、ゼロスピル Paged Attention、レジスタキャッシュ付き 2-rank exact All-Reduce、MALL フラッシュを起こさない `SCOPE_SYS` 転送・リードバック。
- **投機的デコード**: 厳密な RheoSampling 検証を伴うゼロ同期・末尾接ぎ木シリアル MTP ツリー、経路ベースの動的深さ調整（`max=9`）、連続一致ゲート付き 2 倍先読みサフィックスドラフト。
- **VRAM & ランタイム**: ホスト RAM 上の `token_embd.weight` 複製（追加 VRAM 0 で `op_embed_ar` を完全削除）、使用頻度プロファイル順の起動時貸出スロット先読み、Prefill 後の高速なアリーナ再貸出、デコード / MTP バッチ転送の圧縮、PLE gather の直接 VRAM 書き出し。
- **設定 & OS チューニング補助**: 無劣化設定ファイル [`configs/r9700-x2-flashnext-lossless.yaml`](configs/r9700-x2-flashnext-lossless.yaml) と可逆な Linux OS チューニングスクリプト [`scripts/tune-os-r9700.sh`](scripts/tune-os-r9700.sh) を同梱。

## クイックスタート

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# gfx1201（Radeon AI PRO R9700）向けにビルド
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# 任意：無劣化 Linux OS チューニング（GPU 低電圧なし、--revert で復元可能）
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# configs/r9700-x2-flashnext-lossless.yaml 内のモデルパスを編集して起動
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

## ライセンスと謝辞

**Apache License 2.0** の下でライセンスされています — 詳細は [`LICENSE`](LICENSE) および [`NOTICE`](NOTICE)（Copyright 2026 Deadcode and the radiance contributors、上流リポジトリ：[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)）を参照してください。
