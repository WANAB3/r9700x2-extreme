# Qwen3.8-Flash-Next（`IQR-V4`, 113.32 GiB）

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/FLASH_NEXT.md) | **日本語**

**Qwen3.8-Flash-Next IQR-V4（113.32 GiB）** 向けの RDNA4（`gfx1201`）完全無劣化推論ガイドです。**2× AMD Radeon AI PRO R9700（`TP=2`）** と **1× R9700（`TP=1`）AVX-512 ハイブリッド MoE** の両方に対応し、任意スピードプリセット（`Lv 1` / `Lv 2`）も備えています。

---

## ベンチマーク

### 2× R9700（`TP=2`, 完全無劣化デフォルト `Lv 0`）

計測環境：2× Radeon AI PRO R9700（`COMPUTE` DPM、無低電圧）· Ryzen 9 9950X3D · 128 GiB DDR5-5600 · `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`。

| ワークロード | Stock Radiance 2.4.0 | `r9700x2-extreme`（`Lv 0`, 無劣化） | 向上幅 |
|---|---:|---:|---:|
| Greedy 平均（`T=0.0`, code / prose / jp） | `286.4 tok/s` | **`355.9 tok/s`**（`505.8 / 302.4 / 259.5`） | **`+69.5 tok/s` (+24.3%)** |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 20-seed） | `~293.0 tok/s` | **`345.1 tok/s`**（`495.7 / 277.8 / 261.9`） | **`+52.1 tok/s` (+17.8%)** |
| 反復コード編集 / JSON 編集（`T=0.0`） | `541.1 tok/s` | **`616.6 tok/s`**（`615.6 / 617.6`） | **`+75.5 tok/s` (+14.0%)** |
| 16K / 32K Prefill（`ttft_bench` cold） | `7,988 / 7,945 tok/s` | **`9,288 / 9,255 tok/s`**（TTFT `1.80 s / 3.61 s`；`r6_bench` `9,096 / 9,093`） | **`+1,300 / +1,310 tok/s` (+16.3% / +16.5%)** |
| 短文 49 tok / 16K プリフィックスキャッシュ / 4K TTFT | `50.0 / 335.5 / 508.9 ms` | **`42.0 ms` cold（ウォーム `29.9–30.2 ms`、37 tok `27.9 ms`） / `286.3 ms` / `450.5 ms`**（`9,177 tok/s`） | **`-8.0 / -49.2 / -58.4 ms`** |
| Stock IQR-V4 からの品質劣化 | 基準 | **0.00%**（`5/5` Greedy SHA-256 ビット完全一致） | 完全無劣化 |

> **統合 `v2.9.0` 実機検証結果（`reasoning-effort: medium`, `--expert-pin-top 0.95`, `RADIANCE_AHEAD_SAMPLE=1`）：** `v2.5.0`（`v2.5-fn-freeze`）に対し **`5/5` Greedy SHA-256 ビット完全一致**のまま、Greedy **`345.55 tok/s`**（`492.74 / 287.61 / 256.29`）、Prod20 **`339.54 tok/s`**（`487.79 / 272.90 / 257.94`）、反復コード/JSON 編集 **`605.07 tok/s`**（`603.48 / 606.66`、未改修 `v2.9.0` 比 **`+28.5 tok/s`**）、16K / 32K Cold Prefill **`9,074.0 / 9,052.3 tok/s`**（16K 最速 `1,840.8 ms`、短文 TTFT **`32.0 ms`**、16K ウォームプリフィックス TTFT **`292.3 ms`**、VRAM 常駐ヒット率 `99.78%`）を達成。スクラッチ `0 B` 化した GPU 自律パイプライン `RADIANCE_AHEAD_SAMPLE=1`（`ADV_TRUNK -> Verify -> ADV_SAMPLE_PREP -> Sampler::run_burst -> ADV_ACCEPT`）により **`3,838` ステップが CPU サンプラ介入ゼロ**で実行され、QSA Phase 5A `256 MiB` スコアプレーンタイリング（200K 時に `-137.33 MiB/枚`、1M 時に `-1.75 GiB/枚` 削減）および 1M 対応 `qsa_local_wide_kernel` も統合済みです。

ラウンド別の検証ログ・Roofline 物理限界解析・却下した実験の一覧は [`docs/R9700_BENCHMARKS.md`](../../R9700_BENCHMARKS.md)（英語）を参照してください。

---

### 1× R9700（`TP=1`）完全無劣化 AVX-512 ハイブリッド MoE

1× Radeon AI PRO R9700（`32 GiB` VRAM、GPU 0 単体）· Ryzen 9 9950X3D（AVX-512）· 128 GiB DDR5-5600 · PCIe 5.0 x8 · `tp=1`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`, `placement=expert_tiered`, `host-pool-mib=42500`, `expert-pin-top=0.35`。

| ワークロード | `r9700x2-extreme`（`1× R9700`, `Lv 0` 完全無劣化） |
|---|---:|
| 汎用 Greedy 平均（`T=0.0`） | **`142.5 tok/s`**（`v2.5.0`；`140.5` 基準時の内訳 code `157.4` / prose `136.6` / jp `127.6`） |
| 汎用 Sampled 平均（`T=0.6, p=0.95, k=20`） | **`148.3 tok/s`**（`v2.5.0`；`145.2` 基準時の内訳 code `160.4` / jp `129.9`） |
| コード／JSON 編集 Greedy（`T=0.0`, `py_refactor / json_copy`） | **`172.7 tok/s`**（`138.5 / 206.9`） |
| 4K / 16K Prefill | **`1,571 / 2,520 tok/s`** |
| 標準 IQR-V4 に対する品質劣化 | **完全無劣化**（厳密 BF16 KV・FP32 GDN 状態・全 top-10 MoE・全 QSA `qsa=2051`・厳密 `draft-coupling: on`） |

ホスト RAM 側（PCIe コールド）のルーテッドエキスパートを GPU からの PCIe 読み込み（`25%`）と AVX-512 CPU スレッドプール（`75%`、`libr4d/r4d_moe_cpu_hybrid.cpp`）に並列分割（`RADIANCE_CPU_HYBRID_MOE=2`, `RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25`, `RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25`）し、`TP=1` で既定有効の `R4D_MOE_IQR_NOSTRADDLE` および `RADIANCE_HEAT_PROFILE_PRIOR=8` と組み合わせて高速化しています。

---

### 任意スピードプリセット（軽微な劣化許容：`Lv 1` / `Lv 2`）

軽微な品質緩和を許容できる場合、オプトインの `Lv 1`（バランス）および `Lv 2`（最大速度）プリセットにより 4 つの高速化レバーを組み合わせてさらに引き上げられます。デフォルトの `Lv 0` は 100% ビット完全一致（`5/5` Greedy SHA-256）のまま影響を受けません。

| 指標 | `Lv 0`（完全無劣化・デフォルト） | `Lv 1`（バランス） | `Lv 2`（最大速度） |
|---|---:|---:|---:|
| 16K Prefill（`ttft_bench` cold） | `1795.2 ms`（`9,322.5 tok/s`） | **`1694.4 ms`**（`9,877.2 tok/s`） | **`1665.9 ms`**（`10,047.9 tok/s`） |
| 32K Prefill（`ttft_bench` cold） | `3590.6 ms`（`9,289.5 tok/s`） | **`3375.4 ms`**（`9,882.2 tok/s`） | **`3337.4 ms`**（`9,995.6 tok/s`） |
| Greedy 平均（`T=0.0`, code / prose / jp） | `358.2 tok/s`（`509.2 / 304.4 / 261.1`） | **`382.5 tok/s`**（`558.5 / 318.3 / 270.6`, **+6.8%**） | **`393.7 tok/s`**（`586.1 / 305.9 / 289.1`, **+9.9%**） |
| 実用サンプリング平均（`T=0.6, p=0.95, k=20`, 20-seed） | `347.1 tok/s`（`498.9 / 279.4 / 263.0`） | **`377.9 tok/s`**（`543.2 / 311.9 / 278.6`, **+8.9%**） | **`383.7 tok/s`**（`557.5 / 297.9 / 295.8`, **+10.6%**） |
| 反復コード編集 / JSON 編集（`T=0.0`） | `620.0 tok/s`（`618.9 / 621.0`） | **`672.3 tok/s`**（`661.9 / 682.7`, **+8.4%**） | **`693.2 tok/s`**（`681.8 / 704.7`, **+11.8%**） |
| 32K Prefill 直後のコードデコード（`T=0.0`） | `399.9 tok/s` | **`421.4 tok/s`**（**+5.4%**） | **`433.0 tok/s`**（**+8.3%**） |
| デコードステップ周期（`d=9`） | `16.17 ms` | **`14.46 ms`**（**-10.6%**） | **`13.56 ms`**（**-16.1%**） |
| Greedy SHA-256（5 プロンプト） | **`5/5`**（ビット完全一致） | `2/5` | `2/5` |
| Python `LRUCache`（`OrderedDict` 禁止・実行テスト） | `EXEC_PASS` | **`EXEC_PASS`**（`522.8 tok/s`） | **`EXEC_PASS`**（`528.4 tok/s`） |
| 算数計算（定価 `4,500` / 税込 `4,950`） | `PASS` | **`PASS`**（`378.3 tok/s`） | **`PASS`**（`408.0 tok/s`） |
| 日本語解説品質（`T=0.0` / `T=0.6`） | 自然・正確 | 自然・正確 | 自然・正確 |

<details>
<summary><b>プリセット設定一覧（<code>Lv 0</code> / <code>Lv 1</code> / <code>Lv 2</code>）</b></summary>

<br>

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

</details>

---

## 使い方・起動手順

### 1. 2× R9700（起動スクリプト利用・推奨）

[`start-flashnext-rad.sh`](../../../start-flashnext-rad.sh) は [`configs/r9700-x2-flashnext-lossless.yaml`](../../../configs/r9700-x2-flashnext-lossless.yaml) から実行時設定を自動生成し、プリセットを切り替えます：

```bash
export FLASHNEXT_MODEL=/path/to/qwen3.8-next-flash-uncensored-iqr-v4.rad
export FLASHNEXT_EXPERT_PROFILE=/path/to/flashnext-expert-stats.json   # 任意

./start-flashnext-rad.sh --lv 0   # 完全無劣化（デフォルト）
./start-flashnext-rad.sh --lv 1   # バランス高速化
./start-flashnext-rad.sh --lv 2   # 最大高速化
# または環境変数で指定: RADIANCE_LV=1 ./start-flashnext-rad.sh
```

### 2. 2× R9700（`radiance` 直接起動）

[`configs/r9700-x2-flashnext-lossless.yaml`](../../../configs/r9700-x2-flashnext-lossless.yaml) の `model:` を編集して起動します：

```bash
# 完全無劣化 Lv 0
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_AHEAD_SAMPLE=1
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

<details>
<summary><b>単体起動時の <code>Lv 1</code> / <code>Lv 2</code> 環境変数指定例</b></summary>

<br>

`configs/r9700-x2-flashnext-lossless.yaml` を複製して `tp-wire: wht6`、および `draft-depth-stop` / `draft-depth-stop-greedy` を `0.58`（`Lv 1`）または `0.42`（`Lv 2`）に変更して実行します：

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

</details>

### 3. 1× R9700（`TP=1`）AVX-512 ハイブリッド MoE 起動

[`configs/r9700-x1-flashnext-lossless.yaml`](../../../configs/r9700-x1-flashnext-lossless.yaml) 内の `model:` と `expert-profile:` を編集して GPU 0 単体で起動します：

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0
export ROCR_VISIBLE_DEVICES=0
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_XP_DISABLE=1
export RADIANCE_CPU_HYBRID_MOE=2
export RADIANCE_CPU_HYBRID_PCIE_FRAC=0.25
export RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC=0.25
export RADIANCE_HEAT_PROFILE_PRIOR=8
export RADIANCE_MTP_TREE="rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=2051"
./build/bin/radiance --config configs/r9700-x1-flashnext-lossless.yaml
```

---

## 主なエンジン・カーネル最適化

<details>
<summary><b>技術内訳（無劣化コア ＆ 任意プリセット制御レバー）</b></summary>

<br>

- **Prefill & TTFT（`gfx1201`）**: ゼロスピル `W=1, KPF=2` QSA スパース Prefill（`r4dchain_attn_sparse_prefill_ghq`, `2.33×`）、事前スウィズル `udec` ＋ WHT int8 融合エピローグ付き PF4 `hc_read`（`RT=64` / `RT=32`）、ゼロスピル `gdn_chunk_scan`（`1.25×`）、融合 `gdn_gated_rmsnorm_had_quant_i8g`（`1.47×`）、4 ストリーム並列 `ar_hc_write`、マルチブロック `gather_inv`（`3.31×`）、`mtp_prefill_gemm_kernel` / `gemm_bf16_nt` / `qsa_select_bf16` の LDS 専用バリア化、および `early_push_prefill`（`tok_end_` 完了直後に adaptive MTP 待機より先んじて先頭トークンを即時送出）。
- **Decode & `r4dchain`**: `TrellisMad` の直接 LDS ストリーミング（`iqr_m16` / `moe_iqr`）、`hc_read_g_down` での `s_red`/`sN` LDS エイリアシング、`VS=2` ベクトル化 GDN 畳み込み再帰（64 CU 上 48 WG、トークンループ内バリア 0 回）、ゼロスピル Router scatter（`48 B -> 0 B`）、ゼロ LDS `M==1` 行列ベクトル積（`w2a8`, `mtp_enter`）、ゼロスピル Paged Attention、レジスタキャッシュ付き 2-rank exact AR、MALL フラッシュを起こさない `SCOPE_SYS` 転送。
- **GPU `advance.hip` ＆ 投機パイプライン**: AQL チェーン化 `ADV_SAMPLE_PREP`（`SamplePrepArgs <= 768 B`）、EOG/`stop_pos` ラッチ付き `StepBurstRec` バースト記録、シリアル MTP ドラフト周回 `rd >= 2` での `Sampler::run_greedy` H2D スキップ、および `RADIANCE_AHEAD_SAMPLE=1`（ゼロ H2D `Sampler::run_burst` 検証チェーニング）。
- **任意 `Lv 1` / `Lv 2` 高速化レバー（`Lv 0` では完全無影響）**: バッチ認識・動的 MoE エキスパート枝刈り（`RADIANCE_MOE_PRUNE`、共有 `freq >= 2` は無コスト保持）、ドラフター専用 `top_k` 上限（`RADIANCE_MTP_MOE_TOPK`）、Infinity Cache 常駐均衡ショートリスト（`RADIANCE_DRAFT_HEAD_VOCAB=bal:<N>`）、エントロピー連動検証許容幅（`RADIANCE_VERIFY_TOL` ＋ `RADIANCE_VERIFY_ENTROPY=1`）、実行時 QSA top-k 上書き（`RADIANCE_QSA_TOPK`）、Greedy ＋ Sampled 末尾接ぎ木ツリー（`gtree=1`）。

</details>
