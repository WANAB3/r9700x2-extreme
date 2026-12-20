# DeepSeek-V4.1-Flash-1214 Unbound v2（`UD-IQ1_S` / `UD-IQ1_M`）

[← README に戻る](../../../README.ja.md) · [インストールガイド](../INSTALL.md) · [English](../../models/DEEPSEEK_V41.md) | **日本語**

**2× AMD Radeon AI PRO R9700（`TP=2`, `64 GiB` VRAM）** ＋ **128 GiB DDR5-5600** ＋ **Gen5 NVMe**（103 GiB ディスク Engram）で **DeepSeek-V4.1-Flash-1214** を完全無劣化のまま高速動作させるガイドです。**`UD-IQ1_S`（233 GB）** と **`UD-IQ1_M`（250 GB・完全無劣化 `IQ2_XS`/`IQ2_S` RDNA4 WMMA・ディスクスピル 0）** の両方に対応しています。

---

## ベンチマーク（2× R9700, TP=2, 完全無劣化）

基本設定：`COMPUTE` DPM（無低電圧）、`tp=2`、`tp-wire=exact`、`kv-cache-dtype=bf16`、`placement=expert_tiered`、`dspark-walk=on`。

### Wave 6 最終（`UD-IQ1_S` + Piecrust rank-2 + コンパクト `IQ3_XXS`/`Q5_K` DSpark・統一 16K 設定）

| ワークロード | `v2.9.0` クリーン基準（`4a29f624`） | `r9700x2-extreme` Wave 6 最終 | 向上幅 |
|---|---:|---:|---:|
| W5 Prod20 平均（`T=0.6, p=0.95`, 5 タスク × 4 シード） | — | **`120.77 tok/s`**（`E2E 106.85`, 中央値 **`115.05`**, `seed=101` **`125.07`**；edit `149.72`, math `131.38`, jp `116.50`, code `107.34`, prose `98.92`） | Wave 5（`106.11`）比 **`+14.66 tok/s`** |
| W5 Greedy（`T=0.0`, 256 tok, 5 タスク） | `67.29 tok/s`（`42.8 ms/step`） | **`110.04 tok/s`**（`E2E 96.65`；math `114.42` / edit `112.22` / jp `110.86` / code `110.19` / prose `102.49`） | **`+42.75 tok/s` (+63.5%)** |
| 16K ユニーク Cold Prefill（`15,998 tok`, `EV-100000` 正答） | — | **`5,739.9 tok/s`**（TTFT `2.79 秒`；`18K-rep` `20,620 tok` も **`3,770.8 tok/s`**, `5.47 秒`, `OK`） | 単一 16K 設定で両立 |
| 品質・数値整合性 | 基準 | **厳密整数 BF16 WMMA**（`1,039,170/1,039,170` PASS）· **`10/10` SHA-256**（W5 `5/5` + W6 `5/5`）· **`4/4` `DET4`**（対数確率差 `0.000000`）· 静的 VRAM `3.83 GiB/枚` | 100% 完全無劣化 |

### Wave 7 `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (v2) アップグレード

容量追加ゼロのインプレース GPU Dual-RTN パッチャー（`tools/patch_unbound_ds41.hip`・`UD-IQ1_S` / `UD-IQ1_M` 両対応）＋ リクエスト温度別 DSpark 最適打ち切り（`RADIANCE_DSPARK_AUTO_TEMP=1`）＋ `5.8 GiB` DDR5 Engram `RowCache`（`RADIANCE_ENGRAM_CACHE_BITS=23`）＋ Prefill 直後 `0 ms` 即時 VRAM アリーナ再貸出：

| ワークロード（`UD-IQ1_S`, Wave 7 Unbound v2） | スループット | 備考 |
|---|---:|---|
| W5 Greedy（`T=0.0`, 256 tok, 5 タスク） | **`113.42 tok/s`**（`E2E 98.66`） | `math 126.89` / `edit 114.40` / `prose 112.74` / `jp 108.73` / `code 104.35` · **`spec=0` と `5/5` SHA-256 完全一致** |
| W5 Prod20（`T=0.6, p=0.95`, 5 タスク × 4 シード） | **`120.38 tok/s`**（`seed=303` **`122.74`**） | `math 148.16`（ピーク **`159.5 tok/s`**） / `edit 145.17` |
| 未学習 6 タスク Warm Greedy（重複 0） | **`100.64 tok/s`** | `rust 112.01` / `math 110.88` |
| Unbound 公式 `T=1.0`（5 タスク） | **`75.67 tok/s`**（最大 `86.28`） | 拒否 `0%` · 説教注釈 `0%` · ループ `0%` |
| 16K Warm Engram RAM Prefill | **`5,685.3 tok/s`** | デコード後 `+536 tok/s` |

### `UD-IQ1_M`（250 GB・完全無劣化 `IQ2_XS` / `IQ2_S` RDNA4 WMMA・ディスクスピル 0）

MoE 重み `+15.8 GiB`、`host-pool-mib: 96000`、`copyless-residents: false`、`6,773` VRAM スロット/カード（常駐率 `43.0%`、routed hit `83.2%`）：

| ワークロード（`UD-IQ1_M`） | スループット | 検証 |
|---|---:|---|
| W5 Prod20（`T=0.6, p=0.95`） | **`99.15 tok/s`**（`seed=303` `103.50`） | `math 117.1` / `edit 113.4` / `jp 95.2` |
| W5 Greedy（`T=0.0`） / 未学習 6 タスク Warm | **`87.63 / 89.19 tok/s`** | `6/6` cold↔warm SHA-256 完全一致 |
| W6 Chat | **`84.40 / 88.18 tok/s`** | 128 GiB RAM で SSD スピル 0 |
| 16K ユニーク Cold Prefill | **`2,856.0 tok/s`**（`5.60 秒`） | prefill staging ring なし |

---

## 起動 ＆ 設定手順

[`configs/r9700-x2-ds41-uncensored-lossless.yaml`](../../../configs/r9700-x2-ds41-uncensored-lossless.yaml) 内の `model:`（および任意の `expert-profile:`）を編集します。Wave 1–6 の RDNA4 カーネル、`gg_split`、`DS41_CHAIN`、`IQ2_XS`/`IQ2_S` WMMA、DSpark 動的打ち切りはすべてデフォルト有効です。

- **`UD-IQ1_M` を使う場合：** YAML 内で `host-pool-mib: 96000`・`copyless-residents: false` に変更してください（64 GiB VRAM ＋ 96 GiB RAM に SSD スピルなしで収まります）。
- **任意：NVMe 低遅延チューニング（ディスク Engram 向け）：**
  ```bash
  echo 0  | sudo tee /sys/module/nvme_core/parameters/default_ps_max_latency_us
  echo on | sudo tee /sys/class/nvme/nvme*/power/control
  ```

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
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
export RADIANCE_DSPARK_AUTO_TEMP=1
export RADIANCE_DSPARK_CUTOFF_MIN=1
export RADIANCE_DSPARK_WALK_FORM=1
export RADIANCE_ENGRAM_CACHE_BITS=23
./build/bin/radiance --config configs/r9700-x2-ds41-uncensored-lossless.yaml
```

> 温度別の自動打ち切りではなく固定しきい値を使う場合は、`RADIANCE_DSPARK_AUTO_TEMP` を未設定にし、`RADIANCE_DSPARK_CUTOFF=0.68`・`RADIANCE_DSPARK_CUTOFF_TEMP=1.0` を指定してください（`RADIANCE_DSPARK_CUTOFF=0` で打ち切り無効化）。

---

## Wave 1–7 アーキテクチャ ＆ カーネル最適化

<details>
<summary><b>RDNA4 カーネル・スケジューラ最適化の詳細</b></summary>

<br>

- **Wave 6 Prefill & Decode**: `r4d_ds41_ggml_moe_pf.hip` 協調 LDS `IQ1_S`/`IQ2_XXS` WMMA ＋ 融合 SwiGLU、`r4d_ds41_ggml.hip` `40 MiB` 適正スクラッチ BF16 展開密 GEMM ＋ 融合 RoPE/G4/SwiGLU、`r4d_ar_mhc_pcn.hip` リプレイ安全なデバイス常駐カウンタ付き 2-rank パイプライン `PC2` ＋ `OB_PC2` オーバーラップ、`r4d_ds41_sparse.hip` 2-query `index_score_wm_2q` ＋ データレース解消済み 2-pass BF16 `index_topk` ＋ 融合 `attn_sparse_sink_o_f`、`gen_glm.hip` Ozaki 3 項 FP32 WMMA、厳密因果ライトコーン枝刈り `TAIL_CONE`（`CONE_MIN_OUT=768`）＋ `DSP_TAIL`、KV ウィンドウ貸出 `kLendKVWin`、2D ハザード追跡 `HAZ_2D`、早期 AQL テープリング、`SCR=0` 化 `mix_split_finish_kernel`。
- **Waves 1–5 基盤**: TP=2 GGML エキスパート分割（`gg_split`）、`Q5_K`/`Q6_K`（`MR=2/4/6/8`）および MoE `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS` 向け厳密整数 BF16 WMMA（`iqw_moe_sa` ＋ 5-wave `K=1280` `iqw_moe_k5`）、`engram_kv` / `dspark.fc` / `dspark.markov_w2` の TP=2 分割と `dspark.markov_w1` の RAM 配置（静的 VRAM `-120.5 MiB/枚`）、統一 `kTrimRouteTable`、`dspark_walk_step` `SINGLE_SEQ` ＋ LDS `form=1`、既定有効 `RADIANCE_DS41_CHAIN`（AQL チェーニング率 `97.6%`）、AVX-512 並列 Engram ギャザー（`kParM=16`）。
- **Wave 7 Unbound v2**: 容量追加ゼロの GPU Dual-RTN パッチャー（`tools/patch_unbound_ds41.hip`）、`RADIANCE_DSPARK_AUTO_TEMP=1`、`5.8 GiB` 遅延ページング DDR5 Engram `RowCache`（`RADIANCE_ENGRAM_CACHE_BITS=23`）、Prefill 直後の即時 VRAM アリーナ再貸出。

</details>
