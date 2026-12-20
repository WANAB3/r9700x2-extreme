# インストール・ビルド・OS チューニング

[← README に戻る](../../README.ja.md) · [English](../INSTALL.md) | **日本語**

**AMD RDNA4（`gfx1201`, Radeon AI PRO R9700）** 向けに `r9700x2-extreme`（Radiance `v2.9.0` ベース）を 1 度ビルドすれば、全 5 系統のモデルが同じ `build/bin/radiance`・`build/bin/rad-convert`・`libr4d` カーネルプラグインを共有して動作します。

---

## 1. 前提環境

| 項目 | 要件 | 補足 |
|---|---|---|
| **GPU** | 1× または 2× AMD Radeon AI PRO R9700（`gfx1201`, 各 32 GiB VRAM） | `TP=2` P2P には CPU 直結 PCIe Gen5 x8/x8 を推奨 |
| **UEFI / BIOS** | **Above 4G Decoding: ON**、**Resizable BAR: ON**、**CSM: OFF** | ホストからの VRAM 直接書き込みと Large-BAR P2P に必須 |
| **OS・ドライバ** | ROCm（`gfx1201` 対応 `hipcc` ＋ `amdgpu` ドライバ）導入済み Linux | ベアメタル構築手順は [実機セットアップ（英語）](../PREPARING_YOUR_RIG.md) を参照 |
| **ビルドツール** | `cmake >= 3.21`、`ninja`、C++20 コンパイラ（`gcc`/`clang`）、`git` | 起動ラッパー（`start-*.sh`）では Python 3 を使用 |
| **ホスト RAM** | 64–128 GiB DDR5 | `Flash-Next`（1×/2×）、`DeepSeek-V4.1`（`UD-IQ1_S`/`UD-IQ1_M`）、`Qwen4-35B` 20B n-gram 向けに 128 GiB 推奨 |
| **NVMe SSD** | PCIe Gen5 NVMe（任意） | `DeepSeek-V4.1` のディスク Engram テーブル利用時のみ推奨 |

---

## 2. クローン ＆ ソースからビルド

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# RDNA4 (gfx1201) 向けに構成・ビルド
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"
```

> **ヒント：** `-DRAD_GPU_TARGETS` を省略するとビルドマシンの ROCm GPU を自動検出します。`-DRAD_GPU_TARGETS=gfx1201` を明示すると RDNA4（`libr4d` ＋ `libgeneric`）のみを最短時間でビルドできます。

<details>
<summary><b>ビルドオプション ＆ テストスイートの実行</b></summary>

<br>

同梱の [`build.sh`](../../build.sh) を使うと、構成・ビルド・高速 CTest をまとめて実行できます：

```bash
./build.sh              # GPU 自動検出・ビルド・高速 CTest 実行
./build.sh -c           # クリーンリビルド
./build.sh --no-hip     # ホストバックエンドのみビルド（ROCm 不要）
```

2× R9700 環境でのテスト検証：

```bash
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
ctest --test-dir build -L '^fast$' -j8 --output-on-failure
```

</details>

---

## 3. 任意：完全無劣化 Linux OS チューニング

[`scripts/tune-os-r9700.sh`](../../scripts/tune-os-r9700.sh) は、24 時間運用でも安全な完全無劣化チューニング（CPU `performance` ガバナー／EPP、PCIe ASPM 無効化、TTM ピン留めメモリ上限拡張、R9700 専用 DPM モード設定）を適用します。**GPU 低電圧は一切行わず、内蔵 AMD iGPU にも触れず、`--revert` で完全に元へ戻せます。**

```bash
# 推奨：24/7 COMPUTE DPM プロファイルを適用
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# いつでも復元可能
sudo ./scripts/tune-os-r9700.sh --revert
```

### Radeon AI PRO R9700（`gfx1201`）における `--gpu-mode` 比較

| `--gpu-mode` | R9700 での挙動 | 推奨度 |
|---|---|---|
| **`compute`** | `COMPUTE` 電力プロファイルで 300 W PPT 下のフル動的 SCLK ブースト ＋ 低アイドル電力 | **推奨**（Decode / Prefill ともに最速） |
| **`fabric`** | 定格 `fclk=2400` / `socclk=1476` / `mclk=1258` 固定 ＋ 動的 SCLK（アイドル約 `56 W/枚`） | 任意（PPT 律速時に約 1.5 tok/s 低下） |
| **`high`** | SMU が SCLK を約 2,320 MHz で頭打ちにし、2.9+ GHz ブーストが無効化（**約 14% 低下**） | **R9700 では非推奨** |

### 任意：NVMe 低遅延チューニング（DeepSeek-V4.1 ディスク Engram 向け）

NVMe の APST 省電力遷移を無効化すると、103 GiB ディスク Engram 読み込み時のレイテンシスパイクが解消されます：

```bash
echo 0  | sudo tee /sys/module/nvme_core/parameters/default_ps_max_latency_us
echo on | sudo tee /sys/class/nvme/nvme*/power/control
```

---

## 4. Docker

コンテナビルドと ROCm デバイスパススルーの詳細は [`docs/DOCKER.md`](../DOCKER.md)（英語）および [`Dockerfile`](../../Dockerfile) を参照してください。

---

## 5. クライアント接続（OpenAI 互換 API）

いずれかのモデルを起動したら（既定 `http://127.0.0.1:8080` または `0.0.0.0:8080`）、標準の OpenAI `/v1/chat/completions`・`/v1/models` エンドポイントで接続できます：

```bash
curl -s http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer ${RADIANCE_API_KEY}" | jq .

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${RADIANCE_API_KEY}" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "こんにちは！"}],
    "max_tokens": 128
  }'
```

---

## 6. トラブルシューティング

<details>
<summary><b>よくある注意点 ＆ クイックチェック</b></summary>

<br>

- **AMD 内蔵 GPU（iGPU）搭載機では可視 GPU を明示する：**
  `HIP_VISIBLE_DEVICES=0,1` と `ROCR_VISIBLE_DEVICES=0,1`（`TP=1` 時は `0`）を必ず設定し、ディスクリート R9700 のみを対象にしてください。
- **`RADIANCE_HOME` をビルド済みカーネルディレクトリへ向ける：**
  `export RADIANCE_HOME="$PWD/build/radiance_home"` を設定してください。
- **カーネルログに `device lost from bus` が出ている場合：**
  `journalctl -k -b | grep "device lost from bus"` に一致する場合は、`radiance` を再起動する前にホストを再起動してください（`start-flashnext-rad.sh` は起動時に自動チェックします）。
- **Flash-Next 用の `Lv 1` / `Lv 2` 環境変数を他モデルへ持ち越さない：**
  `Qwen4-35B-A3B-FP8`・`NemoChonk`・`Muse Glimmer 1.5`・`DeepSeek-V4.1` を起動する際は、`RADIANCE_VERIFY_TOL`・`RADIANCE_MOE_PRUNE`・`RADIANCE_QSA_TOPK` が未設定のクリーンなシェルから起動してください。

</details>

---

## 次のステップ：モデル別ガイドを選ぶ

- [Qwen3.8-Flash-Next（2× / 1× R9700 ＋ `Lv 0/1/2`） →](models/FLASH_NEXT.md)
- [Mistral 5 Nano / NemoChonk-95B-A7B-Uncensored（64K ＆ 1M） →](models/NEMOCHONK.md)
- [Meta Muse Glimmer 1.5 30B Uncensored + DFlash-2 →](models/MUSE_GLIMMER.md)
- [DeepSeek-V4.1-Flash-1214 Unbound v2（`UD-IQ1_S` / `UD-IQ1_M`） →](models/DEEPSEEK_V41.md)
- [Qwen4-35B-A3B-FP8 →](models/QWEN4_35B.md)
