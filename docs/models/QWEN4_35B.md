# Qwen4-35B-A3B-FP8 (2× R9700, TP=2, Strictly Lossless)

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/QWEN4_35B.md)

Native FP8 execution of the official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) snapshot on **2× AMD Radeon AI PRO R9700 (`TP=2`)** with exact TP wire, unquantized BF16 KV cache, FP32 recurrent state, 4-token GQA8 pages, a host-RAM 20B-parameter n-gram lookup table, and native adaptive MTP drafting (`d=1..9`).

---

## 1. Convert the Official FP8 Checkpoint

Download [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) including all tokenizer assets. Convert it **without** a Flash-Next recipe: the individual FP8 expert codes and their FP32 block scales, the FP8 n-gram table and its shared scale, and the native MTP weights are already present in the checkpoint.

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9
```

> **Note:** `--max-tok 64 --max-ctx 4096 --max-spec 9` are conversion graph validation bounds, not runtime limits (runtime config serves up to `131,072` context).

---

## 2. Optional: Smaller Draft-Only Vocabulary Projection (`U2`)

To compare a smaller **draft-only** vocabulary head without changing the target model's output distribution, repeat the conversion with [`data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe`](../../data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe), `--reuse`, and a **different** output path:

```bash
./build/bin/rad-convert "$HOME/models/Qwen4-35B-A3B-FP8" \
  --recipe data/recipes/qwen4-35b-a3b-fp8-draft-u2.recipe \
  --reuse "$HOME/models/rad/qwen4-35b-a3b-fp8.rad" \
  -o "$HOME/models/rad/qwen4-35b-a3b-fp8-draft-u2.rad" --home "$RADIANCE_HOME" \
  --cpu --kv-cache-dtype bf16 --max-tok 64 --max-ctx 4096 --max-spec 9
```

This adds a single `132.6 MiB` U2 projection. Its shortlist is rescored with the original BF16 head and verified strictly by the target. Leave `RADIANCE_DRAFT_HEAD_VOCAB` unset for full-vocabulary drafting, and compare accepted drafts and end-to-end decode rather than head size alone.

---

## 3. Launch on 2× R9700

Edit `model:` in [`configs/r9700-x2-qwen4-35b-fp8.yaml`](../../configs/r9700-x2-qwen4-35b-fp8.yaml), then launch in a **clean shell** (without Flash-Next's `Lv 1` / `Lv 2` environment variables, drafter, or expert profile):

```bash
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export ROCR_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
./build/bin/radiance --config configs/r9700-x2-qwen4-35b-fp8.yaml
```

### Default Configuration Summary (`configs/r9700-x2-qwen4-35b-fp8.yaml`)

| Key | Value | Purpose |
|---|---|---|
| `host` / `port` | `127.0.0.1:8186` | Separate loopback port from Flash-Next (`8080`) |
| `tp` / `tp-wire` | `2` / `exact` | Exact 2-rank TP all-reduce |
| `kv-cache-dtype` / `state-cache-dtype` | `bf16` / `f32` | Strictly lossless KV and recurrent state |
| `placement` / `ngram-placement` | `all_vram` / `ram` | Model weights in VRAM; 20B n-gram table in host RAM |
| `max-model-len` | `131072` | 128K context |
| `num-speculative-tokens` / `draft-depth` | `9` / `adaptive` (`1..9`) | Native MTP with `draft-coupling: on` & `traversal` verify |

> See also upstream architecture notes in [`docs/QWEN4-35B.md`](../QWEN4-35B.md).
