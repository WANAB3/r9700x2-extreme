# Meta Muse Glimmer 1.5 30B Uncensored + Official DFlash-2

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/MUSE_GLIMMER.md)

**100% VRAM-resident** on **2× AMD Radeon AI PRO R9700 (`64 GiB` VRAM, `0 B` host offload)** with **262K unquantized BF16 KV cache**, official 5-layer block-diffusion drafter (`DFlash-2`, 15-node best-first speculative tree), and **runtime orthogonal refusal projection** (`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction` — weights uncorrupted, `0%` refusal, fused into inter-layer `ar_rmsnorm_had_quant_i8g`).

- **KV efficiency:** GQA `32:2` + `39/52` sliding-window (`SWA-2048`) layers consume only **`13 KiB/token` total across both GPUs** (`1.63 GiB` at 128K, `3.25 GiB` at 256K).
- **Two CalibFull GPTQ containers:**
  - **`IQ8R-V4-DF2` (`33.00 GiB`)**: 8-bit `group=128` FWHT-128 CalibFull GPTQ trunk + `u4` DFlash-2 + `i8` `conv_proj` ([recipe](../../data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)).
  - **`IQ4R-V4-DF2` (`21.13 GiB`)**: Computed MAD-Trellis CalibFull GPTQ trunk + `u4` DFlash-2 for maximum single-stream speed ([recipe](../../data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)).

---

## Benchmarks (2× R9700, TP=2, Single-Stream `B=1`)

### Official BetterBench (`v26.12.2.2`, `corpus v1.0`, Cold Nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`)

| Workload / Category (`B=1`, `T=0.7`) | `IQ8R-V4-DF2` (`33.00 GiB`, 8-bit GPTQ) | `IQ4R-V4-DF2` (`21.13 GiB`, MAD-Trellis GPTQ) |
|---|---:|---:|
| **BetterBench Weighted Combined (`B=1`)** | **`214.9 tok/s`** (`28.6 ms` update p99, `103 ms` TTFT p50) | **`317.5 tok/s`** (`20.5 ms` update p99, `111 ms` TTFT p50) |
| `file_edit` | **`283.8 tok/s`** (`7.49 tok/step`) | **`520.4 tok/s`** (`9.23 tok/step`; `--diagnose` **`714 tok/s`**) |
| `math` | **`308.6 tok/s`** (`8.59 tok/step`) | **`432.7 tok/s`** (`8.55 tok/step`) |
| `json` | **`289.9 tok/s`** (`7.37 tok/step`) | **`428.0 tok/s`** (`7.85 tok/step`; `--diagnose` **`648 tok/s`**) |
| `summarization` | **`249.5 tok/s`** (`267.5` @ `medium`) | **`347.9 tok/s`** (`6.82 tok/step`) |
| `code` | **`236.1 tok/s`** (`6.46 tok/step`) | **`337.9 tok/s`** (`6.48 tok/step`) |
| `chat` | **`186.0 tok/s`** (`238.9` @ `medium`) | **`214.5 tok/s`** (`4.24 tok/step`) |
| `prose` / `reasoning` | **`137.1 / 133.5 tok/s`** (`--diagnose` peak **`561 tok/s`**) | **`190.6 / 182.3 tok/s`** (`--diagnose` `404 / 462 tok/s`) |
| Cold Prefill `2K / 8K / 16K` (`--prefill` & `--diagnose`) | **`4,019.6 / 4,529.9 / 4,800.0 tok/s`** (`15/15` 0-ULP 2-lane `rs_ag`) | **`4,448.8 / 4,636.4 / 4,825.3 tok/s`** (`5,010.1` @ 6K HTTP) |

---

## Conversion & Launch

### 1. Convert with Full-Width BF16 CalibFull Hessians

Requires `meta-models/Muse-Glimmer-1.5-30B`, `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`), and (for uncensored projection) [`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction).

```bash
# IQ8R-V4-DF2 (33.00 GiB, 8-bit lossless CalibFull GPTQ)
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad

# Or IQ4R-V4-DF2 (21.13 GiB, fastest single-stream): swap --recipe to
#   data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe
```

### 2. Launch on 2× R9700

[`start-muse-glimmer15.sh`](../../start-muse-glimmer15.sh) wraps [`configs/r9700-x2-muse-glimmer15-iq8r.yaml`](../../configs/r9700-x2-muse-glimmer15-iq8r.yaml) and [`configs/r9700-x2-muse-glimmer15-iq4r-v4.yaml`](../../configs/r9700-x2-muse-glimmer15-iq4r-v4.yaml):

```bash
# IQ8R-V4-DF2 (default, 8-bit CalibFull GPTQ)
./start-muse-glimmer15.sh

# IQ4R-V4-DF2 (maximum single-stream speed, 520+ tok/s file_edit)
./start-muse-glimmer15.sh --iq4r
```

<details>
<summary><b>Launcher environment overrides</b></summary>

<br>

| Variable | Default | Purpose |
|---|---|---|
| `MUSE_QUANT` | `iq8r` | `iq8r` or `iq4r` (same as `--iq8r` / `--iq4r`) |
| `MUSE_MODEL` | `$HOME/models/rad/muse-glimmer-1.5-30b-*.rad` | Path to `.rad` container |
| `MUSE_CVEC` | `$HOME/models/.../Muse-Glimmer-1.5-30B-refusal-direction.gguf` | Path to refusal direction GGUF |
| `MUSE_UNCENSORED` | `1` | Set `0` to disable runtime orthogonal refusal projection |
| `MAX_MODEL_LEN` | `262144` | Context length (`bf16` KV) |
| `MAX_NUM_SEQS` | `2` | Max concurrent sequences |
| `PORT` | `8080` | HTTP server port |

</details>

---

## Key Lossless RDNA4 Kernels

- **`GQA=16` Fused Decode & 15-Node Speculative Tree Verification**: `r4dchain`-enabled `attn_decode_ghq_h128_gqa16{,w}_bf16kv` and `attn_tree_decode_{,_ghq}_h128_gqa16{,w}_bf16kv` fuse split-KV merge + `sigmoid(gate) * attn_out` + FWHT-128 + INT8 quantization across all 52 sliding (`window=2048`) and full NoPE layers (`481` AQL records/step; `19.4 ms/step` on `IQ4R-V4-DF2`, `27.8 ms/step` on `IQ8R-V4-DF2`).
- **`int4` + `16 KiB` LDS-Staged 0-ULP Inter-Layer All-Reduce + Dual-RMSNorm + `cvec` + FWHT-128 (`ar_rmsnorm_had_quant_i8g`)**: Register-caches local `x` across PCIe P2P spin-wait, vectorizes uncached fine-grained P2P reads to 128-bit `int4`, stages the row in `16 KiB` LDS through post-norm, residual add, rank-1 orthogonal refusal projection, pre-norm, and FWHT-128 INT8 quantization (`30/30` 2-GPU selftests PASS).
- **2-Shot INT8+Scale All-Gather & 2-Lane Pipelined Prefill**: `ar_rs_sandwich_quant_ag_i8g_kernel` halves second-half PCIe All-Gather bandwidth and pairs with 2-lane ping-pong `step_pipelined` (`15/15` token-identical 0-ULP parity).
