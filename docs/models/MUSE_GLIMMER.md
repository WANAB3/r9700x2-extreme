# Meta Muse Glimmer 1.5 30B Uncensored + Official DFlash-2

[← Back to README](../../README.md) · [Install Guide](../INSTALL.md) · **English** | [日本語](../ja/models/MUSE_GLIMMER.md)

**100% VRAM-resident** on **2× AMD Radeon AI PRO R9700 (`64 GiB` VRAM, `0 B` host offload)** with **262K unquantized BF16 KV cache**, official 5-layer block-diffusion drafter (`DFlash-2`, 15-node best-first speculative tree), and **runtime orthogonal refusal projection** (`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction` — weights uncorrupted, `0%` refusal, fused into inter-layer `ar_rmsnorm_had_quant_i8g`).

- **KV efficiency:** GQA `32:2` + `39/52` sliding-window (`SWA-2048`) layers consume only **`13 KiB/token` total across both GPUs** (`1.63 GiB` at 128K, `3.25 GiB` at 256K).
- **Two CalibFull GPTQ containers:**
  - **`IQ8R-V4-DF2` (`34.22 GiB`)**: 8-bit `group=128` FWHT-128 CalibFull GPTQ trunk + `group=128` rotated-`i8` DFlash-2 (`0.63%` Frobenius error) + `u2` coarse screen / exact `i8` rerank ([recipe](../../data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe)).
  - **`IQ4R-V4-DF2` (`22.36 GiB`)**: Computed MAD-Trellis CalibFull GPTQ trunk + `group=128` rotated-`i8` DFlash-2 + Online Suffix × DFlash-2 hybrid tree grafting for maximum single-stream speed ([recipe](../../data/recipes/museglimmer-1.5-30b-iq4r-v4-df2.recipe)).

---

## Benchmarks (2× R9700, TP=2, Single-Stream `B=1`)

### Official BetterBench (`v26.12.2.2`, `corpus v1.0`, Cold Nonce, `T=0.7, top_p=0.95, top_k=20`, `reasoning-effort: low`)

| Workload / Category (`B=1`, `T=0.7`) | `IQ8R-V4-DF2` (`34.22 GiB`, 8-bit GPTQ) | `IQ4R-V4-DF2` (`22.36 GiB`, MAD-Trellis GPTQ) |
|---|---:|---:|
| **BetterBench Weighted Combined (`B=1`)** | **`221.6 tok/s`** (`29.2 ms` p99, `99 ms` TTFT p50; 20-pass `214.9`) | **`317.5 tok/s`** (`20.5 ms` update p99, `111 ms` TTFT p50) |
| `file_edit` | **`333.3 tok/s`** (`9.10 tok/step`; Greedy **`341.7 tok/s`**) | **`520.4 tok/s`** (`9.23 tok/step`; `--diagnose` **`714 tok/s`**) |
| `math` | **`308.6 tok/s`** (`8.59 tok/step`) | **`432.7 tok/s`** (`8.55 tok/step`) |
| `json` | **`342.9 tok/s`** (`7.34–8.55 tok/step`) | **`454.9 tok/s`** (`9.14 tok/step`; Greedy **`483.8 tok/s`**, short schema **`581.6 tok/s`**) |
| `summarization` | **`249.5 tok/s`** (`267.5` @ `medium`) | **`359.1 tok/s`** (`7.32 tok/step`) |
| `code` | **`236.8 tok/s`** (`6.68 tok/step`; Greedy **`244.1 tok/s`**) | **`337.9 tok/s`** (`6.48 tok/step`) |
| `chat` | **`186.0 tok/s`** (`238.9` @ `medium`) | **`214.5 tok/s`** (`4.24 tok/step`) |
| `prose` / `reasoning` | **`139.3 / 133.5 tok/s`** (`--diagnose` peak **`561 tok/s`**) | **`190.6 / 182.3 tok/s`** (`--diagnose` `404 / 462 tok/s`) |
| Cold Prefill `2K / 8K / 16K` (`RADIANCE_P2P_SDMA=1`, 0-CU SDMA) | **`4,583.5 / 5,273.8 / 5,201.7 tok/s`** (`+9.6%` @ 8K vs shader P2P `4,963.4`) | **`4,690.3 / 5,694.7 / 5,547.1 tok/s`** (`+11.0%` @ 8K vs pre-SDMA `5,130.3`) |

---

## Conversion & Launch

### 1. Convert with Full-Width BF16 CalibFull Hessians

Requires `meta-models/Muse-Glimmer-1.5-30B`, `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`), and (for uncensored projection) [`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction).

```bash
# IQ8R-V4-DF2 (34.22 GiB, 8-bit lossless CalibFull GPTQ)
CALIB=/path/to/muse15_radgram ./build/bin/rad-convert --gpus 0,1 --large-f32-bytes 1048576 \
  /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/Muse-Glimmer-1.5-30B/chat_template.jinja \
  --recipe data/recipes/museglimmer-1.5-30b-iq8r-v4-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  -o /path/to/muse-glimmer-1.5-30b-iq8r-v4-df2.rad

# Or IQ4R-V4-DF2 (22.36 GiB, fastest single-stream): swap --recipe to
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
| `RADIANCE_P2P_SDMA` | `1` | Zero-CU Hardware SDMA 2-shot P2P prefill (`0` falls back to shader P2P) |

</details>

---

## Key Lossless RDNA4 Kernels

- **`GQA=16` Fused Decode & 15-Node Speculative Tree Verification**: `r4dchain`-enabled `attn_decode_ghq_h128_gqa16{,w}_bf16kv` and `attn_tree_decode_{,_ghq}_h128_gqa16{,w}_bf16kv` fuse split-KV merge + `sigmoid(gate) * attn_out` + FWHT-128 + INT8 quantization across all 52 sliding (`window=2048`) and full NoPE layers (`481` AQL records/step; `19.4 ms/step` on `IQ4R-V4-DF2`, `27.8 ms/step` on `IQ8R-V4-DF2`).
- **`int4` + `16 KiB` LDS-Staged 0-ULP Inter-Layer All-Reduce + Dual-RMSNorm + `cvec` + FWHT-128 (`ar_rmsnorm_had_quant_i8g`)**: Register-caches local `x` across PCIe P2P spin-wait, vectorizes uncached fine-grained P2P reads to 128-bit `int4`, stages the row in `16 KiB` LDS through post-norm, residual add, rank-1 orthogonal refusal projection, pre-norm, and FWHT-128 INT8 quantization (`30/30` 2-GPU selftests PASS).
- **Zero-CU Hardware SDMA 2-Shot P2P Engine & 2-Lane Pipelined Prefill (`RADIANCE_P2P_SDMA=1`)**: `rad_aql_p2p_sdma_rsag_begin`/`end` (`core/device/aql.cpp`, `libr4d/r4d_fused_quant.hip`) offloads both Reduce-Scatter (`x[peer_r0..]`) and INT8+Scale All-Gather (`q`, `res`, `s`) transfers onto `HSA_AMD_SDMA_ENGINE_0` (`55.34 GB/s` full-duplex bidirectional = `87.8%` of PCIe Gen5 x8 physical limit, `0` CUs / `0.0%` compute slowdown) synchronized via hardware 2-signal AQL `barrier2` packets (`4/4` even+odd-`M` Greedy SHA-256 0-ULP parity, lifting 8K/16K Cold Prefill to `5,695 / 5,547 tok/s` on `IQ4R-V4-DF2` and `5,274 / 5,202 tok/s` on `IQ8R-V4-DF2`).
- **Small-Payload Decode P2P (`THR=512 + r4dchain`)**: Unlocks `r4dchain` for 512-thread `ar_rmsnorm_had_quant_i8g`, preloads RMSNorm gains + refusal `cvec` during PCIe `while_wait()`, replaces 6 full `__syncthreads()` flushes/layer with LDS-only barriers across active reduction waves, sizes 2-rank small-payload `all_reduce` blocks (`-29%` standalone `M=16` 1-shot AR, `-12.4%` full-model `ar_rmsnorm_had_quant_i8g` to `26.3 µs/call`), and fixes upstream `r4d_ar_seq.h` `drain=4` global-store fencing.

- **`558.9 GB/s` (`87.3%` GDDR6) 0-ULP `kTrellisMad` Hoist, Register-Handshake P2P AR, Shared Prefill Unpack & Hybrid Suffix × DFlash-2**: Hoists continuation wrap and scalar MAD constants out of `Dec<F>`'s inner K-loop (`558.9 GB/s` cold on `19968×6656` `M=16`), fuses `attn_prefill_ghq_h128_gqa16{,w}_bf16kv` + 4-slice `gemm_iqr_multi_tiled` QKVG + 2-slot prefill trellis unpack cache, upgrades DFlash-2 to `group=128` rotated `i8` (`M<=64` `op_ckv_multi`/`op_qkv_multi` + `op_gug`), adds lossless Online Suffix × DFlash-2 tree grafting (`draft-suffix: on`, `9/9` SHA-256 identical), and sets `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 HSA_USE_SVM=0` in `start-muse-glimmer15.sh` to prevent Linux 6.17 `kcompactd0` queue-eviction stalls.
