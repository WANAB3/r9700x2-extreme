# r9700x2-extreme

English | [日本語](README.ja.md)

Strictly-lossless single-stream speculative decode optimizations for **Qwen3.8-Flash-Next IQR-V4 (113.32 GiB)** on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB × 2, TP=2)**.

Based on **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)** (`v2.4.0` + `v2.4.1` kvstream fix), licensed under **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). For general Radiance documentation and other models/GPUs, see upstream or [`docs/`](docs/).

## Benchmarks

2× Radeon AI PRO R9700 (`COMPUTE` DPM, no undervolt) · Ryzen 9 9950X3D · 128 GiB DDR5-5600 · `tp=2`, `tp-wire=exact`, `kv-cache-dtype=bf16`, `state-cache-dtype=f32`.

| Workload | Stock Radiance 2.4.0 | `r9700x2-extreme` | Gain |
|---|---:|---:|---:|
| Greedy avg (`T=0.0`, code / prose / jp) | `286.4 tok/s` | **`358.2 tok/s`** (`509.9 / 303.6 / 261.2`) | **`+71.9 tok/s` (+25.1%)** |
| Prod avg (`T=0.6, p=0.95, k=20`, 20-seed) | `~293.0 tok/s` | **`347.4 tok/s`** (`500.3 / 279.0 / 262.9`) | **`+54.4 tok/s` (+18.6%)** |
| Verbatim code / JSON edit (`T=0.0`) | `541.1 tok/s` | **`622.6 tok/s`** (`621.1 / 624.0`) | **`+81.5 tok/s` (+15.1%)** |
| 16K / 32K prefill (`ttft_bench` cold) | `7,988 / 7,945 tok/s` | **`9,045 / 9,046 tok/s`** (`1.85 s / 3.69 s` TTFT; `r6_bench` `8,907 / 8,941`) | **`+1,057 / +1,101 tok/s` (+13.2% / +13.9%)** |
| 16K warm-prefix / 512-tok TTFT | `335.5 / 114.0 ms` (Round 9) | **`302.8 / 103.0 ms`** (`7,989 / 5,486 tok/s`) | **`-32.7 / -11.0 ms` (-9.7% / -9.6%)** |
| Quality loss vs stock IQR-V4 | baseline | **0.00%** (`5/5` bit-identical greedy SHA-256) | Lossless |

Full round-by-round logs and tested rejections: [`docs/R9700_BENCHMARKS.md`](docs/R9700_BENCHMARKS.md).

## Key Changes

- **RDNA4 (`gfx1201`) prefill & TTFT kernels**: zero-spill `W=1, KPF=2` QSA sparse prefill attention (`r4dchain_attn_sparse_prefill_ghq`) with 8×32-dim V-chunking and fused rotated-int8 epilogue (`2.33×` faster), fused PF4 `hc_read` up-mix + WHT int8 quant (`hc_up_mix_pf4_kernel`, pre-swizzled `udec`, `RT=32` down GEMM, `float4` split-K reduce, dead plain `pq`/`ps` elimination), and parallel 4-stream `ar_hc_write` / `K=10` gather / multi-block `gather_inv` (`3.31×` faster).
- **RDNA4 (`gfx1201`) decode kernels & `r4dchain`**: direct-to-LDS streaming `TrellisMad` decode (`iqr_m16` / `moe_iqr`, `0 B` prefill spill), `s_red`/`sN` LDS aliasing in `hc_read_g_down` (`RG>=7`), `VS=2` vectorized GDN conv-recurrent decode (48 WGs on 64 CUs, 0 token-loop barriers), zero-spill router scatter (`sort_place` unroll, `48 B -> 0 B`), zero-LDS `M==1` matvecs (`w2a8`, `mtp_enter`), LDS-only barriers across `hc_read` / `moe_iqr` / `gemm_iqr` / `gemm_i8a8` / `gdn`, zero-spill paged attention, register-cached 2-rank exact AR, and zero-MALL-flush `SCOPE_SYS` blits/readbacks.
- **Speculative decoding**: zero-sync tail-grafted serial MTP tree with exact RheoSampling traversal verification, path-depth tuning (`max=9`), and streak-gated 2×-lookahead suffix drafting.
- **VRAM & runtime**: replicated RAM `token_embd.weight` (eliminates `op_embed_ar` at `0` extra VRAM), startup lent-slot expert prefill by profile share, fast post-prefill arena re-loan, compact decode/MTP batch upload, and direct-to-VRAM PLE gather.
- **Config & OS helper**: ready-to-use lossless config [`configs/r9700-x2-flashnext-lossless.yaml`](configs/r9700-x2-flashnext-lossless.yaml) and reversible Linux tuner [`scripts/tune-os-r9700.sh`](scripts/tune-os-r9700.sh).

## Quick Start

```bash
git clone https://github.com/WANAB3/r9700x2-extreme.git
cd r9700x2-extreme

# Build for gfx1201 (Radeon AI PRO R9700)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1201
ninja -C build -j "$(nproc)"

# Optional lossless OS tuning (no GPU undervolt; reversible via --revert)
sudo ./scripts/tune-os-r9700.sh --gpu-mode compute

# Edit model path in configs/r9700-x2-flashnext-lossless.yaml, then run:
export RADIANCE_API_KEY="change-me"
export HIP_VISIBLE_DEVICES=0,1
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_MTP_TREE="rheo:w=2,b=8,d=2,bq=0.20,fq=0.55"
./build/bin/radiance --config configs/r9700-x2-flashnext-lossless.yaml
```

## License & Attribution

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) (Copyright 2026 Deadcode and the radiance contributors, upstream at [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)).
