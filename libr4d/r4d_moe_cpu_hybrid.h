#pragma once
#include <cstdint>

/* Coherent GPU<->CPU hybrid MoE mailbox & Zen 5 AVX-512 worker pool.
 *
 * Pure C++ header (no HIP headers required) shared by:
 *   - r4d_moe_cpu_hybrid.cpp (AVX-512 VNNI/VBMI2 host worker pool)
 *   - r4d_moe_iqr.hip        (Stage B1: gate_up IQR u4 tcq=16 mad; Stage B3: fused gate_up->down)
 *   - r4d_moe.hip            (Stage B2: down w4nl64; Stage B3: down pair bind + merge)
 *
 * Zero AQL tape break: seq_ctr lives inside the coherent mailbox and is
 * incremented on-device by the 1-WG chained dispatch kernel.
 */

static constexpr uint32_t R4D_HYBRID_MAX_RANGES = 8;
static constexpr uint32_t R4D_HYBRID_MAX_EXPERTS = 512;
static constexpr uint32_t R4D_HYBRID_MAX_JOBS = 160;
static constexpr uint32_t R4D_HYBRID_MAX_T = 160;
static constexpr uint32_t R4D_HYBRID_MAX_AQ_BYTES = 160 * 2560;   /* 400 KiB */
static constexpr uint32_t R4D_HYBRID_MAX_AS_FLOATS = 160 * 32;    /* 20 KiB */
static constexpr uint32_t R4D_HYBRID_MAX_Y_ELEMS = 160 * 2560;    /* 800 KiB */
static constexpr uint32_t R4D_HYBRID_MAX_PAIRS = 64;
static constexpr uint32_t R4D_HYBRID_MAX_GPU_RUNS = 160;

/* Compact GPU run entry (16 bytes for single uint4 load/store). */
struct R4dHybridGpuRun {
    uint32_t e;
    uint32_t rs;
    uint32_t re;
    uint32_t pad_;
};
static_assert(sizeof(R4dHybridGpuRun) == 16, "R4dHybridGpuRun must be 16 bytes");

enum R4dHybridOp : uint32_t {
    R4D_HYBRID_OP_NONE = 0,
    R4D_HYBRID_OP_IQR_U4_MAD = 1,
    R4D_HYBRID_OP_DOWN_W4NL64 = 2,
    R4D_HYBRID_OP_FUSED_IQR_DOWN = 3,
};

struct R4dHostRanges {
    uint64_t lo[R4D_HYBRID_MAX_RANGES];
    uint64_t hi[R4D_HYBRID_MAX_RANGES];
    int n;
};

/* Stage B3 (RADIANCE_CPU_HYBRID_MOE=3): per-layer binding from gate_up (c0.w key) to
 * live residency tables of the matching down projection (w4nl64). Lives in pinned coherent
 * memory so recorded AQL replay packets read live valid=1 and live residency tables. */
struct alignas(64) R4dHybridDownPair {
    uint64_t gu_key;       /* (uintptr_t)g.c[0].w */
    uint32_t valid;        /* 1 once bound by matching moe_down */
    uint32_t gu_N;         /* gate_up N (must equal 2 * dn_K) */
    uint32_t dn_cshift;
    uint32_t dn_ash;
    uint32_t dn_N;
    uint32_t dn_K;
    uint64_t dn_w[4];      /* (uint64_t)C.w for cls 0..3 */
    uint64_t dn_s[4];      /* (uint64_t)C.s for cls 0..3 */
    uint32_t dn_w_s0[4];
    uint32_t dn_s_s0[4];
    uint32_t dn_n[4];
    uint32_t dn_k[4];
    uint32_t dn_w_ld[4];
    uint32_t dn_s_ld[4];
};

/* Exact 80 bytes (multiple of 16 for coalesced uint4 LDS->host copy). */
struct R4dHybridJob {
    uint64_t w_ptr;     /* host-mapped pointer to weight buffer (gate_up in B1/B3, down in B2) */
    uint64_t s_ptr;     /* host-mapped pointer to scale buffer */
    uint32_t expert;
    uint32_t rs;        /* first sorted row (inclusive) */
    uint32_t re;        /* last sorted row (exclusive) */
    uint32_t n;         /* class N */
    uint32_t k;         /* class K */
    uint32_t fc;        /* class rows per part (n / parts) */
    uint32_t w_ld;      /* Stage B2: weight row stride in bytes */
    uint32_t ws_ld;     /* Stage B2: scale row stride in uint16_t */
    uint64_t dn_w_ptr;  /* Stage B3: host-mapped pointer to down weight buffer */
    uint64_t dn_s_ptr;  /* Stage B3: host-mapped pointer to down scale buffer */
    uint32_t dn_n;      /* Stage B3: down class N */
    uint32_t dn_k;      /* Stage B3: down class K */
    uint32_t dn_w_ld;   /* Stage B3: down weight row stride in bytes */
    uint32_t dn_ws_ld;  /* Stage B3: down scale row stride in uint16_t */
};
static_assert(sizeof(R4dHybridJob) == 80, "R4dHybridJob must be 16-byte aligned size");

struct alignas(64) R4dHybridMailbox {
    /* Cache line 0: GPU -> CPU doorbell (released by GPU dispatch kernel) */
    alignas(64) uint32_t doorbell;
    uint32_t pad0_[15];

    /* Cache line 1: CPU -> GPU completion (released by last CPU worker) */
    alignas(64) uint32_t done;
    uint32_t pad1_[15];

    /* Cache line 2: GPU-side state (written by dispatch, read by merge/workers) */
    alignas(64) uint32_t seq_ctr;
    uint32_t active;
    uint32_t op_kind;
    uint32_t n_jobs;
    uint32_t M;         /* number of rows copied into aq/as */
    uint32_t T;         /* total sorted rows */
    uint32_t N;         /* output columns (gate_up N in B1/B3, down N in B2) */
    uint32_t K;         /* max K across classes (aq row stride in bytes) */
    uint32_t as_cols;   /* as row stride in floats */
    uint32_t top_k;
    uint32_t ash;       /* 0: a_group=128, 1: a_group=256 */
    uint32_t run_tiles; /* IQR trellis run length / 16 */
    uint32_t parts;     /* IQR output parts (e.g. 2 for gate_up) */
    uint32_t fy;        /* IQR output cols per part (N / parts) */
    uint32_t a_sorted;  /* 0: token-ordered Aq, 1: sorted-ordered Aq */
    uint32_t fused_down;/* 1: Stage B3 fused gate_up->SwiGLU/FWHT/i8g->down active */
    uint32_t dn_N;      /* Stage B3: down output columns */
    uint32_t dn_K;      /* Stage B3: down input columns (= N / 2) */
    uint32_t dn_ash;        /* Stage B3: down activation scale shift */
    uint32_t n_gpu_runs;    /* Stage B4: compact cold-first GPU run list count */
    uint32_t gpu_runs_valid;/* Stage B4: 1 when gpu_runs[] is populated for gate_up & down */
    uint32_t pad2_[11];

    /* Cache line 3: CPU-only work-stealing & barrier counters (never touched by GPU) */
    alignas(64) uint32_t work_cursor;
    uint32_t workers_done;
    uint32_t phase1_done;
    uint32_t phase1_gen;
    uint32_t pad3_[12];

    /* Host-mapped pool VA ranges (synced from r4d_set_host_pool_ranges) */
    alignas(64) uint64_t host_lo[R4D_HYBRID_MAX_RANGES];
    uint64_t host_hi[R4D_HYBRID_MAX_RANGES];
    uint32_t n_ranges;
    uint32_t pad4_[15];

    /* Expert bitmask: bit e set => expert e is owned by CPU, GPU skips it */
    alignas(64) uint32_t cpu_mask[R4D_HYBRID_MAX_EXPERTS / 32];

    /* Compact cold-first GPU run list: [GPU-owned cold misses first, VRAM hot experts second] */
    alignas(64) R4dHybridGpuRun gpu_runs[R4D_HYBRID_MAX_GPU_RUNS];

    /* Job descriptors */
    alignas(64) R4dHybridJob jobs[R4D_HYBRID_MAX_JOBS];

    /* Sorted row indices */
    alignas(64) int32_t sorted[R4D_HYBRID_MAX_T];

    /* Packed activations & scales */
    alignas(64) int8_t aq[R4D_HYBRID_MAX_AQ_BYTES];
    alignas(64) float as[R4D_HYBRID_MAX_AS_FLOATS];

    /* CPU output buffer (row-major [T, N_out] bf16; only CPU-owned rows populated) */
    alignas(64) uint16_t y_buf[R4D_HYBRID_MAX_Y_ELEMS];

    /* Per-layer gate_up -> down residency pair registry (coherent with GPU). */
    alignas(64) R4dHybridDownPair pairs[R4D_HYBRID_MAX_PAIRS];
    uint32_t n_pairs;
};

/* Exported to core/engine_bringup.cpp via dlsym. */
extern "C" void r4d_set_host_pool_ranges(const uint64_t* lo, const uint64_t* hi, int n);

/* Internal accessors for libr4d .hip units & tests. */
R4dHostRanges r4d_get_host_pool_ranges();
void r4d_hybrid_sync_ranges(R4dHybridMailbox* mb);
void r4d_hybrid_ensure_workers(R4dHybridMailbox* mb);
int r4d_hybrid_num_threads();

/* Stage B3 pair lookup/binding helpers (host-side, called at launch/record time). */
R4dHybridDownPair* r4d_hybrid_get_or_create_pair(R4dHybridMailbox* mb, uint64_t gu_key, uint32_t gu_N);
void r4d_hybrid_set_pending_pair(R4dHybridDownPair* pair);
R4dHybridDownPair* r4d_hybrid_take_pending_pair();
void r4d_hybrid_set_fused_emitted(bool v);
bool r4d_hybrid_take_fused_emitted();

/* Direct evaluators for unit testing & benchmarking. */
void r4d_hybrid_eval_iqr_u4_mad_tiles(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t ty_begin, uint32_t ty_end,
                                      uint16_t* dst_y = nullptr, uint32_t dst_row_base = 0u,
                                      uint32_t dst_n_out = 0u);
void r4d_hybrid_eval_down_w4nl64_rows(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t row_begin, uint32_t row_end,
                                      const int8_t* src_aq = nullptr, const float* src_as = nullptr,
                                      uint32_t src_row_base = 0u, uint32_t src_aq_ld = 0u,
                                      uint32_t src_as_ld = 0u, uint32_t dn_N_out = 0u,
                                      uint32_t dn_ash_override = UINT32_MAX);
void r4d_hybrid_swiglu_fwht128_i8g(const uint16_t* gu, int8_t* q, float* s, uint32_t n);
void r4d_hybrid_eval_fused_iqr_down_job(const R4dHybridMailbox* mb, const R4dHybridJob& job);
