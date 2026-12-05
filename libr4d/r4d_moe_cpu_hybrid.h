#pragma once
#include <cstdint>

/* Coherent GPU<->CPU hybrid MoE mailbox & Zen 5 AVX-512 worker pool.
 *
 * Pure C++ header (no HIP headers required) shared by:
 *   - r4d_moe_cpu_hybrid.cpp (AVX-512 VNNI/VBMI2 host worker pool)
 *   - r4d_moe_iqr.hip        (Stage B1: gate_up IQR u4 tcq=16 mad)
 *   - r4d_moe.hip            (Stage B2: down w4nl64)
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

enum R4dHybridOp : uint32_t {
    R4D_HYBRID_OP_NONE = 0,
    R4D_HYBRID_OP_IQR_U4_MAD = 1,
    R4D_HYBRID_OP_DOWN_W4NL64 = 2,
};

struct R4dHostRanges {
    uint64_t lo[R4D_HYBRID_MAX_RANGES];
    uint64_t hi[R4D_HYBRID_MAX_RANGES];
    int n;
};

struct R4dHybridJob {
    uint64_t w_ptr;     /* host-mapped pointer to weight buffer */
    uint64_t s_ptr;     /* host-mapped pointer to scale buffer */
    uint32_t expert;
    uint32_t rs;        /* first sorted row (inclusive) */
    uint32_t re;        /* last sorted row (exclusive) */
    uint32_t n;         /* class N */
    uint32_t k;         /* class K */
    uint32_t fc;        /* class rows per part (n / parts) */
    uint32_t w_ld;      /* Stage B2: weight row stride in bytes */
    uint32_t ws_ld;     /* Stage B2: scale row stride in uint16_t */
};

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
    uint32_t N;         /* output columns */
    uint32_t K;         /* max K across classes (aq row stride in bytes) */
    uint32_t as_cols;   /* as row stride in floats */
    uint32_t top_k;
    uint32_t ash;       /* 0: a_group=128, 1: a_group=256 */
    uint32_t run_tiles; /* IQR trellis run length / 16 */
    uint32_t parts;     /* IQR output parts (e.g. 2 for gate_up) */
    uint32_t fy;        /* IQR output cols per part (N / parts) */
    uint32_t a_sorted;  /* 0: token-ordered Aq, 1: sorted-ordered Aq */
    uint32_t pad2_;

    /* Cache line 3: CPU-only work-stealing counters (never touched by GPU) */
    alignas(64) uint32_t work_cursor;
    uint32_t workers_done;
    uint32_t pad3_[14];

    /* Host-mapped pool VA ranges (synced from r4d_set_host_pool_ranges) */
    alignas(64) uint64_t host_lo[R4D_HYBRID_MAX_RANGES];
    uint64_t host_hi[R4D_HYBRID_MAX_RANGES];
    uint32_t n_ranges;
    uint32_t pad4_[15];

    /* Expert bitmask: bit e set => expert e is owned by CPU, GPU skips it */
    alignas(64) uint32_t cpu_mask[R4D_HYBRID_MAX_EXPERTS / 32];

    /* Job descriptors */
    alignas(64) R4dHybridJob jobs[R4D_HYBRID_MAX_JOBS];

    /* Sorted row indices */
    alignas(64) int32_t sorted[R4D_HYBRID_MAX_T];

    /* Packed activations & scales */
    alignas(64) int8_t aq[R4D_HYBRID_MAX_AQ_BYTES];
    alignas(64) float as[R4D_HYBRID_MAX_AS_FLOATS];

    /* CPU output buffer (row-major [T, N] bf16; only CPU-owned rows populated) */
    alignas(64) uint16_t y_buf[R4D_HYBRID_MAX_Y_ELEMS];
};

/* Exported to core/engine_bringup.cpp via dlsym. */
extern "C" void r4d_set_host_pool_ranges(const uint64_t* lo, const uint64_t* hi, int n);

/* Internal accessors for libr4d .hip units & tests. */
R4dHostRanges r4d_get_host_pool_ranges();
void r4d_hybrid_sync_ranges(R4dHybridMailbox* mb);
void r4d_hybrid_ensure_workers(R4dHybridMailbox* mb);
int r4d_hybrid_num_threads();

/* Direct single-range evaluator for unit testing & benchmarking. */
void r4d_hybrid_eval_iqr_u4_mad_tiles(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t ty_begin, uint32_t ty_end);
void r4d_hybrid_eval_down_w4nl64_rows(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t row_begin, uint32_t row_end);
