/* advance.hip -- the advance kernel: one thread per row of the batch it patches. See advance.h.
 *
 * Launched through hipLaunchKernel, which the AQL backend intercepts, so it is one dispatch on the
 * rank's own queue, in stream order with its pass.
 */
#include <hip/hip_runtime.h>

#include <cstdlib>

#include "advance_impl.h"
#include "device/chain_kernel.h"
#include "rad_abi.h"

extern "C" int rad_dev_chain_enabled(void);   /* core/device/device.h */

namespace {

constexpr int kThreads = 64;
static_assert(sizeof(rad::AdvanceArgs) <= 768,
              "AdvanceArgs must fit inside AQL kKargMax (768 B) for chained launches");
static_assert(sizeof(rad::SamplePrepArgs) <= 768,
              "SamplePrepArgs must fit inside AQL kKargMax (768 B) for chained launches");

__global__ __launch_bounds__(kThreads) void rad_step_advance(rad::AdvanceArgs a) {
    const int i = (int)(blockIdx.x * kThreads + threadIdx.x);
    if (i < a.n_seq) rad::adv_row(a, i);
}

/* The chained forms (chain_kernel.h), launched where launches chain. */
__global__ __launch_bounds__(kThreads) void r4dchain_step_advance(rad::AdvanceArgs a) {
    rad_chain_wait();
    const int i = (int)(blockIdx.x * kThreads + threadIdx.x);
    if (i < a.n_seq) rad::adv_row(a, i);
    rad_chain_done();
}

__global__ __launch_bounds__(kThreads) void rad_step_sample_prep(rad::SamplePrepArgs a) {
    const int i = (int)(blockIdx.x * kThreads + threadIdx.x);
    if (i < a.n_seq) rad::adv_sample_prep_row(a, i);
}

__global__ __launch_bounds__(kThreads) void r4dchain_step_sample_prep(rad::SamplePrepArgs a) {
    rad_chain_wait();
    const int i = (int)(blockIdx.x * kThreads + threadIdx.x);
    if (i < a.n_seq) rad::adv_sample_prep_row(a, i);
    rad_chain_done();
}

/* ADV_COMPACT: block (x, y) is work item x (a pool, layer and head) of batch row y; its threads
 * split the K|V row into 16-byte chunks and its last words. Chained like the advance where launches chain, every
 * block waiting for the kernels before it and counting itself in after its moves. */
constexpr int kCompactThreads = 64;
__device__ __forceinline__ void step_compact_body(const rad::AdvanceArgs& a) {
    int p = 0, l = 0, h = 0;
    if (!rad::adv_compact_item(a, (int)blockIdx.x, &p, &l, &h)) return;
    rad::adv_compact(a, (int)blockIdx.y, p, l, h, (int)threadIdx.x, kCompactThreads);
}
__global__ __launch_bounds__(kCompactThreads) void rad_step_compact(rad::AdvanceArgs a) {
    step_compact_body(a);
}
__global__ __launch_bounds__(kCompactThreads) void r4dchain_step_compact(rad::AdvanceArgs a) {
    rad_chain_wait();
    step_compact_body(a);
    rad_chain_done();
}


template <bool Chained>
__device__ __forceinline__ void depth_readback_body(const rad::DepthReadbackArgs& a) {
    /* Single Wave32 per launch: on gfx12 (RDNA4), SCOPE_SYS relaxed stores bypass GL0/GL1/GL2
     * directly to pinned host RAM over PCIe WITHOUT emitting global_wb/global_inv (which would
     * flush the entire 64 MiB MALL and stall ~200 us per MTP round). For batch <= 1 (n_u32 <= 64),
     * load all 60 words into VGPRs first, release the chain immediately so the next MTP round
     * overlaps the PCIe write, wait only for this wave stores (s_wait_storecnt 0), then publish
     * the sequence flag in strict PCIe posted-write order. */
    const int32_t lane = (int32_t)threadIdx.x;
    if (a.n_u32 <= 64) {
        uint32_t v0 = (lane < a.n_u32) ? a.src[lane] : 0u;
        uint32_t v1 = (lane + 32 < a.n_u32) ? a.src[lane + 32] : 0u;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_loadcnt 0" : "+v"(v0), "+v"(v1) :: "memory");
#endif
        if constexpr (Chained) rad_chain_done();
        if (lane < a.n_u32)
            __hip_atomic_store(a.dst + lane, v0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (lane + 32 < a.n_u32)
            __hip_atomic_store(a.dst + lane + 32, v1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        for (int32_t i = lane; i < a.n_u32; i += 32) {
            const uint32_t v = a.src[i];
            __hip_atomic_store(a.dst + i, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if constexpr (Chained) rad_chain_done();
    }
    if (a.flag) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0" ::: "memory");
#else
        __threadfence_system();
#endif
        if (lane == 0)
            __hip_atomic_store(a.flag, a.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(32) void rad_depth_readback(rad::DepthReadbackArgs a) {
    depth_readback_body<false>(a);
}

__global__ __launch_bounds__(32) void r4dchain_depth_readback(rad::DepthReadbackArgs a) {
    rad_chain_wait();
    depth_readback_body<true>(a);
}

/* Multi-sequence depth readback (64 < n_u32 <= 1024, i.e., B = 2..17 sequences):
 * 4 waves (128 threads) preload up to 8 words each into VGPRs, immediately release the chain
 * (rad_chain_done runs __syncthreads before signaling, so all waves have read a.src before the
 * next MTP round can start), then emit SCOPE_SYS stores in parallel and publish a.flag after
 * all waves complete s_wait_storecnt 0. */
constexpr int kDepthMultiThreads = 128;

template <bool Chained>
__device__ __forceinline__ void depth_readback_multi_body(const rad::DepthReadbackArgs& a) {
    const int32_t tid = (int32_t)threadIdx.x;
    uint32_t v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int32_t idx = tid + k * kDepthMultiThreads;
        v[k] = (idx < a.n_u32) ? a.src[idx] : 0u;
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_loadcnt 0"
                 : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]),
                   "+v"(v[4]), "+v"(v[5]), "+v"(v[6]), "+v"(v[7])
                 :: "memory");
#endif
    if constexpr (Chained) rad_chain_done();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int32_t idx = tid + k * kDepthMultiThreads;
        if (idx < a.n_u32)
            __hip_atomic_store(a.dst + idx, v[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (a.flag) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0" ::: "memory");
#else
        __threadfence_system();
#endif
        __syncthreads();
        if (tid == 0)
            __hip_atomic_store(a.flag, a.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(kDepthMultiThreads) void rad_depth_readback_multi(rad::DepthReadbackArgs a) {
    depth_readback_multi_body<false>(a);
}

__global__ __launch_bounds__(kDepthMultiThreads) void r4dchain_depth_readback_multi(rad::DepthReadbackArgs a) {
    rad_chain_wait();
    depth_readback_multi_body<true>(a);
}

}  // namespace

extern "C" int rad_step_compact_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const int items = rad::adv_compact_items(*args);
    if (items <= 0) return 0;
    if (!rad_dev_chain_enabled())
        hipLaunchKernelGGL(rad_step_compact, dim3((unsigned)items, (unsigned)args->n_seq),
                           dim3(kCompactThreads), 0, (hipStream_t)stream, *args);
    else
        hipLaunchKernelGGL(r4dchain_step_compact, dim3((unsigned)items, (unsigned)args->n_seq),
                           dim3(kCompactThreads), 0, (hipStream_t)stream, *args);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_step_advance_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const unsigned blocks = (unsigned)((args->n_seq + kThreads - 1) / kThreads);
    /* The chained form only where launches chain (rad_dev_chain_enabled): there the backend writes
     * its record; elsewhere a launch carries only these arguments, so the plain kernel runs. */
    if (!rad_dev_chain_enabled())
        hipLaunchKernelGGL(rad_step_advance, dim3(blocks), dim3(kThreads), 0, (hipStream_t)stream,
                           *args);
    else
        hipLaunchKernelGGL(r4dchain_step_advance, dim3(blocks), dim3(kThreads), 0,
                           (hipStream_t)stream, *args);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_step_sample_prep_launch(const rad::SamplePrepArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const unsigned blocks = (unsigned)((args->n_seq + kThreads - 1) / kThreads);
    if (!rad_dev_chain_enabled())
        hipLaunchKernelGGL(rad_step_sample_prep, dim3(blocks), dim3(kThreads), 0,
                           (hipStream_t)stream, *args);
    else
        hipLaunchKernelGGL(r4dchain_step_sample_prep, dim3(blocks), dim3(kThreads), 0,
                           (hipStream_t)stream, *args);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_depth_readback_launch(const rad::DepthReadbackArgs* args, void* stream) {
    if (!args || args->n_u32 <= 0) return 0;
    const bool ch = rad_dev_chain_enabled();
    if (args->n_u32 > 64 && args->n_u32 <= 1024) {
        if (!ch)
            hipLaunchKernelGGL(rad_depth_readback_multi, dim3(1), dim3(kDepthMultiThreads), 0,
                               (hipStream_t)stream, *args);
        else
            hipLaunchKernelGGL(r4dchain_depth_readback_multi, dim3(1), dim3(kDepthMultiThreads), 0,
                               (hipStream_t)stream, *args);
    } else {
        if (!ch)
            hipLaunchKernelGGL(rad_depth_readback, dim3(1), dim3(32), 0, (hipStream_t)stream, *args);
        else
            hipLaunchKernelGGL(r4dchain_depth_readback, dim3(1), dim3(32), 0, (hipStream_t)stream, *args);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
