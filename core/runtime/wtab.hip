/* wtab.hip -- the weight-table patch kernel: one thread a write. See wtab.h. */
#include <hip/hip_runtime.h>

#include "device/chain_kernel.h"
#include "device/device.h" 
#include "wtab.h"

extern "C" int rad_dev_chain_enabled(void);   /* core/device/device.h */

static_assert(sizeof(rad::WtabPatch) <= RAD_CHAIN_KARG_OFF,
              "WtabPatch must fit ahead of the AQL chain record");

namespace {

__global__ __launch_bounds__(64) void rad_wtab_patch(rad::WtabPatch p) {
    const uint32_t i = threadIdx.x;
    if (i < p.n) *p.dst[i] = p.val[i];
}

__global__ __launch_bounds__(64) void r4dchain_wtab_patch(rad::WtabPatch p) {
    rad_chain_wait_vec();
    const uint32_t i = threadIdx.x;
    if (i < p.n) *p.dst[i] = p.val[i];
    rad_chain_done();
}

}  // namespace

extern "C" int rad_wtab_patch_launch(const rad::WtabPatch* p, void* stream) {
    if (!p || p->n == 0) return 0;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_wtab_patch, dim3(1), dim3(64), 0, (hipStream_t)stream, *p);
    else
        hipLaunchKernelGGL(rad_wtab_patch, dim3(1), dim3(64), 0, (hipStream_t)stream, *p);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
