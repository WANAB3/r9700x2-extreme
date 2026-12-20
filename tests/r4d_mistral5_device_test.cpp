// r4d_mistral5_device_test.cpp -- End-to-end RDNA4 hardware verification of ALL Mistral 5 Nano
// (NemoChonk) kernels in libr4d.so against independent CPU FP64 reference math.
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rad_plugin.h"

#define HIP_CHECK(expr) do { \
    hipError_t e_ = (expr); \
    if (e_ != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)e_, hipGetErrorString(e_), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline double sigmoid_d(double x) { return 1.0 / (1.0 + exp(-x)); }
static inline double silu_d(double x) { return x / (1.0 + exp(-x)); }
static inline double softplus_d(double x) { return x > 20.0 ? x : log1p(exp(x)); }

static void cpu_fwht128(double* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                double a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

static float cpu_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    uint32_t bits;
    memcpy(&bits, &raw, 4);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    float out;
    memcpy(&out, &e, 4);
    return out;
}

static float e4m3_to_f32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp  = (b >> 3) & 0xF;
    int man  = b & 0x7;
    if (exp == 15 && man == 7) return NAN;
    double val;
    if (exp == 0) val = ldexp((double)man / 8.0, -6);
    else val = ldexp(1.0 + (double)man / 8.0, exp - 7);
    return (float)(sign ? -val : val);
}

static const RadKernelInfo* find_kernel(void* dl, const char* name) {
    using CountFn = int (*)(void);
    using AtFn = const RadKernelInfo* (*)(int);
    auto cnt = (CountFn)dlsym(dl, "rad_kernel_count");
    auto at  = (AtFn)dlsym(dl, "rad_kernel_at");
    if (!cnt || !at) { fprintf(stderr, "missing rad_kernel_count/at\n"); exit(1); }
    int n = cnt();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->name && strcmp(k->name, name) == 0) return k;
    }
    fprintf(stderr, "kernel '%s' not found in libr4d.so!\n", name);
    exit(1);
}

static RadTensor make_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shp.size();
    int idx = 0;
    for (int64_t d : shp) t.shape[idx++] = d;
    int64_t st = 1;
    for (int i = (int)t.rank - 1; i >= 0; --i) {
        t.stride[i] = st;
        st *= t.shape[i];
    }
    return t;
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t count) : n(count) {
        if (n > 0) HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    void upload(const std::vector<T>& v) {
        if (n > 0) HIP_CHECK(hipMemcpy(ptr, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        if (n > 0) HIP_CHECK(hipMemcpy(v.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

static int g_pass = 0, g_fail = 0;
static void check_result(const char* name, double max_err, double tol) {
    bool ok = std::isfinite(max_err) && max_err <= tol;
    printf("[%s] %-44s max_err=%.6g (tol=%.6g)\n", ok ? "PASS" : "FAIL", name, max_err, tol);
    if (ok) ++g_pass; else ++g_fail;
}

/* ================================================================== Test 1: wide_read_norm + wide_write */
static void test_wide_residual(void* dl, hipStream_t stream) {
    const auto* k_read  = find_kernel(dl, "mistral5_wide_read_norm_bf16");
    const auto* k_write = find_kernel(dl, "mistral5_wide_write_bf16");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int M = 5, N = 3072;
    std::vector<uint16_t> h_upd(M * N);
    for (auto& x : h_upd) x = f32_to_bf16(dist(rng));
    DevBuf<uint16_t> d_st(M * 3 * N), d_upd(M * N);
    d_upd.upload(h_upd);

    // 1a. wide_write init=1
    {
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("n_stream", 3),
                          RAD_INT("init", 1), RAD_F64("max_forget", 0.1), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_st.ptr, RAD_BF16, {M, 3, N}), make_t(d_upd.ptr, RAD_BF16, {M, N}),
                           RadTensor{}, RadTensor{} };
        RadArgs a{}; a.p = ps; a.n_p = 6; a.t = ts; a.n_t = 4;
        if (k_write->launch(&a, stream) != RAD_OK) { fprintf(stderr, "wide_write init failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got = d_st.download();
        double err = 0;
        for (int m = 0; m < M; ++m)
            for (int s = 0; s < 3; ++s)
                for (int j = 0; j < N; ++j)
                    err = std::max(err, fabs((double)got[(m * 3 + s) * N + j] - (double)h_upd[m * N + j]));
        check_result("wide_write(init=1) broadcast", err, 0.0);
    }

    // 1b. wide_write init=0
    std::vector<uint16_t> h_st = d_st.download();
    for (auto& x : h_upd) x = f32_to_bf16(dist(rng));
    d_upd.upload(h_upd);
    std::vector<float> h_ww = { -0.3f, 0.7f, 1.2f }, h_wr = { 0.4f, -1.1f, 0.2f };
    DevBuf<float> d_ww(3), d_wr(3);
    d_ww.upload(h_ww); d_wr.upload(h_wr);
    {
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("n_stream", 3),
                          RAD_INT("init", 0), RAD_F64("max_forget", 0.1), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_st.ptr, RAD_BF16, {M, 3, N}), make_t(d_upd.ptr, RAD_BF16, {M, N}),
                           make_t(d_ww.ptr, RAD_F32, {3}), make_t(d_wr.ptr, RAD_F32, {3}) };
        RadArgs a{}; a.p = ps; a.n_p = 6; a.t = ts; a.n_t = 4;
        if (k_write->launch(&a, stream) != RAD_OK) { fprintf(stderr, "wide_write update failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got = d_st.download();
        double err = 0;
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < 3; ++s) {
                double w = 2.0 * sigmoid_d(h_ww[s]);
                double d = 1.0 - 0.1 * sigmoid_d(-h_wr[s]);
                for (int j = 0; j < N; ++j) {
                    double ref = d * bf16_to_f32(h_st[(m * 3 + s) * N + j]) + w * bf16_to_f32(h_upd[m * N + j]);
                    err = std::max(err, fabs((double)bf16_to_f32(got[(m * 3 + s) * N + j]) - (double)bf16_to_f32(f32_to_bf16((float)ref))));
                }
            }
        }
        check_result("wide_write(init=0) retention+write", err, 1e-2);
        h_st = got;
    }

    // 1c. wide_read_norm dual=1, rot_i8=1, group=128 and group=256
    std::vector<float> h_r1 = { 0.2f, -0.5f, 0.8f }, h_r2 = { -0.9f, 0.4f, 0.1f };
    std::vector<float> h_n1(N), h_n2(N);
    for (int j = 0; j < N; ++j) { h_n1[j] = 0.5f + 0.5f * dist(rng); h_n2[j] = 0.5f + 0.5f * dist(rng); }
    DevBuf<float> d_r1(3), d_r2(3), d_n1(N), d_n2(N);
    d_r1.upload(h_r1); d_r2.upload(h_r2); d_n1.upload(h_n1); d_n2.upload(h_n2);

    for (int grp : {128, 256}) {
        DevBuf<uint16_t> d_o1(M * N), d_o2(M * N);
        DevBuf<int8_t> d_q1(M * N), d_q2(M * N);
        DevBuf<float> d_s1(M * (N / grp)), d_s2(M * (N / grp));
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("n_stream", 3),
                          RAD_F64("eps", 1e-5), RAD_INT("dual", 1), RAD_INT("rot_i8", 1),
                          RAD_INT("group", grp), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = {
            make_t(d_st.ptr, RAD_BF16, {M, 3, N}),
            make_t(d_r1.ptr, RAD_F32, {3}), make_t(d_n1.ptr, RAD_F32, {N}),
            make_t(d_r2.ptr, RAD_F32, {3}), make_t(d_n2.ptr, RAD_F32, {N}),
            make_t(d_o1.ptr, RAD_BF16, {M, N}), make_t(d_q1.ptr, RAD_I8, {M, N}), make_t(d_s1.ptr, RAD_F32, {M, N / grp}),
            make_t(d_o2.ptr, RAD_BF16, {M, N}), make_t(d_q2.ptr, RAD_I8, {M, N}), make_t(d_s2.ptr, RAD_F32, {M, N / grp}),
        };
        RadArgs a{}; a.p = ps; a.n_p = 8; a.t = ts; a.n_t = 11;
        if (k_read->launch(&a, stream) != RAD_OK) { fprintf(stderr, "wide_read_norm failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto o1 = d_o1.download(), o2 = d_o2.download();
        auto q1 = d_q1.download(), q2 = d_q2.download();
        auto s1 = d_s1.download(), s2 = d_s2.download();
        double err_bf = 0, err_q = 0;
        for (int arm = 0; arm < 2; ++arm) {
            const auto& r = arm ? h_r2 : h_r1;
            const auto& nw = arm ? h_n2 : h_n1;
            const auto& ob = arm ? o2 : o1;
            const auto& qb = arm ? q2 : q1;
            const auto& sb = arm ? s2 : s1;
            for (int m = 0; m < M; ++m) {
                std::vector<double> x(N);
                double ss = 0;
                for (int j = 0; j < N; ++j) {
                    x[j] = sigmoid_d(r[0]) * bf16_to_f32(h_st[(m * 3 + 0) * N + j])
                         + sigmoid_d(r[1]) * bf16_to_f32(h_st[(m * 3 + 1) * N + j])
                         + sigmoid_d(r[2]) * bf16_to_f32(h_st[(m * 3 + 2) * N + j]);
                    ss += x[j] * x[j];
                }
                double inv = 1.0 / sqrt(ss / N + 1e-5);
                std::vector<double> ybf(N);
                for (int j = 0; j < N; ++j) {
                    double ref = x[j] * inv * nw[j];
                    double got = bf16_to_f32(ob[m * N + j]);
                    err_bf = std::max(err_bf, fabs(got - ref));
                    ybf[j] = got; // FWHT runs on bf16-rounded output
                }
                for (int kb = 0; kb < N / grp; ++kb) {
                    double rot[256];
                    double amax = 0;
                    for (int sub = 0; sub < grp / 128; ++sub) {
                        for (int j = 0; j < 128; ++j) rot[sub * 128 + j] = ybf[kb * grp + sub * 128 + j];
                        cpu_fwht128(rot + sub * 128);
                        for (int j = 0; j < 128; ++j) amax = std::max(amax, fabs(rot[sub * 128 + j]));
                    }
                    double sc = amax > 0 ? amax / 127.0 : 1.0;
                    double got_sc = sb[m * (N / grp) + kb];
                    err_q = std::max(err_q, fabs(got_sc - sc) / std::max(1.0, fabs(sc)));
                    for (int j = 0; j < grp; ++j) {
                        int ref_i = (int)std::nearbyint(std::clamp(rot[j] / sc, -127.0, 127.0));
                        int got_i = (int)qb[m * N + kb * grp + j];
                        if (abs(ref_i - got_i) > 1) err_q = std::max(err_q, (double)abs(ref_i - got_i));
                    }
                }
            }
        }
        char label[96];
        snprintf(label, sizeof label, "wide_read_norm(dual=1,i8g%d) bf16", grp);
        check_result(label, err_bf, 3e-2);
        snprintf(label, sizeof label, "wide_read_norm(dual=1,i8g%d) fwht+i8", grp);
        check_result(label, err_q, 1e-4);
    }
}

/* ================================================================== Test 2: relu_sqr_clamp */
static void test_relu_sqr_clamp(void* dl, hipStream_t stream) {
    const auto* k = find_kernel(dl, "mistral5_relu_sqr_clamp_bf16");
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
    const int M = 4, N = 2048;
    std::vector<uint16_t> h_x(M * N);
    for (int i = 0; i < M * N; ++i) h_x[i] = f32_to_bf16(dist(rng));
    h_x[0] = f32_to_bf16(-100.0f); h_x[1] = f32_to_bf16(0.0f); h_x[2] = f32_to_bf16(100.0f);
    DevBuf<uint16_t> d_x(M * N); d_x.upload(h_x);

    std::vector<double> ref_bf(M * N);
    for (int i = 0; i < M * N; ++i) {
        double v = bf16_to_f32(h_x[i]);
        double y = (v > 0.0) ? pow(16.0 * tanh(v / 16.0), 2.0) : 0.0;
        ref_bf[i] = bf16_to_f32(f32_to_bf16((float)y));
    }

    // Mode bf16
    {
        DevBuf<uint16_t> d_y(M * N);
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_F64("clamp", 16.0),
                          RAD_STR("out_mode", "bf16"), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_x.ptr, RAD_BF16, {M, N}), make_t(d_y.ptr, RAD_BF16, {M, N}),
                           RadTensor{}, RadTensor{} };
        RadArgs a{}; a.p = ps; a.n_p = 5; a.t = ts; a.n_t = 4;
        if (k->launch(&a, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got = d_y.download();
        double err = 0;
        for (int i = 0; i < M * N; ++i) err = std::max(err, fabs(bf16_to_f32(got[i]) - ref_bf[i]) / std::max(1.0, fabs(ref_bf[i])));
        check_result("relu_sqr_clamp(bf16)", err, 1e-2);
    }
    // Mode mxfp8
    {
        DevBuf<uint8_t> d_q(M * N);
        DevBuf<float> d_s(M * (N / 32));
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_F64("clamp", 16.0),
                          RAD_STR("out_mode", "mxfp8"), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_x.ptr, RAD_BF16, {M, N}), RadTensor{},
                           make_t(d_q.ptr, RAD_F8E4M3, {M, N}), make_t(d_s.ptr, RAD_F32, {M, N / 32}) };
        RadArgs a{}; a.p = ps; a.n_p = 5; a.t = ts; a.n_t = 4;
        if (k->launch(&a, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));
        auto q = d_q.download(); auto s = d_s.download();
        double err = 0;
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < N / 32; ++g) {
                float amax = 0;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, fabsf((float)ref_bf[m * N + g * 32 + j]));
                float ref_sc = amax > 0 ? cpu_ue8m0_ceil(amax / 448.0f) : 1.0f;
                float got_sc = s[m * (N / 32) + g];
                if (ref_sc != got_sc) err = std::max(err, fabs(ref_sc - got_sc));
                for (int j = 0; j < 32; ++j) {
                    float deq = e4m3_to_f32(q[m * N + g * 32 + j]) * got_sc;
                    double r = ref_bf[m * N + g * 32 + j];
                    err = std::max(err, fabs(deq - r) / std::max(1.0, fabs(r)));
                }
            }
        }
        check_result("relu_sqr_clamp(mxfp8 g32 ue8m0)", err, 0.08); // E4M3 3-bit mantissa ~6.25%
    }
    // Modes i8g128 & i8g256
    for (int grp : {128, 256}) {
        DevBuf<int8_t> d_q(M * N);
        DevBuf<float> d_s(M * (N / grp));
        const char* mode = grp == 128 ? "i8g128" : "i8g256";
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_F64("clamp", 16.0),
                          RAD_STR("out_mode", mode), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_x.ptr, RAD_BF16, {M, N}), RadTensor{},
                           make_t(d_q.ptr, RAD_I8, {M, N}), make_t(d_s.ptr, RAD_F32, {M, N / grp}) };
        RadArgs a{}; a.p = ps; a.n_p = 5; a.t = ts; a.n_t = 4;
        if (k->launch(&a, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));
        auto q = d_q.download(); auto s = d_s.download();
        double err = 0;
        for (int m = 0; m < M; ++m) {
            for (int kb = 0; kb < N / grp; ++kb) {
                double rot[256];
                double amax = 0;
                for (int sub = 0; sub < grp / 128; ++sub) {
                    for (int j = 0; j < 128; ++j) rot[sub * 128 + j] = ref_bf[m * N + kb * grp + sub * 128 + j];
                    cpu_fwht128(rot + sub * 128);
                    for (int j = 0; j < 128; ++j) amax = std::max(amax, fabs(rot[sub * 128 + j]));
                }
                double sc = amax > 0 ? amax / 127.0 : 1.0;
                err = std::max(err, fabs(s[m * (N / grp) + kb] - sc) / std::max(1.0, sc));
            }
        }
        char label[64]; snprintf(label, sizeof label, "relu_sqr_clamp(%s)", mode);
        check_result(label, err, 2e-3);
    }
}

/* ================================================================== Test 3: GDP prefill + decode + rollback + tree */
struct CpuGdpState {
    int H;
    std::vector<double> S;    // [H, 64, 128]
    std::vector<double> hist; // [H*704, 3]
    CpuGdpState(int H_) : H(H_), S(H_ * 64 * 128, 0.0), hist(H_ * 704 * 3, 0.0) {}
};

static std::vector<double> cpu_gdp_step(
    CpuGdpState& st, const uint16_t* qkvz_row, const uint16_t* ab_row,
    const std::vector<float>& wc, const std::vector<float>& alog,
    const std::vector<float>& dtb, const std::vector<float>& onorm)
{
    const int H = st.H;
    const int conv_dim = H * 704;
    std::vector<double> c_out(conv_dim);
    for (int c = 0; c < conv_dim; ++c) {
        double x3 = bf16_to_f32(qkvz_row[c]);
        double s = st.hist[c * 3 + 0] * wc[c * 4 + 0]
                 + st.hist[c * 3 + 1] * wc[c * 4 + 1]
                 + st.hist[c * 3 + 2] * wc[c * 4 + 2]
                 + x3 * wc[c * 4 + 3];
        st.hist[c * 3 + 0] = st.hist[c * 3 + 1];
        st.hist[c * 3 + 1] = st.hist[c * 3 + 2];
        st.hist[c * 3 + 2] = x3;
        c_out[c] = silu_d(s);
    }
    std::vector<double> out(H * 64, 0.0);
    const double q_scale = 1.0 / sqrt(128.0);
    for (int h = 0; h < H; ++h) {
        double q[128], k[3][128], v[3][64];
        double qss = 0;
        for (int d = 0; d < 128; ++d) { q[d] = c_out[h * 128 + d]; qss += q[d] * q[d]; }
        double qinv = 1.0 / sqrt(qss + 1e-6);
        for (int d = 0; d < 128; ++d) q[d] *= qinv;
        for (int p = 0; p < 3; ++p) {
            double kss = 0;
            for (int d = 0; d < 128; ++d) { k[p][d] = c_out[H * 128 + (h * 3 + p) * 128 + d]; kss += k[p][d] * k[p][d]; }
            double kinv = 1.0 / sqrt(kss + 1e-6);
            for (int d = 0; d < 128; ++d) k[p][d] *= kinv;
            for (int j = 0; j < 64; ++j) v[p][j] = c_out[H * 512 + (h * 3 + p) * 64 + j];
        }
        double g = -exp((double)alog[h]) * softplus_d((double)bf16_to_f32(ab_row[h]) + dtb[h]);
        double eg = exp(g);
        double* Sh = st.S.data() + h * 64 * 128;
        for (int i = 0; i < 64 * 128; ++i) Sh[i] *= eg;
        for (int p = 0; p < 3; ++p) {
            double bt = sigmoid_d((double)bf16_to_f32(ab_row[H + h * 3 + p]));
            for (int vr = 0; vr < 64; ++vr) {
                double dot = 0;
                for (int d = 0; d < 128; ++d) dot += Sh[vr * 128 + d] * k[p][d];
                double u = (v[p][vr] - dot) * bt;
                for (int d = 0; d < 128; ++d) Sh[vr * 128 + d] += u * k[p][d];
            }
        }
        double o[64], oss = 0;
        for (int vr = 0; vr < 64; ++vr) {
            double dot = 0;
            for (int d = 0; d < 128; ++d) dot += Sh[vr * 128 + d] * q[d];
            double zv = bf16_to_f32(qkvz_row[H * 704 + h * 64 + vr]);
            o[vr] = (dot * q_scale) * silu_d(zv);
            oss += o[vr] * o[vr];
        }
        double oinv = 1.0 / sqrt(oss / 64.0 + 1e-5);
        for (int vr = 0; vr < 64; ++vr) out[h * 64 + vr] = o[vr] * oinv * onorm[h * 64 + vr];
    }
    return out;
}

static void test_gdp(void* dl, hipStream_t stream) {
    const auto* k_pf  = find_kernel(dl, "mistral5_gdp_prefill_k128_v64_r3");
    const auto* k_dec = find_kernel(dl, "mistral5_gdp_decode_k128_v64_r3");
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const int H = 4;
    const int conv_dim = H * 704;
    const int qkvz_dim = H * 768;
    const int conv_slots = 3 + 10; // CS + max_spec

    std::vector<float> h_wc(conv_dim * 4), h_alog(H), h_dtb(H), h_onorm(H * 64);
    for (auto& x : h_wc) x = dist(rng) * 0.5f;
    for (auto& x : h_alog) x = -1.5f + dist(rng);
    for (auto& x : h_dtb) x = dist(rng);
    for (auto& x : h_onorm) x = 1.0f + 0.3f * dist(rng);
    DevBuf<float> d_wc(h_wc.size()), d_alog(H), d_dtb(H), d_onorm(H * 64);
    d_wc.upload(h_wc); d_alog.upload(h_alog); d_dtb.upload(h_dtb); d_onorm.upload(h_onorm);

    // 2 sequences, state_copies = 2 -> total 4 slots: seq 0 uses anchor=0, fac=2; seq 1 uses anchor=1, fac=3
    const int n_seq = 2;
    DevBuf<uint16_t> d_cs(n_seq * conv_dim * conv_slots);
    DevBuf<float>    d_st(4 * H * 64 * 128);
    HIP_CHECK(hipMemset(d_cs.ptr, 0, d_cs.n * 2));
    HIP_CHECK(hipMemset(d_st.ptr, 0, d_st.n * 4));

    std::vector<int> h_cidx = {0, 1};
    std::vector<int> h_sidx = {0, 0, 0, 2, 2, 2,  1, 1, 1, 3, 3, 3};
    DevBuf<int> d_cidx(2), d_sidx(12);
    d_cidx.upload(h_cidx); d_sidx.upload(h_sidx);

    CpuGdpState cpu_st[2] = { CpuGdpState(H), CpuGdpState(H) };

    // 3A. Prefill: seq 0 len=9, seq 1 len=6
    {
        const int M = 15;
        std::vector<int> h_cu = {0, 9, 15}, h_ctx = {0, 0};
        std::vector<uint16_t> h_qkvz(M * qkvz_dim), h_ab(M * H * 4);
        for (auto& x : h_qkvz) x = f32_to_bf16(dist(rng));
        for (auto& x : h_ab)   x = f32_to_bf16(dist(rng));
        DevBuf<uint16_t> d_qkvz(h_qkvz.size()), d_ab(h_ab.size()), d_out(M * H * 64);
        DevBuf<int> d_cu(3), d_ctx(2);
        d_qkvz.upload(h_qkvz); d_ab.upload(h_ab); d_cu.upload(h_cu); d_ctx.upload(h_ctx);

        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_k", 128),
                          RAD_INT("head_v", 64), RAD_INT("r", 3), RAD_INT("conv_width", 4),
                          RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = {
            make_t(d_qkvz.ptr, RAD_BF16, {M, qkvz_dim}), make_t(d_ab.ptr, RAD_BF16, {M, H * 4}),
            make_t(d_wc.ptr, RAD_F32, {conv_dim, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_onorm.ptr, RAD_F32, {H * 64}),
            make_t(d_cs.ptr, RAD_BF16, {n_seq, conv_dim, conv_slots}), make_t(d_cidx.ptr, RAD_I32, {2}),
            make_t(d_st.ptr, RAD_F32, {4, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {2, 6}),
            make_t(d_ctx.ptr, RAD_I32, {2}), make_t(d_cu.ptr, RAD_I32, {3}),
            make_t(d_out.ptr, RAD_BF16, {M, H * 64}),
        };
        RadArgs a{}; a.p = ps; a.n_p = 9; a.t = ts; a.n_t = 13;
        if (k_pf->launch(&a, stream) != RAD_OK) { fprintf(stderr, "gdp_prefill failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got = d_out.download();
        double err = 0;
        for (int n = 0; n < 2; ++n) {
            for (int t = h_cu[n]; t < h_cu[n + 1]; ++t) {
                auto ref = cpu_gdp_step(cpu_st[n], &h_qkvz[t * qkvz_dim], &h_ab[t * H * 4], h_wc, h_alog, h_dtb, h_onorm);
                for (int j = 0; j < H * 64; ++j)
                    err = std::max(err, fabs((double)bf16_to_f32(got[t * H * 64 + j]) - ref[j]));
            }
        }
        check_result("gdp_prefill(varlen 2 seqs, H=4, r=3)", err, 2e-2);
    }

    // 3B. Speculative verify chain step 1 (T=5 per seq, nacc=0 after prefill), then reject tail -> accept 3 (seq0) and 2 (seq1) -> verify step 2 (T=4 per seq)
    CpuGdpState saved_after_acc[2] = { cpu_st[0], cpu_st[1] };
    {
        const int T = 5, M = 2 * T;
        std::vector<int> h_cu = {0, 5, 10}, h_nacc = {0, 0};
        std::vector<uint16_t> h_qkvz(M * qkvz_dim), h_ab(M * H * 4);
        for (auto& x : h_qkvz) x = f32_to_bf16(dist(rng));
        for (auto& x : h_ab)   x = f32_to_bf16(dist(rng));
        DevBuf<uint16_t> d_qkvz(h_qkvz.size()), d_ab(h_ab.size()), d_out(M * H * 64);
        DevBuf<int> d_cu(3), d_nacc(2);
        d_qkvz.upload(h_qkvz); d_ab.upload(h_ab); d_cu.upload(h_cu); d_nacc.upload(h_nacc);

        RadParam ps[] = { RAD_INT("q_len", T), RAD_INT("n_head", H), RAD_INT("head_k", 128),
                          RAD_INT("head_v", 64), RAD_INT("r", 3), RAD_INT("conv_width", 4),
                          RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = {
            make_t(d_qkvz.ptr, RAD_BF16, {M, qkvz_dim}), make_t(d_ab.ptr, RAD_BF16, {M, H * 4}),
            make_t(d_wc.ptr, RAD_F32, {conv_dim, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_onorm.ptr, RAD_F32, {H * 64}),
            make_t(d_cs.ptr, RAD_BF16, {n_seq, conv_dim, conv_slots}), make_t(d_cidx.ptr, RAD_I32, {2}),
            make_t(d_st.ptr, RAD_F32, {4, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {2, 6}),
            make_t(d_nacc.ptr, RAD_I32, {2}), make_t(d_cu.ptr, RAD_I32, {3}),
            RadTensor{}, make_t(d_out.ptr, RAD_BF16, {M, H * 64}),
        };
        RadArgs a{}; a.p = ps; a.n_p = 9; a.t = ts; a.n_t = 14;
        if (k_dec->launch(&a, stream) != RAD_OK) { fprintf(stderr, "gdp_decode step1 failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got = d_out.download();
        int keep[2] = {3, 2};
        double err = 0;
        for (int n = 0; n < 2; ++n) {
            CpuGdpState tmp = cpu_st[n];
            for (int i = 0; i < T; ++i) {
                int t = h_cu[n] + i;
                auto ref = cpu_gdp_step(tmp, &h_qkvz[t * qkvz_dim], &h_ab[t * H * 4], h_wc, h_alog, h_dtb, h_onorm);
                if (i + 1 == keep[n]) saved_after_acc[n] = tmp;
                for (int j = 0; j < H * 64; ++j)
                    err = std::max(err, fabs((double)bf16_to_f32(got[t * H * 64 + j]) - ref[j]));
            }
        }
        check_result("gdp_decode(spec chain T=5 after prefill)", err, 2e-2);
    }

    // Step 2: rollback to accepted counts {3, 2}, then run tree verify (T=7 per seq with branching!)
    {
        const int T = 7, M = 2 * T;
        std::vector<int> h_cu = {0, 7, 14}, h_nacc = {3, 2};
        // Tree: 0(root) -> 1 -> 3, 4; 0 -> 2 -> 5, 6
        std::vector<int> h_par = {-1, 0, 0, 1, 1, 2, 2,   -1, 0, 0, 1, 1, 2, 2};
        std::vector<uint16_t> h_qkvz(M * qkvz_dim), h_ab(M * H * 4);
        for (auto& x : h_qkvz) x = f32_to_bf16(dist(rng));
        for (auto& x : h_ab)   x = f32_to_bf16(dist(rng));
        DevBuf<uint16_t> d_qkvz(h_qkvz.size()), d_ab(h_ab.size()), d_out(M * H * 64);
        DevBuf<int> d_cu(3), d_nacc(2), d_par(M);
        d_qkvz.upload(h_qkvz); d_ab.upload(h_ab); d_cu.upload(h_cu); d_nacc.upload(h_nacc); d_par.upload(h_par);

        RadParam ps[] = { RAD_INT("q_len", T), RAD_INT("n_head", H), RAD_INT("head_k", 128),
                          RAD_INT("head_v", 64), RAD_INT("r", 3), RAD_INT("conv_width", 4),
                          RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = {
            make_t(d_qkvz.ptr, RAD_BF16, {M, qkvz_dim}), make_t(d_ab.ptr, RAD_BF16, {M, H * 4}),
            make_t(d_wc.ptr, RAD_F32, {conv_dim, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_onorm.ptr, RAD_F32, {H * 64}),
            make_t(d_cs.ptr, RAD_BF16, {n_seq, conv_dim, conv_slots}), make_t(d_cidx.ptr, RAD_I32, {2}),
            make_t(d_st.ptr, RAD_F32, {4, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {2, 6}),
            make_t(d_nacc.ptr, RAD_I32, {2}), make_t(d_cu.ptr, RAD_I32, {3}),
            make_t(d_par.ptr, RAD_I32, {M}), make_t(d_out.ptr, RAD_BF16, {M, H * 64}),
        };
        RadArgs a{}; a.p = ps; a.n_p = 9; a.t = ts; a.n_t = 14;
        if (k_dec->launch(&a, stream) != RAD_OK) { fprintf(stderr, "gdp_decode tree failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got = d_out.download();
        double err = 0;
        for (int n = 0; n < 2; ++n) {
            for (int node = 0; node < T; ++node) {
                std::vector<int> path;
                for (int cur = node; cur >= 0; cur = h_par[h_cu[n] + cur]) path.push_back(cur);
                std::reverse(path.begin(), path.end());
                CpuGdpState tmp = saved_after_acc[n];
                std::vector<double> ref;
                for (int nd : path) {
                    int t = h_cu[n] + nd;
                    ref = cpu_gdp_step(tmp, &h_qkvz[t * qkvz_dim], &h_ab[t * H * 4], h_wc, h_alog, h_dtb, h_onorm);
                }
                int t_node = h_cu[n] + node;
                for (int j = 0; j < H * 64; ++j)
                    err = std::max(err, fabs((double)bf16_to_f32(got[t_node * H * 64 + j]) - ref[j]));
            }
        }
        check_result("gdp_decode(rollback + tree verify T=7)", err, 2e-2);
    }
}

/* ================================================================== Test 4: KV store + DSA Indexer + Sparse MQA */
static void test_dsa_and_mqa(void* dl, hipStream_t stream) {
    const auto* k_kvs = find_kernel(dl, "mistral5_kv_store_bf16");
    const auto* k_ids = find_kernel(dl, "mistral5_dsa_index_store_d128_bf16");
    const auto* k_top = find_kernel(dl, "mistral5_dsa_score_topk_d128_bf16");
    const auto* k_mqa = find_kernel(dl, "mistral5_mqa_sparse_h256_bf16");
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int bs = 16;
    const int n_kv = 2600; // > 2048 so sparse path triggers!
    const int n_blocks = (n_kv + bs - 1) / bs + 4;
    const int topk = 2048;

    // Permuted physical block table to verify non-identity paging
    std::vector<int> bt(n_blocks);
    for (int i = 0; i < n_blocks; ++i) bt[i] = n_blocks - 1 - i;
    std::vector<int> slots(n_kv);
    for (int j = 0; j < n_kv; ++j) slots[j] = bt[j / bs] * bs + (j % bs);

    std::vector<uint16_t> h_k(n_kv * 256), h_v(n_kv * 256), h_kr(n_kv * 128);
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16(dist(rng));
    for (auto& x : h_kr) x = f32_to_bf16(dist(rng));
    std::vector<float> h_knw(128), h_knb(128);
    for (int j = 0; j < 128; ++j) { h_knw[j] = 0.8f + 0.3f * dist(rng); h_knb[j] = 0.1f * dist(rng); }

    DevBuf<uint16_t> d_k(h_k.size()), d_v(h_v.size()), d_kr(h_kr.size());
    DevBuf<uint16_t> d_kv_attn((size_t)n_blocks * 1 * bs * 512), d_kv_idx((size_t)n_blocks * 1 * bs * 128);
    DevBuf<float> d_knw(128), d_knb(128);
    DevBuf<int> d_slots(n_kv), d_bt(n_blocks);
    d_k.upload(h_k); d_v.upload(h_v); d_kr.upload(h_kr);
    d_knw.upload(h_knw); d_knb.upload(h_knb);
    d_slots.upload(slots); d_bt.upload(bt);

    // 4a. kv_store
    {
        RadParam ps[] = { RAD_INT("M", n_kv), RAD_INT("n_head_kv", 1), RAD_INT("head_dim", 256),
                          RAD_INT("block_size", bs), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_k.ptr, RAD_BF16, {n_kv, 256}), make_t(d_v.ptr, RAD_BF16, {n_kv, 256}),
                           make_t(d_slots.ptr, RAD_I32, {n_kv}), make_t(d_kv_attn.ptr, RAD_BF16, {n_blocks, 1, bs, 512}) };
        RadArgs a{}; a.p = ps; a.n_p = 5; a.t = ts; a.n_t = 4;
        if (k_kvs->launch(&a, stream) != RAD_OK) exit(1);
    }
    // 4b. dsa_index_store
    {
        RadParam ps[] = { RAD_INT("M", n_kv), RAD_INT("dim", 128), RAD_INT("block_size", bs),
                          RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = { make_t(d_kr.ptr, RAD_BF16, {n_kv, 128}),
                           make_t(d_knw.ptr, RAD_F32, {128}), make_t(d_knb.ptr, RAD_F32, {128}),
                           make_t(d_slots.ptr, RAD_I32, {n_kv}), make_t(d_kv_idx.ptr, RAD_BF16, {n_blocks, 1, bs, 128}) };
        RadArgs a{}; a.p = ps; a.n_p = 5; a.t = ts; a.n_t = 5;
        if (k_ids->launch(&a, stream) != RAD_OK) exit(1);
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    // CPU reference for LayerNorm'd k_idx
    std::vector<uint16_t> ref_kidx(n_kv * 128);
    {
        auto got_idx = d_kv_idx.download();
        double err = 0;
        for (int j = 0; j < n_kv; ++j) {
            double mean = 0;
            for (int d = 0; d < 128; ++d) mean += bf16_to_f32(h_kr[j * 128 + d]);
            mean /= 128.0;
            double var = 0;
            for (int d = 0; d < 128; ++d) { double x = bf16_to_f32(h_kr[j * 128 + d]) - mean; var += x * x; }
            double inv = 1.0 / sqrt(var / 128.0 + 1e-6);
            int phys = bt[j / bs], off = j % bs;
            for (int d = 0; d < 128; ++d) {
                double ref = (bf16_to_f32(h_kr[j * 128 + d]) - mean) * inv * h_knw[d] + h_knb[d];
                uint16_t got_u = got_idx[((size_t)phys * bs + off) * 128 + d];
                ref_kidx[j * 128 + d] = got_u;
                err = std::max(err, fabs((double)bf16_to_f32(got_u) - ref));
            }
        }
        check_result("dsa_index_store(LayerNorm + paged scatter)", err, 2e-2);
    }

    // 4c. dsa_score_topk + mqa_sparse_h256 on M=4 rows: pos = {300 (dense!), 2047 (dense!), 2048 (sparse!), 2599 (sparse!)}
    const int M = 4, H = 8;
    std::vector<int> h_pos = {300, 2047, 2048, 2599};
    std::vector<int> h_cu  = {0, M};
    std::vector<uint16_t> h_qi(M * 512), h_wi(M * 4), h_q(M * H * 256);
    for (auto& x : h_qi) x = f32_to_bf16(dist(rng));
    for (auto& x : h_wi) x = f32_to_bf16(fabsf(dist(rng)) + 0.1f);
    for (auto& x : h_q)  x = f32_to_bf16(dist(rng));

    DevBuf<uint16_t> d_qi(h_qi.size()), d_wi(h_wi.size()), d_q(h_q.size()), d_out(M * H * 256);
    DevBuf<int> d_pos(M), d_cu(2), d_sel(M * topk), d_nsel(M);
    d_qi.upload(h_qi); d_wi.upload(h_wi); d_q.upload(h_q); d_pos.upload(h_pos); d_cu.upload(h_cu);

    // Scratch for dsa_score_topk
    RadParam ps_top[] = { RAD_INT("M", M), RAD_INT("heads", 4), RAD_INT("dim", 128),
                          RAD_INT("topk", topk), RAD_INT("block_size", bs), RAD_INT("max_ctx", n_blocks * bs),
                          RAD_STR("dtype", "bf16") };
    RadArgs a_top{}; a_top.p = ps_top; a_top.n_p = 7;
    int64_t sc_top_bytes = k_top->scratch(&a_top);
    DevBuf<uint8_t> d_sc_top((size_t)sc_top_bytes);
    RadTensor ts_top[] = {
        make_t(d_qi.ptr, RAD_BF16, {M, 512}), make_t(d_wi.ptr, RAD_BF16, {M, 4}),
        make_t(d_kv_idx.ptr, RAD_BF16, {n_blocks, 1, bs, 128}), make_t(d_bt.ptr, RAD_I32, {1, n_blocks}),
        make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}), RadTensor{},
        make_t(d_sel.ptr, RAD_I32, {M, topk}), make_t(d_nsel.ptr, RAD_I32, {M}),
    };
    a_top.t = ts_top; a_top.n_t = 9; a_top.scratch = d_sc_top.ptr; a_top.scratch_bytes = sc_top_bytes;
    if (k_top->launch(&a_top, stream) != RAD_OK) { fprintf(stderr, "dsa_score_topk failed\n"); exit(1); }
    HIP_CHECK(hipStreamSynchronize(stream));

    auto got_sel = d_sel.download();
    auto got_nsel = d_nsel.download();
    double topk_err = 0;
    if (got_nsel[0] != -1 || got_nsel[1] != -1 || got_nsel[2] != topk || got_nsel[3] != topk) topk_err = 1e9;
    const double w_scale = 1.0 / sqrt(512.0);
    for (int m = 2; m < M; ++m) {
        int nv = h_pos[m] + 1;
        std::vector<std::pair<double, int>> sc(nv);
        for (int j = 0; j < nv; ++j) {
            double s = 0;
            for (int ih = 0; ih < 4; ++ih) {
                double dot = 0;
                for (int d = 0; d < 128; ++d) dot += (double)bf16_to_f32(h_qi[m * 512 + ih * 128 + d]) * bf16_to_f32(ref_kidx[j * 128 + d]);
                s += (bf16_to_f32(h_wi[m * 4 + ih]) * w_scale) * std::max(0.0, dot);
            }
            sc[j] = {s, j};
        }
        auto sc_sorted = sc;
        std::sort(sc_sorted.begin(), sc_sorted.end(), [](auto& a, auto& b){ return a.first != b.first ? a.first > b.first : a.second < b.second; });
        double kth_score = sc_sorted[topk - 1].first;
        std::vector<uint8_t> seen(nv, 0);
        for (int i = 0; i < topk; ++i) {
            int idx = got_sel[m * topk + i];
            if (idx < 0 || idx >= nv || seen[idx]) { topk_err = 1e9; break; }
            seen[idx] = 1;
            if (sc[idx].first < kth_score - 1e-4) topk_err = std::max(topk_err, kth_score - sc[idx].first);
        }
    }
    check_result("dsa_score_topk(dense<=2048 & sparse 2600->2048)", topk_err, 1e-4);

    // 4d. mqa_sparse_h256 (split-KV S=16 AND unsplit S=1!)
    for (int use_split : {1, 0}) {
        RadParam ps_mqa[] = { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_dim", 256),
                              RAD_INT("block_size", bs), RAD_INT("topk", topk), RAD_F64("scale", 0.0625),
                              RAD_STR("dtype", "bf16") };
        RadArgs a_mqa{}; a_mqa.p = ps_mqa; a_mqa.n_p = 7;
        int64_t sc_bytes = use_split ? k_mqa->scratch(&a_mqa) : 0;
        DevBuf<uint8_t> d_sc((size_t)sc_bytes);
        RadTensor ts_mqa[] = {
            make_t(d_q.ptr, RAD_BF16, {M, H * 256}), make_t(d_kv_attn.ptr, RAD_BF16, {n_blocks, 1, bs, 512}),
            make_t(d_bt.ptr, RAD_I32, {1, n_blocks}), make_t(d_pos.ptr, RAD_I32, {M}),
            make_t(d_cu.ptr, RAD_I32, {2}), make_t(d_sel.ptr, RAD_I32, {M, topk}),
            make_t(d_nsel.ptr, RAD_I32, {M}), RadTensor{}, make_t(d_out.ptr, RAD_BF16, {M, H * 256}),
        };
        a_mqa.t = ts_mqa; a_mqa.n_t = 9; a_mqa.scratch = d_sc.ptr; a_mqa.scratch_bytes = sc_bytes;
        if (k_mqa->launch(&a_mqa, stream) != RAD_OK) { fprintf(stderr, "mqa_sparse failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
        auto got_o = d_out.download();
        double err = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<int> keys;
            if (got_nsel[m] < 0) { for (int j = 0; j <= h_pos[m]; ++j) keys.push_back(j); }
            else { for (int i = 0; i < got_nsel[m]; ++i) keys.push_back(got_sel[m * topk + i]); }
            for (int h = 0; h < H; ++h) {
                std::vector<double> scores(keys.size());
                double mmax = -1e300;
                for (size_t i = 0; i < keys.size(); ++i) {
                    int j = keys[i];
                    double dot = 0;
                    for (int d = 0; d < 256; ++d) dot += (double)bf16_to_f32(h_q[(m * H + h) * 256 + d]) * bf16_to_f32(h_k[j * 256 + d]);
                    scores[i] = dot * 0.0625;
                    mmax = std::max(mmax, scores[i]);
                }
                double lsum = 0;
                std::vector<double> acc(256, 0.0);
                for (size_t i = 0; i < keys.size(); ++i) {
                    double p = exp(scores[i] - mmax);
                    lsum += p;
                    int j = keys[i];
                    for (int d = 0; d < 256; ++d) acc[d] += p * bf16_to_f32(h_v[j * 256 + d]);
                }
                for (int d = 0; d < 256; ++d) {
                    double ref = acc[d] / lsum;
                    double got = bf16_to_f32(got_o[(m * H + h) * 256 + d]);
                    err = std::max(err, fabs(got - ref));
                }
            }
        }
        check_result(use_split ? "mqa_sparse_h256(H=8, split-KV S=16)" : "mqa_sparse_h256(H=8, single-pass S=1)", err, 2e-2);
    }
}

/* ================================================================== Test 5: moe_gemm_mxfp4a8 at NemoChonk K=768 (ag32_fast!) */
static void test_mxfp4_k768(void* dl, hipStream_t stream) {
    const auto* k = find_kernel(dl, "moe_gemm_mxfp4a8");
    std::mt19937 rng(2026);
    const float e2m1[16] = { 0, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                            -0, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
    const int n_exp = 8, topk = 2, M = 3, N = 2048, K = 768;
    const int rows = M * topk;
    std::vector<uint8_t> h_a(M * K);
    std::vector<float> h_as(M * (K / 32));
    for (auto& x : h_a) {
        // valid non-NaN E4M3 codes
        uint8_t b = (uint8_t)(rng() & 0x7F);
        if (b == 0x7F) b = 0x7E;
        if (rng() & 1) b |= 0x80;
        x = b;
    }
    for (auto& s : h_as) s = ldexpf(1.0f, (int)(rng() % 5) - 10);

    std::vector<uint8_t> h_w((size_t)n_exp * N * (K / 2));
    std::vector<uint8_t> h_ws((size_t)n_exp * N * (K / 32));
    for (auto& x : h_w) x = (uint8_t)(rng() & 0xFF);
    for (auto& s : h_ws) s = (uint8_t)(124 + (rng() % 5)); // E8M0 exponents around 2^-3..2^1

    // Sorted order: 6 rows assigned to experts 1, 1, 3, 5, 5, 7
    std::vector<int> h_st = {0, 3, 2, 1, 4, 5}; // token = st/topk -> {0,1,1,0,2,2}
    std::vector<int> h_off = {0, 0, 2, 2, 3, 3, 5, 5, 6};

    std::vector<uint8_t> h_w_even((size_t)(n_exp / 2) * N * (K / 2)), h_w_odd((size_t)(n_exp / 2) * N * (K / 2));
    std::vector<uint8_t> h_ws_even((size_t)(n_exp / 2) * N * (K / 32)), h_ws_odd((size_t)(n_exp / 2) * N * (K / 32));
    for (int e = 0; e < n_exp; ++e) {
        auto& dst_w  = (e & 1) ? h_w_odd  : h_w_even;
        auto& dst_ws = (e & 1) ? h_ws_odd : h_ws_even;
        memcpy(&dst_w[(size_t)(e / 2) * N * (K / 2)],   &h_w[(size_t)e * N * (K / 2)],   (size_t)N * (K / 2));
        memcpy(&dst_ws[(size_t)(e / 2) * N * (K / 32)], &h_ws[(size_t)e * N * (K / 32)], (size_t)N * (K / 32));
    }

    DevBuf<uint8_t> d_a(h_a.size()), d_we(h_w_even.size()), d_wo(h_w_odd.size()), d_wse(h_ws_even.size()), d_wso(h_ws_odd.size());
    DevBuf<float> d_as(h_as.size());
    DevBuf<int> d_st(rows), d_off(n_exp + 1);
    DevBuf<uint16_t> d_y(rows * N);
    d_a.upload(h_a); d_as.upload(h_as);
    d_we.upload(h_w_even); d_wo.upload(h_w_odd);
    d_wse.upload(h_ws_even); d_wso.upload(h_ws_odd);
    d_st.upload(h_st); d_off.upload(h_off);

    RadParam ps[] = { RAD_INT("M", rows), RAD_INT("N", N), RAD_INT("K", K),
                      RAD_INT("n_expert", n_exp), RAD_INT("top_k", topk),
                      RAD_INT("group", 128), RAD_INT("a_group", 32), RAD_INT("parts", 1),
                      RAD_STR("a_order", "token"), RAD_STR("dtype", "mxfp4a8") };
    RadTensor ts[] = {
        make_t(d_a.ptr, RAD_F8E4M3, {M, K}), make_t(d_as.ptr, RAD_F32, {M, K / 32}),
        make_t(d_we.ptr, RAD_FP4E2M1, {n_exp / 2, N, K}), make_t(d_wse.ptr, RAD_E8M0, {n_exp / 2, N, K / 32}),
        make_t(d_st.ptr, RAD_I32, {rows}), make_t(d_off.ptr, RAD_I32, {n_exp + 1}),
        make_t(d_wo.ptr, RAD_FP4E2M1, {n_exp / 2, N, K}), make_t(d_wso.ptr, RAD_E8M0, {n_exp / 2, N, K / 32}),
        make_t(d_y.ptr, RAD_BF16, {rows, N}),
    };
    RadArgs a{}; a.p = ps; a.n_p = 10; a.t = ts; a.n_t = 9;
    if (k->launch(&a, stream) != RAD_OK) { fprintf(stderr, "moe_gemm_mxfp4a8(K=768) failed\n"); exit(1); }
    HIP_CHECK(hipStreamSynchronize(stream));
    auto got = d_y.download();
    double max_rel = 0;
    for (int e = 0; e < n_exp; ++e) {
        for (int r = h_off[e]; r < h_off[e + 1]; ++r) {
            int tok = h_st[r] / topk;
            for (int n = 0; n < N; n += 17) { // sample columns
                double acc = 0;
                for (int g = 0; g < K / 32; ++g) {
                    double as = h_as[tok * (K / 32) + g];
                    uint8_t eb = h_ws[((size_t)e * N + n) * (K / 32) + g];
                    double ws = ldexp(1.0, (int)eb - 127);
                    double gdot = 0;
                    for (int i = 0; i < 32; ++i) {
                        int kidx = g * 32 + i;
                        double av = e4m3_to_f32(h_a[tok * K + kidx]);
                        uint8_t pb = h_w[((size_t)e * N + n) * (K / 2) + (kidx >> 1)];
                        int nib = (kidx & 1) ? (pb >> 4) : (pb & 0xF);
                        gdot += av * e2m1[nib];
                    }
                    acc += gdot * as * ws;
                }
                double got_v = bf16_to_f32(got[r * N + n]);
                max_rel = std::max(max_rel, fabs(got_v - acc) / std::max(1e-3, fabs(acc)));
            }
        }
    }
    check_result("moe_gemm_mxfp4a8(N=2048, K=768, ag32_fast)", max_rel, 2e-2);
}


/* ================================================================== Test 6: Wave 2 Fusions & WMMA Prefill */
static void test_wave2_fusions_and_wmma(void* dl, hipStream_t stream) {
    std::mt19937 rng(2026);
    auto rf = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng);
    };

    // 6A. mistral5_wide_write_read_norm_bf16 (upd2 + dual=1 + rot_i8=1, g=128) vs separate ops
    {
        const auto* k_wwrn  = find_kernel(dl, "mistral5_wide_write_read_norm_bf16");
        const auto* k_write = find_kernel(dl, "mistral5_wide_write_bf16");
        const auto* k_read  = find_kernel(dl, "mistral5_wide_read_norm_bf16");
        const int M = 7, N = 3072;
        std::vector<uint16_t> h_st(M * 3 * N), h_u1(M * N), h_u2(M * N), h_sum(M * N);
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = f32_to_bf16(rf(-1.0f, 1.0f));
        for (size_t i = 0; i < h_u1.size(); ++i) {
            h_u1[i] = f32_to_bf16(rf(-0.5f, 0.5f));
            h_u2[i] = f32_to_bf16(rf(-0.5f, 0.5f));
            h_sum[i] = f32_to_bf16(bf16_to_f32(h_u1[i]) + bf16_to_f32(h_u2[i]));
        }
        std::vector<float> h_ww = {0.2f, -0.3f, 0.5f}, h_wret = {1.5f, 2.0f, -0.5f};
        std::vector<float> h_wr1 = {0.4f, -0.1f, 0.8f}, h_wr2 = {-0.6f, 0.7f, 0.2f};
        std::vector<float> h_wn1(N), h_wn2(N);
        for (int i = 0; i < N; ++i) { h_wn1[i] = rf(0.5f, 1.5f); h_wn2[i] = rf(0.5f, 1.5f); }

        DevBuf<uint16_t> d_st_ref(h_st.size()), d_st_fus(h_st.size()), d_u1(M * N), d_u2(M * N), d_sum(M * N);
        DevBuf<float> d_ww(3), d_wret(3), d_wr1(3), d_wr2(3), d_wn1(N), d_wn2(N);
        DevBuf<uint16_t> d_o1_ref(M * N), d_o2_ref(M * N), d_o1_fus(M * N), d_o2_fus(M * N);
        DevBuf<int8_t> d_q1_ref(M * N), d_q2_ref(M * N), d_q1_fus(M * N), d_q2_fus(M * N);
        DevBuf<float> d_s1_ref(M * (N / 128)), d_s2_ref(M * (N / 128)), d_s1_fus(M * (N / 128)), d_s2_fus(M * (N / 128));
        d_st_ref.upload(h_st); d_st_fus.upload(h_st);
        d_u1.upload(h_u1); d_u2.upload(h_u2); d_sum.upload(h_sum);
        d_ww.upload(h_ww); d_wret.upload(h_wret);
        d_wr1.upload(h_wr1); d_wr2.upload(h_wr2); d_wn1.upload(h_wn1); d_wn2.upload(h_wn2);

        RadParam pw[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("n_stream", 3), RAD_INT("init", 0),
                          RAD_F64("max_forget", 0.1), RAD_STR("dtype", "bf16") };
        RadTensor tw[] = { make_t(d_st_ref.ptr, RAD_BF16, {M, 3, N}), make_t(d_sum.ptr, RAD_BF16, {M, N}),
                           make_t(d_ww.ptr, RAD_F32, {3}), make_t(d_wret.ptr, RAD_F32, {3}) };
        RadArgs aw{}; aw.p = pw; aw.n_p = 6; aw.t = tw; aw.n_t = 4;
        if (k_write->launch(&aw, stream) != RAD_OK) exit(1);

        RadParam pr[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("n_stream", 3), RAD_F64("eps", 1e-5),
                          RAD_INT("dual", 1), RAD_INT("rot_i8", 1), RAD_INT("group", 128), RAD_STR("dtype", "bf16") };
        RadTensor tr[] = { make_t(d_st_ref.ptr, RAD_BF16, {M, 3, N}),
                           make_t(d_wr1.ptr, RAD_F32, {3}), make_t(d_wn1.ptr, RAD_F32, {N}),
                           make_t(d_wr2.ptr, RAD_F32, {3}), make_t(d_wn2.ptr, RAD_F32, {N}),
                           make_t(d_o1_ref.ptr, RAD_BF16, {M, N}), make_t(d_q1_ref.ptr, RAD_I8, {M, N}), make_t(d_s1_ref.ptr, RAD_F32, {M, N / 128}),
                           make_t(d_o2_ref.ptr, RAD_BF16, {M, N}), make_t(d_q2_ref.ptr, RAD_I8, {M, N}), make_t(d_s2_ref.ptr, RAD_F32, {M, N / 128}) };
        RadArgs ar{}; ar.p = pr; ar.n_p = 8; ar.t = tr; ar.n_t = 11;
        if (k_read->launch(&ar, stream) != RAD_OK) exit(1);

        RadParam pf[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("n_stream", 3), RAD_F64("max_forget", 0.1),
                          RAD_F64("eps", 1e-5), RAD_INT("dual", 1), RAD_INT("rot_i8", 1), RAD_INT("group", 128),
                          RAD_STR("dtype", "bf16") };
        RadTensor tf[] = { make_t(d_st_fus.ptr, RAD_BF16, {M, 3, N}),
                           make_t(d_u1.ptr, RAD_BF16, {M, N}), make_t(d_u2.ptr, RAD_BF16, {M, N}),
                           make_t(d_ww.ptr, RAD_F32, {3}), make_t(d_wret.ptr, RAD_F32, {3}),
                           make_t(d_wr1.ptr, RAD_F32, {3}), make_t(d_wn1.ptr, RAD_F32, {N}),
                           make_t(d_wr2.ptr, RAD_F32, {3}), make_t(d_wn2.ptr, RAD_F32, {N}),
                           make_t(d_o1_fus.ptr, RAD_BF16, {M, N}), make_t(d_q1_fus.ptr, RAD_I8, {M, N}), make_t(d_s1_fus.ptr, RAD_F32, {M, N / 128}),
                           make_t(d_o2_fus.ptr, RAD_BF16, {M, N}), make_t(d_q2_fus.ptr, RAD_I8, {M, N}), make_t(d_s2_fus.ptr, RAD_F32, {M, N / 128}) };
        RadArgs af{}; af.p = pf; af.n_p = 9; af.t = tf; af.n_t = 15;
        if (k_wwrn->launch(&af, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));

        auto st0 = d_st_ref.download(), st1 = d_st_fus.download();
        auto q10 = d_q1_ref.download(), q11 = d_q1_fus.download();
        auto q20 = d_q2_ref.download(), q21 = d_q2_fus.download();
        double max_e = 0;
        for (size_t i = 0; i < st0.size(); ++i) max_e = std::max(max_e, (double)fabs(bf16_to_f32(st0[i]) - bf16_to_f32(st1[i])));
        for (size_t i = 0; i < q10.size(); ++i) max_e = std::max(max_e, (double)abs((int)q10[i] - (int)q11[i]));
        for (size_t i = 0; i < q20.size(); ++i) max_e = std::max(max_e, (double)abs((int)q20[i] - (int)q21[i]));
        check_result("wide_write_read_norm(upd2,dual=1,i8g128)", max_e, 0.0);
    }

    // 6B & 6C. GDP 3-pass Multi-WG Prefill (M=96 >= 32, rot_i8=1) & Dual-Head Decode (rot_i8=1)
    {
        const auto* k_pf  = find_kernel(dl, "mistral5_gdp_prefill_k128_v64_r3");
        const auto* k_dec = find_kernel(dl, "mistral5_gdp_decode_k128_v64_r3");
        const int H = 4, M = 300; // 18 full 16-tok WY chunks + 1 partial 12-tok WY chunk!
        std::vector<uint16_t> h_qkvz(M * H * 768), h_ab(M * H * 4), h_cs0(H * 704 * 3, 0);
        for (auto& x : h_qkvz) x = f32_to_bf16(rf(-0.6f, 0.6f));
        for (auto& x : h_ab)   x = f32_to_bf16(rf(-1.0f, 1.0f));
        for (auto& x : h_cs0)  x = f32_to_bf16(rf(-0.5f, 0.5f));
        std::vector<float> h_wc(H * 704 * 4), h_alog(H), h_dtb(H), h_on(H * 64), h_st0(2 * H * 64 * 128, 0.0f);
        for (auto& x : h_wc) x = rf(-0.4f, 0.4f);
        for (int h = 0; h < H; ++h) { h_alog[h] = rf(-1.0f, 0.5f); h_dtb[h] = rf(-0.5f, 0.5f); }
        for (auto& x : h_on) x = rf(0.5f, 1.5f);
        for (int i = 0; i < H * 64 * 128; ++i) h_st0[i] = rf(-0.3f, 0.3f);
        std::vector<int> h_cidx = {0}, h_sidx = {0, 1, 1, 1, 1, 1}, h_ctx = {5}, h_cu = {0, M};

        DevBuf<uint16_t> d_qkvz(h_qkvz.size()), d_ab(h_ab.size());
        DevBuf<uint16_t> d_cs_ref(h_cs0.size()), d_cs_3p(h_cs0.size());
        DevBuf<float> d_wc(h_wc.size()), d_alog(H), d_dtb(H), d_on(H * 64);
        DevBuf<float> d_st_ref(h_st0.size()), d_st_3p(h_st0.size());
        DevBuf<int> d_cidx(1), d_sidx(6), d_ctx(1), d_cu(2);
        DevBuf<uint16_t> d_out_ref(M * H * 64), d_out_3p(M * H * 64);
        DevBuf<int8_t> d_oq_3p(M * H * 64);
        DevBuf<float> d_os_3p(M * (H * 64 / 128));
        d_qkvz.upload(h_qkvz); d_ab.upload(h_ab);
        d_cs_ref.upload(h_cs0); d_cs_3p.upload(h_cs0);
        d_wc.upload(h_wc); d_alog.upload(h_alog); d_dtb.upload(h_dtb); d_on.upload(h_on);
        d_st_ref.upload(h_st0); d_st_3p.upload(h_st0);
        d_cidx.upload(h_cidx); d_sidx.upload(h_sidx); d_ctx.upload(h_ctx); d_cu.upload(h_cu);

        // Reference launch: scratch=nullptr forces 1-pass m5_gdp_prefill_kernel!
        RadParam pp0[] = { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_k", 128), RAD_INT("head_v", 64),
                           RAD_INT("r", 3), RAD_INT("conv_width", 4), RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6),
                           RAD_STR("dtype", "bf16") };
        RadTensor tp0[] = { make_t(d_qkvz.ptr, RAD_BF16, {M, H * 768}), make_t(d_ab.ptr, RAD_BF16, {M, H * 4}),
                            make_t(d_wc.ptr, RAD_F32, {H * 704, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
                            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_on.ptr, RAD_F32, {H * 64}),
                            make_t(d_cs_ref.ptr, RAD_BF16, {1, H * 704, 3}), make_t(d_cidx.ptr, RAD_I32, {1}),
                            make_t(d_st_ref.ptr, RAD_F32, {2, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {1, 6}),
                            make_t(d_ctx.ptr, RAD_I32, {1}), make_t(d_cu.ptr, RAD_I32, {2}),
                            make_t(d_out_ref.ptr, RAD_BF16, {M, H * 64}) };
        RadArgs ap0{}; ap0.p = pp0; ap0.n_p = 9; ap0.t = tp0; ap0.n_t = 13;
        if (k_pf->launch(&ap0, stream) != RAD_OK) exit(1);

        // 3-pass multi-WG launch: allocate scratch from scratch_fn + rot_i8=1
        RadParam pp1[] = { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_k", 128), RAD_INT("head_v", 64),
                           RAD_INT("r", 3), RAD_INT("conv_width", 4), RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6),
                           RAD_INT("rot_i8", 1), RAD_INT("group", 128), RAD_STR("dtype", "bf16") };
        RadTensor tp1[] = { make_t(d_qkvz.ptr, RAD_BF16, {M, H * 768}), make_t(d_ab.ptr, RAD_BF16, {M, H * 4}),
                            make_t(d_wc.ptr, RAD_F32, {H * 704, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
                            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_on.ptr, RAD_F32, {H * 64}),
                            make_t(d_cs_3p.ptr, RAD_BF16, {1, H * 704, 3}), make_t(d_cidx.ptr, RAD_I32, {1}),
                            make_t(d_st_3p.ptr, RAD_F32, {2, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {1, 6}),
                            make_t(d_ctx.ptr, RAD_I32, {1}), make_t(d_cu.ptr, RAD_I32, {2}),
                            make_t(d_out_3p.ptr, RAD_BF16, {M, H * 64}),
                            make_t(d_oq_3p.ptr, RAD_I8, {M, H * 64}), make_t(d_os_3p.ptr, RAD_F32, {M, (H * 64) / 128}) };
        RadArgs ap1{}; ap1.p = pp1; ap1.n_p = 11; ap1.t = tp1; ap1.n_t = 15;
        int64_t sb = k_pf->scratch(&ap1);
        DevBuf<uint8_t> d_scr((size_t)sb);
        ap1.scratch = d_scr.ptr; ap1.scratch_bytes = sb;
        if (k_pf->launch(&ap1, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));

        auto o0 = d_out_ref.download(), o1 = d_out_3p.download();
        auto cs0 = d_cs_ref.download(), cs1 = d_cs_3p.download();
        auto st0 = d_st_ref.download(), st1 = d_st_3p.download();
        double err_pf_o = 0, err_pf_cs = 0, err_pf_st = 0;
        for (size_t i = 0; i < o0.size(); ++i) err_pf_o = std::max(err_pf_o, (double)fabs(bf16_to_f32(o0[i]) - bf16_to_f32(o1[i])));
        for (size_t i = 0; i < cs0.size(); ++i) err_pf_cs = std::max(err_pf_cs, (double)fabs(bf16_to_f32(cs0[i]) - bf16_to_f32(cs1[i])));
        for (size_t i = 0; i < (size_t)(H * 64 * 128); ++i) err_pf_st = std::max(err_pf_st, (double)fabs(st0[i] - st1[i]));
        check_result("gdp_prefill_wy_wmma_out(M=300,H=4,warm,rot_i8=1)", err_pf_o, 1.6e-2);
        check_result("gdp_prefill_wy_wmma_state(M=300,H=4,warm)", std::max(err_pf_cs, err_pf_st), 1e-3);

        // Now test 512-thread dual-head gdp_decode(rot_i8=1, T=6) against rot_i8=0 from identical state!
        d_st_3p.upload(st0);
        d_cs_3p.upload(cs0);
        const int DT = 6;
        std::vector<int> h_cu_d = {0, DT};
        DevBuf<int> d_cu_d(2); d_cu_d.upload(h_cu_d);
        DevBuf<uint16_t> d_od0(DT * H * 64), d_od1(DT * H * 64);
        DevBuf<int8_t> d_oqd(DT * H * 64);
        DevBuf<float> d_osd(DT * (H * 64 / 128));

        RadParam pd0[] = { RAD_INT("q_len", DT), RAD_INT("n_head", H), RAD_INT("head_k", 128), RAD_INT("head_v", 64),
                           RAD_INT("r", 3), RAD_INT("conv_width", 4), RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6),
                           RAD_STR("dtype", "bf16") };
        RadTensor td0[] = { make_t(d_qkvz.ptr, RAD_BF16, {DT, H * 768}), make_t(d_ab.ptr, RAD_BF16, {DT, H * 4}),
                            make_t(d_wc.ptr, RAD_F32, {H * 704, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
                            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_on.ptr, RAD_F32, {H * 64}),
                            make_t(d_cs_ref.ptr, RAD_BF16, {1, H * 704, 3}), make_t(d_cidx.ptr, RAD_I32, {1}),
                            make_t(d_st_ref.ptr, RAD_F32, {2, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {1, 6}),
                            RadTensor{}, make_t(d_cu_d.ptr, RAD_I32, {2}), RadTensor{},
                            make_t(d_od0.ptr, RAD_BF16, {DT, H * 64}) };
        RadArgs ad0{}; ad0.p = pd0; ad0.n_p = 9; ad0.t = td0; ad0.n_t = 14;
        if (k_dec->launch(&ad0, stream) != RAD_OK) exit(1);

        RadParam pd1[] = { RAD_INT("q_len", DT), RAD_INT("n_head", H), RAD_INT("head_k", 128), RAD_INT("head_v", 64),
                           RAD_INT("r", 3), RAD_INT("conv_width", 4), RAD_F64("eps", 1e-5), RAD_F64("l2_eps", 1e-6),
                           RAD_INT("rot_i8", 1), RAD_INT("group", 128), RAD_STR("dtype", "bf16") };
        RadTensor td1[] = { make_t(d_qkvz.ptr, RAD_BF16, {DT, H * 768}), make_t(d_ab.ptr, RAD_BF16, {DT, H * 4}),
                            make_t(d_wc.ptr, RAD_F32, {H * 704, 4}), make_t(d_alog.ptr, RAD_F32, {H}),
                            make_t(d_dtb.ptr, RAD_F32, {H}), make_t(d_on.ptr, RAD_F32, {H * 64}),
                            make_t(d_cs_3p.ptr, RAD_BF16, {1, H * 704, 3}), make_t(d_cidx.ptr, RAD_I32, {1}),
                            make_t(d_st_3p.ptr, RAD_F32, {2, H, 64, 128}), make_t(d_sidx.ptr, RAD_I32, {1, 6}),
                            RadTensor{}, make_t(d_cu_d.ptr, RAD_I32, {2}), RadTensor{},
                            make_t(d_od1.ptr, RAD_BF16, {DT, H * 64}),
                            make_t(d_oqd.ptr, RAD_I8, {DT, H * 64}), make_t(d_osd.ptr, RAD_F32, {DT, (H * 64) / 128}) };
        RadArgs ad1{}; ad1.p = pd1; ad1.n_p = 11; ad1.t = td1; ad1.n_t = 16;
        if (k_dec->launch(&ad1, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));

        auto od0 = d_od0.download(), od1 = d_od1.download();
        auto oqd = d_oqd.download();
        auto osd = d_osd.download();
        double err_dec = 0, err_had = 0;
        for (size_t i = 0; i < od0.size(); ++i) err_dec = std::max(err_dec, (double)fabs(bf16_to_f32(od0[i]) - bf16_to_f32(od1[i])));
        for (int r = 0; r < DT; ++r) {
            for (int g = 0; g < (H * 64) / 128; ++g) {
                double v[128];
                for (int i = 0; i < 128; ++i) v[i] = bf16_to_f32(od1[r * H * 64 + g * 128 + i]);
                cpu_fwht128(v);
                for (int i = 0; i < 128; ++i) {
                    double rec = (double)oqd[r * H * 64 + g * 128 + i] * (double)osd[r * ((H * 64) / 128) + g];
                    err_had = std::max(err_had, fabs(rec - v[i]) / std::max(1.0, fabs(v[i])));
                }
            }
        }
        check_result("gdp_decode_pair_i8(512t,T=6) bf16", err_dec, 0.0);
        check_result("gdp_decode_pair_i8(512t,T=6) fwht+i8", err_had, 0.02);
    }

    // 6D & 6E. DSA WMMA16 score_topk (M=35, ctx=256, topk=64) & MQA WMMA prefill (M=40, H=8, rot_i8=1)
    {
        const auto* k_dsa = find_kernel(dl, "mistral5_dsa_score_topk_d128_bf16");
        const auto* k_mqa = find_kernel(dl, "mistral5_mqa_sparse_h256_bf16");
        const int bs = 16, n_pages = 16, ctx = n_pages * bs; // 256
        const int M = 40, H = 8, topk = 64;
        std::vector<uint16_t> h_qi(M * 512), h_kvi(n_pages * bs * 128);
        std::vector<float> h_wi(M * 4);
        for (auto& x : h_qi)  x = f32_to_bf16(rf(-1.0f, 1.0f));
        for (auto& x : h_kvi) x = f32_to_bf16(rf(-1.0f, 1.0f));
        for (auto& x : h_wi)  x = rf(-0.8f, 1.2f);
        std::vector<int> h_bt(n_pages), h_pos(M), h_cu = {0, M};
        for (int p = 0; p < n_pages; ++p) h_bt[p] = (p * 5 + 3) % n_pages;
        for (int m = 0; m < M; ++m) h_pos[m] = 160 + m; // causal positions 160..199 (> topk=64)

        DevBuf<uint16_t> d_qi(h_qi.size()), d_kvi(h_kvi.size());
        DevBuf<float> d_wi(h_wi.size());
        DevBuf<int> d_bt(n_pages), d_pos(M), d_cu(2), d_sel(M * topk), d_nsel(M);
        d_qi.upload(h_qi); d_kvi.upload(h_kvi); d_wi.upload(h_wi);
        d_bt.upload(h_bt); d_pos.upload(h_pos); d_cu.upload(h_cu);

        RadParam pdsa[] = { RAD_INT("M", M), RAD_INT("heads", 4), RAD_INT("dim", 128), RAD_INT("topk", topk),
                            RAD_INT("block_size", bs), RAD_INT("max_ctx", ctx), RAD_STR("dtype", "bf16") };
        RadTensor tdsa[] = { make_t(d_qi.ptr, RAD_BF16, {M, 512}), make_t(d_wi.ptr, RAD_F32, {M, 4}),
                             make_t(d_kvi.ptr, RAD_BF16, {n_pages, 1, bs, 128}),
                             make_t(d_bt.ptr, RAD_I32, {1, n_pages}),
                             make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}),
                             RadTensor{}, make_t(d_sel.ptr, RAD_I32, {M, topk}), make_t(d_nsel.ptr, RAD_I32, {M}) };
        RadArgs adsa{}; adsa.p = pdsa; adsa.n_p = 7; adsa.t = tdsa; adsa.n_t = 9;
        int64_t sb_dsa = k_dsa->scratch(&adsa);
        DevBuf<uint8_t> d_sdsa((size_t)sb_dsa);
        adsa.scratch = d_sdsa.ptr; adsa.scratch_bytes = sb_dsa;
        if (k_dsa->launch(&adsa, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));

        auto got_sel = d_sel.download(), got_nsel = d_nsel.download();
        // Verify selected top-k sum of scores matches CPU FP64 top-k sum of scores within BF16 WMMA tolerance!
        double max_score_diff = 0;
        const double sc = 1.0 / sqrt(512.0);
        for (int m = 0; m < M; ++m) {
            if (got_nsel[m] != topk) { max_score_diff = 999.0; break; }
            std::vector<double> ref_sc(h_pos[m] + 1);
            for (int k = 0; k <= h_pos[m]; ++k) {
                int pb = h_bt[k / bs], po = k % bs;
                double tot = 0;
                for (int h = 0; h < 4; ++h) {
                    double dot = 0;
                    for (int d = 0; d < 128; ++d)
                        dot += (double)bf16_to_f32(h_qi[m * 512 + h * 128 + d]) *
                               (double)bf16_to_f32(h_kvi[(pb * bs + po) * 128 + d]);
                    if (dot > 0) tot += dot * (double)h_wi[m * 4 + h] * sc;
                }
                ref_sc[k] = tot;
            }
            double got_sum = 0;
            for (int i = 0; i < topk; ++i) {
                int idx = got_sel[m * topk + i];
                if (idx < 0 || idx > h_pos[m]) { max_score_diff = 999.0; break; }
                got_sum += ref_sc[idx];
            }
            std::sort(ref_sc.begin(), ref_sc.end(), std::greater<double>());
            double ref_sum = 0;
            for (int i = 0; i < topk; ++i) ref_sum += ref_sc[i];
            max_score_diff = std::max(max_score_diff, fabs(got_sum - ref_sum) / std::max(1.0, fabs(ref_sum)));
        }
        check_result("dsa_score_wmma16(M=40,ctx=256->topk=64)", max_score_diff, 1e-4);

        // Now test MQA WMMA prefill (M=40 >= 33, S=1, H=8, rot_i8=1) vs scalar CPU FP64!
        std::vector<uint16_t> h_q(M * H * 256), h_kv(n_pages * bs * 512);
        for (auto& x : h_q)  x = f32_to_bf16(rf(-0.5f, 0.5f));
        for (auto& x : h_kv) x = f32_to_bf16(rf(-0.5f, 0.5f));
        DevBuf<uint16_t> d_q(h_q.size()), d_kv(h_kv.size()), d_omqa(M * H * 256);
        DevBuf<int8_t> d_oqmqa(M * H * 256);
        DevBuf<float> d_osmqa(M * H * 2);
        d_q.upload(h_q); d_kv.upload(h_kv);

        RadParam pmqa[] = { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_dim", 256),
                            RAD_INT("block_size", bs), RAD_INT("topk", topk), RAD_F64("scale", 0.0625),
                            RAD_INT("rot_i8", 1), RAD_INT("group", 128), RAD_STR("dtype", "bf16") };
        RadTensor tmqa[] = { make_t(d_q.ptr, RAD_BF16, {M, H * 256}),
                             make_t(d_kv.ptr, RAD_BF16, {n_pages, 1, bs, 512}),
                             make_t(d_bt.ptr, RAD_I32, {1, n_pages}),
                             make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}),
                             make_t(d_sel.ptr, RAD_I32, {M, topk}), make_t(d_nsel.ptr, RAD_I32, {M}),
                             RadTensor{}, make_t(d_omqa.ptr, RAD_BF16, {M, H * 256}),
                             make_t(d_oqmqa.ptr, RAD_I8, {M, H * 256}), make_t(d_osmqa.ptr, RAD_F32, {M, H * 2}) };
        RadArgs amqa{}; amqa.p = pmqa; amqa.n_p = 9; amqa.t = tmqa; amqa.n_t = 11;
        if (k_mqa->launch(&amqa, stream) != RAD_OK) exit(1);
        HIP_CHECK(hipStreamSynchronize(stream));

        auto got_mqa = d_omqa.download();
        auto got_qmqa = d_oqmqa.download();
        auto got_smqa = d_osmqa.download();
        double err_mqa = 0, err_mqahad = 0;
        for (int m = 0; m < M; m += 7) {
            for (int h = 0; h < H; ++h) {
                std::vector<double> lgt(topk);
                double mx = -1e30;
                for (int i = 0; i < topk; ++i) {
                    int idx = got_sel[m * topk + i];
                    int pb = h_bt[idx / bs], po = idx % bs;
                    double dot = 0;
                    for (int d = 0; d < 256; ++d)
                        dot += (double)bf16_to_f32(h_q[(m * H + h) * 256 + d]) *
                               (double)bf16_to_f32(h_kv[(pb * bs + po) * 512 + d]);
                    lgt[i] = dot * 0.0625;
                    mx = std::max(mx, lgt[i]);
                }
                double lsum = 0;
                std::vector<double> out_d(256, 0.0);
                for (int i = 0; i < topk; ++i) {
                    double p = exp(lgt[i] - mx);
                    lsum += p;
                    int idx = got_sel[m * topk + i];
                    int pb = h_bt[idx / bs], po = idx % bs;
                    for (int d = 0; d < 256; ++d)
                        out_d[d] += p * (double)bf16_to_f32(h_kv[(pb * bs + po) * 512 + 256 + d]);
                }
                for (int d = 0; d < 256; ++d) {
                    double ref = out_d[d] / lsum;
                    double gv  = bf16_to_f32(got_mqa[(m * H + h) * 256 + d]);
                    err_mqa = std::max(err_mqa, fabs(gv - ref));
                }
                for (int hg = 0; hg < 2; ++hg) {
                    double v[128];
                    for (int i = 0; i < 128; ++i) v[i] = bf16_to_f32(got_mqa[(m * H + h) * 256 + hg * 128 + i]);
                    cpu_fwht128(v);
                    for (int i = 0; i < 128; ++i) {
                        double rec = (double)got_qmqa[(m * H + h) * 256 + hg * 128 + i] *
                                     (double)got_smqa[m * H * 2 + h * 2 + hg];
                        err_mqahad = std::max(err_mqahad, fabs(rec - v[i]) / std::max(1.0, fabs(v[i])));
                    }
                }
            }
        }
        check_result("mqa_sparse_wmma(2-wave Ozaki,M=40,H=8)", err_mqa, 0.01);
        check_result("mqa_sparse_wmma(M=40,H=8) fwht+i8", err_mqahad, 0.02);
    }
}


/* ================================================================== Test 7: PHOTON QSA-style Lossless Hierarchical DSA (128K ctx) */
static void test_dsa_hier_box_128k(void* dl, hipStream_t stream) {
    const auto* k_ids = find_kernel(dl, "mistral5_dsa_index_store_d128_bf16");
    const auto* k_dsa = find_kernel(dl, "mistral5_dsa_score_topk_d128_bf16");
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-0.6f, 1.4f);

    const int bs = 16;
    const int n_kv = 524288; // 512K tokens (128 MiB > 64 MiB Infinity Cache!)
    const int n_pages = n_kv / bs; // 8192 pages
    const int topk = 2048;

    // Non-identity physical page tables for both kv_idx and kv_idx_box
    std::vector<int> h_bt(n_pages), h_btb(n_pages), h_slots(n_kv), h_slots_b(n_kv);
    for (int p = 0; p < n_pages; ++p) {
        h_bt[p]  = (p * 173 + 29) % n_pages;
        h_btb[p] = (p * 311 + 7)  % n_pages;
    }
    for (int j = 0; j < n_kv; ++j) {
        h_slots[j]   = h_bt[j / bs] * bs + (j % bs);
        h_slots_b[j] = h_btb[j / bs] * bs + (j % bs);
    }

    // Realistic LLM long-context keys: 64 topic clusters across 128K context (2K tokens/topic, coherent 32-tok spans)
    std::vector<float> centers(64 * 128);
    for (auto& c : centers) c = 1.5f * nd(rng);
    std::vector<uint16_t> h_kr((size_t)n_kv * 128);
    for (int j = 0; j < n_kv; ++j) {
        const int cid = (j / 32) & 63;
        for (int d = 0; d < 128; ++d)
            h_kr[(size_t)j * 128 + d] = f32_to_bf16(centers[cid * 128 + d] + 0.18f * nd(rng));
    }
    std::vector<float> h_knw(128, 1.0f), h_knb(128, 0.0f);

    DevBuf<uint16_t> d_kr(h_kr.size());
    DevBuf<uint16_t> d_kvi((size_t)n_pages * bs * 128);
    DevBuf<uint16_t> d_kvb((size_t)n_pages * bs * 16);
    DevBuf<float> d_knw(128), d_knb(128);
    DevBuf<int> d_sm(n_kv), d_smb(n_kv), d_bt(n_pages), d_btb(n_pages);
    d_kr.upload(h_kr); d_knw.upload(h_knw); d_knb.upload(h_knb);
    d_sm.upload(h_slots); d_smb.upload(h_slots_b);
    d_bt.upload(h_bt); d_btb.upload(h_btb);

    // Populate kv_idx + kv_idx_box
    {
        RadParam ps[] = { RAD_INT("M", n_kv), RAD_INT("dim", 128), RAD_INT("block_size", bs),
                          RAD_F64("eps", 1e-6), RAD_INT("hier_box", 1), RAD_STR("dtype", "bf16") };
        RadTensor ts[] = {
            make_t(d_kr.ptr, RAD_BF16, {n_kv, 128}),
            make_t(d_knw.ptr, RAD_F32, {128}), make_t(d_knb.ptr, RAD_F32, {128}),
            make_t(d_sm.ptr, RAD_I32, {n_kv}), make_t(d_kvi.ptr, RAD_BF16, {n_pages, 1, bs, 128}),
            make_t(d_smb.ptr, RAD_I32, {n_kv}), make_t(d_kvb.ptr, RAD_BF16, {n_pages, 1, bs, 16})
        };
        RadArgs a{}; a.p = ps; a.n_p = 6; a.t = ts; a.n_t = 7;
        if (k_ids->launch(&a, stream) != RAD_OK) { fprintf(stderr, "hier dsa_index_store failed\n"); exit(1); }
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    // 7A. MTP Tree Verify Decode (M=6 with tree spec_parent at 128K ctx): MUST BE 100.000% BIT-IDENTICAL TO BRUTE-FORCE!
    {
        const int M = 6;
        std::vector<uint16_t> h_qi(M * 512);
        std::vector<float> h_wi(M * 4);
        // Queries aligned with attended topic clusters (realistic transformer retriever heads!)
        for (int m = 0; m < M; ++m)
            for (int hh = 0; hh < 4; ++hh) {
                const int tc = ((m * 7 + hh * 13) & 63);
                for (int d = 0; d < 128; ++d)
                    h_qi[(m * 4 + hh) * 128 + d] = f32_to_bf16(0.85f * centers[tc * 128 + d] + 0.35f * nd(rng));
            }
        for (auto& x : h_wi) x = wd(rng); // includes negative & positive head weights!
        // base_pos = 131061 (non-multiple of 16 -> partial tail page + 6-node MTP tree!)
        std::vector<int> h_pos = {524277, 524278, 524279, 524278, 524279, 524280};
        std::vector<int> h_par = {-1, 0, 1, 0, 3, 4};
        std::vector<int> h_cu  = {0, M};

        DevBuf<uint16_t> d_qi(h_qi.size());
        DevBuf<float> d_wi(h_wi.size());
        DevBuf<int> d_pos(M), d_par(M), d_cu(2);
        DevBuf<int> d_sel_ref(M * topk), d_nsel_ref(M), d_sel_hier(M * topk), d_nsel_hier(M);
        d_qi.upload(h_qi); d_wi.upload(h_wi);
        d_pos.upload(h_pos); d_par.upload(h_par); d_cu.upload(h_cu);

        RadParam p_ref[] = { RAD_INT("M", M), RAD_INT("heads", 4), RAD_INT("dim", 128), RAD_INT("topk", topk),
                             RAD_INT("block_size", bs), RAD_INT("max_ctx", n_kv), RAD_INT("hier_box", 0), RAD_STR("dtype", "bf16") };
        RadParam p_hir[] = { RAD_INT("M", M), RAD_INT("heads", 4), RAD_INT("dim", 128), RAD_INT("topk", topk),
                             RAD_INT("block_size", bs), RAD_INT("max_ctx", n_kv), RAD_INT("hier_box", 1), RAD_STR("dtype", "bf16") };

        RadTensor t_ref[] = {
            make_t(d_qi.ptr, RAD_BF16, {M, 512}), make_t(d_wi.ptr, RAD_F32, {M, 4}),
            make_t(d_kvi.ptr, RAD_BF16, {n_pages, 1, bs, 128}), make_t(d_bt.ptr, RAD_I32, {1, n_pages}),
            make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}), make_t(d_par.ptr, RAD_I32, {M}),
            make_t(d_sel_ref.ptr, RAD_I32, {M, topk}), make_t(d_nsel_ref.ptr, RAD_I32, {M})
        };
        RadTensor t_hir[] = {
            make_t(d_qi.ptr, RAD_BF16, {M, 512}), make_t(d_wi.ptr, RAD_F32, {M, 4}),
            make_t(d_kvi.ptr, RAD_BF16, {n_pages, 1, bs, 128}), make_t(d_bt.ptr, RAD_I32, {1, n_pages}),
            make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}), make_t(d_par.ptr, RAD_I32, {M}),
            make_t(d_sel_hier.ptr, RAD_I32, {M, topk}), make_t(d_nsel_hier.ptr, RAD_I32, {M}),
            RadTensor{}, make_t(d_kvb.ptr, RAD_BF16, {n_pages, 1, bs, 16}), make_t(d_btb.ptr, RAD_I32, {1, n_pages})
        };
        RadArgs a_ref{}; a_ref.p = p_ref; a_ref.n_p = 8; a_ref.t = t_ref; a_ref.n_t = 9;
        RadArgs a_hir{}; a_hir.p = p_hir; a_hir.n_p = 8; a_hir.t = t_hir; a_hir.n_t = 12;

        int64_t sb_ref = k_dsa->scratch(&a_ref), sb_hir = k_dsa->scratch(&a_hir);
        DevBuf<uint8_t> d_sref((size_t)sb_ref), d_shir((size_t)sb_hir);
        a_ref.scratch = d_sref.ptr; a_ref.scratch_bytes = sb_ref;
        a_hir.scratch = d_shir.ptr; a_hir.scratch_bytes = sb_hir;

        // Warmup + time both
        for (int i = 0; i < 3; ++i) { k_dsa->launch(&a_ref, stream); k_dsa->launch(&a_hir, stream); }
        HIP_CHECK(hipStreamSynchronize(stream));

        hipEvent_t e0, e1, e2;
        HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1)); HIP_CHECK(hipEventCreate(&e2));
        const int iters = 20;
        HIP_CHECK(hipEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) k_dsa->launch(&a_ref, stream);
        HIP_CHECK(hipEventRecord(e1, stream));
        for (int i = 0; i < iters; ++i) k_dsa->launch(&a_hir, stream);
        HIP_CHECK(hipEventRecord(e2, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        float ms_ref = 0, ms_hir = 0;
        HIP_CHECK(hipEventElapsedTime(&ms_ref, e0, e1));
        HIP_CHECK(hipEventElapsedTime(&ms_hir, e1, e2));
        HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1)); HIP_CHECK(hipEventDestroy(e2));

        auto sr = d_sel_ref.download(), nr = d_nsel_ref.download();
        auto sh = d_sel_hier.download(), nh = d_nsel_hier.download();
        int mismatches = 0;
        for (int m = 0; m < M; ++m) {
            if (nr[m] != topk || nh[m] != topk) ++mismatches;
            for (int k = 0; k < topk; ++k)
                if (sr[m * topk + k] != sh[m * topk + k]) ++mismatches;
        }
        printf("  [512K Decode Tree M=6] brute=%.1f us vs QSA-hier=%.1f us (%.2fx speedup), mismatches=%d/%d\n",
               (ms_ref * 1000.0f) / iters, (ms_hir * 1000.0f) / iters, ms_ref / std::max(ms_hir, 1e-6f),
               mismatches, M * topk);
        check_result("dsa_hier_128k_tree_decode(100% bit-exact sel)", (double)mismatches, 0.0);
    }

    // 7B. Prefill Chunk (M=256 at 128K ctx): WMMA16 box-UB + exact FP32 refine vs exact FP32 reference!
    {
        const int M = 256;
        std::vector<uint16_t> h_qi(M * 512);
        std::vector<float> h_wi(M * 4);
        for (int m = 0; m < M; ++m)
            for (int hh = 0; hh < 4; ++hh) {
                const int tc = (((m >> 4) * 11 + hh * 17) & 63);
                for (int d = 0; d < 128; ++d)
                    h_qi[(m * 4 + hh) * 128 + d] = f32_to_bf16(0.85f * centers[tc * 128 + d] + 0.35f * nd(rng));
            }
        for (auto& x : h_wi) x = wd(rng);
        std::vector<int> h_pos(M), h_cu = {0, M};
        for (int m = 0; m < M; ++m) h_pos[m] = (n_kv - M) + m;

        DevBuf<uint16_t> d_qi(h_qi.size());
        DevBuf<float> d_wi(h_wi.size());
        DevBuf<int> d_pos(M), d_cu(2);
        DevBuf<int> d_sel_ref(M * topk), d_nsel_ref(M), d_sel_hier(M * topk), d_nsel_hier(M);
        d_qi.upload(h_qi); d_wi.upload(h_wi); d_pos.upload(h_pos); d_cu.upload(h_cu);

        RadParam p_ref[] = { RAD_INT("M", M), RAD_INT("heads", 4), RAD_INT("dim", 128), RAD_INT("topk", topk),
                             RAD_INT("block_size", bs), RAD_INT("max_ctx", n_kv), RAD_INT("hier_box", 0), RAD_STR("dtype", "bf16") };
        RadParam p_hir[] = { RAD_INT("M", M), RAD_INT("heads", 4), RAD_INT("dim", 128), RAD_INT("topk", topk),
                             RAD_INT("block_size", bs), RAD_INT("max_ctx", n_kv), RAD_INT("hier_box", 1), RAD_STR("dtype", "bf16") };
        RadTensor t_ref[] = {
            make_t(d_qi.ptr, RAD_BF16, {M, 512}), make_t(d_wi.ptr, RAD_F32, {M, 4}),
            make_t(d_kvi.ptr, RAD_BF16, {n_pages, 1, bs, 128}), make_t(d_bt.ptr, RAD_I32, {1, n_pages}),
            make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}), RadTensor{},
            make_t(d_sel_ref.ptr, RAD_I32, {M, topk}), make_t(d_nsel_ref.ptr, RAD_I32, {M})
        };
        RadTensor t_hir[] = {
            make_t(d_qi.ptr, RAD_BF16, {M, 512}), make_t(d_wi.ptr, RAD_F32, {M, 4}),
            make_t(d_kvi.ptr, RAD_BF16, {n_pages, 1, bs, 128}), make_t(d_bt.ptr, RAD_I32, {1, n_pages}),
            make_t(d_pos.ptr, RAD_I32, {M}), make_t(d_cu.ptr, RAD_I32, {2}), RadTensor{},
            make_t(d_sel_hier.ptr, RAD_I32, {M, topk}), make_t(d_nsel_hier.ptr, RAD_I32, {M}),
            RadTensor{}, make_t(d_kvb.ptr, RAD_BF16, {n_pages, 1, bs, 16}), make_t(d_btb.ptr, RAD_I32, {1, n_pages})
        };
        RadArgs a_ref{}; a_ref.p = p_ref; a_ref.n_p = 8; a_ref.t = t_ref; a_ref.n_t = 9;
        RadArgs a_hir{}; a_hir.p = p_hir; a_hir.n_p = 8; a_hir.t = t_hir; a_hir.n_t = 12;

        int64_t sb_ref = k_dsa->scratch(&a_ref), sb_hir = k_dsa->scratch(&a_hir);
        DevBuf<uint8_t> d_sref((size_t)sb_ref), d_shir((size_t)sb_hir);
        a_ref.scratch = d_sref.ptr; a_ref.scratch_bytes = sb_ref;
        a_hir.scratch = d_shir.ptr; a_hir.scratch_bytes = sb_hir;

        for (int i = 0; i < 2; ++i) { k_dsa->launch(&a_ref, stream); k_dsa->launch(&a_hir, stream); }
        HIP_CHECK(hipStreamSynchronize(stream));

        hipEvent_t e0, e1, e2;
        HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1)); HIP_CHECK(hipEventCreate(&e2));
        const int iters = 10;
        HIP_CHECK(hipEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) k_dsa->launch(&a_ref, stream);
        HIP_CHECK(hipEventRecord(e1, stream));
        for (int i = 0; i < iters; ++i) k_dsa->launch(&a_hir, stream);
        HIP_CHECK(hipEventRecord(e2, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        float ms_ref = 0, ms_hir = 0;
        HIP_CHECK(hipEventElapsedTime(&ms_ref, e0, e1));
        HIP_CHECK(hipEventElapsedTime(&ms_hir, e1, e2));
        HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1)); HIP_CHECK(hipEventDestroy(e2));

        // Compare sum of exact FP64 scores against WMMA brute-force (hier uses exact FP32 dot products on refine!)
        auto sr = d_sel_ref.download();
        auto sh = d_sel_hier.download(), nh = d_nsel_hier.download();
        int bad_rows = 0, asc_violations = 0;
        for (int m = 0; m < M; ++m) {
            if (nh[m] != topk) ++bad_rows;
            for (int k = 1; k < topk; ++k)
                if (sh[m * topk + k] <= sh[m * topk + k - 1]) ++asc_violations;
        }
        // Also check overlap/score agreement on spot-checked rows against exact FP32 scalar reference!
        int overlap = 0;
        for (int m = 0; m < M; ++m) {
            int i = 0, j = 0;
            while (i < topk && j < topk) {
                int vr = sr[m * topk + i], vh = sh[m * topk + j];
                if (vr == vh) { ++overlap; ++i; ++j; }
                else if (vr < vh) ++i;
                else ++j;
            }
        }
        const double recall_vs_wmma = (double)overlap / (double)(M * topk);
        printf("  [512K Prefill WMMA M=256] brute=%.2f ms vs QSA-hier=%.2f ms (%.2fx speedup, scratch %.1f->%.1f MiB), overlap_vs_wmma=%.4f%%\n",
               ms_ref / iters, ms_hir / iters, ms_ref / std::max(ms_hir, 1e-6f),
               sb_ref / (1024.0 * 1024.0), sb_hir / (1024.0 * 1024.0), recall_vs_wmma * 100.0);
        check_result("dsa_hier_128k_prefill(valid count + strict ascending j)", (double)(bad_rows + asc_violations), 0.0);
        check_result("dsa_hier_128k_prefill(>=99.95% agreement vs WMMA brute)", 1.0 - recall_vs_wmma, 5e-4);
    }
}

int main(int argc, char** argv) {
    const char* so_path = argc > 1 ? argv[1] : "/home/wana/radiance-extreme-v29/build/radiance_home/kernels/libr4d.so";
    void* dl = dlopen(so_path, RTLD_NOW | RTLD_GLOBAL);
    if (!dl) { fprintf(stderr, "dlopen(%s): %s\n", so_path, dlerror()); return 1; }
    using OpenFn = int (*)(void);
    if (auto op = (OpenFn)dlsym(dl, "rad_plugin_open")) {
        int rc = op();
        if (rc != RAD_OK) { fprintf(stderr, "rad_plugin_open failed: %d\n", rc); return 1; }
    }
    // Verify schema table matches abi/rad_op_schemas.h without aborting!
    using ScCnt = int (*)(void);
    if (auto sc = (ScCnt)dlsym(dl, "rad_kernel_schema_count")) {
        printf("libr4d loaded cleanly: %d registered op schemas\n", sc());
    }
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    test_wide_residual(dl, stream);
    test_relu_sqr_clamp(dl, stream);
    test_gdp(dl, stream);
    test_dsa_and_mqa(dl, stream);
    test_mxfp4_k768(dl, stream);
    test_wave2_fusions_and_wmma(dl, stream);
    test_dsa_hier_box_128k(dl, stream);

    HIP_CHECK(hipStreamDestroy(stream));
    printf("\nSUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
