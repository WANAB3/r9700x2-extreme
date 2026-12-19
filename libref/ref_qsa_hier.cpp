// ref_qsa_hier.cpp -- CPU reference implementations for Phase 5A/5C QSA ops:
//   qsa_win_cu, qsa_l2_build, qsa_l2_score, qsa_l2_refine

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "ref_ops.h"
#include "ref_common.h"

using namespace ref;

namespace {

static inline uint32_t qsa_key_f32(float s, int32_t pg) {
    if (pg < 0 || !std::isfinite(s) || s < 0.0f) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &s, 4);
    return (u & 0x7FFFFFFFu) + 1u;
}

static inline uint16_t f2bf_ceil_nonneg(float f) {
    if (f <= 0.0f) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    uint32_t hi = u >> 16;
    if ((u & 0xFFFFu) != 0u) ++hi;
    if (hi > 0x7F7Fu) hi = 0x7F7Fu;
    return (uint16_t)hi;
}

}  // namespace

int ref_qsa_win_cu(const RadArgs* a, RadStream) {
    if (a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* cu   = &a->t[0];
    const RadTensor* meta = &a->t[1];
    const RadTensor* wcu  = &a->t[2];
    if (!cu->data || !meta->data || !wcu->data) return RAD_E_INVAL;
    const int64_t nseq = cu->shape[0] - 1;
    const int32_t* cp = (const int32_t*)cu->data;
    const int32_t* mp = (const int32_t*)meta->data;
    int32_t* wp = (int32_t*)wcu->data;
    const int32_t w0 = mp[0], win = mp[1];
    for (int64_t i = 0; i <= nseq; ++i) {
        int32_t v = cp[i] - w0;
        if (v < 0) v = 0;
        if (v > win) v = win;
        wp[i] = v;
    }
    return RAD_OK;
}

int ref_qsa_l2_build(const RadArgs* a, RadStream) {
    if (a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* bk  = &a->t[0];
    const RadTensor* bt  = &a->t[1];
    const RadTensor* nc  = &a->t[2];
    const RadTensor* mid = &a->t[3];
    const RadTensor* rad = &a->t[4];
    const int64_t n     = p_int(a, "n", 128);
    const int64_t group = p_int(a, "group", 16);
    const int64_t nb    = bt->shape[1];
    const int64_t nb2   = mid->shape[0];
    const int32_t* btp  = (const int32_t*)bt->data;
    const int32_t* ncp  = (const int32_t*)nc->data;
    const int64_t nlive = std::min<int64_t>(ncp[0], nb);
    const int64_t bk_ld = bk->stride[0];

    for (int64_t sb = 0; sb < nb2; ++sb) {
        const int64_t b0 = sb * group;
        const int64_t b1 = std::min<int64_t>(b0 + group, nlive);
        std::vector<float> kmin((size_t)n, 1e30f), kmax((size_t)n, -1e30f);
        bool any = false;
        for (int64_t b = b0; b < b1; ++b) {
            const int32_t pg = btp[b];
            if (pg < 0) continue;
            any = true;
            for (int64_t d = 0; d < n; ++d) {
                const float v = ldt(bk, (int64_t)pg * bk_ld + d);
                if (v < kmin[(size_t)d]) kmin[(size_t)d] = v;
                if (v > kmax[(size_t)d]) kmax[(size_t)d] = v;
            }
        }
        if (!any) {
            for (int64_t d = 0; d < n; ++d) {
                stt(mid, sb * mid->stride[0] + d, 0.0f);
                stt(rad, sb * rad->stride[0] + d, -1.0f);
            }
        } else {
            uint16_t* mp = (uint16_t*)mid->data + sb * mid->stride[0];
            uint16_t* rp = (uint16_t*)rad->data + sb * rad->stride[0];
            for (int64_t d = 0; d < n; ++d) {
                const float mv = 0.5f * (kmax[(size_t)d] + kmin[(size_t)d]);
                stt(mid, sb * mid->stride[0] + d, mv);
                const float mf = ldt(mid, sb * mid->stride[0] + d);
                const float rv = std::max(std::fabs(kmax[(size_t)d] - mf), std::fabs(kmin[(size_t)d] - mf));
                if (rad->dtype == RAD_BF16) rp[d] = f2bf_ceil_nonneg(rv);
                else stt(rad, sb * rad->stride[0] + d, rv);
                (void)mp;
            }
        }
    }
    return RAD_OK;
}

int ref_qsa_l2_score(const RadArgs* a, RadStream) {
    if (a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* q   = &a->t[0];
    const RadTensor* mid = &a->t[1];
    const RadTensor* rad = &a->t[2];
    const RadTensor* nc  = &a->t[3];
    const RadTensor* out = &a->t[4];
    const int64_t M     = out->shape[0];
    const int64_t nb2   = out->shape[1];
    const int64_t n     = p_int(a, "n", 128);
    const int64_t heads = p_int(a, "heads", 4);
    const int64_t group = p_int(a, "group", 16);
    const int64_t nsb   = std::min<int64_t>((((const int32_t*)nc->data)[0] + group - 1) / group, nb2);
    const float inv     = 1.0f / std::sqrt((float)n);
    float* op           = (float*)out->data;

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t sb = 0; sb < nsb; ++sb) {
            if (ldt(rad, sb * rad->stride[0]) < 0.0f) {
                op[m * out->stride[0] + sb] = -INFINITY;
                continue;
            }
            float s = 0.0f;
            for (int64_t h = 0; h < heads; ++h) {
                float dm = 0.0f, dr = 0.0f;
                for (int64_t d = 0; d < n; ++d) {
                    const float qv = ldt(q, m * q->stride[0] + h * n + d);
                    dm += qv * ldt(mid, sb * mid->stride[0] + d);
                    dr += std::fabs(qv) * ldt(rad, sb * rad->stride[0] + d);
                }
                s += std::max(dm + dr, 0.0f);
            }
            const float ub = s * inv;
            op[m * out->stride[0] + sb] = ub + 1e-4f * ub + 1e-5f;
        }
    }
    return RAD_OK;
}

int ref_qsa_l2_refine(const RadArgs* a, RadStream) {
    if (a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q    = &a->t[0];
    const RadTensor* bk   = &a->t[1];
    const RadTensor* bt   = &a->t[2];
    const RadTensor* atbt = &a->t[3];
    const RadTensor* nc   = &a->t[4];
    const RadTensor* pos  = &a->t[5];
    const RadTensor* ub   = &a->t[6];
    const RadTensor* sel  = &a->t[7];
    const RadTensor* nsel = &a->t[8];
    const RadTensor* sequ = a->n_t > 9 ? &a->t[9] : nullptr;
    if (!sequ) return RAD_E_INVAL;

    const int64_t M     = sel->shape[0];
    const int64_t n     = p_int(a, "n", 128);
    const int64_t heads = p_int(a, "heads", 4);
    const int64_t nb    = p_int(a, "blocks", bt->shape[1]);
    const int64_t topk  = p_int(a, "topk", 512);
    const int64_t ratio = p_int(a, "ratio", 4);
    const int64_t group = p_int(a, "group", 16);
    const int64_t n_sup = p_int(a, "n_sup", 512);
    const int64_t exact = p_int(a, "exact", 1);

    const int32_t* bkp  = (const int32_t*)bt->data;
    const int32_t* atp  = (const int32_t*)atbt->data;
    const int32_t* ncp  = (const int32_t*)nc->data;
    const int32_t* posp = (const int32_t*)pos->data;
    const float*   ubp  = (const float*)ub->data;
    int32_t*       selp = (int32_t*)sel->data;
    int32_t*       nsp  = (int32_t*)nsel->data;
    int32_t*       sqp  = (int32_t*)sequ->data;
    const float inv     = 1.0f / std::sqrt((float)n);

    for (int64_t m = 0; m < M; ++m) {
        const int32_t p = posp[m];
        int64_t nlive = std::min<int64_t>(ncp[0], nb);
        nlive = std::min<int64_t>(nlive, (p + 1) / ratio);
        int32_t* ou = selp + m * sel->stride[0];

        std::vector<std::pair<uint32_t, int32_t>> cand;
        const int64_t nsb = (nlive + group - 1) / group;
        std::vector<int64_t> sb_ids;
        if (exact || nsb <= n_sup) {
            sb_ids.resize((size_t)nsb);
            for (int64_t s = 0; s < nsb; ++s) sb_ids[(size_t)s] = s;
        } else {
            std::vector<std::pair<float, int64_t>> sbs((size_t)nsb);
            for (int64_t s = 0; s < nsb; ++s) sbs[(size_t)s] = { ubp[m * ub->stride[0] + s], s };
            std::partial_sort(sbs.begin(), sbs.begin() + n_sup, sbs.end(),
                              [](auto& x, auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
            sb_ids.resize((size_t)n_sup);
            for (int64_t i = 0; i < n_sup; ++i) sb_ids[(size_t)i] = sbs[(size_t)i].second;
        }

        for (int64_t sb : sb_ids) {
            const int64_t b0 = sb * group;
            const int64_t b1 = std::min<int64_t>(b0 + group, nlive);
            for (int64_t b = b0; b < b1; ++b) {
                const int32_t pg_bk = bkp[b];
                const int32_t pg_at = atp[b];
                if (pg_bk < 0 || pg_at < 0) continue;
                float sc = 0.0f;
                for (int64_t h = 0; h < heads; ++h) {
                    float dsum = 0.0f;
                    for (int64_t d = 0; d < n; ++d)
                        dsum += ldt(q, m * q->stride[0] + h * n + d) * ldt(bk, (int64_t)pg_bk * bk->stride[0] + d);
                    sc += std::max(dsum, 0.0f);
                }
                const uint32_t k = qsa_key_f32(sc * inv, pg_at);
                if (k != 0u) cand.push_back({ k, (int32_t)b });
            }
        }

        int64_t out_n = 0;
        if ((int64_t)cand.size() <= topk) {
            std::sort(cand.begin(), cand.end(), [](auto& x, auto& y) { return x.second < y.second; });
            for (auto& kv : cand) ou[out_n++] = atp[kv.second];
        } else {
            std::nth_element(cand.begin(), cand.begin() + topk - 1, cand.end(),
                             [](auto& x, auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
            const uint32_t T = cand[(size_t)(topk - 1)].first;
            std::vector<int32_t> hi, eq;
            for (auto& kv : cand) {
                if (kv.first > T) hi.push_back(kv.second);
                else if (kv.first == T) eq.push_back(kv.second);
            }
            std::sort(hi.begin(), hi.end());
            std::sort(eq.begin(), eq.end());
            for (int32_t b : hi) ou[out_n++] = atp[b];
            for (int32_t b : eq) { if (out_n >= topk) break; ou[out_n++] = atp[b]; }
        }
        const int32_t part = (nlive < nb && (p + 1) % ratio != 0) ? atp[nlive] : -1;
        if (part >= 0) ou[out_n++] = part;
        for (int64_t i = out_n; i < topk + 1; ++i) ou[i] = -1;
        nsp[m] = (int32_t)out_n;
        sqp[m] = (out_n == 0) ? 0 : (int32_t)((out_n - 1) * ratio + (p % ratio) + 1);
    }
    return RAD_OK;
}
