/* advance_impl.h -- one row of an advance, shared by the kernel (advance.hip) and the host backend
 * (advance.cpp). See advance.h for the modes.
 *
 * Rows are independent: each reads its own slot's state and writes only its own positions, tokens
 * and slots, so the kernel runs one thread per row and the host a loop.
 */
#pragma once
#include "advance.h"
#include "rad_sample.h"
#include "rad_spechub.h"

#if defined(__HIPCC__)
#define RAD_ADV_FN __host__ __device__ inline
#else
#define RAD_ADV_FN inline
#endif

namespace rad {

RAD_ADV_FN int32_t* adv_i32(const AdvanceArgs& a, int64_t off) {
    return reinterpret_cast<int32_t*>(a.slab + off);
}

RAD_ADV_FN bool adv_is_eog(const AdvanceArgs& a, int32_t t) {
    int32_t lo = 0, hi = a.n_eog;
    while (lo < hi) {
        const int32_t mid = (lo + hi) / 2;
        if (a.eog[mid] < t) lo = mid + 1; else hi = mid;
    }
    return lo < a.n_eog && a.eog[lo] == t;
}

/* Group `e`'s slot for position `p` of batch row `i`, or -1 past its block table. A runtime
 * window's position at or past ring_pos is in its ring (see adv_groups). */
RAD_ADV_FN int32_t adv_slot(const AdvanceArgs& a, const AdvGroup& e, int i, int32_t p) {
    const int32_t first = adv_i32(a, e.first_off)[i];
    const int32_t* bt = adv_i32(a, e.bt_off) + (int64_t)i * e.pitch;
    int32_t bi = (p - first) / e.block_size;
    if (e.ring && e.ring_blocks > 0 && adv_i32(a, e.tlen_off)[i] > 0) {
        const int32_t rpos = adv_i32(a, e.rpos_off)[i];
        if (p >= rpos) bi = rpos / e.block_size + ((p - rpos) / e.block_size) % e.ring_blocks;
    }
    return (p >= first && bi >= 0 && bi < e.pitch && bt[bi] >= 0)
               ? bt[bi] * e.block_size + p % e.block_size : -1;
}

/* Every group's slots for the row's `n` positions (from the positions just written) and its
 * length from `base`. A position past the block table gets slot -1 ("no slot"); the builder sizes
 * tables for the furthest reachable position, so only a row whose output is unused hits this.
 *
 * A runtime window (e.ring, KVManager::set_window) must be computed exactly as the host builder
 * staged it (BatchBuilder::build_groups), because this runs after the build and overwrites what it
 * wrote:
 *   - `used` stops at the table: the ring reuses its blocks, so the sequence's held span is the
 *     table's, not the context's. Without this the decode walks bt[(used-1)/block] past the end,
 *     reads the -1 padding the builder fills and faults the card on a negative block;
 *   - a position at or past ring_pos lives in the ring, at block
 *     ring_pos/block + ((p - ring_pos)/block) % ring_blocks, not at (p - first)/block, which runs
 *     off the table once the ring wraps.
 *
 * `len`, when given, is the length's count from `base` in place of `n` (ADV_HIST: rows that
 * repeat a position must not lengthen the context). `at`, when given, is where each row stores its
 * K and V instead of its position: a tree verify's rows rotate at their depth but store at their
 * row index, since siblings share a depth (ADV_TRUNK), and a context row the tree rejected stores
 * nowhere (-1, ADV_CTXTREE). */
enum AdvAtMode { ADV_AT_POS = 0, ADV_AT_LINEAR = 1, ADV_AT_CTXTREE = 2 };

RAD_ADV_FN void adv_groups(const AdvanceArgs& a, int i, int32_t k, int32_t base, int32_t n,
                           int32_t len = -1, AdvAtMode at_mode = ADV_AT_POS) {
    const AdvGroup* G = reinterpret_cast<const AdvGroup*>(a.slab + a.grp_off);
    const int32_t* pos = adv_i32(a, a.pos_off);
    for (int g = 0; g < a.n_groups; ++g) {
        const AdvGroup& e = G[g];
        const int32_t first = adv_i32(a, e.first_off)[i];
        /* Per sequence: each prompt has its own floor and its own table (advance.h). */
        const int32_t tlen = e.ring ? adv_i32(a, e.tlen_off)[i] : 0;
        const bool ring = e.ring && tlen > 0;
        int64_t used = (int64_t)base + (len >= 0 ? len : n) - first;
        if (ring) {
            const int64_t span = (int64_t)tlen * e.block_size;
            if (used > span) used = span;
        }
        adv_i32(a, e.used_off)[i] = (int32_t)used;
        if (!e.paged) continue;
        int32_t* slot = adv_i32(a, e.slot_off);
        for (int32_t j = 0; j < n; ++j) {
            int32_t p;
            if (at_mode == ADV_AT_LINEAR) {
                p = base + j;
            } else if (at_mode == ADV_AT_CTXTREE) {
                p = (j == 0) ? base : (pos[k + j] > base ? pos[k + j] : -1);
            } else {
                p = pos[k + j];
            }
            slot[k + j] = p >= 0 ? adv_slot(a, e, i, p) : -1;
        }
    }
}

/* A tree's node depths from its parents: node 0 (the bonus token) at 0, node j + 1 one below
 * par[j]. A parent outside [0, j] is a drafter bug; it is read as the previous node, so the row
 * still stores and rotates somewhere sane, and the verify rejects whatever it proposed. */
RAD_ADV_FN int32_t adv_parent(const StepSlot& S, int32_t j) {
    const int32_t p = S.par[j - 1];
    return (p < 0 || p >= j) ? j - 1 : p;
}

/* Writes a row's position and moves its rotary components by the same amount. A row whose
 * position does not change keeps the host's components. */
RAD_ADV_FN void adv_pos(const AdvanceArgs& a, int32_t* pos, int32_t row, int32_t p) {
    const int32_t was = pos[row];
    pos[row] = p;
    if (a.rope_off < 0 || was == p) return;
    int32_t* r = adv_i32(a, a.rope_off);
    const int32_t shift = r[row] - was;
    r[row] = p + shift;
    r[a.rope_pitch + row] = p + shift;
    r[2 * a.rope_pitch + row] = p + shift;
}

RAD_ADV_FN void adv_rc_push(int32_t open, int32_t close, int32_t known,
                            int32_t tok, int32_t& st, int32_t& body) {
    if (!known || st == 2 /* Done */) { st = 2; return; }
    if (st == 0 /* Lead */) {
        if (open >= 0 && tok == open) st = 1; /* Think */
        else st = 2; /* Done */
    } else { /* Think */
        if (tok == close) st = 2; /* Done */
        else ++body;
    }
}

RAD_ADV_FN int32_t adv_cvec_flag(const StepSlot& S, int32_t pos, int32_t st, int32_t body) {
    const int32_t phase = (!S.cvec_known || st == 2 /* Done */) ? 4
                        : (body < S.cvec_think_after ? 2 : 3);
    if (phase == 4 && S.cvec_skip_answer != 0) return 0;
    const int32_t reset = (pos == S.cvec_prompt_len) ? 0x10 : 0;
    return (1 << 20) | ((S.cvec_slot & 0xFFF) << 8) | reset | (phase & 0xF);
}

RAD_ADV_FN void adv_row(const AdvanceArgs& a, int i) {
    if (a.mode == ADV_GRAFT) {
        if (i != 0) return;
        StepSlot& S = a.st[a.round];
        const int32_t d = a.n_groups;
        const int32_t u = a.row_pitch;
        const int32_t k = a.n_eog;
        for (int32_t j = 0; j < d && j < RAD_SCHED_MAX_SPEC; ++j) S.par[j] = j;
        if (k >= 1 && d < RAD_SCHED_MAX_SPEC) {
            S.tok[1 + d] = a.shared_kv;
            S.par[d]     = u;
        }
        if (k >= 2 && d + 1 < RAD_SCHED_MAX_SPEC) {
            S.tok[2 + d] = a.rot_shift;
            S.par[d + 1] = u;
        }
        S.ntree = d + k;
        return;
    }
    const int32_t* rows = adv_i32(a, a.row_off);
    const int32_t rtok = rows[a.row_pitch + i];
    const int32_t rout = rows[2 * a.row_pitch + i];
    const int32_t aux  = rows[3 * a.row_pitch + i];
    /* Acceptance runs over every row that sampled, whoever staged it; every other mode over the
     * rows the card owns. */
    if (a.mode == ADV_ACCEPT ? rout < 0 : !rows[i]) return;

    int32_t* tok = adv_i32(a, a.tok_off);
    int32_t* pos = adv_i32(a, a.pos_off);
    int32_t* ctx = adv_i32(a, a.ctx_off);
    const int32_t slot = adv_i32(a, a.sid_off)[i];
    const int32_t k = adv_i32(a, a.cu_off)[i];
    const int32_t n = adv_i32(a, a.q_off)[i];
    StepSlot& S = a.st[slot];

    switch (a.mode) {
    case ADV_ACCEPT: {
        const int32_t* y = a.src + rout;
        const int32_t ctx_start = ctx[i] + (rtok - k);
        if (!rows[i]) {
            /* Host-staged step (prefill or fresh decode): clear any latched burst-done flag. */
            S.done = 0;
        }
        if (a.burst_rec && S.done) {
            /* Already latched done on an earlier sub-step of this GPU burst: emit an empty
             * record and keep S.ctx / S.head clamped so remaining sub-steps stay in-bounds. */
            if (slot >= 0 && slot < a.max_slots) {
                StepBurstRec& rec = a.burst_rec[(int64_t)a.burst_step * a.max_slots + slot];
                rec.n_acc     = 0;
                rec.acc       = 0;
                rec.ctx_start = S.ctx;
                rec.done      = 1;
            }
            S.acc   = 0;
            S.n_acc = 1;
            S.npath = 0;
            return;
        }
        S.ctx_prev = ctx_start;
        /* A tree verify, which the trunk's spec_parent row says (its first entry is -1, the root,
         * whoever staged it: ADV_TRUNK for a card row, the builder for a host row): accept_tree's
         * rule. From the bonus token, follow the first child (lowest node index) whose token is
         * the target's pick at its parent's row, as long as one is; then the same
         * end-of-generation cut over the tokens that walk emits. */
        const int32_t* tp = a.parent_off >= 0 ? adv_i32(a, a.parent_off) + rtok : nullptr;
        const bool is_tree = (tp && aux > 0 && tp[0] == -1);
        bool hit_done = false;
        if (is_tree) {
            const int32_t* d = tok + rtok;          /* node j's token is d[j], 1 <= j <= aux */
            const int32_t a0 = rtok - k;            /* parents count rows from the sequence's first */
            int32_t cur = 0, acc = 0;
            for (;;) {
                int32_t nxt = -1;
                for (int32_t j = cur + 1; j <= aux; ++j)
                    if (tp[j] - a0 == cur && d[j] == y[cur]) { nxt = j; break; }
                if (nxt < 0) break;
                S.path[acc++] = nxt;
                cur = nxt;
            }
            for (int32_t t = 0; t <= acc; ++t)
                if (adv_is_eog(a, y[t == 0 ? 0 : S.path[t - 1]])) { acc = t; hit_done = true; break; }
            if (a.burst_rec && S.stop_pos > 0 && ctx_start + 1 + acc >= S.stop_pos) {
                const int32_t lim = S.stop_pos - ctx_start - 1;
                if (lim < acc) acc = lim < 0 ? 0 : lim;
                hit_done = true;
            }
            const int32_t head = ctx_start + acc;
            S.acc = acc;
            S.head = head;
            S.ctx = head + 1;
            S.n_acc = acc + 1;
            S.tok[0] = y[acc == 0 ? 0 : S.path[acc - 1]];
            S.hrow = rtok + (acc == 0 ? 0 : S.path[acc - 1]);   /* rows are nodes, in order */
            S.npath = acc;
            if (a.burst_rec) {
                if (hit_done) S.done = 1;
                if (slot >= 0 && slot < a.max_slots) {
                    StepBurstRec& rec = a.burst_rec[(int64_t)a.burst_step * a.max_slots + slot];
                    for (int32_t t = 0; t <= acc && t <= RAD_SCHED_MAX_SPEC; ++t)
                        rec.tok[t] = y[t == 0 ? 0 : S.path[t - 1]];
                    rec.n_acc     = acc + 1;
                    rec.acc       = acc;
                    rec.ctx_start = ctx_start;
                    rec.done      = S.done;
                }
            }
        } else {
            /* accept_greedy's rule, then collect_step's end-of-generation cut: a draft is accepted
             * while it equals the target's pick at its position, and the run stops at an
             * end-of-generation token, not after it. */
            const int32_t* d = tok + rtok + 1;
            int32_t acc = 0;
            while (acc < aux && d[acc] == y[acc]) ++acc;
            for (int32_t j = 0; j <= acc; ++j)
                if (adv_is_eog(a, y[j])) { acc = j; hit_done = true; break; }
            if (a.burst_rec && S.stop_pos > 0 && ctx_start + 1 + acc >= S.stop_pos) {
                const int32_t lim = S.stop_pos - ctx_start - 1;
                if (lim < acc) acc = lim < 0 ? 0 : lim;
                hit_done = true;
            }
            const int32_t head = ctx_start + acc;
            S.acc = acc;
            S.head = head;
            S.hrow = rtok + acc;
            S.ctx = head + 1;
            S.n_acc = acc + 1;
            S.tok[0] = y[acc];
            S.npath = 0;
            if (a.burst_rec) {
                if (hit_done) S.done = 1;
                if (slot >= 0 && slot < a.max_slots) {
                    StepBurstRec& rec = a.burst_rec[(int64_t)a.burst_step * a.max_slots + slot];
                    for (int32_t j = 0; j <= acc && j <= RAD_SCHED_MAX_SPEC; ++j)
                        rec.tok[j] = y[j];
                    rec.n_acc     = acc + 1;
                    rec.acc       = acc;
                    rec.ctx_start = ctx_start;
                    rec.done      = S.done;
                }
            }
        }
        if (a.cvec_init_off >= 0) {
            if (!rows[i]) {
                const AdvCvecInit& init =
                    reinterpret_cast<const AdvCvecInit*>(a.slab + a.cvec_init_off)[i];
                S.cvec_active      = init.active;
                S.cvec_slot        = init.slot;
                S.cvec_prompt_len  = init.prompt_len;
                S.cvec_think_after = init.think_after;
                S.cvec_open        = init.open;
                S.cvec_close       = init.close;
                S.cvec_known       = init.known;
                S.cvec_rc_st       = init.rc_st;
                S.cvec_rc_body     = init.rc_body;
                S.cvec_skip_answer = init.skip_answer;
                if (init.is_prefill) return;
            }
            if (S.cvec_active) {
                int32_t st = S.cvec_rc_st, body = S.cvec_rc_body;
                adv_rc_push(S.cvec_open, S.cvec_close, S.cvec_known, tok[rtok], st, body);
                if (is_tree) {
                    for (int32_t t = 0; t < S.acc; ++t)
                        adv_rc_push(S.cvec_open, S.cvec_close, S.cvec_known,
                                    tok[rtok + S.path[t]], st, body);
                } else {
                    for (int32_t t = 1; t <= S.acc; ++t)
                        adv_rc_push(S.cvec_open, S.cvec_close, S.cvec_known,
                                    tok[rtok + t], st, body);
                }
                S.cvec_rc_st   = st;
                S.cvec_rc_body = body;
            }
        }
        return;
    }
    case ADV_TRUNK: {
        const int32_t base = S.ctx;
        if (a.parent_off >= 0) {
            int32_t* par = adv_i32(a, a.parent_off);
            /* A row verifying fewer nodes than the drafter proposed (a window cut it) verifies
             * their prefix, which is a tree too: every parent precedes its child. */
            if (n > 1 && S.ntree >= n - 1) {
                /* A tree: node j stores its K and V at base + j (siblings share a depth, so the
                 * position cannot address them) and rotates at base + its depth, the position the
                 * token would have if its path were committed. Attention reads spec_parent to see
                 * only a row's own ancestors inside the block. */
                const bool upd_cvec = (a.proj_on != nullptr && S.cvec_active != 0);
                for (int32_t j = 0; j < n; ++j) {
                    const int32_t p = j == 0 ? -1 : adv_parent(S, j);
                    const int32_t dj = j == 0 ? 0 : (pos[k + p] - base) + 1;
                    tok[k + j] = S.tok[j];
                    par[k + j] = p;
                    adv_pos(a, pos, k + j, base + dj);
                    if (upd_cvec) {
                        /* Replay root..j in registers (0 B private stack frame on step_advance). */
                        int32_t st = S.cvec_rc_st, body = S.cvec_rc_body;
                        for (int32_t step = dj; step >= 0; --step) {
                            int32_t u = j;
                            for (int32_t s = 0; s < step; ++s) {
                                const int32_t pu = u > 0 ? adv_parent(S, u) : 0;
                                u = (pu >= 0 && pu < u) ? pu : 0;
                            }
                            adv_rc_push(S.cvec_open, S.cvec_close, S.cvec_known, S.tok[u], st, body);
                        }
                        a.proj_on[k + j] = adv_cvec_flag(S, base + dj, st, body);
                    } else if (a.proj_on) {
                        a.proj_on[k + j] = 0;
                    }
                }
                ctx[i] = base;
                adv_i32(a, a.acc_off)[i] = S.n_acc;
                adv_groups(a, i, k, base, n, -1, ADV_AT_LINEAR);
                return;
            }
            for (int32_t j = 0; j < n; ++j) par[k + j] = -2;
        }
        const bool upd_cvec = (a.proj_on != nullptr && S.cvec_active != 0);
        int32_t st = S.cvec_rc_st, body = S.cvec_rc_body;
        for (int32_t j = 0; j < n; ++j) {
            tok[k + j] = S.tok[j];
            adv_pos(a, pos, k + j, base + j);
            if (upd_cvec) {
                adv_rc_push(S.cvec_open, S.cvec_close, S.cvec_known, S.tok[j], st, body);
                a.proj_on[k + j] = adv_cvec_flag(S, base + j, st, body);
            } else if (a.proj_on) {
                a.proj_on[k + j] = 0;
            }
        }
        ctx[i] = base;
        adv_i32(a, a.acc_off)[i] = S.n_acc;
        adv_groups(a, i, k, base, n);
        return;
    }
    case ADV_CTXTREE: {
        /* The drafter's context pass over a tree verify's rows (one per node, in node order, as
         * the trunk tapped them), a card row only where the host marked the step's entry as one.
         * Only the accepted path is context: path node t's row writes at the anchor + t + 1,
         * rotated there, which is where its token now sits, and every rejected node's row stores
         * nowhere. Run after ADV_ACCEPT, which wrote the path, and before ADV_BTAKE. A chain
         * verify's path is its first `acc` rows (npath 0). */
        const int32_t base = S.head - S.acc;
        adv_pos(a, pos, k, base);
        for (int32_t j = 1; j < n; ++j) adv_pos(a, pos, k + j, base);
        for (int32_t t = 0; t < S.acc; ++t) {
            const int32_t r = t < S.npath ? S.path[t] : t + 1;
            if (r < 1 || r >= n) continue;
            adv_pos(a, pos, k + r, base + t + 1);
        }
        ctx[i] = base;
        adv_groups(a, i, k, base, n, -1, ADV_AT_CTXTREE);
        return;
    }
    case ADV_HIST: {
        if (a.shared_kv) {
            /* A head that reads the trunk's cache and keeps none (rad_drafter_shared_kv). With no
             * history to fill, the pass is round 1 alone: one row at the committed position, with
             * the trunk's row there and the token chosen after it. Its context ends at the
             * committed position, not the verify step's whole run, because the cache past it
             * holds K/V of rejected drafts. The host staged the run's first trunk row; the card
             * adds the accepted drafts. */
            int32_t* out = adv_i32(a, a.out_off);
            tok[k] = a.src[rout + S.acc];
            adv_pos(a, pos, k, S.head + a.rot_shift);
            out[k] += S.acc;
            ctx[i] = S.head;
            adv_groups(a, i, k, S.head, 1);
            return;
        }
        /* `aux` host-known positions, then the verify step's positions up to the last committed
         * one, each with the token committed after it (the sampler's pick there). The pass has a
         * row for every position the step could have committed; rows past the last committed
         * repeat it, so no rejected draft's hidden state enters the head's cache. The repeat also
         * makes the run's last row draft round 1's input whatever the acceptance was
         * (RadBatch::draft_out_ids). */
        const int32_t base = S.head - S.acc - aux;
        const int32_t last = aux + S.acc;
        const bool has_tree_path = S.npath > 0 && S.npath == S.acc && S.npath <= RAD_SCHED_MAX_SPEC
                                && S.npath < n - aux;
        int32_t* out = adv_i32(a, a.out_off);
        const int32_t row0 = out[k];
        for (int32_t j = 0; j < n; ++j) {
            const int32_t jj = j < last ? j : last;
            const int32_t step_i = jj - aux;
            int32_t node = step_i;
            if (has_tree_path && step_i > 0 && step_i <= S.npath) {
                const int32_t p = S.path[step_i - 1];
                if (p >= 1 && p < n - aux) node = p;
            }
            if (jj >= aux) {
                tok[k + j] = a.src[rout + node];
                out[k + j] = row0 + aux + node;
            } else {
                out[k + j] = row0 + jj;
            }
            adv_pos(a, pos, k + j, base + jj);
        }
        ctx[i] = base;
        /* The context ends at the last committed position, not at the run's end. Attention places
         * row j of a q_len-row run at seqused - q_len + j and reads keys up to there (attn_paged's
         * contract). With the run's whole length the last row, the only one whose output is used,
         * would also read the n_spec - acc positions after it, which the head has not written for
         * this sequence (stale rounds, or another request's K and V). Earlier rows then count
         * lower than their positions, but nothing reads their output, and every row's K and V
         * still store at its own position's slot. */
        adv_groups(a, i, k, base, n, last + 1);
        return;
    }
    case ADV_ROUND: {
        /* Round 2 onward (round 1 is the history pass's last row); each round embeds the previous
         * round's proposal. A head with no cache of its own stays at the committed position over
         * the committed context; its proposal reaches the next round through its hidden state. */
        const int32_t base = a.shared_kv ? S.head : S.head + a.round - 1;
        const int32_t t = a.src[(int64_t)i * a.src_pitch];
        S.tok[a.round - 1] = t;
        tok[k] = t;
        adv_pos(a, pos, k, a.shared_kv ? base + a.rot_shift : base);
        ctx[i] = base;
        adv_groups(a, i, k, base, 1);
        return;
    }
    case ADV_TAKE:
        S.tok[a.round] = a.src[(int64_t)i * a.src_pitch];
        S.ntree = 0;
        return;
    case ADV_BLOCK: {
        /* A block drafter's query row: the anchor (the token the verify just chose) at the
         * committed end, where the next verify starts, then `aux`, the mask id, at every position
         * after it. The host staged the furthest the anchor can be. */
        const int32_t base = S.ctx;
        tok[k] = S.tok[0];
        for (int32_t j = 1; j < n; ++j) tok[k + j] = aux;
        for (int32_t j = 0; j < n; ++j) adv_pos(a, pos, k + j, base + j);
        ctx[i] = base;
        if (a.arow_off >= 0) adv_i32(a, a.arow_off)[i] = S.hrow;
        adv_groups(a, i, k, base, n);
        return;
    }
    case ADV_BTAKE:
        /* Row i is the query pass's i-th block, which is the i-th drafting sequence. A tree
         * drafter's parents come with the tokens, at the same pitch. */
        for (int32_t j = 0; j < a.round; ++j)
            S.tok[1 + j] = a.src[(int64_t)i * a.src_pitch + j];
        if (a.par) {
            for (int32_t j = 0; j < a.round; ++j) S.par[j] = a.par[(int64_t)i * a.src_pitch + j];
            S.ntree = a.round;
        } else {
            S.ntree = 0;
        }
        return;
    default:
        return;
    }
}

/* ADV_COMPACT for one (batch row, pool, layer, head): the moves the row's accepted path asks
 * for. Node path[t] is stored at index path[t] (a paged pool: the anchor's position + path[t];
 * a conv or anchor pool: entry or record path[t]) and belongs at index t + 1. path[] increases
 * (a parent's index is below its child's) and path[t] >= t + 1, so in t order no move overwrites
 * a node a later move still reads: a destination t + 1 is either the node's own place or a place
 * a node already moved out of. The threads of a work item split the bytes of each move: `c0` and
 * every `cstep`-th unit, one unit a 16-byte chunk of a K|V row, an element of a record, or a
 * channel of a conv window. A K|V row is whole 32-bit words; the words past its last whole chunk
 * (an int8 cache's two f16 scales) go with the caller whose chunk set the next chunk would be in.
 * Each caller keeps one unit set across every t, so its reads and writes stay in order. */
RAD_ADV_FN void adv_compact(const AdvanceArgs& a, int i, int p, int l, int h, int c0, int cstep) {
    /* Only a row that sampled in this step: ADV_ACCEPT just wrote its slot. Any other row's slot
     * may hold a path from an earlier request that used the same slot. */
    const int32_t* rows = adv_i32(a, a.row_off);
    if (rows[2 * a.row_pitch + i] < 0) return;
    const StepSlot& S = a.st[adv_i32(a, a.sid_off)[i]];
    const int32_t np = S.npath < S.acc ? S.npath : S.acc;
    if (np <= 0) return;
    const AdvPool& P = a.pool[p];
    if (!P.base || l >= P.n_layers || h >= P.n_head) return;
    const AdvGroup& e = reinterpret_cast<const AdvGroup*>(a.slab + a.grp_off)[P.grp];
    char* lay = P.base + (int64_t)l * P.layer_stride;

    if (P.kind == ADV_POOL_PAGED) {
        if (!e.paged) return;
        const int32_t base = S.head - S.acc;
        const int32_t bs = e.block_size;
        const int32_t chunks = P.row_bytes / 16, tail = P.row_bytes % 16 / 4;
        const bool tails = tail > 0 && chunks % cstep == c0;
        for (int32_t t = 0; t < np; ++t) {
            const int32_t src = base + S.path[t], dst = base + t + 1;
            if (src == dst) continue;
            const int32_t ss = adv_slot(a, e, i, src), ds = adv_slot(a, e, i, dst);
            if (ss < 0 || ds < 0) continue;
            const uint32_t* from = reinterpret_cast<const uint32_t*>(
                lay + (((int64_t)(ss / bs) * P.n_head + h) * bs + ss % bs) * P.row_bytes);
            uint32_t* to = reinterpret_cast<uint32_t*>(
                lay + (((int64_t)(ds / bs) * P.n_head + h) * bs + ds % bs) * P.row_bytes);
            for (int32_t c = c0; c < chunks; c += cstep) {
                const uint32_t v0 = from[4 * c], v1 = from[4 * c + 1], v2 = from[4 * c + 2],
                               v3 = from[4 * c + 3];
                to[4 * c] = v0; to[4 * c + 1] = v1; to[4 * c + 2] = v2; to[4 * c + 3] = v3;
            }
            if (tails)
                for (int32_t j = 0; j < tail; ++j) to[4 * chunks + j] = from[4 * chunks + j];
        }
        return;
    }

    /* A state group: the row's slot is every token's slot mapping (BatchBuilder stages one per
     * sequence; ADV_TRUNK rewrites paged groups' only). */
    if (e.paged) return;
    const int32_t k = adv_i32(a, a.cu_off)[i];
    const int32_t slot = adv_i32(a, e.slot_off)[k];
    if (slot < 0) return;

    if (P.kind == ADV_POOL_CONV) {
        /* Work item h: channels [h * kAdvConvChunk, +kAdvConvChunk), a thread per channel. */
        const int32_t ch0 = h * kAdvConvChunk;
        for (int32_t c = ch0 + c0; c < ch0 + kAdvConvChunk && c < P.n_chan; c += cstep) {
            char* chan = lay + ((int64_t)slot * P.n_chan + c) * P.n_ent * P.row_bytes;
            for (int32_t t = 0; t < np; ++t) {
                const int32_t src = P.hist + S.path[t], dst = P.hist + t + 1;
                if (src == dst || src >= P.n_ent || dst >= P.n_ent) continue;
                if (P.row_bytes == 2)
                    reinterpret_cast<uint16_t*>(chan)[dst] = reinterpret_cast<const uint16_t*>(chan)[src];
                else if (P.row_bytes == 4)
                    reinterpret_cast<uint32_t*>(chan)[dst] = reinterpret_cast<const uint32_t*>(chan)[src];
                else
                    for (int32_t b = 0; b < P.row_bytes; ++b)
                        chan[dst * P.row_bytes + b] = chan[src * P.row_bytes + b];
            }
        }
        return;
    }

    if (P.kind == ADV_POOL_ANCHOR) {
        /* Head h's block of the factor copy; a record is rec_elems elements, a thread per
         * element. Records past the block's capacity are the kernel's to refuse; the move is
         * bounded by the head's block. */
        char* blk = lay + (((int64_t)(slot + P.copy_off) * P.slot_elems + (int64_t)h * P.head_elems)
                           * P.row_bytes);
        for (int32_t t = 0; t < np; ++t) {
            const int64_t src = (int64_t)S.path[t] * P.rec_elems, dst = (int64_t)(t + 1) * P.rec_elems;
            if (src == dst || src + P.rec_elems > P.head_elems || dst + P.rec_elems > P.head_elems)
                continue;
            if (P.row_bytes == 4) {
                const uint32_t* from = reinterpret_cast<const uint32_t*>(blk) + src;
                uint32_t* to = reinterpret_cast<uint32_t*>(blk) + dst;
                for (int32_t c = c0; c < P.rec_elems; c += cstep) to[c] = from[c];
            } else if (P.row_bytes == 2) {
                const uint16_t* from = reinterpret_cast<const uint16_t*>(blk) + src;
                uint16_t* to = reinterpret_cast<uint16_t*>(blk) + dst;
                for (int32_t c = c0; c < P.rec_elems; c += cstep) to[c] = from[c];
            }
        }
        return;
    }

    if (P.kind == ADV_POOL_QSA_TAIL) {
        const int32_t base = S.head - S.acc;
        const int32_t ring = P.n_ent;
        const int32_t dim  = P.n_chan;
        uint16_t* st = reinterpret_cast<uint16_t*>(lay) + (int64_t)slot * P.slot_elems;
        for (int32_t t = 0; t < np; ++t) {
            const int32_t src = (base + S.path[t]) % ring;
            const int32_t dst = (base + t + 1) % ring;
            if (src == dst) continue;
            const uint16_t* from = st + (int64_t)src * dim;
            uint16_t* to         = st + (int64_t)dst * dim;
            for (int32_t c = c0; c < dim; c += cstep) to[c] = from[c];
        }
        return;
    }
}

/* The (pool, layer, head) of ADV_COMPACT's work item `w`, counting every pool's layers x heads in
 * order; false past the last. */
RAD_ADV_FN bool adv_compact_item(const AdvanceArgs& a, int w, int* p, int* l, int* h) {
    for (int q = 0; q < a.n_pool; ++q) {
        const int n = a.pool[q].n_layers * a.pool[q].n_head;
        if (w < n) { *p = q; *l = w / a.pool[q].n_head; *h = w % a.pool[q].n_head; return true; }
        w -= n;
    }
    return false;
}

RAD_ADV_FN int adv_compact_items(const AdvanceArgs& a) {
    int n = 0;
    for (int q = 0; q < a.n_pool; ++q) n += a.pool[q].n_layers * a.pool[q].n_head;
    return n;
}

/* GPU-side sampler & coupled-draw preparation (ADV_SAMPLE_PREP): writes DeviceSampleParams,
 * RadMtpCoupleState, traversal links, and optionally the next draft's RadMtpCoupleDraw::base
 * directly from StepSlot + mtp_couple_state with zero CPU involvement and zero H2D uploads. */
RAD_ADV_FN void adv_sample_prep_row(const SamplePrepArgs& a, int i) {
    if (!a.slab || !a.st || !a.meta || !a.params_tpl || !a.dst_params) return;
    const int32_t* rows = reinterpret_cast<const int32_t*>(a.slab + a.row_off);
    const int32_t  rout = rows[2 * a.row_pitch + i];
    const int32_t  aux  = rows[3 * a.row_pitch + i];
    if (rout < 0) return;

    const int32_t slot = reinterpret_cast<const int32_t*>(a.slab + a.sid_off)[i];
    StepSlot& S = a.st[slot];
    const AdvSampleMeta& m = a.meta[i];
    S.prompt_len = m.prompt_len;
    S.stop_pos   = m.stop_pos;
    if (m.init_slot) S.done = 0;

    int64_t n_out = (int64_t)S.ctx - (int64_t)m.prompt_len + 1;
    if (n_out < 0) n_out = 0;

    const int32_t n_spec = aux < 0 ? 0 : (aux > RAD_SCHED_MAX_SPEC ? RAD_SCHED_MAX_SPEC : aux);
    const bool is_tree = (n_spec > 0 && S.ntree >= n_spec);

    const RadSampleParams* tpl_p = reinterpret_cast<const RadSampleParams*>(a.params_tpl) + i;
    const uint64_t tpl_seed  = tpl_p->seed;
    const uint32_t tpl_flags = tpl_p->flags;
    RadSampleParams* dst_p = reinterpret_cast<RadSampleParams*>(a.dst_params);
    RadMtpCoupleState* dst_c = reinterpret_cast<RadMtpCoupleState*>(a.dst_couple);
    const RadMtpCoupleState* src_c = reinterpret_cast<const RadMtpCoupleState*>(a.couple_src);

    int32_t blk_len = 0;
    bool blk_open = (a.couple_blk != 0 && !is_tree);
    for (int32_t k = 0; k <= n_spec; ++k) {
        const int32_t row = rout + k;
        int32_t dk = k;
        if (is_tree) {
            dk = 0;
            for (int32_t u = k; u > 0; ++dk) {
                const int32_t pj = S.par[u - 1];
                u = (pj >= 0 && pj < u) ? pj : 0;
            }
        }
        __builtin_memcpy(&dst_p[row], tpl_p, sizeof(RadSampleParams));
        dst_p[row].pos = (uint64_t)(n_out + dk);

        if (a.dst_trav) {
            int32_t pk = -1;
            if (k > 0) {
                pk = k - 1;
                if (is_tree) {
                    const int32_t pj = S.par[k - 1];
                    if (pj >= 0 && pj < k) pk = pj;
                }
            }
            a.dst_trav[2 * row]     = pk < 0 ? -1 : (rout + pk);
            a.dst_trav[2 * row + 1] = k > 0 ? S.tok[k] : 0;
        }

        if (dst_c) {
            bool bound = false;
            if (src_c && m.draft_idx >= 0 && k < n_spec && !is_tree && !S.done &&
                !(tpl_flags & RAD_SP_GREEDY)) {
                const RadMtpCoupleState& c = src_c[(int64_t)k * a.couple_stride + m.draft_idx];
                if (c.status == 1 && c.draw.seed == tpl_seed && c.draw.card == slot &&
                    c.round == k + 1 && c.x == S.tok[1 + k] &&
                    rad_mtp_couple_state_valid(c, a.n_vocab)) {
                    __builtin_memcpy(&dst_c[row], &c, sizeof(RadMtpCoupleState));
                    dst_c[row].pos  = rad_mtp_couple_verify_pos((uint64_t)n_out, k + 1);
                    dst_c[row].blk  = 0;
                    dst_c[row].pad_ = 0;
                    bound = true;
                }
            }
            if (!bound) {
                __builtin_memset(&dst_c[row], 0, sizeof(RadMtpCoupleState));
            }
            if (blk_open) {
                if (bound && k == blk_len) ++blk_len;
                else blk_open = false;
            }
        }
    }
    if (dst_c && a.couple_blk && !is_tree && blk_len > 0) {
        for (int32_t k = 0; k < blk_len; ++k) dst_c[rout + k].blk = blk_len;
    }

    if (a.update_draws && a.couple_draws && m.draft_idx >= 0) {
        RadMtpCoupleDraw* draws = reinterpret_cast<RadMtpCoupleDraw*>(a.couple_draws);
        draws[m.draft_idx].base = (uint64_t)n_out;
    }
}

}  /* namespace rad */
