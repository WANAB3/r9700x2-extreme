/* engine_draft.cpp -- the two drafter drivers (spec §10).
 *
 * A draft head runs as extra passes after the trunk step. SERIAL runs `depth` dependent passes;
 * BLOCK runs a context pass, then one pass that fills the whole block. The architecture plugin
 * declares which (rad_declare_drafter); nothing here depends on the model.
 */
#include "engine_priv.h"

#include "sample/mtp_couple_evidence.h"
#include "sched/mtp_couple_bind.h"
#include "sched/mtp_couple_plan.h"
#include "sched/scheduler.h"
#include "device/device.h"
#include "rad_gdn_anchor.h"
#include "../plugin/spechub/rad_mtp_rrs.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>


namespace rad {

/* ------------------------------------------------------------------ the card's step state */
/* Every rank's zeroed StepSlots and sorted end-of-generation ids, and the pinned host copy of rank
 * 0's slots the step reads back. Allocated once at start, so the step path never allocates. */
int Engine::step_state_init() {
    std::vector<int32_t> eog;
    if (vocab_) eog = vocab_->eog();
    std::sort(eog.begin(), eog.end());
    eog.erase(std::unique(eog.begin(), eog.end()), eog.end());
    /* Scheduler::ends_every_request reads the same ids. */
    sched_.set_eog(eog);
    const int64_t n_slot = cfg_.max_seqs > 0 ? cfg_.max_seqs : 1;
    const int64_t slot_bytes = n_slot * (int64_t)sizeof(StepSlot);
    ahead_sample_on_ = true;
    if (const char* e = std::getenv("RADIANCE_AHEAD_SAMPLE"); e && std::strcmp(e, "0") == 0)
        ahead_sample_on_ = false;
    ahead_sampled_ = false;
    ahead_draws_prepped_ = false;
    skip_next_accept_ = false;
    skip_next_couple_upload_ = false;
    ahead_sample_steps_ = 0;
    const int64_t tpl_bytes  = n_slot * (int64_t)sizeof(RadSampleParams);
    const int64_t meta_bytes = n_slot * (int64_t)sizeof(AdvSampleMeta);
    for (auto& rk : ranks_) {
        RAD_TRY(rad_dev_set(rk->device));
        rk->step_slots = static_cast<StepSlot*>(rad_dev_alloc(slot_bytes, RAD_MEM_DEVICE));
        rk->n_eog = (int32_t)eog.size();
        rk->eog = static_cast<int32_t*>(
            rad_dev_alloc(std::max<int64_t>(1, (int64_t)eog.size()) * 4, RAD_MEM_DEVICE));
        rk->ahead_tpl_dev  = static_cast<RadSampleParams*>(rad_dev_alloc(tpl_bytes, RAD_MEM_DEVICE));
        rk->ahead_meta_dev = static_cast<AdvSampleMeta*>(rad_dev_alloc(meta_bytes, RAD_MEM_DEVICE));
        for (int b = 0; b < 2; ++b) {
            rk->ahead_tpl_stage[b]  = static_cast<RadSampleParams*>(rad_dev_alloc(tpl_bytes, RAD_MEM_HOST_PINNED));
            rk->ahead_meta_stage[b] = static_cast<AdvSampleMeta*>(rad_dev_alloc(meta_bytes, RAD_MEM_HOST_PINNED));
        }
        rk->ahead_stage_wr = 0;
        rk->ahead_tpl_cache.clear();
        rk->ahead_meta_cache.clear();
        if (!rk->step_slots || !rk->eog || !rk->ahead_tpl_dev || !rk->ahead_meta_dev ||
            !rk->ahead_tpl_stage[0] || !rk->ahead_tpl_stage[1] ||
            !rk->ahead_meta_stage[0] || !rk->ahead_meta_stage[1]) {
            RAD_ERR("step state: no device memory for %lld slot(s) on card %d",
                    (long long)n_slot, rk->device);
            return RAD_E_NOMEM;
        }
        RAD_TRY(rad_memset_async(rk->step_slots, 0, slot_bytes, rk->ctx.stream()));
        if (!eog.empty())
            RAD_TRY(rad_memcpy_async(rk->eog, eog.data(), (int64_t)eog.size() * 4,
                                     rk->ctx.stream()));
        RAD_TRY(rad_stream_sync(rk->ctx.stream()));
    }
    if (!ranks_.empty()) RAD_TRY(rad_dev_set(ranks_[0]->device));
    slots_host_ = static_cast<StepSlot*>(rad_dev_alloc(slot_bytes, RAD_MEM_HOST_PINNED));
    if (!slots_host_) return RAD_E_NOMEM;

    /* --draft-coupling: the head's two planes, found by name in the declared program, and the
     * pinned staging beside them. A program without them is refused rather than served
     * uncoupled. */
    mtp_couple_ = cfg_.draft_coupling;
    if (cfg_.draft_verify_traversal && !mtp_couple_) {
        RAD_ERR("--draft-verify traversal requires --draft-coupling on: the walk needs the draft's "
                "law Q, which only a coupled draft carries");
        return RAD_E_INVAL;
    }
    if (mtp_couple_) {
        /* Coupling is defined on a linear chain of drafts: a serial head's rounds, or a block
         * drafter whose walk samples each position in turn (DFlash2, dflash_couple_propose), its
         * position l standing for round l + 1. Either way one draw a drafting row and one state a
         * (round, row). */
        if ((drafter_.kind != RAD_DRAFT_SERIAL && drafter_.kind != RAD_DRAFT_BLOCK) ||
            drafter_.depth <= 0) {
            RAD_ERR("--draft-coupling on requires a linear draft chain (a serial head or a block "
                    "drafter with a coupled walk, depth > 0); this model declares drafter '%s' "
                    "kind %d depth %d, which has no per-round draw to couple",
                    drafter_.name ? drafter_.name : "(none)", drafter_.kind, drafter_.depth);
            return RAD_E_UNSUPPORTED;
        }
        const Program& prog = ranks_[0]->program;
        /* By name in each rank's own program: handles index the program that declared them
         * (advance_all), and the draws are staged on every rank. */
        couple_draws_rank_.assign(ranks_.size(), 0);
        couple_state_rank_.assign(ranks_.size(), 0);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const Program& pr = ranks_[r]->program;
            for (size_t i = 0; i < pr.buffers.size(); ++i) {
                const std::string& name = pr.buffers[i].name;
                auto ends = [&](const char* suffix) {
                    const size_t n = std::strlen(suffix);
                    return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
                };
                if (ends("mtp_couple_draws")) couple_draws_rank_[r] = (rad_buf)i;
                if (ends("mtp_couple_state")) {
                    couple_state_rank_[r] = (rad_buf)i;
                    if (r == 0) couple_state_buf_ = (rad_buf)i;
                }
            }
        }
        bool all_draws = true;
        for (rad_buf h : couple_draws_rank_) all_draws = all_draws && h;
        if (!all_draws || !couple_state_buf_) {
            RAD_ERR("--draft-coupling on, but the architecture declared no coupled MTP planes; "
                    "this model's drafter cannot couple");
            return RAD_E_STATE;
        }
        const RadBufDecl& sd = prog.buffers[couple_state_buf_].decl;
        if (sd.rank != 3 || sd.shape[2] != (int64_t)RAD_MTP_COUPLE_STATE_WORDS ||
            sd.shape[0] < (int64_t)drafter_.depth || sd.shape[1] < n_slot) {
            RAD_ERR("--draft-coupling: 'mtp_couple_state' is not the [rounds, rows>=%lld, %d]-word "
                    "plane the coupling reads", (long long)n_slot, (int)RAD_MTP_COUPLE_STATE_WORDS);
            return RAD_E_STATE;
        }
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const RadBufDecl& dd = ranks_[r]->program.buffers[couple_draws_rank_[r]].decl;
            if (dd.rank < 1 || dd.shape[0] < n_slot) {
                RAD_ERR("--draft-coupling: rank %zu 'mtp_couple_draws' has %lld rows, need >= %lld",
                        r, (long long)(dd.rank >= 1 ? dd.shape[0] : 0), (long long)n_slot);
                return RAD_E_STATE;
            }
        }
        couple_rows_ = sd.shape[1];
        couple_planes_ = sd.shape[0];
        /* One entry per card slot, indexed by StepEntry::card as slots_host_ is. */
        couple_by_card_.assign((size_t)n_slot, RadMtpCoupleDraw{});
        couple_draw_stage_ = static_cast<RadMtpCoupleDraw*>(
            rad_dev_alloc(n_slot * (int64_t)sizeof(RadMtpCoupleDraw), RAD_MEM_HOST_PINNED));
        couple_readback_ = static_cast<RadMtpCoupleState*>(rad_dev_alloc(
            (int64_t)drafter_.depth * couple_rows_ * (int64_t)sizeof(RadMtpCoupleState),
            RAD_MEM_HOST_PINNED));
        if (!couple_draw_stage_ || !couple_readback_) return RAD_E_NOMEM;
        couple_copy_ev_.assign(ranks_.size(), nullptr);
        couple_copy_armed_.assign(ranks_.size(), 0);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RAD_TRY(rad_dev_set(ranks_[r]->device));
            RAD_TRY(rad_event_create_as(&couple_copy_ev_[r], RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
        }
        RAD_TRY(rad_dev_set(ranks_[0]->device));
        if (drafter_.kind == RAD_DRAFT_BLOCK)
            RAD_INFO("DFlash coupled LIVE: %d position(s), x~Q along the candidate walk, maximal "
                     "coupling at the verify; fixed-seed tokens are NOT preserved", drafter_.depth);
        else
            RAD_INFO("MTP coupled LIVE: %d linear round(s), x~Q from the draft shortlist, "
                     "maximal coupling at the verify; fixed-seed tokens are NOT preserved",
                     drafter_.depth);
    }

    /* --draft-depth adaptive: the rule, the per-round readback of the chain's states and one host
     * event a round. Refused wherever the chain it stops does not exist, rather than served fixed. */
    depth_cfg_ = DraftDepthCfg{};
    if (cfg_.draft_depth_adaptive) {
        if (!mtp_couple_ || (drafter_.kind != RAD_DRAFT_SERIAL && drafter_.kind != RAD_DRAFT_BLOCK)) {
            RAD_ERR("--draft-depth adaptive needs a coupled serial or block draft head (--draft-coupling on); "
                    "this deployment's drafter is '%s'",
                    drafter_.name ? drafter_.name : "(none)");
            return RAD_E_INVAL;
        }
        /* --draft-window adaptive picks a window from the acceptance and the cost of the steps
         * before (sched/draft.h); this rule picks the depth inside the step from the head's laws.
         * Two controllers on one chain would fight over it. */
        if (cfg_.draft_window == DraftWindow::Adaptive) {
            RAD_ERR("--draft-depth adaptive and --draft-window adaptive both choose the chain's "
                    "depth; serve one of them");
            return RAD_E_INVAL;
        }
        depth_cfg_.on   = true;
        int head_cap = (int)std::min<int64_t>(drafter_.depth, couple_planes_);
        /* --draft-suffix widens the verify window (and the depth the plugin declares) past the head's
         * own rounds: the chain never goes deeper than the head's num-speculative-tokens. */
        if (cfg_.n_spec_head > 0) head_cap = std::min(head_cap, cfg_.n_spec_head);
        head_cap = std::min(head_cap, (int)RAD_MTP_COUPLE_MAX_ROUNDS);
        depth_cfg_.max  = cfg_.draft_depth_max > 0 ? std::min(head_cap, cfg_.draft_depth_max) : head_cap;
        depth_cfg_.max_greedy = cfg_.draft_depth_max_greedy > 0
                              ? std::min(head_cap, cfg_.draft_depth_max_greedy) : 0;
        depth_cfg_.min  = std::min(std::max(cfg_.draft_depth_min, 1), depth_cfg_.max);
        depth_cfg_.lag  = cfg_.draft_depth_lag;
        depth_cfg_.stat = cfg_.draft_depth_stat;
        depth_cfg_.stop = cfg_.draft_depth_stop;
        depth_cfg_.stop_greedy = cfg_.draft_depth_stop_greedy;
        depth_cfg_.lawless = std::min(3, depth_cfg_.max);
        /* --draft-depth-lawless N (1 .. RAD_MTP_COUPLE_MAX_ROUNDS): a coupled block drafter's row
         * with no law (such as every greedy row) verifies N of its drafts via
         * draft_depth_block_cut instead of all of them. 0: off. */
        df2_lawless_ = 0;
        if (cfg_.draft_depth_lawless > 0) {
            if (drafter_.kind == RAD_DRAFT_BLOCK && !tree_) {
                df2_lawless_ = cfg_.draft_depth_lawless;
                depth_cfg_.lawless = std::min(df2_lawless_, depth_cfg_.max);
            } else {
                RAD_WARN("--draft-depth-lawless is for a coupled block drafter with no tree; "
                         "this drafter ignores it");
            }
        }
        /* --draft-depth-load: the rule's tables (built in, or the configured lists) and the online
         * calibration that keeps them. */
        if (cfg_.draft_depth_load) {
            draft_depth_load_defaults(&depth_cfg_);
            depth_cfg_.load      = true;
            depth_load_on_       = true;
            depth_cfg_.load_from = std::max(1, cfg_.draft_depth_load_from);
            depth_cfg_.load_min  = std::min(std::max(cfg_.draft_depth_load_min, 1), depth_cfg_.max);
            depth_cfg_.late      = cfg_.draft_depth_load_late;
            depth_cfg_.late_lag  = 1;
            const int kN = DraftDepthCfg::kLoadSeqs, kJ = DraftDepthCfg::kJumps;
            /* a list by drafting rows 1 .. 8; a short one repeats its last number */
            auto by_rows = [&](const std::string& l, double* dst) {
                double v[DraftDepthCfg::kLoadSeqs];
                const int k = l.empty() ? 0 : draft_depth_parse_list(l.c_str(), v, kN, 0.0, 1000.0);
                for (int i = 0; i < kN && k > 0; ++i) dst[1 + i] = v[std::min(i, k - 1)];
                dst[0] = dst[1];
            };
            by_rows(cfg_.draft_depth_load_tok_ms, depth_cfg_.load_lam);
            by_rows(cfg_.draft_depth_load_row_ms, depth_cfg_.load_row_ms);
            by_rows(cfg_.draft_depth_load_round_ms, depth_cfg_.load_round_ms);
            if (!cfg_.draft_depth_load_jump_ms.empty()) {
                double v[DraftDepthCfg::kJumps] = {};
                const int k = draft_depth_parse_list(cfg_.draft_depth_load_jump_ms.c_str(), v, kJ, 0.0, 1000.0);
                for (int nn = 0; nn <= kN && k > 0; ++nn)
                    for (int j = 0; j < kJ; ++j) depth_cfg_.load_jump_ms[nn][j] = j < k ? v[j] : 0.0;
            }
            depth_online_on_ = cfg_.draft_depth_load_online;
            draft_depth_online_begin(depth_cfg_, &depth_online_);
            depth_pend_.assign((size_t)n_slot, DepthPend{});
            if (const char* e = std::getenv("RADIANCE_DEBUG_CONC_LOG"); e && *e) {
                depth_log_ = std::fopen(e, "w");
                if (depth_log_) std::setvbuf(depth_log_, nullptr, _IOFBF, 1 << 20);
            }
        }
        depth_rb_ = static_cast<RadMtpCoupleState*>(rad_dev_alloc(
            (int64_t)RAD_MTP_COUPLE_MAX_ROUNDS * couple_rows_ * (int64_t)sizeof(RadMtpCoupleState),
            RAD_MEM_HOST_PINNED));
        if (!depth_rb_) return RAD_E_NOMEM;
        depth_flags_ = static_cast<uint64_t*>(rad_dev_alloc(
            (int64_t)RAD_MTP_COUPLE_MAX_ROUNDS * (int64_t)sizeof(uint64_t), RAD_MEM_HOST_PINNED));
        if (!depth_flags_) return RAD_E_NOMEM;
        std::memset(depth_flags_, 0, (size_t)RAD_MTP_COUPLE_MAX_ROUNDS * sizeof(uint64_t));
        for (RadEvent& e : depth_ev_)
            if (!e) RAD_TRY(rad_event_create_as(&e, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
        depth_row_.assign((size_t)n_slot, DraftDepthRow{});
        depth_of_.assign((size_t)n_slot, 0);
        RAD_INFO("draft depth adaptive: 1..%d draft(s) a step, the chain goes on while the product of "
                 "the head's %s probabilities is >= %.3f (decided %d round(s) behind, %d round(s) "
                 "always run); a row with no law drafts %d",
                 depth_cfg_.max, depth_cfg_.stat == DRAFT_DEPTH_PATH ? "drawn-token" : "top",
                 depth_cfg_.stop, depth_cfg_.lag, depth_cfg_.min, depth_cfg_.lawless);
        if (depth_cfg_.load)
            RAD_INFO("draft depth load-aware: a step drafting for %d sequence(s) or more runs a round "
                     "for the rows whose expected accepted drafts pay their verify rows, the tile "
                     "they open and the round (%d round(s) always run; late choice of the verify's "
                     "rows %s); tables %s (at 8 sequences: %.3f tok/ms, a row %.3f ms, a round "
                     "%.3f ms, past %d/%d/%d/%d rows +%.2f/%.2f/%.2f/%.2f ms)",
                     depth_cfg_.load_from, depth_cfg_.load_min, depth_cfg_.late ? "on" : "off",
                     depth_online_on_ ? "calibrated online from these" : "static",
                     depth_cfg_.load_lam[8], depth_cfg_.load_row_ms[8], depth_cfg_.load_round_ms[8],
                     depth_cfg_.load_jump_at[0], depth_cfg_.load_jump_at[1], depth_cfg_.load_jump_at[2],
                     depth_cfg_.load_jump_at[3], depth_cfg_.load_jump_ms[8][0],
                     depth_cfg_.load_jump_ms[8][1], depth_cfg_.load_jump_ms[8][2],
                     depth_cfg_.load_jump_ms[8][3]);
    }

    RAD_TRY(rad_event_create_as(&step_end_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
    RAD_TRY(rad_event_create_as(&tok_end_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT | RAD_EVENT_NO_EPOCH));
    /* DSpark adaptive block-length cutoff (RADIANCE_DSPARK_CUTOFF > 0): strictly lossless
     * truncation of verified drafts K in [min_k..depth] from dspark_walk_keys_all top-1/top-2
     * margin-sigmoid confidence product. */
    dspark_cutoff_ = 0.0;
    dspark_temp_ = 1.0;
    dspark_min_k_ = 0;
    dspark_keys_buf_ = 0;
    std::memset(dspark_cut_hist_, 0, sizeof dspark_cut_hist_);
    if (drafter_.kind == RAD_DRAFT_BLOCK && !tree_ && !depth_cfg_.on) {
        if (const char* e = std::getenv("RADIANCE_DSPARK_CUTOFF"); e && *e) {
            const double v = std::atof(e);
            if (v > 0.0 && v <= 1.0) dspark_cutoff_ = v;
            else dspark_cutoff_ = 0.0;
        } else if (!ranks_.empty() && ranks_[0]->plan.dynamic) {
            /* Default on under dynamic expert tiering where extra verify rows stream experts over PCIe.
             * Keep at least K=1 draft (M=2) so DSpark work is never discarded on a K=0 fallback.
             * Set RADIANCE_DSPARK_CUTOFF=0 to disable or RADIANCE_DSPARK_CUTOFF_MIN=0 to allow K=0. */
            dspark_cutoff_ = 0.68;
            dspark_temp_ = 1.0;
            dspark_min_k_ = 1;
        }
        if (const char* e = std::getenv("RADIANCE_DSPARK_CUTOFF_TEMP"); e && *e) {
            const double v = std::atof(e);
            if (v > 0.05 && v <= 20.0) dspark_temp_ = v;
        }
        if (dspark_cutoff_ > 0.0 && drafter_.depth >= 1) dspark_min_k_ = 1;
        if (const char* e = std::getenv("RADIANCE_DSPARK_CUTOFF_MIN"); e && *e) {
            const int v = std::atoi(e);
            if (v >= 0 && v <= drafter_.depth) dspark_min_k_ = v;
        }
        if (dspark_cutoff_ > 0.0) {
            const Program& pr = ranks_[0]->program;
            for (size_t i = 0; i < pr.buffers.size(); ++i) {
                const std::string& nm = pr.buffers[i].name;
                const char* suf = "dspark_walk_keys_all";
                const size_t sn = std::strlen(suf);
                if (nm.size() >= sn && nm.compare(nm.size() - sn, sn, suf) == 0) {
                    dspark_keys_buf_ = (rad_buf)i;
                    break;
                }
            }
            if (dspark_keys_buf_) {
                const RadBufDecl& kd = pr.buffers[dspark_keys_buf_].decl;
                const int64_t blk = drafter_.block > 0 ? drafter_.block : drafter_.depth;
                if (kd.rank == 2 && blk > 0 && kd.shape[0] >= blk && (kd.shape[0] % blk) == 0 &&
                    kd.shape[1] >= 4 && (kd.shape[1] % 2) == 0) {
                    dspark_wseqs_ = kd.shape[0] / blk;
                    dspark_keys_cols_ = kd.shape[1] / 2;   /* 2 f32 per u64 = 2 * world u64s */
                    dspark_keys_bytes_ = kd.shape[0] * kd.shape[1] * (int64_t)sizeof(float);
                    dspark_keys_host_ = static_cast<uint64_t*>(
                        rad_dev_alloc(dspark_keys_bytes_, RAD_MEM_HOST_PINNED));
                    if (!dspark_keys_host_) return RAD_E_NOMEM;
                    RAD_TRY(rad_event_create_as(&dspark_ev_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
                    depth_of_.assign((size_t)n_slot, -1);
                    RAD_INFO("DSpark adaptive cutoff: K=%d..%lld while cum_sigmoid(margin/%.2f) >= %.3f "
                             "(buffer %lldx%lld f32, %lld B readback)",
                             dspark_min_k_, (long long)drafter_.depth, dspark_temp_, dspark_cutoff_,
                             (long long)kd.shape[0], (long long)kd.shape[1], (long long)dspark_keys_bytes_);
                } else {
                    dspark_keys_buf_ = 0;
                    dspark_cutoff_ = 0.0;
                }
            } else {
                RAD_WARN("RADIANCE_DSPARK_CUTOFF set but 'dspark_walk_keys_all' buffer not found (enable dspark-walk: on)");
                dspark_cutoff_ = 0.0;
            }
        }
    }
    if (serial_tree_) {
        const Program& p0 = ranks_[0]->program;
        for (size_t i = 0; i < p0.buffers.size(); ++i) {
            const std::string& nm = p0.buffers[i].name;
            auto ends = [&](const char* suf) {
                const size_t n = std::strlen(suf);
                return nm.size() >= n && nm.compare(nm.size() - n, n, suf) == 0;
            };
            if (ends("mtp_didx")) tree_didx_buf_ = (rad_buf)i;
            if (ends("mtp_dval")) tree_dval_buf_ = (rad_buf)i;
        }
        if (!tree_didx_buf_ || !tree_dval_buf_) {
            RAD_WARN("MTP tree: mtp_didx/mtp_dval buffers not found; disabling serial tree mode");
            serial_tree_ = false;
        } else {
            tree_didx_host_  = static_cast<int32_t*>(rad_dev_alloc(16 * 8 * 4, RAD_MEM_HOST_PINNED));
            tree_dval_host_  = static_cast<float*>(rad_dev_alloc(16 * 8 * 4, RAD_MEM_HOST_PINNED));
            tree_slot_stage_ = static_cast<StepSlot*>(rad_dev_alloc((int64_t)sizeof(StepSlot), RAD_MEM_HOST_PINNED));
            if (!tree_didx_host_ || !tree_dval_host_ || !tree_slot_stage_) return RAD_E_NOMEM;
            for (RadEvent& e : depth_ev_)
                if (!e) RAD_TRY(rad_event_create_as(&e, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
            RAD_INFO("MTP tree: serial batched tree drafter ready (mtp_didx=%u mtp_dval=%u coupling=%s trav=%s)",
                     (unsigned)tree_didx_buf_, (unsigned)tree_dval_buf_,
                     mtp_couple_ ? "on" : "off", cfg_.draft_verify_traversal ? "on" : "off");
        }
    }
    return RAD_OK;
}

void Engine::step_state_fini() {
    if (ahead_sample_steps_ > 0)
        RAD_INFO("ahead GPU sample-prep: %llu pipelined step(s) ran Verify+Sample+Accept on GPU "
                 "with zero CPU sampler staging", (unsigned long long)ahead_sample_steps_);
    for (auto& rk : ranks_) {
        (void)rad_dev_set(rk->device);
        if (rk->step_slots) rad_dev_free(rk->step_slots, RAD_MEM_DEVICE);
        if (rk->eog) rad_dev_free(rk->eog, RAD_MEM_DEVICE);
        if (rk->ahead_tpl_dev) rad_dev_free(rk->ahead_tpl_dev, RAD_MEM_DEVICE);
        if (rk->ahead_meta_dev) rad_dev_free(rk->ahead_meta_dev, RAD_MEM_DEVICE);
        for (int b = 0; b < 2; ++b) {
            if (rk->ahead_tpl_stage[b]) rad_dev_free(rk->ahead_tpl_stage[b], RAD_MEM_HOST_PINNED);
            if (rk->ahead_meta_stage[b]) rad_dev_free(rk->ahead_meta_stage[b], RAD_MEM_HOST_PINNED);
            rk->ahead_tpl_stage[b] = nullptr;
            rk->ahead_meta_stage[b] = nullptr;
        }
        rk->step_slots = nullptr;
        rk->eog = nullptr;
        rk->ahead_tpl_dev = nullptr;
        rk->ahead_meta_dev = nullptr;
        rk->ahead_tpl_cache.clear();
        rk->ahead_meta_cache.clear();
    }
    if (slots_host_) rad_dev_free(slots_host_, RAD_MEM_HOST_PINNED);
    slots_host_ = nullptr;
    if (couple_draw_stage_) rad_dev_free(couple_draw_stage_, RAD_MEM_HOST_PINNED);
    if (couple_readback_) rad_dev_free(couple_readback_, RAD_MEM_HOST_PINNED);
    couple_draw_stage_ = nullptr;
    couple_readback_ = nullptr;
    for (RadEvent& e : couple_copy_ev_) { if (e) rad_event_destroy(e); e = nullptr; }
    couple_copy_ev_.clear();
    couple_copy_armed_.clear();
    if (depth_rb_) rad_dev_free(depth_rb_, RAD_MEM_HOST_PINNED);
    depth_rb_ = nullptr;
    if (depth_flags_) rad_dev_free(depth_flags_, RAD_MEM_HOST_PINNED);
    depth_flags_ = nullptr;
    for (RadEvent& e : depth_ev_) { if (e) rad_event_destroy(e); e = nullptr; }
    if (depth_log_) std::fclose(depth_log_);
    depth_log_ = nullptr;
    if (dspark_cutoff_ > 0.0) {
        uint64_t tot = 0;
        for (int k = 0; k < 8; ++k) tot += dspark_cut_hist_[k];
        if (tot > 0) {
            RAD_INFO("DSpark adaptive cutoff stats (%llu steps, tau=%.3f min=%d): "
                     "K0=%llu K1=%llu K2=%llu K3=%llu K4=%llu K5=%llu",
                     (unsigned long long)tot, dspark_cutoff_, dspark_min_k_,
                     (unsigned long long)dspark_cut_hist_[0], (unsigned long long)dspark_cut_hist_[1],
                     (unsigned long long)dspark_cut_hist_[2], (unsigned long long)dspark_cut_hist_[3],
                     (unsigned long long)dspark_cut_hist_[4], (unsigned long long)dspark_cut_hist_[5]);
        }
    }
    if (dspark_keys_host_) rad_dev_free(dspark_keys_host_, RAD_MEM_HOST_PINNED);
    dspark_keys_host_ = nullptr;
    if (dspark_ev_) rad_event_destroy(dspark_ev_);
    dspark_ev_ = nullptr;
    dspark_keys_buf_ = 0;
    if (step_end_) rad_event_destroy(step_end_);
    step_end_ = nullptr;
    if (tok_end_) rad_event_destroy(tok_end_);
    tok_end_ = nullptr;
    if (tree_stats_.steps > 0 || tree_stats_.fast_chain > 0) {
        const double avg_n = tree_stats_.steps > 0 ? (double)tree_stats_.nodes_sum / (double)tree_stats_.steps : 0.0;
        const double avg_r = tree_stats_.steps > 0 ? (double)tree_stats_.rounds_sum / (double)tree_stats_.steps : 0.0;
        const double avg_a = tree_stats_.acc_steps > 0 ? (double)tree_stats_.acc_sum / (double)tree_stats_.acc_steps : 0.0;
        RAD_INFO("MTP tree (final): %llu tree step(s) (%llu branched), %llu fast-chain step(s); "
                 "avg %.2f draft nodes / %.2f rounds, avg %.3f accepted drafts (%llu verified)",
                 (unsigned long long)tree_stats_.steps, (unsigned long long)tree_stats_.branched,
                 (unsigned long long)tree_stats_.fast_chain, avg_n, avg_r, avg_a,
                 (unsigned long long)tree_stats_.acc_steps);
    }
    if (tree_didx_host_) { rad_dev_free(tree_didx_host_, RAD_MEM_HOST_PINNED); tree_didx_host_ = nullptr; }
    if (tree_dval_host_) { rad_dev_free(tree_dval_host_, RAD_MEM_HOST_PINNED); tree_dval_host_ = nullptr; }
    if (tree_slot_stage_) { rad_dev_free(tree_slot_stage_, RAD_MEM_HOST_PINNED); tree_slot_stage_ = nullptr; }
}

/* ------------------------------------------------------------------ the serial driver
 *
 * RAD_DRAFT_SERIAL: one head pass per drafted token after the trunk step (MTP, EAGLE, Medusa).
 * Round 1 consumes the sampled token and the hidden state of the position it came from, which
 * depends on how many drafts were accepted; it runs in the history pass, whose rows include that
 * position (RadBatch::draft_out_ids).
 *
 * The card, not the host, resolves those positions (sched/advance.h): behind the trunk's sampler
 * every rank runs the acceptance into its StepSlots, and an advance before each draft pass fills
 * in its positions and tokens. So the host issues the whole step (trunk, history, every round)
 * without waiting and reads back once after the last round, instead of idling the card for a
 * readback, commit and batch build per step.
 *
 * Each pass is an ordinary RadBatch through the same barrier and sampler chain; `draft_pass`
 * tells the plugin to run the head. Tokens go out through set_draft(), like prompt lookup's; a
 * sequence the head declined keeps n_draft 0, leaving it to the n-gram drafter.
 */
bool Engine::serial_drafting() const {
    return drafter_.kind == RAD_DRAFT_SERIAL && drafter_.depth > 0;
}

/* One advance on every rank against the scheduler's latest build, over its first `rows` rows
 * when given, else all. */
int Engine::advance_rank(int rank, int mode, int round, bool from_proposal, int rows) {
    Rank& rk = *ranks_[(size_t)rank];
    AdvanceArgs a = sched_.advance_args(rank);
    if (rows >= 0 && rows < a.n_seq) a.n_seq = rows;
    a.mode  = mode;
    a.round = round;
    a.st    = rk.step_slots;
    a.eog   = rk.eog;
    a.n_eog = rk.n_eog;
    if (from_proposal) {
        const RadDrafterDecl& dd = rk.program.drafter;
        a.src = static_cast<const int32_t*>(dd.proposal ? rk.ctx.buf_ptr(dd.proposal)
                                                        : rk.ctx.buf_ptr(rk.tok_buf));
        a.src_pitch = (dd.proposal && dd.proposal_pitch > 0) ? dd.proposal_pitch : 1;
        if (tree_ && mode == ADV_BTAKE) {
            const rad_buf par = rk.program.drafter_parents;
            a.par = static_cast<const int32_t*>(par ? rk.ctx.buf_ptr(par) : nullptr);
            if (!a.par) {
                RAD_ERR("drafter '%s': rank %d has no parents buffer", drafter_.name, rank);
                return RAD_E_STATE;
            }
        }
    } else {
        a.src = static_cast<const int32_t*>(rk.ctx.buf_ptr(rk.tok_buf));
    }
    if (!a.src || !a.st) {
        RAD_ERR("drafter '%s': rank %d has no %s to advance from", drafter_.name, rank,
                a.st ? "proposal buffer" : "step state");
        return RAD_E_STATE;
    }
    return step_advance(a, rk.ctx.stream());
}

int Engine::advance_all(int mode, int round, bool from_proposal, int rows) {
    for (size_t i = 0; i < ranks_.size(); ++i)
        RAD_TRY(advance_rank((int)i, mode, round, from_proposal, rows));
    return RAD_OK;
}

bool Engine::can_ahead_sample(const RadBatch* nb) {
    if (!ahead_sample_on_ || !nb || !sched_.next_open()) return false;
    if (embedding_ || cfg_.kld() || cfg_.calib() || !score_rows_.empty() || !think_exit_rows_.empty())
        return false;
    if (cvec_.is_cast() || serial_tree_used_) return false;
    if (block_drafting() && mtp_couple_) return false;
    if (serial_drafting() && serial_done_ <= 0) return false;
    static const bool has_verify_tol = [] {
        const char* e = std::getenv("RADIANCE_VERIFY_TOL");
        return e && std::atof(e) > 0.0;
    }();
    if (has_verify_tol) return false;

    const StepPlan& pn = sched_.plan_next();
    if (pn.e.empty() || (pn.spec_is_tree && !block_drafting())) return false;
    const int n_seq = (int)pn.e.size();
    if (n_seq > (int)(cfg_.max_seqs > 0 ? cfg_.max_seqs : 1)) return false;

    const Sampler& s0 = ranks_[0]->sampler;
    const bool vp = s0.is_vocab_parallel();
    Sampler::BurstPlan bp{};
    ahead_tpl_host_.resize((size_t)n_seq);
    ahead_meta_host_.resize((size_t)n_seq);
    ahead_draws_seq_.clear();
    ahead_draws_card_.clear();

    bool all_draws_match = mtp_couple_ && serial_rows_ == n_seq && couple_draw_stage_ != nullptr;
    for (int i = 0; i < n_seq; ++i) {
        const StepEntry& e = pn.e[(size_t)i];
        if (!e.produces_token || e.ckpt_slot >= 0 || !e.req || e.card < 0 || e.card >= cfg_.max_seqs) return false;
        const Request& r = *e.req;
        const SamplingParams& sp = r.sp;
        if (!s0.has_request(r.id)) return false;
        if (!sp.grammar.empty() || sp.grammar_program || sp.n_probs >= 0 || !sp.suppress_tokens.empty()) return false;
        if (sp.rep_penalty != 1.0f || sp.freq_penalty != 0.0f || sp.pres_penalty != 0.0f) return false;
        if (sp.dry_multiplier != 0.0f || sp.ngram_ban_n > 0) return false;
        if (sp.temp_last && !sp.greedy() && sp.temp != 1.0f) return false;
        if (sp.thinking_min_tokens > 0) return false;
        if (sp.thinking_budget >= 0) {
            const int64_t margin = 2 * (1 + std::max<int>(cfg_.n_spec, 1));
            if ((int64_t)r.output.size() + margin >= sp.thinking_budget) return false;
        }
        if (e.suffix || e.ngram) return false;

        int32_t di = -1;
        if (mtp_couple_ && serial_drafting()) {
            for (int j = 0; j < serial_rows_; ++j) {
                if (serial_row_[(size_t)j].seq == e.seq && serial_row_[(size_t)j].card == e.card) {
                    di = j;
                    break;
                }
            }
            if (!sp.greedy() && e.n_spec > 0 && di < 0) return false;
            if (all_draws_match) {
                if (di != i) {
                    all_draws_match = false;
                } else {
                    const RadMtpCoupleDraw& prev = couple_draw_stage_[i];
                    const uint32_t want_mode = sp.greedy() ? 0u : 1u;
                    if (prev.seq != e.seq || prev.card != e.card || prev.seed != sp.seed ||
                        prev.mode != want_mode)
                        all_draws_match = false;
                }
            }
        } else {
            all_draws_match = false;
        }

        RadSampleParams p{};
        std::memset(&p, 0, sizeof p);
        p.seed              = sp.seed;
        p.temp              = sp.temp;
        p.top_p             = sp.top_p;
        p.min_p             = sp.min_p;
        p.typical_p         = sp.typical_p;
        p.rep_penalty       = sp.rep_penalty;
        p.freq_penalty      = sp.freq_penalty;
        p.pres_penalty      = sp.pres_penalty;
        p.xtc_probability   = sp.xtc_probability;
        p.xtc_threshold     = sp.xtc_threshold;
        p.dry_multiplier    = sp.dry_multiplier;
        p.dry_base          = sp.dry_base;
        p.top_k             = sp.top_k;
        p.penalty_last_n    = sp.penalty_last_n;
        p.dry_allowed_length = sp.dry_allowed_length;
        p.dry_penalty_last_n = sp.dry_penalty_last_n;
        p.mask_row          = -1;
        if (sp.greedy()) {
            if (vp) p.top_k = 1;
            else    p.flags |= RAD_SP_GREEDY;
        }
        if (sp.xtc_probability > 0.0f) p.flags |= RAD_SP_XTC;
        ahead_tpl_host_[(size_t)i] = p;

        AdvSampleMeta m{};
        m.prompt_len = (int32_t)r.prompt.size();
        m.stop_pos   = (r.max_tokens > 0) ? (int32_t)(r.prompt.size() + r.max_tokens - 1) : 0;
        m.draft_idx  = di;
        m.init_slot  = 0;
        ahead_meta_host_[(size_t)i] = m;

        bp.n_rows += 1 + e.n_spec;
        if (p.flags & RAD_SP_GREEDY) {
            bp.any_greedy = true;
        } else {
            bp.any_chain = true;
            bp.any_temp |= (p.temp > 0.0f && p.temp != 1.0f);
            if (p.top_k != 1) {
                bp.any_topp |= (p.top_p > 0.0f && p.top_p < 1.0f);
                bp.any_minp |= (p.min_p > 0.0f);
                bp.any_typ  |= (p.typical_p > 0.0f && p.typical_p < 1.0f);
                bp.any_xtc  |= (p.flags & RAD_SP_XTC) != 0;
            }
            if (mtp_couple_ && s0.couple_on() && e.n_spec > 0 && di >= 0) {
                bp.any_couple = true;
                bp.any_trav  |= s0.trav_on();
            }
        }
    }
    if (bp.n_rows <= 0) return false;
    if (bp.any_couple) {
        if (!couple_evidence_) return false;
        if (couple_state_rank_.size() != ranks_.size()) return false;
        for (size_t r = 0; r < ranks_.size(); ++r)
            if (!couple_state_rank_[r]) return false;
    }
    ahead_bp_ = bp;
    ahead_n_seq_ = n_seq;
    ahead_draws_prepped_ = all_draws_match;
    if (all_draws_match) {
        ahead_draws_seq_.resize((size_t)n_seq);
        ahead_draws_card_.resize((size_t)n_seq);
        for (int i = 0; i < n_seq; ++i) {
            ahead_draws_seq_[(size_t)i]  = pn.e[(size_t)i].seq;
            ahead_draws_card_[(size_t)i] = pn.e[(size_t)i].card;
        }
    }
    return true;
}

int Engine::advance_sample_prep_rank(int rank, bool update_draws) {
    Rank& rk = *ranks_[(size_t)rank];
    const AdvanceArgs a = sched_.advance_args(rank);
    SamplePrepArgs sp{};
    sp.n_seq         = ahead_n_seq_;
    sp.row_pitch     = a.row_pitch;
    sp.couple_stride = (int32_t)couple_rows_;
    sp.couple_blk    = cfg_.draft_verify_block ? 1 : 0;
    sp.update_draws  = update_draws ? 1 : 0;
    sp.n_vocab       = meta_.n_vocab;
    sp.slab          = a.slab;
    sp.sid_off       = a.sid_off;
    sp.row_off       = a.row_off;
    sp.st            = rk.step_slots;
    sp.meta          = rk.ahead_meta_dev;
    sp.params_tpl    = rk.ahead_tpl_dev;
    sp.dst_params    = rk.sampler.dev_params(&rk.ctx);
    if (ahead_bp_.any_couple) {
        sp.dst_couple = rk.sampler.dev_couple(&rk.ctx);
        sp.couple_src = rk.ctx.buf_ptr(couple_state_rank_[(size_t)rank]);
        if (ahead_bp_.any_trav) sp.dst_trav = rk.sampler.dev_trav(&rk.ctx);
    }
    if (update_draws && (size_t)rank < couple_draws_rank_.size() && couple_draws_rank_[(size_t)rank])
        sp.couple_draws = rk.ctx.buf_ptr(couple_draws_rank_[(size_t)rank]);
    if (!sp.dst_params || !sp.st || !sp.slab) return RAD_E_STATE;
    return step_sample_prep(sp, rk.ctx.stream());
}

/* ADV_COMPACT on every rank, against the scheduler's latest build (the tree step just accepted):
 * the accepted paths' K and V into place in every paged group, and the accepted paths' conv
 * window entries and anchor replay records to the front of every recurrent group's window and
 * factor block (AdvPoolKind), so the next step's `num_accepted` names a prefix again. Each rank's
 * pools are its own. */
int Engine::tree_compact(int rows) {
    for (size_t i = 0; i < ranks_.size(); ++i) {
        Rank& rk = *ranks_[i];
        AdvanceArgs a = sched_.advance_args((int)i);
        if (rows >= 0 && rows < a.n_seq) a.n_seq = rows;
        a.mode = 0;
        a.st   = rk.step_slots;
        const Program& p = rk.program;
        for (size_t g = 1; g < p.kv_groups.size() && (int)g < a.n_groups; ++g) {
            const RadKVGroupDecl& d = p.kv_groups[g].decl;
            const int kind = d.kind;
            if (kind != RAD_KV_FULL && kind != RAD_KV_WINDOW && kind != RAD_KV_CONV &&
                kind != RAD_KV_LINEAR)
                continue;
            const KVPoolBinding* b = rk.ctx.kv_binding((uint32_t)g);
            if (!b || !b->base) continue;   /* a zero group on this rank */
            const int bits = rad_dtype_bits(b->dtype);
            int32_t layers = 0;
            for (int32_t s : b->layer_slot) layers += s >= 0;
            if (a.n_pool >= kAdvMaxPools) {
                RAD_ERR("speculation: more than %d KV groups for a tree's acceptance",
                        (int)kAdvMaxPools);
                return RAD_E_UNSUPPORTED;
            }
            AdvPool q{};
            q.base         = static_cast<char*>(b->base);
            q.layer_stride = b->layer_stride;
            q.n_layers     = layers;
            q.grp          = (int32_t)g;
            if (kind == RAD_KV_FULL || kind == RAD_KV_WINDOW) {
                /* QSA compressed block keys hold one 4-token block per page and are rebuilt from
                 * the compacted tail on the next step, not compacted as per-token K/V rows. */
                if (p.kv_groups[g].name.find("qsa_bkey") != std::string::npos) continue;
                if (b->rank != 4) continue;
                const int64_t row = bits > 0 ? b->shape[3] * bits / 8 : 0;
                if (row <= 0 || row % 4 || (bits != 8 && bits != 16 && bits != 32) ||
                    (b->bytes && (int64_t)layers * b->layer_stride > b->bytes)) {
                    RAD_ERR("speculation: KV group %zu's cache (%s, %lld-byte rows) is not one a "
                            "tree's acceptance can move", g, rad_dtype_name(b->dtype),
                            (long long)row);
                    return RAD_E_UNSUPPORTED;
                }
                q.kind      = ADV_POOL_PAGED;
                q.n_head    = (int32_t)b->shape[1];
                q.row_bytes = (int32_t)row;
            } else if (kind == RAD_KV_CONV) {
                /* The rolling window (docs/OPS.md, gdn_conv_update): conv_width - 2 entries of
                 * history, then one per row of the step. */
                if (b->rank != 3 || d.conv_width < 2 || (bits != 16 && bits != 32)) {
                    RAD_ERR("speculation: conv group %zu's window (%s, width %lld) is not one a "
                            "tree's acceptance can move", g, rad_dtype_name(b->dtype),
                            (long long)d.conv_width);
                    return RAD_E_UNSUPPORTED;
                }
                q.kind      = ADV_POOL_CONV;
                q.row_bytes = bits / 8;
                q.hist      = (int32_t)(d.conv_width - 2);
                q.n_chan    = (int32_t)b->shape[1];
                q.n_ent     = (int32_t)b->shape[2];
                q.n_head    = (int32_t)((b->shape[1] + kAdvConvChunk - 1) / kAdvConvChunk);
            } else {
                /* A recurrent state under the anchor form (two copies: the state and the replay
                 * records, abi/rad_gdn_anchor.h), or QSA's raw-key tail ring (1 copy, [slots, 1, ring, dim]). */
                const KVGroupPlan* pl = rk.kv.plan((int32_t)g);
                if (pl && pl->state_copies == 1 &&
                    p.kv_groups[g].name.find("qsa_tail") != std::string::npos &&
                    b->rank == 4 && b->shape[1] == 1 && b->shape[2] > 1 && b->shape[3] > 0 && bits == 16) {
                    q.kind       = ADV_POOL_QSA_TAIL;
                    q.row_bytes  = 2;
                    q.n_head     = 1;
                    q.n_ent      = (int32_t)b->shape[2];
                    q.n_chan     = (int32_t)b->shape[3];
                    q.slot_elems = b->shape[2] * b->shape[3];
                    a.pool[a.n_pool++] = q;
                    continue;
                }
                if (!pl || pl->state_copies != 2) continue;
                if (b->rank != 4 || (bits != 16 && bits != 32)) {
                    RAD_ERR("speculation: state group %zu (%s, rank %u) is not one a tree's "
                            "acceptance can move", g, rad_dtype_name(b->dtype), b->rank);
                    return RAD_E_UNSUPPORTED;
                }
                const int64_t H = b->shape[1], V = b->shape[2], K = b->shape[3];
                q.kind       = ADV_POOL_ANCHOR;
                q.row_bytes  = bits / 8;
                q.n_head     = (int32_t)H;
                q.copy_off   = (int32_t)pl->n_seq_states();
                q.rec_elems  = (p.kv_groups[g].name.find("gdp_state") != std::string::npos)
                               ? 584
                               : (int32_t)rad_gdn_anchor_fstr(K, V);
                q.head_elems = V * K;
                q.slot_elems = H * V * K;
            }
            a.pool[a.n_pool++] = q;
        }
        RAD_TRY(step_compact(a, rk.ctx.stream()));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ --draft-depth adaptive
 *
 * The chain's depth is decided while it is drafted (sched/draft_depth.h), so the rounds cannot all
 * be queued behind the step as a fixed chain's are: round j is issued once the statistic of round
 * j - 1 - lag is known. That costs the host one tiny readback a round (the round's state rows of
 * the drafting sequences, rank 0's copy; every rank holds the same) and a wait for it. With lag 1
 * the card is running round j - 1 meanwhile, so nothing idles as long as the host answers within a
 * round (about 0.5 ms; reading the row and issuing a recorded pass takes about 0.1 ms). The next
 * verify is issued the same way, right after the chain's last decision, with exactly the rows the
 * chain has (Engine::issue_ahead): each row count is its own recorded pass.
 *
 * The commit of the step in flight moves behind those decisions (the step loop collects after
 * issue_ahead), so its tokens are streamed up to the chain's rounds later than with a fixed chain;
 * the card is not held up by that. */
int Engine::depth_row_nodes(int i) const {
    if (serial_tree_used_ && i == 0) return serial_tree_nodes_;
    if (!depth_cfg_.on) return serial_done_;
    if (i < 0 || (size_t)i >= depth_of_.size()) return 0;
    return depth_of_[(size_t)i];
}

/* Behind the pass of round `round`: its state rows of the `n` drafting sequences to the host, and
 * the event the driver waits on. */
int Engine::depth_readback_issue(int round, int n) {
    if (round < 1 || round > (int)RAD_MTP_COUPLE_MAX_ROUNDS || round > (int)couple_planes_ || n <= 0)
        return RAD_OK;
    Rank& r0 = *ranks_[0];
    const char* state = static_cast<const char*>(r0.ctx.buf_ptr(couple_state_buf_));
    if (!state) return RAD_E_STATE;
    const int64_t plane = couple_rows_ * (int64_t)sizeof(RadMtpCoupleState);
    if (depth_flags_ && !device_is_host() && rad_dev_chain_enabled()) {
        DepthReadbackArgs da{};
        da.src   = reinterpret_cast<const uint32_t*>(state + (int64_t)(round - 1) * plane);
        da.dst   = reinterpret_cast<uint32_t*>(depth_rb_ + (int64_t)(round - 1) * couple_rows_);
        da.flag  = depth_flags_ + (round - 1);
        da.seq   = depth_seq_;
        da.n_u32 = (int32_t)((int64_t)n * (int64_t)sizeof(RadMtpCoupleState) / 4);
        RAD_TRY(depth_readback(da, r0.ctx.stream()));
    } else {
        RAD_TRY(rad_memcpy_async(depth_rb_ + (int64_t)(round - 1) * couple_rows_,
                                 state + (int64_t)(round - 1) * plane,
                                 (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), r0.ctx.stream()));
        RAD_TRY(rad_event_record(depth_ev_[round - 1], r0.ctx.stream()));
    }
    depth_issued_[round - 1] = true;
    return RAD_OK;
}

void Engine::early_push_prefill(StepOut& so) {
    if (!so.early || !so.rb || so.n_rows <= 0 || !so.early_pushed.empty()) return;
    sched_.early_push_prefill(so.rb, so.n_rows, so.first_row.data(),
                              (int)so.first_row.size(),
                              &so.early_pushed, &so.early_overflow);
}

/* Waits for the statistics of every round up to `round` and feeds them to the rows. A round whose
 * readback was never issued (its pass did not run) leaves the rows without a law. */
int Engine::depth_observe_upto(int round, int n, StepOut& so) {
    while (depth_seen_ < round) {
        const int r = depth_seen_ + 1;
        const bool have = r <= (int)RAD_MTP_COUPLE_MAX_ROUNDS && depth_issued_[r - 1];
        if (have) {
            const bool use_flag = depth_flags_ && !device_is_host() && rad_dev_chain_enabled();
            const auto t0 = std::chrono::steady_clock::now();
            int q = 0;
            if (use_flag) {
                const uint64_t* fl = depth_flags_ + (r - 1);
                q = (__atomic_load_n(fl, __ATOMIC_ACQUIRE) >= depth_seq_) ? 1 : 0;
                if (q == 0) {
                    if (so.early && depth_seen_ == 0) {
                        if (!so.tok_synced) {
                            RAD_TRY(rad_event_sync(tok_end_));
                            so.tok_synced = true;
                        }
                        early_push_prefill(so);
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    bool blocked = false;
                    for (uint32_t spin = 0;; ++spin) {
                        if (__atomic_load_n(fl, __ATOMIC_ACQUIRE) >= depth_seq_) { q = 1; break; }
                        if ((spin & 255u) == 255u &&
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1)
                                    .count() > 250000.0) {
                            blocked = true;
                            break;
                        }
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#endif
                    }
                    if (blocked) {
                        ++depth_stats_.blocked;
                        RAD_TRY(rad_stream_sync(ranks_[0]->ctx.stream()));
                        q = 1;
                    }
                    ++depth_stats_.waits;
                } else {
                    if (so.early && depth_seen_ == 0) {
                        so.tok_synced = true;
                        early_push_prefill(so);
                    }
                    ++depth_stats_.late;
                }
            } else {
                RadEvent ev = depth_ev_[r - 1];
                q = rad_event_query(ev);
                if (q < 0) return q;
                if (q == 0) {
                    if (so.early && depth_seen_ == 0) {
                        if (!so.tok_synced) {
                            RAD_TRY(rad_event_sync(tok_end_));
                            so.tok_synced = true;
                        }
                        early_push_prefill(so);
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    bool blocked = false;
                    for (uint32_t spin = 0;; ++spin) {
                        q = rad_event_query(ev);
                        if (q != 0) break;
                        if ((spin & 255u) == 255u &&
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1)
                                    .count() > (double)kDepthSpinUs) {
                            blocked = true;
                            break;
                        }
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#endif
                    }
                    if (q < 0) return q;
                    if (blocked) ++depth_stats_.blocked;
                    ++depth_stats_.waits;
                } else {
                    if (so.early && depth_seen_ == 0) {
                        so.tok_synced = true;
                        early_push_prefill(so);
                    }
                    ++depth_stats_.late;
                }
                RAD_TRY(rad_event_sync(ev));
            }
            const auto t2 = std::chrono::steady_clock::now();
            depth_stats_.wait_us += std::chrono::duration<double, std::micro>(t2 - t0).count();
            if (r == 1) {
                const double us = std::chrono::duration<double, std::micro>(t2 - depth_e1_).count();
                if (q == 1 && depth_last_ >= 1 && depth_last_ <= (int)RAD_MTP_COUPLE_MAX_ROUNDS &&
                    us > 0 && us < 30000.0) {
                    depth_stats_.cyc_us[depth_last_] += us;
                    ++depth_stats_.cyc_n[depth_last_];
                }
                depth_e1_ = t2;
            }
        }
        for (int i = 0; i < n; ++i) {
            DraftDepthRow& row = depth_row_[(size_t)i];
            double st = -1.0;
            if (have && !row.lawless) {
                const RadMtpCoupleState& cs = depth_rb_[(int64_t)(r - 1) * couple_rows_ + i];
                /* this step's draw for this row, or a stale plane: no law */
                if (!std::memcmp(&cs.draw, &couple_draw_stage_[(size_t)i], sizeof cs.draw))
                    st = draft_depth_stat_any(cs, r, depth_cfg_.stat);
            }
            draft_depth_observe(&row, r, st);
        }
        depth_seen_ = r;
    }
    return RAD_OK;
}

/* The adaptive chain's tuning line: the shares of each depth and what the host waits cost, then
 * by the drafts a step made, the card's cycle and the drafts its verify accepted. Logged every
 * 4096 drafting rows and at shutdown. */
void Engine::depth_log_stats(const char* when) {
    const DepthStats& ds = depth_stats_;
    if (!depth_cfg_.on || ds.rows == 0 || (depth_logged_ == ds.rows && !std::strcmp(when, "final"))) return;
    depth_logged_ = ds.rows;
    const int dmax = std::max(depth_cfg_.max, depth_cfg_.max_greedy);
    std::string h;
    for (int d2 = 1; d2 <= dmax; ++d2)
        h += fmt("%s%d:%.3f", d2 > 1 ? " " : "", d2, (double)ds.hist[d2] / (double)ds.rows);
    RAD_INFO("draft depth adaptive (%s): %llu drafting step(s), drafts/row %.3f, rounds/step %.3f, "
             "depth shares [%s], lawless rows %llu; host waits %llu (%.1f us each, %llu ended "
             "blocked), statistics already there %llu",
             when, (unsigned long long)ds.steps, (double)ds.drafts / (double)ds.rows,
             (double)ds.rounds / (double)ds.steps, h.c_str(), (unsigned long long)ds.lawless,
             (unsigned long long)ds.waits,
             ds.waits + ds.late ? ds.wait_us / (double)(ds.waits + ds.late) : 0.0,
             (unsigned long long)ds.blocked, (unsigned long long)ds.late);
    std::string by;
    for (int d2 = 1; d2 <= dmax; ++d2)
        by += fmt("%s%d: %.0f us (%llu), %.3f accepted (%llu)", d2 > 1 ? "; " : "", d2,
                 ds.cyc_n[d2] ? ds.cyc_us[d2] / (double)ds.cyc_n[d2] : 0.0,
                 (unsigned long long)ds.cyc_n[d2],
                 ds.acc_n[d2] ? (double)ds.acc[d2] / (double)ds.acc_n[d2] : 0.0,
                 (unsigned long long)ds.acc_n[d2]);
    RAD_INFO("draft depth adaptive (%s): by drafts made, the card's cycle and the drafts the "
             "verify accepted -- %s", when, by.c_str());
    if (depth_load_on_) depth_load_log(when);
}

/* --draft-depth-load, once a step, after its draft passes ended and its verify was committed:
 * the step's milliseconds (since the step before it ended, when both were pure decode steps of the
 * same drafting rows), its verify rows, rounds and tokens for the rule's rate and prices; every 64
 * steps the tables again from what was measured. Between steps: the next step's chain is decided
 * after this returns, from tables that nothing of that step went into (sched/draft_depth.h). */
void Engine::depth_step_note(const RadBatch* b, const StepOut& so) {
    const auto now = std::chrono::steady_clock::now();
    const StepPlan& plan = sched_.plan();
    bool pure = b->phase == RAD_PHASE_DECODE;
    int tokens = 0;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        if (plan.e[i].is_prefill) pure = false;
        if (i < so.first_row.size() && so.first_row[i] >= 0)
            tokens += 1 + std::max(0, i < so.accepted.size() ? so.accepted[i] : 0);
    }
    const int n = serial_rows_;
    if (depth_online_on_ && pure && n >= 1 && serial_done_ >= 1 && tokens > 0 &&
        depth_note_step_ == b->step - 1 && depth_note_rows_ == n) {
        const double ms = std::chrono::duration<double, std::milli>(now - depth_note_t_).count();
        draft_depth_online_step(depth_cfg_, &depth_online_, n, (int)b->n_tok, serial_done_, ms, tokens);
    }
    depth_note_t_ = now;
    depth_note_step_ = pure ? b->step : -2;
    depth_note_rows_ = n;
    if (depth_log_) depth_log_step(b, so);
    if (depth_online_on_ && (++depth_note_n_ & 63u) == 0) {
        draft_depth_online_refresh(&depth_cfg_, &depth_online_);
        if ((depth_note_n_ & 32767u) == 0) depth_load_log("running");
        if (depth_log_) {
            /* K: the tables after a refresh, at the step's drafting rows */
            const int nn = draft_depth_seqs(std::max(n, 1));
            std::string k = fmt("K %d %d %.4f %.4f %.4f", b->step, nn, depth_cfg_.load_lam[nn],
                                depth_cfg_.load_row_ms[nn], depth_cfg_.load_round_ms[nn]);
            for (int j = 0; j < DraftDepthCfg::kJumps; ++j) k += fmt(" %.3f", depth_cfg_.load_jump_ms[nn][j]);
            for (int t = 0; t < 3; ++t)
                for (int j = 2; j <= depth_cfg_.max && j <= DraftDepthCfg::kCalRounds; ++j) {
                    k += fmt(" | %d,%d", t, j);
                    for (int x = 0; x < draft_depth_knots(depth_cfg_); ++x)
                        k += fmt(" %.3f", depth_cfg_.cal_p[t][j][x]);
                }
            std::fprintf(depth_log_, "%s\n", k.c_str());
        }
    }
}

/* What the load-aware rule's tables hold now, by drafting rows that were measured. */
void Engine::depth_load_log(const char* when) const {
    const DraftDepthOnline& o = depth_online_;
    std::string t;
    for (int n = 1; n <= DraftDepthCfg::kLoadSeqs; ++n) {
        if (o.reg[n].n < 64 && o.lam[n].n < 32) continue;
        t += fmt("%s%d seq: %.3f tok/ms, row %.3f ms, round %.3f ms, tiles +%.2f/%.2f/%.2f/%.2f ms "
                 "(%lld steps)", t.empty() ? "" : "; ", n, depth_cfg_.load_lam[n],
                 depth_cfg_.load_row_ms[n], depth_cfg_.load_round_ms[n], depth_cfg_.load_jump_ms[n][0],
                 depth_cfg_.load_jump_ms[n][1], depth_cfg_.load_jump_ms[n][2],
                 depth_cfg_.load_jump_ms[n][3], (long long)o.reg[n].n);
    }
    std::string c;
    for (int j = 2; j <= depth_cfg_.max && j <= DraftDepthCfg::kCalRounds; ++j) {
        c += fmt("%sdraft %d:", j > 2 ? "; " : "", j);
        for (int x = 0; x < draft_depth_knots(depth_cfg_); ++x) c += fmt(" %.2f", depth_cfg_.cal_p[2][j][x]);
    }
    RAD_INFO("draft depth load-aware (%s): %s calibration, %lld chain(s) and %lld step(s) counted "
             "(%lld stalled step(s) left out), %lld refresh(es); %s; acceptance by the confidence "
             "that includes the draft's own law, at %.2f .. %.2f -- %s", when,
             depth_online_on_ ? "online" : "static", (long long)o.chains, (long long)o.steps,
             (long long)o.outliers, (long long)o.refreshes, t.empty() ? "no step count measured yet" : t.c_str(),
             depth_cfg_.cal_x[0], depth_cfg_.cal_x[draft_depth_knots(depth_cfg_) - 1], c.c_str());
}

/* RADIANCE_DEBUG_CONC_LOG: the step just finished, one line.
 *   S step ns phase n_seq n_tok rounds drafting_rows load_step | entry;... | chain;...
 * An entry is a sequence of the step's verify: seq,is_prefill,n_tokens,drafts verified,drafts
 * accepted (-1: no token row),ctx_len. A chain is what a drafting row made behind the step, for
 * the next verify: seq,depth,the rule's round,rounds that ran for it,lawless, then each of those
 * rounds' top mass. Called after finish_serial_drafter, while plan() still describes the step. */
void Engine::depth_log_step(const RadBatch* b, const StepOut& so) {
    const StepPlan& plan = sched_.plan();
    std::string e, d;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& x = plan.e[i];
        e += fmt("%s%llu,%d,%d,%d,%d,%d", i ? ";" : "", (unsigned long long)x.seq, (int)x.is_prefill,
                 (int)x.n_tokens, (int)x.n_spec,
                 i < so.accepted.size() && so.first_row[i] >= 0 ? (int)so.accepted[i] : -1,
                 (int)x.ctx_len);
    }
    for (int i = 0; i < serial_rows_ && serial_done_ > 0; ++i) {
        const DraftDepthRow& row = depth_row_[(size_t)i];
        const int ran = serial_done_;
        d += fmt("%s%llu,%d,%d,%d,%d", i ? ";" : "", (unsigned long long)serial_row_[(size_t)i].seq,
                 depth_row_nodes(i), depth_load_step_ ? row.rule : 0, ran, (int)row.lawless);
        if (mtp_couple_ && couple_readback_)
            for (int r = 1; r <= ran && r <= (int)couple_planes_; ++r)
                d += fmt(",%.4f", draft_depth_stat_any(couple_readback_[(int64_t)(r - 1) * couple_rows_ + i],
                                                    r, DRAFT_DEPTH_TOP));
    }
    const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(depth_log_, "S %d %llu %d %lld %lld %d %d %d | %s | %s\n", b->step,
                 (unsigned long long)ns, (int)b->phase, (long long)b->n_seq, (long long)b->n_tok,
                 serial_done_, serial_rows_, (int)depth_load_step_, e.c_str(), d.c_str());
}

/* Issue the step's draft passes behind it, without waiting. After the trunk's ranks join: the
 * acceptance on every rank, the sampled-id readback (before a round can overwrite them), the
 * history pass and every round, then the final proposal into the slots and their readback.
 * Nothing synchronises here: collect_step waits for the ids alone, and the step loop for the
 * passes after the commit, before finish_serial_drafter reads the slots. */
int Engine::issue_serial_drafter(int step, StepOut& so) {
    serial_rounds_     = 0;
    serial_rows_       = 0;
    serial_done_       = 0;
    serial_tree_used_  = false;
    serial_tree_nodes_ = 0;
    serial_tree_graft_ = false;
    serial_graft_base_d_ = 0;
    serial_graft_u_ = -1;
    serial_graft_st_u_ = {};
    const bool skip_accept = skip_next_accept_;
    const bool skip_couple_up = skip_next_couple_upload_;
    skip_next_accept_ = false;
    skip_next_couple_upload_ = false;
    const bool history_only = drafter_.kind == RAD_DRAFT_HISTORY;
    /* A step issued ahead continues from the card's acceptance, so run it even without drafts. */
    if (!serial_drafting() && !history_only) {
        if (pipelining_ && !skip_accept) RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
        return RAD_OK;
    }

    if (!skip_accept) RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
    if (tree_ && sched_.plan().spec_is_tree) RAD_TRY(tree_compact(-1));
    RAD_TRY(collect_issue(so, /*fence=*/true));

    /* serial_begin needs a pass budget even for history alone. The scheduler's speculative
     * depth is still zero there, so it stages history rows but never reserves a proposal row. */
    int rounds = history_only ? 1 : drafter_.depth;
    /* --draft-depth-max below the head's declared depth: no round past it is ever asked for. */
    if (depth_cfg_.on) {
        const int dmax = std::max(depth_cfg_.max, depth_cfg_.max_greedy);
        if (rounds > dmax) rounds = dmax;
    }
    serial_row_.resize((size_t)cfg_.max_seqs);
    /* `n` counts rows that can draft. It can be zero while the history pass still has work (a
     * mid-prompt sequence has hidden states the head needs but no token to propose from). */
    const int n = sched_.serial_begin(&rounds, serial_row_.data(), (int)serial_row_.size());
    if (rounds <= 0) return RAD_OK;
    serial_rounds_ = rounds;
    serial_rows_   = n;
    /* Before any serial pass reads a draw; round 1 is the history pass below. When
     * ADV_SAMPLE_PREP already updated couple_draws[i].base directly on GPU, only refresh the
     * host-side couple_draw_stage_ / couple_by_card_ mirrors (zero GPU syncs, zero H2D copies). */
    if (mtp_couple_ && n > 0) {
        bool draws_prepped = skip_couple_up && n == (int)ahead_draws_seq_.size();
        for (int i = 0; draws_prepped && i < n; ++i)
            if (serial_row_[(size_t)i].seq != ahead_draws_seq_[(size_t)i] ||
                serial_row_[(size_t)i].card != ahead_draws_card_[(size_t)i])
                draws_prepped = false;
        if (draws_prepped) {
            std::string why;
            const int stg = mtp_couple_plan_stage(sched_.plan(),
                                                  (int)(cfg_.max_seqs > 0 ? cfg_.max_seqs : 1),
                                                  serial_row_.data(), n, &couple_by_card_,
                                                  couple_draw_stage_, &why);
            if (stg < 0) {
                RAD_ERR("MTP coupled (prepped): %s", why.c_str());
                return stg;
            }
        } else {
            RAD_TRY(stage_couple_draws(serial_row_.data(), n));
        }
    }

    /* RADIANCE_DEBUG_STAGE: running means of a draft pass's host time: batch + advance, greedy
     * sampler chain, barrier release and issue. They cost the step nothing until their sum exceeds
     * the previous pass's device time. */
    static const bool stg = std::getenv("RADIANCE_DEBUG_STAGE") != nullptr;
    static double a_batch = 0, a_samp = 0, a_rel = 0, a_iss = 0;
    static long   n_pass = 0;

    /* --draft-depth adaptive: every row starts a chain; a greedy row (no draw) has no law. */
    const bool adepth = depth_cfg_.on && n > 0;
    depth_load_step_ = false;
    if (adepth) {
        ++depth_seq_;
        depth_seen_ = 0;
        for (bool& b : depth_issued_) b = false;
        for (int i = 0; i < n; ++i) {
            const uint32_t dm = couple_draw_stage_[(size_t)i].mode;
            draft_depth_begin(depth_cfg_, &depth_row_[(size_t)i], dm > 1, dm == 0);
            depth_of_[(size_t)i] = 0;
        }
        /* --draft-depth-load: the next verify's rows beside the drafting sequences' (the plan's
         * other token rows), and whether this step has the sequences for the load-aware rule. */
        depth_other_rows_ = 0;
        for (const StepEntry& pe : sched_.plan().e) depth_other_rows_ += pe.produces_token;
        depth_other_rows_ = std::max(0, depth_other_rows_ - n);
        depth_load_step_ = depth_cfg_.load && n >= depth_cfg_.load_from;
    }

    static const int kMainSpinUs = [] {
        const char* e = std::getenv("RADIANCE_BARRIER_SPIN_US");
        if (e && *e) return std::max(0, (int)std::strtol(e, nullptr, 10));
        return 400;
    }();
    draft_burst_.store(n > 0, std::memory_order_release);

    /* Pass 0, then rounds 2..rounds: round 1 has no pass of its own. */
    int prev_greedy_n = -1;
    for (int rd = 0; rd <= rounds; rd += rd == 0 ? 2 : 1) {
        if (rd > 0 && n <= 0) break;
        /* The adaptive chain: round rd runs only for a row whose confidence up to round
         * rd - 1 - lag holds (sched/draft_depth.h); the pass runs while any row goes on. */
        if (adepth && rd >= 2) {
            const int need = draft_depth_need(depth_cfg_, rd);
            if (need >= 1) RAD_TRY(depth_observe_upto(need, n, so));
            bool any = false;
            if (depth_load_step_)
                any = draft_depth_go_load(depth_cfg_, depth_row_.data(), n, rd, depth_other_rows_);
            else
                for (int i = 0; i < n; ++i)
                    any = draft_depth_go(depth_cfg_, &depth_row_[(size_t)i], rd) || any;
            if (!any) break;
        }
        const auto tA = std::chrono::steady_clock::now();
        const RadBatch* db = sched_.serial_batch(rd, step);
        if (!db) {
            if (history_only) {
                RAD_ERR("'%s' calibration: missing history batch for step %d", drafter_.name, step);
                return RAD_E_STATE;
            }
            /* Without rd == 0 (history + round 1), running rd >= 2 would read stale proposals and
             * advance draft_filled past unwritten drafter KV positions. */
            break;
        }
        /* Pass 0 is the history pass, writing the head's own K and V (nothing else does). It is
         * also draft round 1 for drafting rows, whose inputs are the last row of their history run
         * (RadBatch::draft_out_ids), so it ends in the lm_head over those rows. Round r >= 2 embeds
         * round r-1's proposal, which the advance takes from the proposal buffer on the card. */
        const int drafted = rd == 0 ? (int)db->n_draft_out : n;
        if (history_only && (n != 0 || drafted != 0 || rd != 0)) {
            RAD_ERR("'%s' history-only calibration cannot reserve draft proposals", drafter_.name);
            return RAD_E_STATE;
        }
        const auto tB = std::chrono::steady_clock::now();

        const int done_this = rd > 0 ? rd : (drafted > 0 ? 1 : 0);
        const bool want_rb = adepth && done_this > 0 &&
            done_this <= (int)RAD_MTP_COUPLE_MAX_ROUNDS && done_this <= (int)couple_planes_ &&
            !depth_issued_[done_this - 1] &&
            (done_this <= draft_depth_need(depth_cfg_, rounds) ||
             (depth_load_step_ && depth_cfg_.late));

        draft_adv_mode_  = rd == 0 ? ADV_HIST : ADV_ROUND;
        draft_adv_round_ = rd;
        draft_from_prop_ = rd > 0;
        draft_adv_rows_  = -1;
        draft_greedy_n_  = drafter_.proposal ? 0 : drafted;
        draft_skip_h2d_  = (rd >= 2 && draft_greedy_n_ > 0 && draft_greedy_n_ == prev_greedy_n);
        if (draft_greedy_n_ > 0) prev_greedy_n = draft_greedy_n_;
        draft_rb_round_  = want_rb ? done_this : 0;
        draft_rb_n_      = n;

        const auto tC = std::chrono::steady_clock::now();
        issue_what_.store(kIssueDraftPass, std::memory_order_release);
        step_batch_.store(db, std::memory_order_release);
        /* Timed separately: the first crossing releases the ranks, the second waits for them to
         * advance + build_greedy + issue + depth_readback in parallel. */
        barrier_->arrive_and_wait(kMainSpinUs);
        const auto tC2 = std::chrono::steady_clock::now();
        barrier_->arrive_and_wait(kMainSpinUs);
        const auto tD = std::chrono::steady_clock::now();

        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("drafter '%s': pass %d of step %d failed: %s -- the engine cannot continue",
                    drafter_.name, rd, step, rad_strerror(st));
            return st;
        }
        if (stg) {
            using us = std::chrono::duration<double, std::micro>;
            a_batch += us(tB - tA).count();
            a_samp  += us(tC - tB).count();
            a_rel   += us(tC2 - tC).count();
            a_iss   += us(tD - tC2).count();
            if (++n_pass % 400 == 0)
                RAD_INFO("draft: %ld passes; batch %.1f, sampler %.1f, release %.1f, issue %.1f us "
                         "a pass", n_pass, a_batch / (double)n_pass, a_samp / (double)n_pass,
                         a_rel / (double)n_pass, a_iss / (double)n_pass);
        }
        if (rd > 0) serial_done_ = rd;
        else if (drafted > 0) serial_done_ = 1;
        if (want_rb) depth_issued_[done_this - 1] = true;
    }
    if (serial_done_ <= 0 || n <= 0) return RAD_OK;
    /* The late choice (--draft-depth-load-late): every row's verified prefix again, from the
     * rounds read by now and the wait for all but the last (it is still running, so the card is
     * not held up as long as the wait and the next step's issue fit in it). */
    if (adepth && depth_load_step_ && depth_cfg_.late && serial_done_ >= 2) {
        const int upto = std::max(depth_seen_, serial_done_ - std::max(0, depth_cfg_.late_lag));
        if (upto > depth_seen_) RAD_TRY(depth_observe_upto(upto, n, so));
        draft_depth_select(depth_cfg_, depth_row_.data(), n, serial_done_, depth_other_rows_);
    }
    if (adepth) {
        DepthStats& ds = depth_stats_;
        ++ds.steps;
        ds.rounds += (uint64_t)serial_done_;
        for (int i = 0; i < n; ++i) {
            const DraftDepthRow& row = depth_row_[(size_t)i];
            const int d = std::max(1, std::min(row.depth, serial_done_));
            depth_of_[(size_t)i] = d;
            ++ds.rows;
            ds.drafts += (uint64_t)d;
            ds.lawless += row.lawless;
            ++ds.hist[std::min(d, (int)RAD_MTP_COUPLE_MAX_ROUNDS)];
        }
        depth_last_ = 0;
        for (int i = 0; i < n; ++i) depth_last_ = std::max(depth_last_, (int)depth_of_[(size_t)i]);
        if (ds.rows >= depth_logged_ + 4096) depth_log_stats("running");
    } else {
        depth_last_ = 0;
    }

    /* The last round's proposal into the slots, then rank 0's slots back to the host. Only the
     * drafting rows: at depth 1 the last pass is the history pass, whose later rows only carried
     * history (Scheduler::serial_batch). */
    RAD_TRY(advance_all(ADV_TAKE, serial_done_, true, n));
    if (serial_tree_ && n == 1 && depth_seen_ >= 1) {
        const int base_d = adepth ? depth_of_[0] : serial_done_;
        RAD_TRY(try_serial_tree_graft(rounds, n, base_d));
    }
    Rank& r0 = *ranks_[0];
    if (mtp_couple_) {
        /* Rounds 1..done of the drafting rows, on the same stream as the slots below. */
        const void* state = r0.ctx.buf_ptr(couple_state_buf_);
        if (!state || serial_done_ > (int)drafter_.depth) return RAD_E_STATE;
        const int64_t pitch = couple_rows_ * (int64_t)sizeof(RadMtpCoupleState);
        RAD_TRY(rad_memcpy_2d_async(couple_readback_, pitch, state, pitch,
                                    (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), serial_done_,
                                    r0.ctx.stream()));
    }
    int32_t max_card = -1;
    const StepPlan& splan = sched_.plan();
    for (size_t i = 0; i < splan.e.size(); ++i)
        if (i < so.first_row.size() && so.first_row[i] >= 0 && splan.e[i].card > max_card)
            max_card = splan.e[i].card;
    for (int i = 0; i < n; ++i)
        if (serial_row_[(size_t)i].card > max_card) max_card = serial_row_[(size_t)i].card;
    const int64_t n_slots = max_card >= 0
                          ? std::min<int64_t>(cfg_.max_seqs, (int64_t)max_card + 1)
                          : (int64_t)cfg_.max_seqs;
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             n_slots * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
    return RAD_OK;
}

/* After commit: check the host's acceptance against the card's, publish the proposals through
 * set_draft, and move the history watermark. The card's acceptance positioned every draft pass,
 * so a disagreement is a defect and the step is refused. */
int Engine::finish_serial_drafter(const StepOut& so) {
    if (serial_rounds_ <= 0) return RAD_OK;
    if (drafter_.kind == RAD_DRAFT_HISTORY) {
        sched_.serial_end(0);  /* advance the history watermark, not the draft chain */
        return RAD_OK;
    }
    if (!serial_drafting()) return RAD_OK;
    const StepPlan& plan = sched_.plan();
    if (serial_done_ > 0 && serial_rows_ > 0) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0) continue;
            const StepSlot& S = slots_host_[e.card];   /* in range: the builder refuses others */
            if (S.acc != so.accepted[i] || S.tok[0] != so.token[i]) {
                RAD_ERR("drafter '%s': the card accepted %d draft(s) ending in token %d for "
                        "sequence %llu and the host %d ending in %d; the draft passes ran from "
                        "the card's", drafter_.name, S.acc, S.tok[0],
                        (unsigned long long)e.seq, so.accepted[i], so.token[i]);
                return RAD_E_STATE;
            }
        }
    }
    /* --draft-depth adaptive: what the verify of d drafts accepted, by d (the tuning line). */
    if (depth_cfg_.on) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0 || e.n_spec <= 0 || e.n_spec > (int)RAD_MTP_COUPLE_MAX_ROUNDS ||
                e.suffix || e.card < 0 || (size_t)e.card >= couple_by_card_.size())
                continue;
            const RadMtpCoupleDraw& d = couple_by_card_[(size_t)e.card];
            if (d.seq != e.seq || d.mode > 1) continue;
            /* --draft-depth-load: the chain this verify settled, with the confidences its
             * decisions read, for the online calibration. */
            if (d.mode == 1 && depth_online_on_ && (size_t)e.card < depth_pend_.size()) {
                const DepthPend& pd = depth_pend_[(size_t)e.card];
                if (pd.depth > 0 && pd.seq == e.seq && pd.depth == e.n_spec)
                    draft_depth_online_chain(depth_cfg_, &depth_online_, pd.depth, pd.rule,
                                             std::max(0, so.accepted[i]), pd.s, pd.n_s);
            }
            depth_stats_.acc[e.n_spec] += (uint64_t)std::max(0, so.accepted[i]);
            ++depth_stats_.acc_n[e.n_spec];
        }
    }
    if (serial_tree_) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] >= 0 && e.draft_parent && e.n_spec > 0) {
                ++tree_stats_.acc_steps;
                tree_stats_.acc_sum += (uint64_t)std::max(0, so.accepted[i]);
            }
        }
    }
    sched_.serial_end(serial_done_);
    for (DepthPend& pd : depth_pend_) pd.depth = 0;     /* settled above, or never verified */
    if (serial_done_ <= 0 || serial_rows_ <= 0) return RAD_OK;

    Rank& r0 = *ranks_[0];
    if (serial_tree_used_) {
        const uint64_t seq  = serial_row_[0].seq;
        const int32_t  card = serial_row_[0].card;
        if (serial_tree_graft_) {
            const StepSlot& S = slots_host_[card];
            for (int j = 0; j < serial_tree_nodes_; ++j) {
                serial_tree_tok_[j] = S.tok[1 + j];
                serial_tree_par_[j] = S.par[j];
            }
        }
        if (r0.sampler.allows_speculation(seq)) {
            const int rc = sched_.set_draft(seq, serial_tree_tok_, serial_tree_nodes_,
                                            serial_tree_par_);
            if (mtp_couple_) RAD_TRY(bind_couple_tree(seq, card, rc == RAD_OK));
        }
        return RAD_OK;
    }
    const int rounds = serial_rounds_, done = serial_done_;
    draft_out_.assign((size_t)serial_rows_ * (size_t)rounds, 0);
    for (int i = 0; i < serial_rows_; ++i) {
        const StepSlot& S = slots_host_[serial_row_[(size_t)i].card];
        for (int rd = 1; rd <= done; ++rd)
            draft_out_[(size_t)i * (size_t)rounds + (size_t)(rd - 1)] = S.tok[rd];
    }
    for (int i = 0; i < serial_rows_; ++i) {
        /* No draft for a request the sampler will not speculate on (a constraining grammar that
         * cannot snapshot its state); the sampler would refuse the next step otherwise. */
        if (!r0.sampler.allows_speculation(serial_row_[(size_t)i].seq)) continue;
        const uint64_t seq = serial_row_[(size_t)i].seq;
        /* Under --draft-depth adaptive the row's own chain: the drafts the step issued ahead was
         * planned with (issue_ahead's expect_draft), a prefix of the rounds that ran. */
        const int row_nodes = depth_cfg_.on ? depth_row_nodes(i) : done;
        const int rc = sched_.set_draft(seq, &draft_out_[(size_t)i * (size_t)rounds], row_nodes);
        /* --draft-depth-load: the chain as the next verify will settle it -- its depth, the round
         * the rule sent it to, and the statistics of the rounds that ran for it. */
        if (depth_online_on_ && rc == RAD_OK && mtp_couple_ && couple_readback_ && row_nodes >= 1 &&
            couple_draw_stage_[(size_t)i].mode == 1 && !depth_row_[(size_t)i].lawless) {
            const int32_t card = serial_row_[(size_t)i].card;
            if (card >= 0 && (size_t)card < depth_pend_.size()) {
                DepthPend& pd = depth_pend_[(size_t)card];
                pd.seq = seq;
                pd.depth = row_nodes;
                pd.rule = depth_load_step_ ? depth_row_[(size_t)i].rule : 0;
                pd.n_s = 0;
                const int ran = std::min(done, (int)std::min<int64_t>(RAD_MTP_COUPLE_MAX_ROUNDS, couple_planes_));
                for (int r = 1; r <= ran; ++r) {
                    const RadMtpCoupleState& cs = couple_readback_[(int64_t)(r - 1) * couple_rows_ + i];
                    if (std::memcmp(&cs.draw, &couple_draw_stage_[(size_t)i], sizeof cs.draw)) break;
                    const double st = draft_depth_stat(cs, r, DRAFT_DEPTH_TOP);
                    if (st < 0.0) break;
                    pd.s[r - 1] = (float)st;
                    pd.n_s = r;
                }
                if (pd.n_s < row_nodes) pd.depth = 0;   /* a round with no law: not counted */
            }
        }
        if (mtp_couple_)
            RAD_TRY(bind_couple(seq, i, row_nodes, rc == RAD_OK, serial_row_[(size_t)i].card));
    }
    return RAD_OK;
}

/* --draft-coupling, after the commit: bind drafting row `i`'s `done` states (its readback column)
 * to the positions the next build samples, and hand them to every rank's sampler.
 *
 * Bound only for a request still running: one this commit finished, or whose draft the scheduler
 * refused (`drafted` false), binds nothing, and set_mtp_couple(..., 0) clears an earlier step's
 * states (RAD_E_NOTFOUND for a request the sampler already dropped).
 *
 * The position is the committed output length after this commit, the n_out the next build_step
 * reads. It comes from the scheduler's commit snapshot, not the plan's Request pointer, which
 * reap() may already have freed (sched/mtp_couple_bind.h). */

/* ================================================================== serial MTP batched tree drafter */

namespace {

struct SerialTreeCfg {
    bool   rheo        = true;   /* RheoSampling (Thm 8) vs Gumbel-top-k siblings */
    int    max_w       = 2;      /* max branching factor at grafted node (2=1 sib, 3=2 sibs) */
    int    max_b       = 6;      /* max total draft nodes after graft (verify = 1 + max_b) */
    int    max_d       = 2;      /* only graft onto short low-confidence chains (base_d <= max_d) */
    double bq          = 0.28;   /* min 2nd-slot priority to graft 1st sibling */
    double b3          = 0.14;   /* min 3rd-slot priority to graft 2nd sibling */
    double fq          = 0.45;   /* node top-1 < fq to be eligible for grafting */
    int    qsa_max     = 2051;   /* fall back to chain when bpos+2+N > qsa_max */
    bool   greedy_tree = false;  /* sampled-only by default (100% bit-exact greedy SHAs) */
    bool   root_only   = true;   /* graft at root u==0 (reach = 1.0) */
};

static const SerialTreeCfg& serial_tree_cfg() {
    static const SerialTreeCfg c = []() {
        SerialTreeCfg cfg{};
        const char* env = std::getenv("RADIANCE_MTP_TREE");
        if (!env || !*env) return cfg;
        std::string s(env);
        if (s.rfind("gumbel", 0) == 0) cfg.rheo = false;
        else if (s.rfind("rheo", 0) == 0 || s.rfind("graft", 0) == 0) cfg.rheo = true;
        auto parse_kv = [&](const std::string& tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) return;
            const std::string k = tok.substr(0, eq);
            const std::string v = tok.substr(eq + 1);
            const double d = std::strtod(v.c_str(), nullptr);
            if      (k == "w")      cfg.max_w = std::max(1, std::min(3, (int)d));
            else if (k == "b")      cfg.max_b = std::max(2, std::min(15, (int)d));
            else if (k == "d")      cfg.max_d = std::max(1, std::min(9, (int)d));
            else if (k == "bq")     cfg.bq    = d;
            else if (k == "b3")     cfg.b3    = d;
            else if (k == "fq")     cfg.fq    = d;
            else if (k == "qsa")    cfg.qsa_max = (int)d;
            else if (k == "gtree")  cfg.greedy_tree = d != 0.0;
            else if (k == "root")   cfg.root_only = d != 0.0;
        };
        size_t p = s.find(':');
        if (p != std::string::npos) ++p; else p = 0;
        while (p < s.size()) {
            size_t nxt = s.find(',', p);
            if (nxt == std::string::npos) nxt = s.size();
            parse_kv(s.substr(p, nxt - p));
            p = nxt + 1;
        }
        return cfg;
    }();
    return c;
}

static void sorted_q_state(const RadMtpCoupleState& s, int32_t* out_ids, double* out_q, int* n_out) {
    const int n = s.count < 8 ? s.count : 8;
    int ord[8];
    for (int i = 0; i < n; ++i) ord[i] = i;
    for (int i = 1; i < n; ++i) {
        const int o = ord[i];
        int j = i;
        while (j > 0 && s.q[ord[j - 1]] < s.q[o]) { ord[j] = ord[j - 1]; --j; }
        ord[j] = o;
    }
    for (int i = 0; i < n; ++i) {
        out_ids[i] = s.ids[ord[i]];
        out_q[i]   = s.q[ord[i]];
    }
    for (int i = n; i < 8; ++i) { out_ids[i] = -1; out_q[i] = 0.0; }
    *n_out = n;
}

static double slot_priority(const double* qs, int n, int j, bool rheo_sampled) {
    if (j >= n || qs[j] <= 0.0) return 0.0;
    if (!rheo_sampled) return qs[j];
    if (j == 0) return qs[0];
    double tail = 0.0;
    for (int i = j; i < n; ++i) tail += qs[i];
    if (tail > 1.0) tail = 1.0;
    return tail < qs[j - 1] ? tail : qs[j - 1];
}

/* Exact Rheo / Plackett-Luce child construction at node u reusing X = qu.x (already drafted into
 * S.tok[u + 1]): returns idx_x in [0, actual_k), or -1 if X was not in Q's support. */
static int build_node_reusing_x(const RadMtpCoupleState& qu, const RadMtpCoupleDraw& draw0,
                                int node_u, int32_t X, int k_u, bool rheo,
                                RadMtpCoupleState* out_st) {
    const int n = qu.count < 8 ? qu.count : 8;
    if (n <= 0) return -1;
    RadMtpCoupleState st = qu;
    st.status = 1;
    st.draw   = draw0;
    st.round  = node_u + 1;
    st.pos    = 0;

    if (rheo) {
        int ord[8];
        for (int i = 0; i < n; ++i) ord[i] = i;
        for (int i = 1; i < n; ++i) {
            const int o = ord[i];
            int j = i;
            while (j > 0 && qu.q[ord[j - 1]] < qu.q[o]) { ord[j] = ord[j - 1]; --j; }
            ord[j] = o;
        }
        int pos_x = -1;
        for (int i = 0; i < n; ++i)
            if (qu.ids[ord[i]] == X) { pos_x = i; break; }
        if (pos_x < 0) return -1;

        const int m  = k_u - 1;
        const int nt = m < n ? m : n;
        if (pos_x < nt) {
            rad_mtp_rrs_draw_rheo(&st, (uint64_t)node_u, k_u, m);
            if (st.nkids <= pos_x || st.ids[pos_x] != X) return -1;
            *out_st = st;
            return pos_x;
        }
        const int ox = ord[pos_x];
        for (int i = pos_x; i > nt; --i) ord[i] = ord[i - 1];
        ord[nt] = ox;
        for (int i = 0; i < n; ++i) {
            st.ids[i] = qu.ids[ord[i]];
            st.q[i]   = qu.q[ord[i]];
        }
        const int cap = nt + (n > nt ? 1 : 0);
        st.x      = st.ids[0];
        st.scheme = m + 1;
        st.nkids  = k_u < cap ? k_u : cap;
        if (st.nkids <= nt) return -1;
        *out_st = st;
        return nt;
    }

    int pos_x = -1;
    for (int i = 0; i < n; ++i)
        if (qu.ids[i] == X) { pos_x = i; break; }
    if (pos_x < 0) return -1;
    int ord[8];
    bool used[8] = {};
    ord[0] = pos_x;
    used[pos_x] = true;
    const int want = k_u < n ? k_u : n;
    int filled = 1;
    for (int s = 1; s < want; ++s) {
        double rem_mass = 0.0;
        for (int i = 0; i < n; ++i) if (!used[i]) rem_mass += qu.q[i];
        if (!(rem_mass > 0.0)) break;
        const double u = rad_mtp_rrs_gumbel_u(draw0.seed, draw0.base, (uint64_t)node_u, s);
        double c = u * rem_mass;
        int pick = -1;
        for (int i = 0; i < n; ++i) {
            if (used[i]) continue;
            pick = i;
            c -= qu.q[i];
            if (c < 0.0) break;
        }
        if (pick < 0) break;
        ord[filled++] = pick;
        used[pick] = true;
    }
    int tail_i = filled;
    for (int i = 0; i < n; ++i) if (!used[i]) ord[tail_i++] = i;
    for (int i = 0; i < n; ++i) {
        st.ids[i] = qu.ids[ord[i]];
        st.q[i]   = qu.q[ord[i]];
    }
    st.x      = st.ids[0];
    st.scheme = 0;
    st.nkids  = filled;
    *out_st   = st;
    return 0;
}

}  /* namespace */

/* Zero-round, zero-sync, zero-bubble tail-grafted speculative tree:
 * Runs right after baseline adaptive depth finishes its chain (0..base_d-1 already observed on
 * host with zero extra wait). Never truncates a chain; appends 1..2 sibling leaves onto the
 * highest-leverage uncertain node u in [0, depth_seen_) via a 1-thread GPU ADV_GRAFT kernel so
 * issue_ahead queues immediately with 0 us GPU bubble. */
int Engine::try_serial_tree_graft(int rounds, int n, int base_d) {
    if (!serial_tree_ || n != 1 || base_d < 1 || depth_seen_ < 1 || !depth_rb_) return RAD_OK;

    const SerialTreeCfg& cfg = serial_tree_cfg();
    const int max_tot = std::min({ rounds, cfg.max_b, (int)RAD_MTP_COUPLE_MAX_ROUNDS - 1 });
    if (cfg.max_w < 2 || base_d > cfg.max_d || base_d + 1 > max_tot) {
        ++tree_stats_.fast_chain;
        return RAD_OK;
    }

    const int64_t bpos = sched_.serial_base_pos(0);
    if (bpos < 0 || bpos + 2 + max_tot > cfg.qsa_max) {
        ++tree_stats_.fast_chain;
        return RAD_OK;
    }

    const bool sampled = mtp_couple_ && couple_draw_stage_[0].mode == 1;
    if (sampled && !cfg_.draft_verify_traversal) return RAD_OK;
    if (!sampled && !cfg.greedy_tree) {
        ++tree_stats_.fast_chain;
        return RAD_OK;
    }

    const bool use_rheo = sampled && cfg.rheo;
    const int lim = std::min(depth_seen_, base_d);
    const int max_u = cfg.root_only ? 1 : lim;

    int best_u = -1;
    double best_score = 0.0;
    int best_k = 0;
    double reach = 1.0;

    for (int u = 0; u < max_u; ++u) {
        const RadMtpCoupleState& qu = depth_rb_[(int64_t)u * couple_rows_];
        if (qu.count <= 0 ||
            std::memcmp(&qu.draw, &couple_draw_stage_[0], sizeof qu.draw) != 0)
            break;
        if (sampled && (qu.status != 1 || !rad_mtp_couple_state_valid(qu, meta_.n_vocab)))
            break;
        int32_t ids[8] = {};
        double  qs[8] = {};
        int     cnt = 0;
        sorted_q_state(qu, ids, qs, &cnt);
        const double p1 = slot_priority(qs, cnt, 1, use_rheo);
        const double p2 = slot_priority(qs, cnt, 2, use_rheo);
        if (qs[0] < cfg.fq && cnt >= 2 && p1 >= cfg.bq) {
            const double sc = reach * p1;
            if (sc > best_score) {
                best_score = sc;
                best_u = u;
                best_k = 2;
                if (cfg.max_w >= 3 && base_d + 2 <= max_tot && cnt >= 3 && p2 >= cfg.b3)
                    best_k = 3;
            }
        }
        reach *= qs[0];
    }

    if (best_u < 0 || best_k < 2) {
        ++tree_stats_.fast_chain;
        return RAD_OK;
    }

    const RadMtpCoupleState& qu = depth_rb_[(int64_t)best_u * couple_rows_];
    const int32_t X = qu.x;   /* exact token drafted into S.tok[best_u + 1] */
    int32_t sibs[2] = { -1, -1 };
    int n_sib = 0;

    if (sampled) {
        RadMtpCoupleState st_u{};
        const int idx_x = build_node_reusing_x(qu, couple_draw_stage_[0], best_u, X, best_k,
                                               cfg.rheo, &st_u);
        if (idx_x < 0 || st_u.nkids < 2) {
            ++tree_stats_.fast_chain;
            return RAD_OK;
        }
        for (int j = 0; j < st_u.nkids && n_sib < 2; ++j)
            if (j != idx_x) sibs[n_sib++] = st_u.ids[j];
        if (n_sib <= 0) {
            ++tree_stats_.fast_chain;
            return RAD_OK;
        }
        serial_graft_st_u_ = st_u;
    } else {
        serial_graft_st_u_ = {};
        int32_t ids[8] = {};
        double  qs[8] = {};
        int     cnt = 0;
        sorted_q_state(qu, ids, qs, &cnt);
        const int actual_k = std::min(best_k, cnt);
        bool saw_x = false;
        for (int j = 0; j < actual_k; ++j) {
            if (ids[j] == X && !saw_x) { saw_x = true; continue; }
            if (n_sib < 2) sibs[n_sib++] = ids[j];
        }
        if (!saw_x || n_sib <= 0) {
            ++tree_stats_.fast_chain;
            return RAD_OK;
        }
    }

    const int32_t card = serial_row_[0].card;
    AdvanceArgs args{};
    args.mode      = ADV_GRAFT;
    args.n_seq     = 1;
    args.round     = card;
    args.n_groups  = base_d;
    args.row_pitch = best_u;
    args.n_eog     = n_sib;
    args.shared_kv = sibs[0];
    args.rot_shift = n_sib >= 2 ? sibs[1] : -1;

    for (auto& rk : ranks_) {
        RAD_TRY(rad_dev_set(rk->device));
        args.st = rk->step_slots;
        RAD_TRY(step_advance(args, rk->ctx.stream()));
    }
    RAD_TRY(rad_dev_set(ranks_[0]->device));

    serial_tree_used_    = true;
    serial_tree_graft_   = true;
    serial_graft_base_d_ = base_d;
    serial_graft_u_      = best_u;
    serial_tree_nodes_   = base_d + n_sib;

    ++tree_stats_.steps;
    ++tree_stats_.branched;
    tree_stats_.nodes_sum  += (uint64_t)(base_d + n_sib);
    tree_stats_.rounds_sum += (uint64_t)serial_done_;
    return RAD_OK;
}

int Engine::bind_couple_tree(uint64_t seq, int32_t card, bool drafted) {
    MtpCoupleBindPoint bp;
    bp.found = sched_.committed_seq(seq, &bp.n_out, &bp.live);
    if (!bp.found || !bp.live || !drafted || serial_tree_nodes_ <= 0) {
        for (auto& rk : ranks_) {
            const int st = rk->sampler.set_mtp_couple_tree(seq, nullptr, 0);
            if (st < 0 && st != RAD_E_NOTFOUND) return st;
        }
        return RAD_OK;
    }
    const int total = serial_tree_nodes_ + 1;
    RadMtpCoupleState bound[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    if (serial_tree_graft_) {
        const int bd = serial_graft_base_d_;
        const RadMtpCoupleDraw& want = couple_draw_stage_[0];
        for (int j = 0; j < bd && j < RAD_MTP_COUPLE_MAX_ROUNDS; ++j) {
            if (j == serial_graft_u_) {
                if (serial_graft_st_u_.status == 1 &&
                    serial_graft_st_u_.draw.seq == seq &&
                    std::memcmp(&serial_graft_st_u_.draw, &want, sizeof want) == 0 &&
                    rad_mtp_couple_state_valid(serial_graft_st_u_, meta_.n_vocab)) {
                    bound[j] = serial_graft_st_u_;
                    bound[j].pos = bp.n_out + (uint64_t)j;
                }
            } else if (couple_readback_ && j < (int)couple_planes_) {
                const RadMtpCoupleState& cs = couple_readback_[(int64_t)j * couple_rows_];
                if (cs.status == 1 &&
                    std::memcmp(&cs.draw, &want, sizeof want) == 0 &&
                    rad_mtp_couple_state_valid(cs, meta_.n_vocab)) {
                    bound[j] = cs;
                    bound[j].pos = bp.n_out + (uint64_t)j;
                }
            }
        }
    } else {
        for (int k = 0; k < total && k < RAD_MTP_COUPLE_MAX_ROUNDS; ++k) {
            if (serial_tree_states_[k].status == 1) {
                bound[k] = serial_tree_states_[k];
                bound[k].pos = bp.n_out + (uint64_t)serial_tree_dep_[k];
            }
        }
    }
    (void)card;
    for (auto& rk : ranks_) {
        const int st = rk->sampler.set_mtp_couple_tree(seq, bound, total);
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
    }
    return RAD_OK;
}

int Engine::bind_couple(uint64_t seq, int i, int done, bool drafted, int32_t card) {
    MtpCoupleBindPoint bp;
    bp.found = sched_.committed_seq(seq, &bp.n_out, &bp.live);
    if (!bp.found)
        RAD_WARN("coupled draft: row for sequence %llu is not in the committed step; clearing its "
                 "coupling", (unsigned long long)seq);
    int n_bound = 0, n_malformed = 0;
    std::string why;
    const int bs = mtp_couple_bind_rounds(bp, couple_draw_stage_[(size_t)i],
                                          &couple_readback_[(size_t)i], (int)couple_rows_, done,
                                          slots_host_[card], meta_.n_vocab, couple_bound_,
                                          &n_bound, &why, &n_malformed);
    if (bs < 0) { RAD_ERR("%s", why.c_str()); return bs; }
    if (n_malformed > 0 && !couple_malformed_note_) {
        couple_malformed_note_ = true;
        RAD_WARN("coupled draft: sequence %llu: %d draft position(s) had a shortlist with no valid "
                 "Q (non-finite score, duplicate id or no live entry); those keep the greedy "
                 "proposal and the ordinary verify (logged once)",
                 (unsigned long long)seq, n_malformed);
    }
    for (auto& rk : ranks_) {
        const int st = rk->sampler.set_mtp_couple(seq, couple_bound_, drafted ? n_bound : 0);
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
    }
    return RAD_OK;
}

/* One line, once, at the first coupled verify that completed. It reads the snapshot build_step
 * froze for the step whose wait just returned (sample/mtp_couple_evidence.h), which the
 * drafter's build_greedy does not clear, and checks that run() issued the verify for that build.
 * Sequences are re-checked as Running after the wait. Request numbers, the row count and the
 * kernel name only; a host-domain row is labelled as such. */
void Engine::couple_verify_evidence(int step) {
    if (!mtp_couple_ || couple_evidence_) return;
    Sampler& smp = ranks_[0]->sampler;
    const rad_op op = smp.staged_couple_op();
    const MtpCoupleEvidence ev = mtp_couple_evidence(
        smp.couple_build(), step, ranks_[0]->ctx.op_domain(op),
        [this](uint64_t seq) { return sched_.running(seq); });
    if (ev.rows <= 0 || smp.staged_couple_issued_step() != step) return;
    const char* kernel = ranks_[0]->ctx.ip_kernel_name(op);
    if (ev.device) {
        couple_evidence_ = true;
        RAD_INFO("MTP coupled verify completed: step %d, %lld bound row(s) over request(s) [%s], "
                 "kernel %s, domain device", step, (long long)ev.rows, ev.seqs.c_str(), kernel);
    } else if (!couple_host_note_) {
        couple_host_note_ = true;
        RAD_INFO("MTP coupled verify completed on the host domain: step %d, %lld bound row(s) over "
                 "request(s) [%s], kernel %s -- not device evidence", step, (long long)ev.rows,
                 ev.seqs.c_str(), kernel);
    }
}

/* --draft-coupling: the draw for every drafting row, before any draft pass reads it.
 *
 * The coordinate is the pre-commit output size, which strictly grows between two steps that draft
 * one request, so (base, round) never repeats a draft stream. The card is the slot the advance
 * writes; the propose op keeps the greedy proposal for a row whose draw names another card. The
 * rule is sched/mtp_couple_plan.h. */
template <class Row>
int Engine::stage_couple_draws(const Row* rows, int n) {
    /* Wait for any previous step's per-rank H2D copy out of couple_draw_stage_ before overwriting
     * the single pinned staging buffer (TP>=2 pipelined steps do not sync non-rank-0 streams). */
    for (size_t r = 0; r < couple_copy_ev_.size(); ++r) {
        if (!couple_copy_armed_[r] || !couple_copy_ev_[r]) continue;
        const int sr = rad_event_sync(couple_copy_ev_[r]);
        if (sr < 0)
            fatal("MTP coupled: prior draw upload on rank %zu did not drain (%s); refusing to "
                  "overwrite staging buffer", r, rad_strerror(sr));
        couple_copy_armed_[r] = 0;
    }
    std::string why;
    const int stg = mtp_couple_plan_stage(sched_.plan(),
                                          (int)(cfg_.max_seqs > 0 ? cfg_.max_seqs : 1),
                                          rows, n, &couple_by_card_, couple_draw_stage_, &why);
    if (stg < 0) {
        RAD_ERR("MTP coupled: %s", why.c_str());
        return stg;
    }
    for (auto& rk : ranks_) {
        const size_t ri = (size_t)rk->index;
        void* dst = rk->ctx.buf_ptr(couple_draws_rank_[ri]);
        if (!dst) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(dst, couple_draw_stage_,
                                 n * (int64_t)sizeof(RadMtpCoupleDraw), rk->ctx.stream()));
        if (ri < couple_copy_ev_.size() && couple_copy_ev_[ri]) {
            RAD_TRY(rad_event_record(couple_copy_ev_[ri], rk->ctx.stream()));
            couple_copy_armed_[ri] = 1;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the block driver
 *
 * RAD_DRAFT_BLOCK (block diffusion, e.g. DFlash2): one backbone pass over `block` positions (an
 * anchor and `block - 1` masked slots) proposes `depth` tokens at once, with no rounds. `block` is
 * the drafter's own: depth + 1 when the anchor row predicts nothing, depth when it does
 * (rad_builder.h). Two passes:
 *
 *   Context pass: mirrors the trunk step just run. The drafter projects the trunk's tapped hidden
 *   states and stores K and V for those positions in its own cache, over exactly the trunk's rows
 *   in order.
 *
 *   Query pass: the drafter's layers over the block fill every masked position. Its own selector
 *   writes the tokens to the plugin's `proposal` buffer, which is why RAD_DRAFT_BLOCK requires
 *   one.
 *
 * Proposals go out through set_draft() like every other.
 *
 * Both passes are queued behind the step before its readback, from the card's acceptance, as the
 * serial driver's are (sched/advance.h), so the next step can be issued ahead of the commit.
 */

/* One drafter pass through the barrier. Neither pass samples (no logits in the context pass; the
 * query pass has its own selector), so the sampler chain is zero rows. */
int Engine::block_pass(const RadBatch* db, const char* what, int step) {
    for (auto& rk : ranks_) {
        int s = rk->sampler.build_greedy(0);
        if (s < 0) {
            RAD_ERR("drafter '%s': build_greedy: %s", drafter_.name, rad_strerror(s));
            return s;
        }
    }
    issue_what_.store(kIssueAll, std::memory_order_release);
    step_batch_.store(db, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int s = step_status_.load(std::memory_order_acquire);
    if (s < 0)
        RAD_ERR("drafter '%s': %s pass of step %d failed: %s -- the engine cannot continue",
                drafter_.name, what, step, rad_strerror(s));
    /* Probe after each pass; by the step loop's dump these buffers hold stale values. */
    if (s >= 0) dump_buffers(ranks_[0]->ctx, step, what);
    return s;
}

bool Engine::block_drafting() const {
    return drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0;
}

/* Both passes behind the step, without waiting. After the trunk's ranks join, the acceptance runs
 * on every rank (ADV_ACCEPT), leaving each sequence's anchor and committed end in its StepSlot. The context pass mirrors the trunk step, whose positions the host knows.
 * The query pass's rows are device rows that the card positions at the committed end (ADV_BLOCK),
 * and its proposals go into the slots behind the anchor (ADV_BTAKE): exactly the token row the
 * next verify reads (ADV_TRUNK), so the step issued ahead verifies them with no host round trip.
 * collect_step waits for the sampled ids alone, so the commit streams the tokens while the card
 * runs both passes; the step loop waits for them (step_end_) before finish_block_drafter reads the
 * slots. */
void Engine::block_shape(int* block, int* steps) {
    *steps = drafter_.depth;
    /* The row count is the drafter's (defaulted and checked by declare_drafter). */
    *block = drafter_.block > 0 ? (int)drafter_.block : drafter_.depth + 1;
    /* Its short block under load (rad_drafter_short_block): the same anchor convention, so as many
     * fewer proposals as rows. The load is the step just run's, which the next step, the one these
     * proposals are for, mostly repeats (Scheduler::short_block_on). */
    if (drafter_short_ <= 0) return;
    short_on_ = Scheduler::short_block_on(short_on_, sched_.decoded_seqs(), short_from_);
    if (short_on_) {
        /* A tree (rad_drafter_tree) grows a tree of its own over the shorter pass, at most its
         * draft positions of nodes (DFlash2 attends across its block, so the short pass is not the
         * full pass's prefix); the verify takes that many. */
        if (tree_) *steps = std::min(*steps, (int)drafter_short_ - 1);
        else       *steps -= *block - (int)drafter_short_;
        *block  = (int)drafter_short_;
    }
}

int Engine::issue_block_drafter(int step, StepOut& so) {
    block_rows_ = 0;
    const bool skip_accept = skip_next_accept_;
    skip_next_accept_ = false;
    skip_next_couple_upload_ = false;
    if (!block_drafting()) {
        if (pipelining_ && !skip_accept) RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
        return RAD_OK;
    }

    if (!skip_accept) RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
    /* A tree's accepted path into place in the trunk's cache, against the same build (the step
     * just accepted), before any later pass reads it. Pure suffix chain steps need no compact. */
    if (tree_ && sched_.plan().spec_is_tree) RAD_TRY(tree_compact(-1));
    /* The sampled ids before either pass, as the serial driver reads them. */
    RAD_TRY(collect_issue(so, /*fence=*/true));

    /* The short block too (block_shape): its query pass is a shorter batch the card positions
     * the same way, its proposals the front of each row at the drafter's pitch (ADV_BTAKE), and
     * the step issued ahead verifies that many (issue_ahead). */
    int block = 0, steps = 0;
    block_shape(&block, &steps);
    block_steps_ = steps;
    block_row_.resize((size_t)cfg_.max_seqs);
    /* The head reads the block's draft rows. A tree (rad_drafter_tree; DFlash2's convention, the
     * anchor predicts nothing) reads all block - 1 of them whatever its node count. */
    const int head = tree_ ? block - 1 : steps;
    const int n = sched_.block_begin(block, head, (int)drafter_.window, drafter_.mask_token,
                                     block_row_.data(), (int)block_row_.size(), /*on_card=*/true);

    /* The context pass runs even when nothing drafts: a mid-prompt sequence has hidden states the
     * drafter will need, and skipping would leave a permanent hole in its cache. A tree verify's
     * context rows store only the accepted path, at its committed positions (ADV_CTXTREE). */
    const RadBatch* const cb = sched_.block_context(step);
    if (cb) {
        if (tree_) RAD_TRY(advance_all(ADV_CTXTREE, 0, false));
        RAD_TRY(block_pass(cb, "context", step));
    }
    /* A snapshot carrying the drafter's window is saved now, with the step's context rows stored
     * and before the query pass and the step issued ahead (save_checkpoints). */
    if (drafter_snap_) {
        /* This skip applies only under --checkpoint-draft-window. No context pass behind a step
         * that saves a snapshot (every row reaped or cancelled, say) would leave the drafter's
         * window in the slot as the previous tenant's pages. Such a checkpoint is not committed
         * (Scheduler::skip_ckpt_commit), so no hit resumes from it, and is counted; warned once. */
        if (cfg_.checkpoint_draft_window && !cb) {
            for (const StepEntry& e : sched_.plan().e)
                if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) {
                    sched_.skip_ckpt_commit(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                    if (!ckpt_stale_warned_) {
                        ckpt_stale_warned_ = true;
                        RAD_WARN("step %d saves a checkpoint (slot %d) with no drafter context pass "
                                 "behind it, so the drafter's window in that slot would be stale: "
                                 "not committed (radiance:draft_window_stale_ckpt_total; "
                                 "--checkpoint-draft-window; warned once)", step, (int)e.ckpt_slot);
                    }
                }
        }
        ckpt_save_skip_ = cfg_.checkpoint_draft_window && !cb;
        const int ss = save_checkpoints();
        ckpt_save_skip_ = false;
        RAD_TRY(ss);
    }
    if (n <= 0) return RAD_OK;
    const RadBatch* qb = sched_.block_query(step);
    if (!qb) return RAD_OK;
    /* --draft-coupling: stage draws only once a query batch will actually run. */
    if (mtp_couple_) RAD_TRY(stage_couple_draws(block_row_.data(), n));
    RAD_TRY(advance_all(ADV_BLOCK, 0, false));
    RAD_TRY(block_pass(qb, "query", step));
    Rank& r0 = *ranks_[0];
    bool dspark_ev_armed = false;
    if (dspark_cutoff_ > 0.0 && dspark_keys_buf_ && !tree_) {
        const void* kp = r0.ctx.buf_ptr(dspark_keys_buf_);
        if (kp) {
            RAD_TRY(rad_memcpy_async(dspark_keys_host_, kp, dspark_keys_bytes_, r0.ctx.stream()));
            RAD_TRY(rad_event_record(dspark_ev_, r0.ctx.stream()));
            dspark_ev_armed = true;
        }
    }
    RAD_TRY(advance_all(ADV_BTAKE, steps, true, n));
    if (mtp_couple_) {
        /* Positions 1..steps of the drafting rows, on the stream of the slots below. */
        const void* state = r0.ctx.buf_ptr(couple_state_buf_);
        if (!state || steps > (int)drafter_.depth) return RAD_E_STATE;
        const int64_t pitch = couple_rows_ * (int64_t)sizeof(RadMtpCoupleState);
        RAD_TRY(rad_memcpy_2d_async(couple_readback_, pitch, state, pitch,
                                    (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), steps,
                                    r0.ctx.stream()));
    }
    int32_t max_card = -1;
    const StepPlan& bplan = sched_.plan();
    for (size_t i = 0; i < bplan.e.size(); ++i)
        if (bplan.e[i].card > max_card) max_card = bplan.e[i].card;
    for (int i = 0; i < n; ++i)
        if (block_row_[(size_t)i].card > max_card) max_card = block_row_[(size_t)i].card;
    const int64_t n_slots = max_card >= 0
                          ? std::min<int64_t>(cfg_.max_seqs, (int64_t)max_card + 1)
                          : (int64_t)cfg_.max_seqs;
    /* Zero-sync adaptive wide tree width (B=1): update per-slot accepted-token EWMA from the
     * just-fenced StepOut `so` before slots_host_ is overwritten asynchronously, and pick 15
     * (1 WMMA tile, M=16) on high-confidence streaks vs `steps` (wide tree, M=24..32) on
     * branching segments, keeping expect_draft and set_draft in exact lockstep. */
    static const bool kAdaptTreeOn = []() {
        const char* e = std::getenv("RADIANCE_ADAPTIVE_TREE");
        return !e || !*e || std::strcmp(e, "0") != 0;
    }();
    static const float kAdaptTreeThresh = []() {
        const char* e = std::getenv("RADIANCE_ADAPTIVE_TREE_THRESH");
        if (!e || !*e) return 12.5f;
        const float v = std::strtof(e, nullptr);
        return (v >= 1.0f && v <= 63.0f) ? v : 12.5f;
    }();
    static const float kAdaptTreeLongThresh = []() {
        const char* e = std::getenv("RADIANCE_ADAPTIVE_TREE_LONG_THRESH");
        if (!e || !*e) return 7.8f;
        const float v = std::strtof(e, nullptr);
        return (v >= 1.0f && v <= 63.0f) ? v : 7.8f;
    }();
    static const float kAdaptTreeFloor = []() {
        const char* e = std::getenv("RADIANCE_ADAPTIVE_TREE_FLOOR");
        if (!e || !*e) return 1.5f;
        const float v = std::strtof(e, nullptr);
        return (v >= 0.0f && v <= 63.0f) ? v : 1.5f;
    }();
    static const int kAdaptTreeNarrow = []() {
        const char* e = std::getenv("RADIANCE_ADAPTIVE_TREE_MIN");
        if (!e || !*e) return 15;
        const int v = std::atoi(e);
        return (v >= 7 && v <= 31) ? v : 15;
    }();
    int multi_cap = steps;
    if (tree_ && kAdaptTreeOn && n >= 2) {
        /* Keep total trunk verify rows n * (k + 1) <= 64 across all B = 2..16 so every fused
         * RDNA4 M<=64 decode kernel (gemm_iqr_multi, gemm_iqr_gated, gemm_i8a8_multi,
         * attn_tree_decode_ghq, and multi-sequence QSA sparse tree verify) stays active:
         *   n=2: 15 or 23 (M=32..48 <= 64)
         *   n=3: 15 (M=48 <= 64, 3 WMMA tiles)
         *   n=4: 15 (M=64 <= 64, 4 WMMA tiles)
         *   n=5..8: 7 (M=40..64 <= 64, 8-row short block)
         *   n=9..10: 5 (M=54..60), n=11..12: 4 (M=55..60), n=13..16: 3 (M=52..64) */
        const int fit64 = (64 / n) - 1;
        if (fit64 < 1) {
            multi_cap = 1;
        } else if (n >= 2 && n <= 4) {
            /* 15 nodes (16 rows = 1 exact WMMA tile per sequence): prevents 16-row QSA WMMA
             * tiles from straddling sequence boundaries at B=2..4 (halving 1M bkey reads at B=2). */
            multi_cap = std::min(steps, 15);
        } else {
            multi_cap = std::min(steps, fit64);
        }
    }
    block_k_exp_.assign((size_t)n, multi_cap);
    if (tree_ && kAdaptTreeOn && steps > kAdaptTreeNarrow) {
        if (tree_acc_ema_.size() < (size_t)cfg_.max_seqs) {
            tree_acc_ema_.assign((size_t)cfg_.max_seqs, 5.8f);
            tree_acc_seq_.assign((size_t)cfg_.max_seqs, 0);
            tree_narrow_.assign((size_t)cfg_.max_seqs, 1);
        }
        for (int i = 0; i < n; ++i) {
            const uint64_t seq = block_row_[(size_t)i].seq;
            const int32_t card = block_row_[(size_t)i].card;
            if (card < 0 || (size_t)card >= tree_acc_ema_.size()) continue;
            if (tree_acc_seq_[(size_t)card] != seq) {
                tree_acc_seq_[(size_t)card] = seq;
                tree_acc_ema_[(size_t)card] = 5.8f;
                tree_narrow_[(size_t)card]  = 1;
            }
            int64_t seq_ctx = 0;
            for (size_t j = 0; j < bplan.e.size(); ++j) {
                if (bplan.e[j].seq == seq) {
                    seq_ctx = bplan.e[j].ctx_len;
                    break;
                }
            }
            if (n <= 2) {
                const float eff_thresh = (seq_ctx >= 24576)
                                       ? std::min(kAdaptTreeThresh, kAdaptTreeLongThresh)
                                       : kAdaptTreeThresh;
                const float ema = tree_acc_ema_[(size_t)card];
                const bool prev_nar = tree_narrow_[(size_t)card] != 0;
                const bool hi_nar = prev_nar ? (ema >= eff_thresh - 0.5f)
                                             : (ema >= eff_thresh);
                const bool lo_nar = prev_nar ? (ema < kAdaptTreeFloor + 0.3f)
                                             : (ema < kAdaptTreeFloor);
                const bool use_nar = hi_nar || lo_nar;
                tree_narrow_[(size_t)card] = use_nar ? 1 : 0;
                block_k_exp_[(size_t)i] = use_nar ? std::min(kAdaptTreeNarrow, multi_cap) : multi_cap;
            }
        }
    }
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             n_slots * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
    block_rows_ = n;

    /* --draft-depth adaptive on a block drafter (DFlash2): truncate each row's verified draft
     * count from the running draft-head confidence product before issue_ahead launches verify. */
    if (depth_cfg_.on && mtp_couple_ && !tree_) {
        RAD_TRY(rad_event_record(depth_ev_[0], r0.ctx.stream()));
        const auto t_spin = std::chrono::steady_clock::now();
        while (!stopping_.load(std::memory_order_relaxed)) {
            const int q = rad_event_query(depth_ev_[0]);
            if (q != 0) break;
            if (std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t_spin).count() > (double)kDepthSpinUs)
                break;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
        RAD_TRY(rad_event_sync(depth_ev_[0]));
        const int mn = std::min(std::max(depth_cfg_.min, 1), steps);
        const int mx = std::min(depth_cfg_.max > 0 ? depth_cfg_.max : steps, steps);
        if (df2_lawless_ > 0) {
            for (int i = 0; i < n; ++i)
                depth_of_[(size_t)i] = draft_depth_block_cut(couple_readback_ + i, couple_rows_, mn,
                                                             mx, depth_cfg_.stat, depth_cfg_.stop,
                                                             df2_lawless_);
            return RAD_OK;
        }
        for (int i = 0; i < n; ++i) {
            double conf = 1.0;
            int k_eff = mn;
            for (int r = 1; r <= mx; ++r) {
                const RadMtpCoupleState& cs =
                    couple_readback_[(size_t)(r - 1) * (size_t)couple_rows_ + (size_t)i];
                if (cs.status != 1 || cs.count <= 0) {
                    /* Block drafter already computed all mx drafts in one pass; for greedy/lawless
                     * rows use full mx instead of the serial MTP lawless cap. */
                    k_eff = mx;
                    break;
                }
                double q = cs.q[0];
                if (depth_cfg_.stat == DRAFT_DEPTH_TOP) {
                    for (int j = 1; j < cs.count && j < 8; ++j)
                        if (cs.q[j] > q) q = cs.q[j];
                } else {
                    for (int j = 0; j < cs.count && j < 8; ++j)
                        if (cs.ids[j] == cs.x) { q = cs.q[j]; break; }
                }
                if (q < 0.0) q = 0.0;
                if (q > 1.0) q = 1.0;
                if (r <= mn) {
                    k_eff = r;
                    conf *= q;
                } else if (conf >= depth_cfg_.stop) {
                    k_eff = r;
                    conf *= q;
                } else {
                    break;
                }
            }
            depth_of_[(size_t)i] = k_eff;
        }
    } else if (dspark_ev_armed) {
        {
            /* Two-stage wait: block on tok_end_ (trunk + sampler + ADV_ACCEPT, ~2.1 ms before
             * DSpark ends) with zero CPU burn, pre-warm sleeping rank threads so issue_ahead pays
             * no futex wakeup, then actively spin on dspark_ev_ for sub-microsecond launch. */
            if (so.early && tok_end_) {
                RAD_TRY(rad_event_sync(tok_end_));
                so.tok_synced = true;
                if (barrier_) barrier_->prewarm((int)kDepthSpinUs);
            }
            bool ready = false;
            const auto t_spin = std::chrono::steady_clock::now();
            while (!stopping_.load(std::memory_order_relaxed)) {
                const int q = rad_event_query(dspark_ev_);
                if (q != 0) { ready = (q > 0); break; }
                if (std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t_spin).count() > (double)kDepthSpinUs)
                    break;
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
            if (!ready) RAD_TRY(rad_event_sync(dspark_ev_));
            auto key_score = [](uint64_t k) -> float {
                const uint32_t o = (uint32_t)(k >> 32);
                const uint32_t b = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
                float f = 0.0f;
                std::memcpy(&f, &b, sizeof f);
                return f;
            };
            static const bool auto_temp = [] {
                const char* e = std::getenv("RADIANCE_DSPARK_AUTO_TEMP");
                if (e && *e) return std::atoi(e) != 0;
                const char* c = std::getenv("RADIANCE_DSPARK_CUTOFF");
                const char* cr = std::getenv("RADIANCE_DSPARK_COST_RATIO");
                const char* ct = std::getenv("RADIANCE_DSPARK_COST_TABLE");
                return (!c || !*c) && (!cr || !*cr) && (!ct || !*ct);
            }();
            static const bool sm_mode = [] {
                const char* e = std::getenv("RADIANCE_DSPARK_SOFTMAX");
                return e && *e && std::atoi(e) != 0;
            }();
            static const double cost_ratio = [] {
                const char* e = std::getenv("RADIANCE_DSPARK_COST_RATIO");
                if (e && *e) {
                    const double v = std::atof(e);
                    if (v > 0.0 && v < 2.0) return v;
                }
                return 0.0;
            }();
            static const std::vector<double> cost_table = [] {
                std::vector<double> v;
                if (const char* e = std::getenv("RADIANCE_DSPARK_COST_TABLE"); e && *e) {
                    const char* q = e;
                    while (*q) {
                        char* end = nullptr;
                        const double x = std::strtod(q, &end);
                        if (end == q) break;
                        v.push_back(x);
                        q = end;
                        while (*q == ',' || *q == ' ') ++q;
                    }
                }
                return v;
            }();
            static const double margin_bias = [] {
                const char* e = std::getenv("RADIANCE_DSPARK_BIAS");
                return (e && *e) ? std::atof(e) : 0.0;
            }();
            const int mn = std::min(std::max(dspark_min_k_, 0), steps);
            for (int i = 0; i < n; ++i) {
                if (i >= dspark_wseqs_) {
                    depth_of_[(size_t)i] = steps;
                    continue;
                }
                const float req_temp = (size_t)i < block_row_.size() ? block_row_[(size_t)i].temp : 0.6f;
                /* Per-request temperature-calibrated cutoff for Unbound v2 + DSpark margin sigmoid:
                 *  - T<=0.05 (Greedy): tau=0.66, min_k=1
                 *  - T<=0.80 (Prod T=0.6): tau=0.67, min_k=1
                 *  - T> 0.80 (Unbound T=1.0+): tau=0.74, min_k=1 */
                const double row_tau = !auto_temp ? dspark_cutoff_
                                     : (req_temp <= 0.05f) ? 0.66
                                     : (req_temp <= 0.80f) ? 0.67
                                                           : 0.74;
                double ps[16];
                for (int l = 0; l < steps && l < 16; ++l) {
                    const uint64_t* row = dspark_keys_host_ +
                        (size_t)((int64_t)l * dspark_wseqs_ + i) * (size_t)dspark_keys_cols_;
                    double p = 1.0;
                    if (sm_mode) {
                        uint64_t g1 = 0ull;
                        double gmax = -1e30;
                        bool any_ms = false;
                        for (int64_t c = 0; c + 1 < dspark_keys_cols_; c += 2) {
                            if (row[c] > g1) g1 = row[c];
                            const uint64_t ms = row[c + 1];
                            if (ms) {
                                uint32_t mb = (uint32_t)(ms & 0xffffffffull);
                                uint32_t sb = (uint32_t)(ms >> 32);
                                float mf = 0.0f, sf = 0.0f;
                                std::memcpy(&mf, &mb, 4);
                                std::memcpy(&sf, &sb, 4);
                                if (sf > 0.0f) {
                                    if (!any_ms || (double)mf > gmax) gmax = (double)mf;
                                    any_ms = true;
                                }
                            }
                        }
                        if (!g1) {
                            p = 0.0;
                        } else if (any_ms) {
                            double gsum = 0.0;
                            for (int64_t c = 0; c + 1 < dspark_keys_cols_; c += 2) {
                                const uint64_t ms = row[c + 1];
                                if (!ms) continue;
                                uint32_t mb = (uint32_t)(ms & 0xffffffffull);
                                uint32_t sb = (uint32_t)(ms >> 32);
                                float mf = 0.0f, sf = 0.0f;
                                std::memcpy(&mf, &mb, 4);
                                std::memcpy(&sf, &sb, 4);
                                if (sf > 0.0f) gsum += (double)sf * std::exp((double)mf - gmax);
                            }
                            if (gsum > 0.0) {
                                const double s1 = (double)key_score(g1);
                                p = std::exp(s1 - gmax) / gsum;
                                if (p < 0.0) p = 0.0;
                                if (p > 1.0) p = 1.0;
                                if (dspark_temp_ != 1.0) p = std::pow(p, 1.0 / dspark_temp_);
                            }
                        }
                    } else {
                        uint64_t g1 = 0ull, g2 = 0ull;
                        for (int64_t c = 0; c < dspark_keys_cols_; ++c) {
                            const uint64_t v = row[c];
                            if (v > g1) { g2 = g1; g1 = v; }
                            else if (v > g2 && v != g1) { g2 = v; }
                        }
                        if (!g1) {
                            p = 0.0;
                        } else if (g2) {
                            const double margin = (double)key_score(g1) - (double)key_score(g2);
                            const double z = (margin - margin_bias) / dspark_temp_;
                            p = z >= 0.0 ? 1.0 / (1.0 + std::exp(-z))
                                         : std::exp(z) / (1.0 + std::exp(z));
                        }
                    }
                    ps[l] = p;
                }
                int k_eff = 0;
                if (!cost_table.empty()) {
                    double best_rate = -1.0;
                    double etok = 1.0, cum = 1.0;
                    for (int k = 0; k <= steps && k <= 16; ++k) {
                        if (k > 0) { cum *= ps[k - 1]; etok += cum; }
                        if (k < mn) continue;
                        const double tk = (size_t)k < cost_table.size() ? cost_table[(size_t)k]
                                                                        : cost_table.back();
                        if (tk <= 0.0) continue;
                        const double rate = etok / tk;
                        if (rate > best_rate) { best_rate = rate; k_eff = k; }
                    }
                } else if (cost_ratio > 0.0) {
                    double best_rate = -1.0;
                    double etok = 1.0, cum = 1.0;
                    for (int k = 0; k <= steps && k <= 16; ++k) {
                        if (k > 0) { cum *= ps[k - 1]; etok += cum; }
                        if (k < mn) continue;
                        const double rate = etok / (1.0 + (double)k * cost_ratio);
                        if (rate > best_rate) { best_rate = rate; k_eff = k; }
                    }
                } else {
                    double cum = 1.0;
                    for (int l = 0; l < steps && l < 16; ++l) {
                        cum *= ps[l];
                        if (cum >= row_tau) k_eff = l + 1;
                        else break;
                    }
                }
                if (k_eff < mn) k_eff = mn;
                if (k_eff > steps) k_eff = steps;
                depth_of_[(size_t)i] = k_eff;
                if (k_eff >= 0 && k_eff < 8) ++dspark_cut_hist_[k_eff];
            }
        }
    }
    return RAD_OK;
}

/* After commit: check the host's acceptance against the card's, which positioned the query pass
 * (a disagreement is a defect and the step is refused, as in finish_serial_drafter), move the
 * drafter's filled range, and publish each row's proposal from the slots. */
int Engine::finish_block_drafter(const StepOut& so) {
    if (!block_drafting()) return RAD_OK;
    if (block_rows_ > 0) {
        const StepPlan& plan = sched_.plan();
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0) continue;
            const StepSlot& S = slots_host_[e.card];   /* in range: the builder refuses others */
            if (S.acc != so.accepted[i] || S.tok[0] != so.token[i]) {
                RAD_ERR("drafter '%s': the card accepted %d draft(s) ending in token %d for "
                        "sequence %llu and the host %d ending in %d; the query pass ran from the "
                        "card's", drafter_.name, S.acc, S.tok[0], (unsigned long long)e.seq,
                        so.accepted[i], so.token[i]);
                sched_.block_end();
                return RAD_E_STATE;
            }
        }
    }
    sched_.block_end();
    if (block_rows_ <= 0) return RAD_OK;

    Rank& r0 = *ranks_[0];
    const int steps = block_steps_;
    draft_out_.assign((size_t)block_rows_ * (size_t)steps, 0);
    for (int i = 0; i < block_rows_; ++i) {
        const StepSlot& S = slots_host_[block_row_[(size_t)i].card];
        for (int j = 0; j < steps; ++j)
            draft_out_[(size_t)i * (size_t)steps + (size_t)j] = S.tok[1 + j];
    }
    /* -v: what each block pass proposed, a line a sequence, so two runs can be compared draft by
     * draft where acceptance alone cannot tell them apart (a drafter whose context is wrong still
     * drafts, and its rejected drafts change no token). */
    const bool show = (int)log_level() >= (int)Log::Debug;
    for (int i = 0; i < block_rows_; ++i) {
        const int32_t* d = &draft_out_[(size_t)i * (size_t)steps];
        if (show) {
            std::string t;
            for (int j = 0; j < steps; ++j) t += fmt(" %d", (int)d[j]);
            RAD_DEBUG("drafter '%s': sequence %llu proposes%s", drafter_.name,
                      (unsigned long long)block_row_[(size_t)i].seq, t.c_str());
        }
        /* As in finish_serial_drafter: the step issued ahead only carries a request whose answer
         * is fixed (Scheduler::step_next_locked), so this agrees with the count it verifies. A
         * tree's parents come from the same slot, as ADV_BTAKE took them. */
        if (!r0.sampler.allows_speculation(block_row_[(size_t)i].seq)) continue;
        const uint64_t seq = block_row_[(size_t)i].seq;
        const StepSlot& S = slots_host_[block_row_[(size_t)i].card];
        const bool cut_ok = (depth_cfg_.on && (size_t)i < depth_of_.size() && depth_of_[(size_t)i] > 0) ||
                            (dspark_cutoff_ > 0.0 && (size_t)i < depth_of_.size() && depth_of_[(size_t)i] >= 0);
        const int tree_k = (tree_ && (size_t)i < block_k_exp_.size() && block_k_exp_[(size_t)i] > 0)
                               ? std::min(block_k_exp_[(size_t)i], steps)
                               : steps;
        const int k_use = (!tree_ && cut_ok)
                              ? std::min((int)depth_of_[(size_t)i], steps)
                              : tree_k;
        const int rc = sched_.set_draft(seq, d, k_use, tree_ ? S.par : nullptr);
        if (mtp_couple_)
            RAD_TRY(bind_couple(seq, i, k_use, rc == RAD_OK, block_row_[(size_t)i].card));
    }
    return RAD_OK;
}

}  /* namespace rad */
