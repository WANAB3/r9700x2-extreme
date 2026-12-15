/* rad-sidecar -- a weight sidecar: some of a container's plain weights, quantised, in a small
 * container of their own.
 *
 * usage: rad-sidecar <model.rad> -o <sidecar.rad> (--recipe FILE | --quant RULE | --add FILE)...
 *                    [--home DIR] [--plan-only] [-v]
 *
 * Every entry of <model.rad> the recipe's first matching rule decides (rad-convert's rules, the
 * same spellings, core/format/recipe.h) is read as f32 from its plain planes (bf16, f16 or f32)
 * and quantised by that rule's quantiser through the loop rad-convert writes containers by
 * (core/format/quantise.h), so the sidecar holds the numbers rad-convert would have written from
 * the same values. The engine serves it under `weight-sidecar: FILE`: each sidecar entry stands
 * in for the container's entry of the same name and logical shape (core/engine_bringup.cpp,
 * Engine::open_weight_sidecar). The container is only read.
 *
 * Refused: a matched entry that is a routed expert's (a layer's experts are the container's own
 * expert directory's run), or one whose planes are not plain floats (a quantised weight is not
 * quantised again here). A rule its quantiser declines (a norm under a matrix glob) leaves that
 * entry in the container, as rad-convert keeps it. The sidecar records the container's size and
 * entry count (sidecar.container_bytes / sidecar.container_entries), which the engine checks,
 * and the recipe as written.
 *
 * --add FILE.safetensors: every tensor of FILE, a plain bf16 / f16 / f32 one the container does not
 * hold, is written as stored under its own name (layer N for a `blk.N.` name): weights a plugin
 * declares beyond the container's, such as an out-of-tree architecture's adapter.
 * The sidecar then records sidecar.added_entries, and the engine serves its entries the container
 * lacks as additions; a sidecar of additions alone is not bound to the container's size.
 */
#include "iface.h"
#include "format/checkpoint.h"
#include "format/encoding.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "format/safetensors.h"
#include "plugin/registry.h"
#include "rad_quant.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace rad;

namespace {

void usage() {
    std::printf(
        "rad-sidecar -- some of a container's plain weights, quantised, as a sidecar the engine "
        "serves in their place\n"
        "\n"
        "usage: rad-sidecar <model.rad> -o <sidecar.rad> (--recipe FILE | --quant RULE | --add FILE)... "
        "[options]\n"
        "\n"
        "      --draft-dir D  convert a standalone DFlash2 drafter directory into a draft sidecar\n"
        "      --export-embed-head D  export token_embd & output.weight as BF16 into DIR (read-only)\n"
        "  -o, --out FILE     the sidecar to write\n"
        "      --recipe FILE  rules as rad-convert reads them: PATTERN  QUANTISER  key=value ...;\n"
        "                     the first rule whose glob matches an entry's name decides it; an\n"
        "                     entry no rule matches is left out\n"
        "      --quant RULE   'PATTERN=QUANTISER:key=value,...', ahead of the recipe file's\n"
        "                     rules. Repeatable\n"
        "      --home DIR     $RADIANCE_HOME (its quantizers/)\n"
        "      --plan-only    print what each matched entry becomes, write nothing\n"
        "      --add FILE     every tensor of a .safetensors (plain bf16 / f16 / f32, a name the\n"
        "                     container does not hold) written as stored, an added weight.\n"
        "                     Repeatable\n"
        "  -v, --verbose\n"
        "  -h, --help\n"
        "\n"
        "Serve it with weight-sidecar: <sidecar.rad> in the model's entry beside model: "
        "<model.rad>.\n");
}

std::string basename_of(const std::string& p) {
    const size_t s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

std::string enc_text(const RadEncoding& e) {
    char b[200];
    rad_enc_format(&e, b, sizeof b);
    return b;
}

struct Job {
    const RadFileEntry* e = nullptr;
    std::string         name;
    const CompiledRule* rule = nullptr;
    RadQuantWeight      qw{};
    RadEncoding         enc{};
    int64_t             idx = -1;
    int64_t             bytes = 0;
    double              err = -1;
};


struct DraftJob {
    std::string          name;
    int32_t              layer = -1;
    const SrcTensor*     s0 = nullptr;
    const SrcTensor*     s1 = nullptr;   /* non-null for dim-0 concat (ffn_gate_up) */
    uint32_t             src_dtype = RAD_DT_INVALID;
    int64_t              src_bytes = 0;
    const CompiledRule*  rule = nullptr; /* null = plain pass-through */
    RadQuantWeight       qw{};
    RadEncoding          enc{};
    int64_t              idx = -1;
    int64_t              bytes = 0;
    double               err = -1;
};

int run_draft_dir(const std::string& draft_dir, const std::string& out, const Recipe& recipe,
                  const std::map<const RecipeRule*, const CompiledRule*>& by_rule,
                  bool plan_only, bool verbose) {
    Checkpoint ckpt;
    RAD_TRY(ckpt.open_draft(draft_dir, "draft."));
    const char* arch = ckpt.meta().get("draft.architectures");
    if (!arch || !std::strstr(arch, "DFlash2")) {
        RAD_ERR("--draft-dir %s: draft.architectures is '%s'; only DFlash2DraftModel is supported",
                draft_dir.c_str(), arch ? arch : "(missing)");
        return 2;
    }
    const char* nl_s = ckpt.meta().get("draft.num_hidden_layers");
    const int64_t n_layers = nl_s ? std::strtoll(nl_s, nullptr, 10) : 0;
    if (n_layers <= 0 || n_layers > 64) {
        RAD_ERR("--draft-dir %s: invalid draft.num_hidden_layers (%lld)", draft_dir.c_str(),
                (long long)n_layers);
        return 2;
    }

    std::vector<DraftJob> jobs;
    auto check_plain = [&](const SrcTensor* st, const std::string& ck_name) -> bool {
        if (!st || !st->data || st->shape.empty()) {
            RAD_ERR("--draft-dir %s: missing tensor '%s'", draft_dir.c_str(), ck_name.c_str());
            return false;
        }
        if (st->rad_dtype != RAD_BF16 && st->rad_dtype != RAD_F16 && st->rad_dtype != RAD_F32) {
            RAD_ERR("--draft-dir %s: tensor '%s' is not plain bf16/f16/f32",
                    draft_dir.c_str(), ck_name.c_str());
            return false;
        }
        return true;
    };
    auto add1 = [&](const std::string& name, const std::string& ck_name, int32_t layer) -> bool {
        const SrcTensor* st = ckpt.find(ck_name);
        if (!check_plain(st, ck_name)) return false;
        DraftJob j;
        j.name = name;
        j.layer = layer;
        j.s0 = st;
        j.src_dtype = st->rad_dtype;
        j.src_bytes = st->bytes;
        j.qw.rank = (uint32_t)st->shape.size();
        for (uint32_t k = 0; k < j.qw.rank && k < RAD_MAX_RANK; ++k) j.qw.shape[k] = st->shape[k];
        const int64_t cols = j.qw.rank ? j.qw.shape[j.qw.rank - 1] : 1;
        int64_t rows = 1;
        for (uint32_t k = 0; k + 1 < j.qw.rank; ++k) rows *= j.qw.shape[k];
        j.qw.rows = rows;
        j.qw.cols = cols;
        j.qw.layer = layer;
        j.qw.expert = -1;
        jobs.push_back(std::move(j));
        return true;
    };
    auto add2 = [&](const std::string& name, const std::string& ck0, const std::string& ck1,
                    int32_t layer) -> bool {
        const SrcTensor* s0 = ckpt.find(ck0);
        const SrcTensor* s1 = ckpt.find(ck1);
        if (!check_plain(s0, ck0) || !check_plain(s1, ck1)) return false;
        if (s0->shape.size() != 2 || s1->shape.size() != 2 || s0->shape[1] != s1->shape[1] ||
            s0->rad_dtype != s1->rad_dtype) {
            RAD_ERR("--draft-dir %s: incompatible concat pair '%s' and '%s'",
                    draft_dir.c_str(), ck0.c_str(), ck1.c_str());
            return false;
        }
        DraftJob j;
        j.name = name;
        j.layer = layer;
        j.s0 = s0;
        j.s1 = s1;
        j.src_dtype = s0->rad_dtype;
        j.src_bytes = s0->bytes + s1->bytes;
        j.qw.rank = 2;
        j.qw.shape[0] = s0->shape[0] + s1->shape[0];
        j.qw.shape[1] = s0->shape[1];
        j.qw.rows = j.qw.shape[0];
        j.qw.cols = j.qw.shape[1];
        j.qw.layer = layer;
        j.qw.expert = -1;
        jobs.push_back(std::move(j));
        return true;
    };

    if (!add1("dflash.fc.weight",          "draft.fc.weight", -1) ||
        !add1("dflash.hidden_norm.weight", "draft.hidden_norm.weight", -1) ||
        !add1("dflash.norm.weight",        "draft.norm.weight", -1) ||
        !add1("dflash.sel_proj.weight",    "draft.candidate_selector.hidden_projection.weight", -1) ||
        !add1("dflash.sel_pred",           "draft.candidate_selector.predecessor_codebook", -1) ||
        !add1("dflash.sel_succ",           "draft.candidate_selector.successor_codebook", -1))
        return 2;

    for (int i = 0; i < (int)n_layers; ++i) {
        const std::string dp = "dflash.blk." + std::to_string(i) + ".";
        const std::string cp = "draft.layers." + std::to_string(i) + ".";
        if (!add1(dp + "attn_norm.weight",      cp + "input_layernorm.weight", i) ||
            !add1(dp + "ffn_norm.weight",       cp + "post_attention_layernorm.weight", i) ||
            !add1(dp + "attn_q_norm.weight",    cp + "self_attn.q_norm.weight", i) ||
            !add1(dp + "attn_k_norm.weight",    cp + "self_attn.k_norm.weight", i) ||
            !add1(dp + "attn_conv_proj.weight", cp + "attention_conv.kernel_projection.weight", i) ||
            !add1(dp + "attn_conv_base",        cp + "attention_conv.base_kernel", i) ||
            !add1(dp + "ffn_conv_proj.weight",  cp + "mlp_conv.kernel_projection.weight", i) ||
            !add1(dp + "ffn_conv_base",         cp + "mlp_conv.base_kernel", i) ||
            !add1(dp + "attn_q.weight",         cp + "self_attn.q_proj.weight", i) ||
            !add1(dp + "attn_k.weight",         cp + "self_attn.k_proj.weight", i) ||
            !add1(dp + "attn_v.weight",         cp + "self_attn.v_proj.weight", i) ||
            !add1(dp + "attn_output.weight",    cp + "self_attn.o_proj.weight", i) ||
            !add2(dp + "ffn_gate_up.weight",    cp + "mlp.gate_proj.weight",
                  cp + "mlp.up_proj.weight", i) ||
            !add1(dp + "ffn_down.weight",       cp + "mlp.down_proj.weight", i))
            return 2;
    }

    std::sort(jobs.begin(), jobs.end(), [](const DraftJob& a, const DraftJob& b) {
        return std::make_tuple(a.layer < 0 ? -1 : a.layer, a.name) <
               std::make_tuple(b.layer < 0 ? -1 : b.layer, b.name);
    });
    for (DraftJob& j : jobs) j.qw.name = j.name.c_str();

    int64_t src_bytes = 0, n_quant = 0, n_plain = 0;
    for (DraftJob& j : jobs) {
        src_bytes += j.src_bytes;
        const RecipeRule* r = recipe.match(j.name);
        if (r) {
            const CompiledRule& c = *by_rule.at(r);
            const int st = c.q->encoding(c.params.data(), (int)c.params.size(), &j.qw, &j.enc);
            if (st == RAD_OK && rad_enc_valid(&j.enc)) {
                j.rule = &c;
                ++n_quant;
                continue;
            }
            if (st == RAD_E_UNSUPPORTED) {
                if (verbose)
                    RAD_DEBUG("  %-52s declined by %s: stored plain", j.name.c_str(), c.q->name);
            } else {
                RAD_ERR("%s (%s) refuses '%s': %s", c.rule->origin.c_str(),
                        c.rule->quantizer.c_str(), j.name.c_str(),
                        st != RAD_OK ? rad_strerror(st) : "a malformed encoding");
                return 2;
            }
        }
        j.enc = rad_enc_plain(j.src_dtype);
        ++n_plain;
    }

    if (plan_only) {
        int64_t nb = 0;
        for (const DraftJob& j : jobs) {
            int64_t b = 0;
            for (int k = 0; k < j.enc.n_planes; ++k)
                b += rad_enc_plane_bytes(&j.enc.plane[k], j.qw.rows, j.qw.cols);
            nb += b;
            std::printf("%-52s %-16s -> %-48s %12lld -> %12lld bytes (%s)\n", j.name.c_str(),
                        enc_text(rad_enc_plain(j.src_dtype)).c_str(), enc_text(j.enc).c_str(),
                        (long long)j.src_bytes, (long long)b,
                        j.rule ? j.rule->q->name : "plain");
        }
        std::printf("plan: %zu entries (%lld quantised, %lld plain), %lld -> %lld bytes (%.3f)\n",
                    jobs.size(), (long long)n_quant, (long long)n_plain, (long long)src_bytes,
                    (long long)nb, src_bytes ? (double)nb / (double)src_bytes : 0.0);
        return 0;
    }

    RadWriter w;
    RAD_TRY(w.begin(out.c_str()));
    w.set_arch("dflash2");
    w.set_model_name(basename_of(draft_dir) + " (draft sidecar)");
    w.set_quant("draft");
    w.set_recipe(recipe.text());
    w.set_created_by("rad-sidecar");
    w.meta_s("sidecar.kind", "draft");
    for (size_t i = 0; i < ckpt.meta().keys.size(); ++i)
        w.meta_s(ckpt.meta().keys[i], ckpt.meta().vals[i]);

    for (DraftJob& j : jobs) {
        RadWriter::Weight ww;
        ww.name = j.name;
        ww.quantizer = j.rule ? j.rule->rule->quantizer : "none";
        ww.options = j.rule ? j.rule->rule->options_text() : "";
        ww.enc = j.enc;
        ww.rank = j.qw.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = j.qw.shape[k];
        ww.layer = j.layer;
        ww.expert = -1;
        ww.slot = 0;
        j.idx = w.add_weight(ww);
        if (j.idx < 0) { w.abort(); return 1; }
    }
    if (w.seal() < 0) { w.abort(); return 1; }

    int64_t written = 0;
    for (DraftJob& j : jobs) {
        if (!j.rule) {
            if (w.write_plane(j.idx, 0, 0, j.s0->data, j.s0->bytes) != RAD_OK) {
                w.abort(); return 1;
            }
            if (j.s1 && w.write_plane(j.idx, 0, j.s0->bytes, j.s1->data, j.s1->bytes) != RAD_OK) {
                w.abort(); return 1;
            }
            j.bytes = w.plane_bytes(j.idx, 0);
            written += j.bytes;
            if (verbose)
                std::printf("  %-52s plain -> %-40s %11lld bytes\n", j.name.c_str(),
                            enc_text(j.enc).c_str(), (long long)j.bytes);
            continue;
        }
        const CompiledRule& c = *j.rule;
        const RadEncoding se = rad_enc_plain(j.src_dtype);
        const int64_t C = j.qw.cols;
        const int64_t r0_lim = j.s1 ? j.s0->shape[0] : j.qw.rows;
        const void* d0 = j.s0->data;
        const void* d1 = j.s1 ? j.s1->data : nullptr;
        EncodedView sv0{}, sv1{};
        enc_view(se, r0_lim, C, &d0, &sv0);
        if (j.s1) enc_view(se, j.s1->shape[0], C, &d1, &sv1);

        double num = 0, den = 0;
        bool decodes = true;
        std::vector<float> dec;
        QuantIo io;
        io.read = [&](int64_t r0, int64_t n, float* o, std::string* why) -> int {
            int64_t done = 0;
            if (r0 < r0_lim) {
                const int64_t take = std::min(n, r0_lim - r0);
                const int st = enc_decode_rows(sv0, r0, take, o, why);
                if (st != RAD_OK) return st;
                done += take;
            }
            if (done < n) {
                const int64_t take = n - done;
                const int64_t lr = (r0 + done) - r0_lim;
                return enc_decode_rows(sv1, lr, take, o + done * C, why);
            }
            return RAD_OK;
        };
        io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
            return w.write_plane(j.idx, k, off, data, bytes);
        };
        io.band = [&](int64_t, int64_t n, const float* ref, const void* const* pd) {
            if (!decodes) return;
            EncodedView v;
            std::string why;
            enc_view(j.enc, n, C, pd, &v);
            dec.resize((size_t)(n * C));
            if (enc_decode_rows(v, 0, n, dec.data(), &why) != RAD_OK) {
                RAD_WARN("'%s': nothing decodes what %s wrote (%s); its error is not reported",
                         j.name.c_str(), c.q->name, why.c_str());
                decodes = false;
                return;
            }
            for (int64_t i = 0; i < n * C; ++i) {
                const double d = (double)ref[(size_t)i] - dec[(size_t)i], x = ref[(size_t)i];
                num += d * d;
                den += x * x;
            }
        };
        std::string why;
        const int st = quantise_weight(*c.q, c.params.data(), (int)c.params.size(), j.qw, j.enc,
                                       kQuantBandBytes, io, &why);
        if (st != RAD_OK) {
            RAD_ERR("'%s': %s", j.name.c_str(), why.c_str());
            w.abort();
            return 1;
        }
        j.err = decodes && den > 0 ? std::sqrt(num / den) : -1;
        j.bytes = 0;
        for (int k = 0; k < j.enc.n_planes; ++k) j.bytes += w.plane_bytes(j.idx, k);
        written += j.bytes;
        std::printf("  %-52s %-12s -> %-40s %11lld -> %11lld bytes  rel %.3e  (%s)\n",
                    j.name.c_str(), enc_text(se).c_str(), enc_text(j.enc).c_str(),
                    (long long)j.src_bytes, (long long)j.bytes, j.err, c.q->name);
    }
    if (w.finish() < 0) return 1;
    double worst = 0;
    for (const DraftJob& j : jobs) if (j.err > 0) worst = std::max(worst, j.err);
    std::printf("rad-sidecar: %s: %zu draft entries (%lld quantised, %lld plain) from %s, "
                "%lld -> %lld bytes of planes (%.3f), worst rel error %.3e\n",
                out.c_str(), jobs.size(), (long long)n_quant, (long long)n_plain,
                basename_of(draft_dir).c_str(), (long long)src_bytes, (long long)written,
                src_bytes ? (double)written / (double)src_bytes : 0.0, worst);
    return 0;
}


int export_embed_head(const std::string& model_rad, const std::string& out_dir) {
    RadFile f;
    RAD_TRY(f.open(model_rad.c_str()));
    ::mkdir(out_dir.c_str(), 0755);
    auto dump_weight = [&](const char* wname, const char* fname, int64_t* out_rows, int64_t* out_cols) -> int {
        const RadFileEntry* e = f.find(wname);
        if (!e || e->rank != 2) {
            RAD_ERR("--export-embed-head: '%s' not found (rank 2) in %s", wname, model_rad.c_str());
            return RAD_E_NOTFOUND;
        }
        const int64_t rows = e->shape[0], cols = e->shape[1];
        *out_rows = rows; *out_cols = cols;
        const RadEncoding& enc = f.encoding(*e);
        const std::string path = out_dir + "/" + fname;
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) { RAD_ERR("cannot open %s for writing", path.c_str()); return RAD_E_IO; }
        if (rad_enc_is(&enc, "plain") && enc.n_planes == 1 && enc.plane[0].dtype == RAD_BF16) {
            const RadFilePlane& pl = f.plane(*e, 0);
            const size_t nbytes = (size_t)rows * (size_t)cols * 2;
            if (std::fwrite(f.data(pl), 1, nbytes, fp) != nbytes) {
                std::fclose(fp); RAD_ERR("write failed on %s", path.c_str()); return RAD_E_IO;
            }
            std::fclose(fp);
            std::printf("  exported %-22s (plain bf16) -> %s (%lld x %lld, %.2f GiB)\n",
                        wname, path.c_str(), (long long)rows, (long long)cols,
                        (double)nbytes / (1024.0 * 1024.0 * 1024.0));
            return RAD_OK;
        }
        const void* ptrs[RAD_ENC_MAX_PLANES] = {};
        for (int k = 0; k < enc.n_planes; ++k) ptrs[k] = f.data(f.plane(*e, k));
        EncodedView view{};
        enc_view(enc, rows, cols, ptrs, &view);
        const int64_t band = 1024;
        std::vector<float> fbuf((size_t)band * (size_t)cols);
        std::vector<uint16_t> bbuf((size_t)band * (size_t)cols);
        for (int64_t r0 = 0; r0 < rows; r0 += band) {
            const int64_t nr = std::min(band, rows - r0);
            std::string why;
            const int st = enc_decode_rows(view, r0, nr, fbuf.data(), &why);
            if (st != RAD_OK) {
                std::fclose(fp);
                RAD_ERR("decode '%s' failed at row %lld: %s", wname, (long long)r0, why.c_str());
                return st;
            }
            const int64_t tot = nr * cols;
            for (int64_t i = 0; i < tot; ++i) {
                uint32_t u; std::memcpy(&u, &fbuf[(size_t)i], 4);
                bbuf[(size_t)i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
            if (std::fwrite(bbuf.data(), 2, (size_t)tot, fp) != (size_t)tot) {
                std::fclose(fp); RAD_ERR("write failed on %s", path.c_str()); return RAD_E_IO;
            }
        }
        std::fclose(fp);
        std::printf("  exported %-22s (decoded -> bf16) -> %s (%lld x %lld, %.2f GiB)\n",
                    wname, path.c_str(), (long long)rows, (long long)cols,
                    (double)(rows * cols * 2) / (1024.0 * 1024.0 * 1024.0));
        return RAD_OK;
    };
    int64_t vr = 0, vc = 0, hr = 0, hc = 0;
    RAD_TRY(dump_weight("token_embd.weight", "embed_tokens.bf16", &vr, &vc));
    RAD_TRY(dump_weight("output.weight",     "lm_head.bf16",      &hr, &hc));
    FILE* mf = std::fopen((out_dir + "/meta.json").c_str(), "wb");
    if (!mf) return RAD_E_IO;
    std::fprintf(mf, "{\n  \"vocab_size\": %lld,\n  \"hidden_size\": %lld,\n  \"dtype\": \"bfloat16\"\n}\n",
                 (long long)vr, (long long)vc);
    std::fclose(mf);
    return RAD_OK;
}

}  /* namespace */

int main(int argc, char** argv) {
    std::string in, draft_dir, export_eh, out, home = rad_home();
    std::vector<std::string> recipe_files, quant_flags, add_files;
    bool plan_only = false, verbose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) {
            return rad_flag_value("rad-sidecar", argc, argv, &i, what);
        };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "--draft-dir") draft_dir = next("--draft-dir");
        else if (a == "--export-embed-head") export_eh = next("--export-embed-head");
        else if (a == "-o" || a == "--out") out = next("--out");
        else if (a == "--recipe") recipe_files.push_back(next("--recipe"));
        else if (a == "--quant") quant_flags.push_back(next("--quant"));
        else if (a == "--home") home = next("--home");
        else if (a == "--add") add_files.push_back(next("--add"));
        else if (a == "--plan-only") plan_only = true;
        else if (a == "-v" || a == "--verbose") { verbose = true; log_set_level(Log::Debug); }
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "rad-sidecar: unrecognised argument '%s'. Try --help.\n",
                         a.c_str());
            return 2;
        } else if (in.empty()) in = a;
        else { std::fprintf(stderr, "rad-sidecar: more than one input given\n"); return 2; }
    }
    if (!export_eh.empty()) {
        if (in.empty()) { usage(); return 2; }
        return export_embed_head(in, export_eh);
    }
    if ((!in.empty() && !draft_dir.empty()) || (in.empty() && draft_dir.empty()) ||
        (out.empty() && !plan_only) ||
        (recipe_files.empty() && quant_flags.empty() && add_files.empty())) {
        usage();
        return 2;
    }

    /* ---- the rules, typed by the quantisers' own option tables */
    Recipe recipe;
    for (const std::string& q : quant_flags) {
        std::string why;
        if (recipe.add_flag(q, &why) < 0) {
            RAD_ERR("--quant %s: %s", q.c_str(), why.c_str());
            return 2;
        }
    }
    for (const std::string& f : recipe_files) {
        std::string text, why;
        if (!read_file_bytes(f, &text)) {
            RAD_ERR("--recipe %s cannot be read", f.c_str());
            return 2;
        }
        if (recipe.add_text(text, f, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
    }
    Registry& reg = rad_tools_registry();
    if (!recipe.rules().empty() && rad_load_quantizers(reg, home) < 0) return 1;   /* --add alone quantises nothing */
    std::deque<CompiledRule> compiled;
    std::map<const RecipeRule*, const CompiledRule*> by_rule;
    for (const RecipeRule& r : recipe.rules()) {
        compiled.emplace_back();
        std::string why;
        if (compiled.back().build(r, reg, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
        by_rule[&r] = &compiled.back();
    }

    if (!draft_dir.empty())
        return run_draft_dir(draft_dir, out, recipe, by_rule, plan_only, verbose);

    /* ---- the plan: every matched entry, its encoding as the quantiser answers it */
    RadFile f;
    RAD_TRY(f.open(in.c_str()));
    std::vector<Job> jobs;
    int64_t src_bytes = 0, declined = 0;
    for (int64_t i = 0; i < f.entry_count(); ++i) {
        const RadFileEntry& e = f.entry(i);
        const std::string name = f.str(e.name);
        const RecipeRule* r = recipe.match(name);
        if (!r) continue;
        const RadEncoding& se = f.encoding(e);
        if (e.expert >= 0) {
            RAD_ERR("%s (%s) matches '%s', a routed expert's weight: a layer's experts are the "
                    "container's own expert directory's run, so a sidecar does not replace them",
                    r->origin.c_str(), r->pattern.c_str(), name.c_str());
            return 2;
        }
        const uint32_t dt = se.n_planes == 1 ? se.plane[0].dtype : (uint32_t)RAD_DT_INVALID;
        if (!rad_enc_is(&se, "plain") || se.n_planes != 1 ||
            (dt != RAD_BF16 && dt != RAD_F16 && dt != RAD_F32)) {
            RAD_ERR("%s (%s) matches '%s', which the container holds as %s: only plain bf16 / "
                    "f16 / f32 weights are quantised here, not a quantised one again",
                    r->origin.c_str(), r->pattern.c_str(), name.c_str(), enc_text(se).c_str());
            return 2;
        }
        Job j;
        j.e = &e;
        j.name = name;
        j.rule = by_rule[r];
        j.qw.name = nullptr;
        j.qw.rank = e.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) j.qw.shape[k] = e.shape[k];
        const int64_t cols = e.rank ? e.shape[e.rank - 1] : 1;
        int64_t rows = 1;
        for (uint32_t k = 0; k + 1 < e.rank; ++k) rows *= e.shape[k];
        j.qw.rows = rows;
        j.qw.cols = cols;
        j.qw.layer = e.layer;
        j.qw.expert = -1;
        j.qw.importance = nullptr;
        jobs.push_back(std::move(j));
    }
    /* names point into the jobs' own strings once the vector stops moving */
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    std::vector<Job> keep;
    for (Job& j : jobs) {
        const CompiledRule& c = *j.rule;
        const int st = c.q->encoding(c.params.data(), (int)c.params.size(), &j.qw, &j.enc);
        if (st == RAD_E_UNSUPPORTED) {
            ++declined;
            if (verbose)
                RAD_DEBUG("  %-52s declined by %s: stays in the container", j.name.c_str(),
                          c.q->name);
            continue;
        }
        if (st != RAD_OK || !rad_enc_valid(&j.enc)) {
            RAD_ERR("%s (%s) refuses '%s': %s", c.rule->origin.c_str(), c.rule->quantizer.c_str(),
                    j.name.c_str(), st != RAD_OK ? rad_strerror(st) : "a malformed encoding");
            return 2;
        }
        keep.push_back(std::move(j));
    }
    jobs.swap(keep);
    /* ---- --add: tensors written as stored, under names the container does not hold */
    std::deque<SafeTensorsFile> add_st;
    std::vector<const StTensor*> adds;
    std::map<std::string, int> add_names;
    for (const std::string& af : add_files) {
        add_st.emplace_back();
        if (add_st.back().open(af) != RAD_OK) {
            RAD_ERR("--add %s cannot be read as a .safetensors", af.c_str());
            return 2;
        }
        for (const StTensor& t : add_st.back().tensors()) {
            if (t.dtype != RAD_BF16 && t.dtype != RAD_F16 && t.dtype != RAD_F32) {
                RAD_ERR("--add %s: '%s' is %s; only plain bf16 / f16 / f32 tensors are added", af.c_str(),
                        t.name.c_str(), t.dtype_str.c_str());
                return 2;
            }
            if (t.shape.empty() || t.shape.size() > RAD_MAX_RANK) {
                RAD_ERR("--add %s: '%s' has rank %zu", af.c_str(), t.name.c_str(), t.shape.size());
                return 2;
            }
            if (f.find(t.name)) {
                RAD_ERR("--add %s: %s already holds '%s'; an added weight is a new one (a recipe rule "
                        "re-encodes an existing one)", af.c_str(), in.c_str(), t.name.c_str());
                return 2;
            }
            if (add_names[t.name]++) {
                RAD_ERR("--add: '%s' is given twice", t.name.c_str());
                return 2;
            }
            adds.push_back(&t);
        }
    }
    if (jobs.empty() && adds.empty()) {
        RAD_ERR("no entry of %s is matched by a rule its quantiser takes (%lld declined): "
                "nothing to write", in.c_str(), (long long)declined);
        return 2;
    }
    /* movement-unit order, as rad-convert writes: model-level weights, then each layer's */
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
        return std::make_tuple(a.e->layer < 0 ? -1 : a.e->layer, a.name) <
               std::make_tuple(b.e->layer < 0 ? -1 : b.e->layer, b.name);
    });
    /* the sort moved the names; point each at its own string again */
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    for (const Job& j : jobs) src_bytes += (int64_t)j.e->bytes;
    if (plan_only) {
        int64_t nb = 0;
        for (const Job& j : jobs) {
            int64_t b = 0;
            for (int k = 0; k < j.enc.n_planes; ++k)
                b += rad_enc_plane_bytes(&j.enc.plane[k], j.qw.rows, j.qw.cols);
            nb += b;
            std::printf("%-52s %-24s -> %-48s %12lld -> %12lld bytes (%s)\n", j.name.c_str(),
                        enc_text(f.encoding(*j.e)).c_str(), enc_text(j.enc).c_str(),
                        (long long)j.e->bytes, (long long)b, j.rule->q->name);
        }
        for (const StTensor* t : adds)
            std::printf("%-52s added, %s, %lld bytes\n", t->name.c_str(), t->dtype_str.c_str(), (long long)t->bytes);
        std::printf("plan: %zu entries, %lld -> %lld bytes (%.3f); %lld declined; %zu added\n", jobs.size(),
                    (long long)src_bytes, (long long)nb,
                    src_bytes ? (double)nb / (double)src_bytes : 0.0, (long long)declined, adds.size());
        return 0;
    }

    /* ---- the sidecar */
    {
        struct stat so{};
        if (::stat(out.c_str(), &so) == 0) {
            auto refuse_same = [&](const std::string& p, const char* what) -> bool {
                struct stat si{};
                if (::stat(p.c_str(), &si) == 0 && si.st_dev == so.st_dev && si.st_ino == so.st_ino) {
                    RAD_ERR("%s: output path resolves to %s '%s'; write the sidecar to a separate "
                            "file", out.c_str(), what, p.c_str());
                    return true;
                }
                return false;
            };
            if (refuse_same(in, "the input container")) return 2;
            for (const std::string& p : add_files)
                if (refuse_same(p, "--add file")) return 2;
        }
    }
    RadWriter w;
    RAD_TRY(w.begin(out.c_str()));
    w.set_arch(f.str(f.header().arch_id));
    w.set_model_name(std::string(f.str(f.header().model_name)) + " (weight sidecar)");
    w.set_quant("sidecar");
    w.set_recipe(recipe.text());
    w.set_created_by("rad-sidecar");
    w.meta_i("sidecar.container_bytes", f.size());
    w.meta_i("sidecar.container_entries", f.entry_count());
    w.meta_s("sidecar.container", basename_of(in));
    if (!adds.empty()) w.meta_i("sidecar.added_entries", (int64_t)adds.size());
    for (Job& j : jobs) {
        RadWriter::Weight ww;
        ww.name = j.name;
        ww.quantizer = j.rule->rule->quantizer;
        ww.options = j.rule->rule->options_text();
        ww.enc = j.enc;
        ww.rank = j.e->rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = j.e->shape[k];
        ww.layer = j.e->layer;
        ww.expert = -1;
        ww.slot = 0;
        j.idx = w.add_weight(ww);
        if (j.idx < 0) { w.abort(); return 1; }
    }
    std::vector<int64_t> add_idx;
    for (const StTensor* t : adds) {
        RadWriter::Weight ww;
        ww.name = t->name;
        ww.enc = rad_enc_plain(t->dtype);
        ww.rank = (uint32_t)t->shape.size();
        for (size_t k = 0; k < t->shape.size(); ++k) ww.shape[k] = t->shape[k];
        int l = -1, at = 0;
        if (std::sscanf(t->name.c_str(), "blk.%d.%n", &l, &at) == 1 && at > 0) ww.layer = l;
        add_idx.push_back(w.add_weight(ww));
        if (add_idx.back() < 0) { w.abort(); return 1; }
    }
    if (w.seal() < 0) { w.abort(); return 1; }
    for (size_t i = 0; i < adds.size(); ++i)
        if (w.write_plane(add_idx[i], 0, 0, adds[i]->data, (int64_t)adds[i]->bytes) < 0) { w.abort(); return 1; }
    int64_t written = 0;
    for (Job& j : jobs) {
        const CompiledRule& c = *j.rule;
        const RadEncoding& se = f.encoding(*j.e);
        const RadFilePlane& sp = f.plane(*j.e, 0);
        const void* sd = f.data(sp);
        EncodedView sv;
        enc_view(se, j.qw.rows, j.qw.cols, &sd, &sv);
        const int64_t C = j.qw.cols;
        double num = 0, den = 0;
        bool decodes = true;
        std::vector<float> dec;
        QuantIo io;
        io.read = [&](int64_t r0, int64_t n, float* o, std::string* why) {
            return enc_decode_rows(sv, r0, n, o, why);
        };
        io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
            return w.write_plane(j.idx, k, off, data, bytes);
        };
        io.band = [&](int64_t, int64_t n, const float* ref, const void* const* pd) {
            if (!decodes) return;
            EncodedView v;
            std::string why;
            enc_view(j.enc, n, C, pd, &v);
            dec.resize((size_t)(n * C));
            if (enc_decode_rows(v, 0, n, dec.data(), &why) != RAD_OK) {
                RAD_WARN("'%s': nothing decodes what %s wrote (%s); its error is not reported",
                         j.name.c_str(), c.q->name, why.c_str());
                decodes = false;
                return;
            }
            for (int64_t i = 0; i < n * C; ++i) {
                const double d = (double)ref[(size_t)i] - dec[(size_t)i], x = ref[(size_t)i];
                num += d * d;
                den += x * x;
            }
        };
        std::string why;
        const int st = quantise_weight(*c.q, c.params.data(), (int)c.params.size(), j.qw, j.enc,
                                       kQuantBandBytes, io, &why);
        if (st != RAD_OK) {
            RAD_ERR("'%s': %s", j.name.c_str(), why.c_str());
            w.abort();
            return 1;
        }
        j.err = decodes && den > 0 ? std::sqrt(num / den) : -1;
        j.bytes = 0;
        for (int k = 0; k < j.enc.n_planes; ++k) j.bytes += w.plane_bytes(j.idx, k);
        written += j.bytes;
        std::printf("  %-52s %-22s -> %-40s %11lld -> %11lld bytes  rel %.3e  (%s)\n",
                    j.name.c_str(), enc_text(se).c_str(), enc_text(j.enc).c_str(),
                    (long long)j.e->bytes, (long long)j.bytes, j.err, c.q->name);
    }
    if (w.finish() < 0) return 1;
    double worst = 0;
    for (const Job& j : jobs) worst = std::max(worst, j.err);
    std::printf("rad-sidecar: %s: %zu entries of %s, %lld -> %lld bytes of planes (%.3f), worst "
                "rel error %.3e; %lld declined (left in the container); %zu added\n", out.c_str(),
                jobs.size(), basename_of(in).c_str(), (long long)src_bytes, (long long)written,
                src_bytes ? (double)written / (double)src_bytes : 0.0, worst, (long long)declined, adds.size());
    return 0;
}
