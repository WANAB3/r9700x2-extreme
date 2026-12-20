/* r4d_mistral5_shapes.inc -- shape hooks for Mistral 5 Nano (NemoChonk) ops. */

extern "C" int r4d_shape_mistral5_wide_read_norm(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const int64_t ns = pi(p, n_p, "n_stream", 3), dual = pi(p, n_p, "dual", 0);
    const int64_t rot = pi(p, n_p, "rot_i8", 0), grp = pi(p, n_p, "group", 128);
    if (M <= 0 || n < 128 || (n & 127) || ns != 3 || (grp != 128 && grp != 256) || (rot && (n % grp)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, ns, n),
        opd((uint32_t)RAD_F32, ns),
        opd((uint32_t)RAD_F32, n),
        dual ? opd((uint32_t)RAD_F32, ns) : opd_none(),
        dual ? opd((uint32_t)RAD_F32, n)  : opd_none(),
        opd(D, M, n),
        rot ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        rot ? opd((uint32_t)RAD_F32, M, n / grp) : opd_none(),
        dual ? opd(D, M, n) : opd_none(),
        (dual && rot) ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        (dual && rot) ? opd((uint32_t)RAD_F32, M, n / grp) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_wide_write(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const int64_t ns = pi(p, n_p, "n_stream", 3), init = pi(p, n_p, "init", 0);
    if (M <= 0 || n < 8 || (n & 7) || ns != 3) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, ns, n),
        opd(D, M, n),
        init ? opd_none() : opd((uint32_t)RAD_F32, ns),
        init ? opd_none() : opd((uint32_t)RAD_F32, ns),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_wide_write_read_norm(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const int64_t ns = pi(p, n_p, "n_stream", 3), dual = pi(p, n_p, "dual", 0);
    const int64_t rot = pi(p, n_p, "rot_i8", 0), grp = pi(p, n_p, "group", 128);
    if (M <= 0 || n < 128 || (n & 127) || ns != 3 || (grp != 128 && grp != 256) || (rot && (n % grp)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, ns, n),
        opd(D, M, n),
        opd_none(),
        opd((uint32_t)RAD_F32, ns),
        opd((uint32_t)RAD_F32, ns),
        opd((uint32_t)RAD_F32, ns),
        opd((uint32_t)RAD_F32, n),
        dual ? opd((uint32_t)RAD_F32, ns) : opd_none(),
        dual ? opd((uint32_t)RAD_F32, n)  : opd_none(),
        opd(D, M, n),
        rot ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        rot ? opd((uint32_t)RAD_F32, M, n / grp) : opd_none(),
        dual ? opd(D, M, n) : opd_none(),
        (dual && rot) ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        (dual && rot) ? opd((uint32_t)RAD_F32, M, n / grp) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_relu_sqr_clamp(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const char* mode = rad_param_gets(p, n_p, "out_mode", "bf16");
    if (M <= 0 || n < 32 || (n & 31)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const bool mxfp8 = !std::strcmp(mode, "mxfp8");
    const bool g128  = !std::strcmp(mode, "i8g128");
    const bool g256  = !std::strcmp(mode, "i8g256");
    if ((g128 && (n & 127)) || (g256 && (n & 255))) return RAD_E_UNSUPPORTED;
    const int64_t qg = mxfp8 ? 32 : (g128 ? 128 : (g256 ? 256 : 0));
    const uint32_t qdt = mxfp8 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_I8;
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd(D, M, n),
        qg ? opd(qdt, M, n) : opd_none(),
        qg ? opd((uint32_t)RAD_F32, M, n / qg) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_gdp_decode(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t q = pi(p, n_p, "q_len"), H = pi(p, n_p, "n_head");
    const int64_t K = pi(p, n_p, "head_k", 128), V = pi(p, n_p, "head_v", 64);
    const int64_t R = pi(p, n_p, "r", 3), CW = pi(p, n_p, "conv_width", 4);
    const int64_t rot = pi(p, n_p, "rot_i8", 0), grp = pi(p, n_p, "group", 128);
    if (q < 1 || q > 17 || H < 1 || K != 128 || V != 64 || R != 3 || CW != 4) return RAD_E_UNSUPPORTED;
    if (rot && (grp != 128 || ((H * V) % grp) != 0)) return RAD_E_UNSUPPORTED;
    const int64_t conv_dim = H * (K + R * (K + V));
    const int64_t qkvz_dim = conv_dim + H * V;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, q, qkvz_dim),
        opd(D, q, H * (1 + R)),
        opd((uint32_t)RAD_F32, conv_dim, CW),
        opd((uint32_t)RAD_F32, H),
        opd((uint32_t)RAD_F32, H),
        opd((uint32_t)RAD_F32, H * V),
        opd(D, 1, conv_dim, CW - 1 + q),
        opd_idx(1, 0, 1),
        opd((uint32_t)RAD_F32, 2, H, V, K),
        opd_idx(1, 6, 2),
        opd_idx(1, 0, q),
        opd_idx(2, 0, q, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_none(),
        opd(D, q, H * V),
        rot ? opd((uint32_t)RAD_I8, q, H * V) : opd_none(),
        rot ? opd((uint32_t)RAD_F32, q, (H * V) / grp) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_gdp_prefill(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "n_head");
    const int64_t K = pi(p, n_p, "head_k", 128), V = pi(p, n_p, "head_v", 64);
    const int64_t R = pi(p, n_p, "r", 3), CW = pi(p, n_p, "conv_width", 4);
    const int64_t rot = pi(p, n_p, "rot_i8", 0), grp = pi(p, n_p, "group", 128);
    if (M < 1 || H < 1 || K != 128 || V != 64 || R != 3 || CW != 4) return RAD_E_UNSUPPORTED;
    if (rot && (grp != 128 || ((H * V) % grp) != 0)) return RAD_E_UNSUPPORTED;
    const int64_t conv_dim = H * (K + R * (K + V));
    const int64_t qkvz_dim = conv_dim + H * V;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, qkvz_dim),
        opd(D, M, H * (1 + R)),
        opd((uint32_t)RAD_F32, conv_dim, CW),
        opd((uint32_t)RAD_F32, H),
        opd((uint32_t)RAD_F32, H),
        opd((uint32_t)RAD_F32, H * V),
        opd(D, 1, conv_dim, CW),
        opd_idx(1, 0, 1),
        opd((uint32_t)RAD_F32, 1, H, V, K),
        opd_idx(1, 1, 1),
        opd_idx(1, 0, M),
        opd_idx(2, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, H * V),
        rot ? opd((uint32_t)RAD_I8, M, H * V) : opd_none(),
        rot ? opd((uint32_t)RAD_F32, M, (H * V) / grp) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_kv_store(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), kv = pi(p, n_p, "n_head_kv", 1);
    const int64_t hd = pi(p, n_p, "head_dim", 256), bs = pi(p, n_p, "block_size", 16);
    if (M <= 0 || kv <= 0 || hd <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t nb = (M + bs - 1) / bs;
    const RadOpdDesc l[] = {
        opd(D, M, kv * hd),
        opd(D, M, kv * hd),
        opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(D, nb, kv, bs, 2 * hd),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_dsa_index_store(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), dim = pi(p, n_p, "dim", 128), bs = pi(p, n_p, "block_size", 16);
    const int64_t hb = pi(p, n_p, "hier_box", 0);
    if (M <= 0 || dim != 128 || bs <= 0 || (hb != 0 && (hb != 1 || bs != 16))) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t nb = (M + bs - 1) / bs;
    const RadOpdDesc l[] = {
        opd(D, M, dim),
        opd((uint32_t)RAD_F32, dim),
        opd((uint32_t)RAD_F32, dim),
        opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(D, nb, 1, bs, dim),
        hb ? opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE) : opd_none(),
        hb ? opd(D, nb, 1, bs, 16) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_dsa_score_topk(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "heads", 4), dim = pi(p, n_p, "dim", 128);
    const int64_t K = pi(p, n_p, "topk", 2048), bs = pi(p, n_p, "block_size", 16);
    const int64_t mc = pi(p, n_p, "max_ctx", 2048), hb = pi(p, n_p, "hier_box", 0);
    if (M <= 0 || H != 4 || dim != 128 || K < 1 || bs < 1 || mc < 1 || (hb != 0 && (hb != 1 || bs != 16)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t nb = (mc + bs - 1) / bs;
    const RadOpdDesc l[] = {
        opd(D, M, H * dim),
        opd(D, M, H),
        opd(D, nb, 1, bs, dim),
        opd_idx(1, nb, nb),
        opd_idx(M, 0, mc),
        opd_idx(2, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_none(),
        opd((uint32_t)RAD_I32, M, K),
        opd((uint32_t)RAD_I32, M),
        opd_none(),
        hb ? opd(D, nb, 1, bs, 16) : opd_none(),
        hb ? opd_idx(1, nb, nb) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mistral5_mqa_sparse_h256(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "n_head", 8);
    const int64_t hd = pi(p, n_p, "head_dim", 256), bs = pi(p, n_p, "block_size", 16);
    const int64_t K = pi(p, n_p, "topk", 2048);
    const int64_t rot = pi(p, n_p, "rot_i8", 0), grp = pi(p, n_p, "group", 128);
    if (M <= 0 || H < 1 || hd != 256 || bs < 1 || K < 1) return RAD_E_UNSUPPORTED;
    if (rot && grp != 128) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t nb = (M + bs - 1) / bs;
    const RadOpdDesc l[] = {
        opd(D, M, H * hd),
        opd(D, nb, 1, bs, 2 * hd),
        opd_idx(1, nb, nb),
        opd_idx(M, 0, M),
        opd_idx(2, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_none(),
        opd_none(),
        opd_none(),
        opd(D, M, H * hd),
        rot ? opd((uint32_t)RAD_I8, M, H * hd) : opd_none(),
        rot ? opd((uint32_t)RAD_F32, M, (H * hd) / grp) : opd_none(),
    };
    R4D_PICK(l);
}
