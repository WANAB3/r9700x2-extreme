/* r4d_mistral5.h -- launches, scratch hooks and shape hooks for Mistral 5 Nano (NemoChonk).
 * Included by r4d_plugin.h inside its extern "C". */
#ifndef R4D_MISTRAL5_H
#define R4D_MISTRAL5_H

/* r4d_mistral5.hip & r4d_ar_entry.hip */
int     r4d_rad_mistral5_wide_read_norm(const RadArgs*, RadStream);
int     r4d_rad_mistral5_wide_write(const RadArgs*, RadStream);
int     r4d_rad_mistral5_wide_write_read_norm(const RadArgs*, RadStream);
int     r4d_rad_mistral5_ar_wide_write_read_norm(const RadArgs*, RadStream);
int     r4d_mistral5_add_inplace_bf16(const RadTensor* dst, const RadTensor* src, RadStream stream);
int     r4d_mistral5_ar_wwrn_p2p(const RadArgs* a, RadStream stream,
                                 long peer_scratch, long my_scratch,
                                 long peer_flags, long my_flags,
                                 long seq_ctrs, long slot_stride16,
                                 int max_blocks, int drain);
int     r4d_rad_mistral5_relu_sqr_clamp(const RadArgs*, RadStream);
int     r4d_rad_mistral5_gdp_decode(const RadArgs*, RadStream);
int     r4d_rad_mistral5_gdp_prefill(const RadArgs*, RadStream);
int64_t r4d_rad_mistral5_gdp_prefill_scratch(const RadArgs*);
int     r4d_rad_mistral5_kv_store(const RadArgs*, RadStream);
int     r4d_rad_mistral5_dsa_index_store(const RadArgs*, RadStream);
int     r4d_rad_mistral5_dsa_score_topk(const RadArgs*, RadStream);
int64_t r4d_rad_mistral5_dsa_score_topk_scratch(const RadArgs*);
int     r4d_rad_mistral5_mqa_sparse_h256(const RadArgs*, RadStream);
int64_t r4d_rad_mistral5_mqa_sparse_h256_scratch(const RadArgs*);

/* r4d_mistral5_shapes.inc */
int r4d_shape_mistral5_wide_read_norm(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_wide_write(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_wide_write_read_norm(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_relu_sqr_clamp(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_gdp_decode(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_gdp_prefill(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_kv_store(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_dsa_index_store(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_dsa_score_topk(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mistral5_mqa_sparse_h256(const RadParam*, int, int, RadOpdDesc*);

#endif
