/* Qwen4-MoE uses the same HC / GDN / QSA / PLE graph as Qwen4-Exp, with its
 * own checkpoint identity and metadata namespace. Dimensions and source layouts
 * come from the checkpoint: Qwen4-35B-A3B-FP8 has BF16 trunk/HC linears,
 * individual FP8 experts with F32 inverse block scales, and globally scaled FP8
 * PLE shards, while QWEN4_QUANT "" allows future BF16 / IQR / W4A8H / INT8
 * releases or requantized containers to bind automatically. */
#define QWEN4_NS qwen4moe_fp8
#define QWEN4_ARCH_ID "qwen4moe"
#define QWEN4_QUANT ""
#define QWEN4_DESCRIPTION                                                      \
  "Qwen4-MoE: hybrid Gated DeltaNet / QSA, gated residuals, PLE and native MTP"
#include "../qwen4exp_fp8/qwen4exp_fp8.cpp"
