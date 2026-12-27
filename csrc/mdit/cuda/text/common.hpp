#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mdit::gpu {

// ============================================================================
// Shared 1D RoPE table builders (used by text encoders: Qwen3-VL, Qwen3.5)
// ============================================================================

// Precompute 1D RoPE (cos, sin) [seq_len, head_dim/2] FP32 on GPU.
void build_1d_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                          int seq_len, int head_dim, float theta);

// Precompute 1D RoPE (cos, sin) [seq_len, head_dim/2] FP32 with right-padding
// mapped to position 1 for `tok >= valid_len` (Flux3 Qwen3-VL convention).
void build_1d_rope_tables_padded(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int seq_len, int valid_len,
                                 int head_dim, float theta);

// ============================================================================
// Model-agnostic single-token (M = 1) GEMV kernels for LLM decoding (SM80+)
// ============================================================================

// FP8 E4M3 weight [N, K] x BF16 activation [K] -> BF16 [N] (FP32 acc).
// Optional residual add: y[n] = residual[n] + dot * w_scale (supports in-place).
// Requirements: K > 0 && (K % 16) == 0.
void fp8_gemv(cudaStream_t stream, const __nv_bfloat16 *x,
              const std::uint8_t *w_fp8, float w_scale,
              const __nv_bfloat16 *residual, __nv_bfloat16 *out, int n, int k);

// BF16 weight [N, K] x BF16 activation [K] -> FP32 [N] (used for tied lm_head).
// Requirements: K > 0 && (K % 8) == 0.
void bf16_gemv(cudaStream_t stream, const __nv_bfloat16 *x,
               const __nv_bfloat16 *w, float *out, int n, int k);

// BF16 weight [N, K] x BF16 activation [K] -> BF16 [N] (FP32 acc).
// Requirements: K > 0 && (K % 8) == 0.
void bf16_gemv(cudaStream_t stream, const __nv_bfloat16 *x,
               const __nv_bfloat16 *w, __nv_bfloat16 *out, int n, int k);

// Row-wise INT8 weight [N, K] x INT8 activation [K] -> BF16 [N] (__dp4a).
// Optional residual add (supports in-place out == residual).
// Requirements: K > 0 && (K % 16) == 0.
void int8_gemv(cudaStream_t stream, const std::int8_t *a_i8,
               const float *a_scale, const std::int8_t *w_i8,
               const float *w_scales, const __nv_bfloat16 *residual,
               __nv_bfloat16 *out, int n, int k);

// Row-wise INT8 weight [N, K] x INT8 activation [K] -> FP32 [N] (__dp4a, lm_head).
// Requirements: K > 0 && (K % 16) == 0.
void int8_gemv(cudaStream_t stream, const std::int8_t *a_i8,
               const float *a_scale, const std::int8_t *w_i8,
               const float *w_scales, float *out, int n, int k);

// Fused ComfyUI asym_w4a8_int8 (group_size=16) weight x INT8 activation [K]
// -> BF16 [N] via on-the-fly nibble decode + __dp4a (bit-exact with unpack + int8).
// Optional residual add (supports in-place out == residual).
// Requirements: K > 0 && (K % 16) == 0.
void w4a8_asym_gemv(cudaStream_t stream, const std::int8_t *a_i8,
                    const float *a_scale, const std::int8_t *qdata,
                    const std::uint8_t *s_rel_fp8, const float *codebook16,
                    const float *w_scales, const __nv_bfloat16 *residual,
                    __nv_bfloat16 *out, int n, int k);

} // namespace mdit::gpu
