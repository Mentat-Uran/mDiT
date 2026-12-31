#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace mdit::models::flux3::ops {

// Unweighted LayerNorm + AdaLN ((1 + scale) * LN(x) + shift) -> BF16 with
// optional 2- or 3-span modulation:
//   row < split_row                   -> span A (scale_a, shift_a, prev_gate_a)
//   split_row <= row < split_row2     -> span B (scale_b, shift_b, prev_gate_b)
//   row >= split_row2 (if scale_c!=0) -> span C (scale_c, shift_c, prev_gate_c)
void layernorm_adaln_spans(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    __nv_bfloat16 *out_bf16, int rows, int hidden_dim, float eps,
    int split_row2 = -1, const __nv_bfloat16 *prev_gate_c = nullptr,
    const __nv_bfloat16 *scale_c = nullptr,
    const __nv_bfloat16 *shift_c = nullptr, int seq_len = 0);

// Same as `layernorm_adaln_spans`, fused directly into dynamic activation
// quantization (`ActFormat::NVFP4`, `ActFormat::FP8`, or `ActFormat::INT8`).
void fused_layernorm_adaln_quant_spans(
    cudaStream_t stream, gpu::ActFormat format, __nv_bfloat16 *x,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *prev_gate_a,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *scale_a,
    const __nv_bfloat16 *shift_a, int split_row, const __nv_bfloat16 *scale_b,
    const __nv_bfloat16 *shift_b, gpu::QuantizedActView out_act, int rows,
    int hidden_dim, float eps, int split_row2 = -1,
    const __nv_bfloat16 *prev_gate_c = nullptr,
    const __nv_bfloat16 *scale_c = nullptr,
    const __nv_bfloat16 *shift_c = nullptr, int seq_len = 0);

// Single-pass dual-output variant for SM120 hybrid W4A4 + W4A8 LoRA-A: emits
// both NVFP4 (bit-exact with `fused_layernorm_adaln_quant_spans`) and FP8 in
// one HBM read without a BF16 round-trip.
void fused_layernorm_adaln_quant_spans_dual(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    gpu::QuantizedActView out_nv4, gpu::QuantizedActView out_fp8, int rows,
    int hidden_dim, float eps, int split_row2 = -1,
    const __nv_bfloat16 *prev_gate_c = nullptr,
    const __nv_bfloat16 *scale_c = nullptr,
    const __nv_bfloat16 *shift_c = nullptr, int seq_len = 0);

// Precompute FLUX.3 4D RoPE (cos, sin) [lat_h * lat_w + text_len, 64] FP32
// on GPU (axes [32,32,32,32], image first with row/col*image_rope_scale, then text on axis 3).
void build_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int lat_h, int lat_w, int text_len,
                             float theta, float image_rope_scale);

// Fill one 2D image/reference grid segment of FLUX.3 4D RoPE tables at offset:
//   coords = (0, row * image_rope_scale, col * image_rope_scale, l_index)
void build_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int lat_h, int lat_w,
                                    float l_index, float theta,
                                    float image_rope_scale);

// Fill text segment of FLUX.3 4D RoPE tables: coords = (0, 0, 0, tok_idx).
void build_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int text_len, float theta);

} // namespace mdit::models::flux3::ops
