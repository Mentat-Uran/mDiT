#pragma once

#include "cuda/dit_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace mdit::models::krea2::ops {

// Single-pass residual + RMSNorm + AdaLN writing BOTH NVFP4 (for W4A4 layers)
// and FP8 (for W4A8 sensitive/LoRA layers) from shared memory.
void fused_residual_rmsnorm_adaln_quant_dual(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *mod_scale, const __nv_bfloat16 *mod_shift,
    gpu::QuantizedActView out_nvfp4, gpu::QuantizedActView out_fp8, int rows,
    int hidden_dim, float eps, int split_row = -1,
    const __nv_bfloat16 *prev_gate_b = nullptr,
    const __nv_bfloat16 *mod_scale_b = nullptr,
    const __nv_bfloat16 *mod_shift_b = nullptr, int seq_len = 0,
    int row_offset = 0);

// Weighted sum along axis 1: out[b, d] = sum_{k=0..n-1} x[b, k, d] * w[k].
void weighted_sum_axis1(cudaStream_t stream, const __nv_bfloat16 *x,
                             const __nv_bfloat16 *weights, __nv_bfloat16 *out,
                             int batch, int n, int dim);

// Krea 2 patchify [16, H, W] (NCHW FP32) -> [H/2 * W/2, 64] BF16,
// and unpatchify [H/2 * W/2, 64] BF16 -> [16, H, W] FP32.
void patchify(cudaStream_t stream, const float *latent_nchw,
                                __nv_bfloat16 *tokens_bf16, int h, int w);

void unpatchify(cudaStream_t stream,
                                  const __nv_bfloat16 *tokens_bf16,
                                  float *out_nchw, int h, int w);

// Precompute Krea 2 3-axis RoPE (cos, sin) [total_tokens, 64] FP32 on GPU.
void build_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int txt_len, int h_patches,
                             int w_patches, float theta);

// Fill one 2D image/reference grid segment of Krea 2 3-axis RoPE tables:
//   coords = (index, row, col), axes [32, 48, 48].
void build_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int h_patches,
                                    int w_patches, float index, float theta);

// Fill text segment of Krea 2 3-axis RoPE tables: coords = (0, 0, 0) -> cos=1, sin=0.
void build_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int txt_len);

} // namespace mdit::models::krea2::ops
