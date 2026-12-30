#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace mdit::gpu {

// Transpose [24, T, H, W] FP32 -> [T, H, W, 24] BF16 while applying the extra
// per-channel normalization expected by MiniMaxH3LatentUpscaler: (z - mean)/std.
void minimax_h3_upscaler_in_norm(cudaStream_t stream, const float *z_cthw,
                                 const float *mean_c, const float *std_c,
                                 __nv_bfloat16 *out_thwc, int c, int t, int h,
                                 int w);

// Denormalize [T, H, W, 24] BF16 -> [24, T, H, W] FP32: y * std + mean.
void minimax_h3_upscaler_out_denorm(cudaStream_t stream,
                                    const __nv_bfloat16 *in_thwc,
                                    const float *mean_c, const float *std_c,
                                    float *out_cthw, int c, int t, int h,
                                    int w);

// Clip-wide GroupNorm (32 groups) + optional FiLM modulation ((1+scale)*gn + shift)
// + SiLU on [T, H, W, C] BF16. `stats_buf` needs 64 floats (32 sum + 32 sum_sq).
void minimax_h3_upscaler_gn32_silu(cudaStream_t stream, const __nv_bfloat16 *x,
                                   const __nv_bfloat16 *weight,
                                   const __nv_bfloat16 *bias,
                                   const __nv_bfloat16 *mod_scale,
                                   const __nv_bfloat16 *mod_shift,
                                   __nv_bfloat16 *out, float *stats_buf,
                                   int voxels, int channels, float eps);

// 3x3x3 Conv3d (pad=1, stride=1) on THWC BF16 via per-frame 2D spatial im2col
// + 3 temporal-tap cuBLAS BF16 TC GEMMs (L2-resident col buffer, 3x less DRAM).
// `w_3_o_9_i` has shape [3, c_out, 9, c_in] BF16 (dt in {-1, 0, +1}, spatial (dy, dx)).
// `col_scratch` needs at least `h * w * 9 * c_in` BF16 elements.
// If `residual != nullptr`, adds `residual` into `out` (supports in-place out == residual).
void minimax_h3_upscaler_conv3d_3x3x3(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *in_thwc,
    const __nv_bfloat16 *w_3_o_9_i, const __nv_bfloat16 *bias_o,
    const __nv_bfloat16 *residual_thwc, __nv_bfloat16 *out_thwc,
    __nv_bfloat16 *col_scratch, int t, int h, int w, int c_in, int c_out);

// Depthwise temporal conv (kernel_size=5, pad=2) on [T, H, W, C] BF16.
// `dw_w_ck` has shape [C, 5] BF16, `dw_b_c` has shape [C] BF16.
void minimax_h3_upscaler_temporal_dwconv5(cudaStream_t stream,
                                          const __nv_bfloat16 *in_thwc,
                                          const __nv_bfloat16 *dw_w_ck,
                                          const __nv_bfloat16 *dw_b_c,
                                          __nv_bfloat16 *out_thwc, int t, int h,
                                          int w, int channels);

// Spatial bilinear resize (align_corners=False, identical to trilinear when
// out_t == in_t) on [T, H_in, W_in, C] -> [T, H_out, W_out, C] BF16.
void minimax_h3_upscaler_bilinear_thwc(cudaStream_t stream,
                                       const __nv_bfloat16 *in_thwc,
                                       __nv_bfloat16 *out_thwc, int t, int in_h,
                                       int in_w, int out_h, int out_w,
                                       int channels);

} // namespace mdit::gpu
