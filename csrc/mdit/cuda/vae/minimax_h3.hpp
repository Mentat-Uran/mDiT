#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

// ============================================================================
// MiniMax H3 Video VAE (ViT3DDecoder, dim=2048, 32 heads x 64 head_dim)
// ============================================================================

// Denormalize video latent in-place: z[c, t, h, w] = z * std[c] + mean[c].
void minimax_h3_vae_denorm_latent(cudaStream_t stream, float *z_cthw,
                                  const float *mean_c, const float *std_c,
                                  int c, int t, int h, int w);

// Transpose [C, T, H, W] FP32 -> [T * H * W, C] BF16 for ViT3DDecoder input.
void minimax_h3_vae_cthw_to_tokens(cudaStream_t stream, const float *z_cthw,
                                   __nv_bfloat16 *tokens_bf16, int c, int t,
                                   int h, int w);

// Split ViT3DDecoder per-head-interleaved QKV [B * S, heads * 3 * 64] into
// contiguous Q, K, V [B, S, heads, 64] BF16, applying non-affine per-head
// RMSNorm (eps) and partial split-half 3D RoPE on the first `rot_dim` (48) dims.
void minimax_h3_vit_qkv_rmsnorm_rope(
    cudaStream_t stream, const __nv_bfloat16 *qkv_bf16, const float *rope_cos,
    const float *rope_sin, __nv_bfloat16 *q_out, __nv_bfloat16 *k_out,
    __nv_bfloat16 *v_out, int batch, int seq_len, int num_heads, int head_dim,
    int rot_dim, float eps);

// Exact FP32-accumulated FlashAttention-2 for head_dim = 64 (non-causal),
// Q/Out in [B, Q_len, H, 64] BF16, K/V in [B, KV_len, H, 64] BF16.
void minimax_h3_flash_attention_d64_qk(cudaStream_t stream,
                                       const __nv_bfloat16 *q_bf16,
                                       const __nv_bfloat16 *k_bf16,
                                       const __nv_bfloat16 *v_bf16,
                                       __nv_bfloat16 *out_bf16, int batch,
                                       int q_len, int kv_len, int num_heads);

// Convenience wrapper for self-attention (q_len == kv_len == seq_len).
void minimax_h3_flash_attention_d64(cudaStream_t stream,
                                    const __nv_bfloat16 *q_bf16,
                                    const __nv_bfloat16 *k_bf16,
                                    const __nv_bfloat16 *v_bf16,
                                    __nv_bfloat16 *out_bf16, int batch,
                                    int seq_len, int num_heads);

// Vectorized row gather/scatter for Sol-H3-VAE windowed attention:
//   gather:  dst[i, :]          = src[indices[i], :]
//   scatter: dst[indices[i], :] = src[i, :]
// `row_dim` must be divisible by 8.
void minimax_h3_gather_rows_bf16(cudaStream_t stream,
                                 const __nv_bfloat16 *src,
                                 const std::int32_t *indices,
                                 __nv_bfloat16 *dst, int num_indices,
                                 int row_dim);

void minimax_h3_scatter_rows_bf16(cudaStream_t stream,
                                  const __nv_bfloat16 *src,
                                  const std::int32_t *indices,
                                  __nv_bfloat16 *dst, int num_indices,
                                  int row_dim);

// LayerNorm (weight + bias, FP32 accumulation) on [rows, cols] BF16.
void minimax_h3_layer_norm(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *weight,
                           const __nv_bfloat16 *bias, __nv_bfloat16 *out,
                           int rows, int cols, float eps);

// Unpatchify ViT3DDecoder output [B, T * H * W, 3 * 4 * 16 * 16] BF16 ->
// [B, 3, T * 4, H * 16, W * 16] FP32 (raw before ImageNet denorm).
void minimax_h3_vit_unpatchify(cudaStream_t stream,
                               const __nv_bfloat16 *tokens_bf16,
                               float *out_bcthw, int batch, int lat_t,
                               int lat_h, int lat_w, int patch_t, int patch_s,
                               int token_stride);

// ============================================================================
// MiniMax H3 Video VAE Encoder (3D Causal CNN EncoderFCN3D, FP16)
// ============================================================================

// TemporalIsolatedGroupNorm (per-frame GroupNorm over H*W per group, FP32 stats)
// with optional fused SiLU on [C, T, H, W] FP16.
void minimax_h3_enc_groupnorm_silu_f16(cudaStream_t stream,
                                       const __half *x_cthw,
                                       const __half *weight_c,
                                       const __half *bias_c, __half *out_cthw,
                                       int c, int t, int h, int w,
                                       int num_groups, float eps,
                                       bool apply_silu);

// Causal 3D convolution [C_in, T, H, W] FP16 -> [C_out, T_out, H_out, W_out] FP16
// with reflect spatial padding and causal front-only zero temporal padding.
// Supports optional fused bias + residual add. `col_scratch` holds at most
// `col_scratch_elems` FP16 elements; large outputs chunk automatically.
void minimax_h3_enc_causal_conv3d_f16(
    cublasHandle_t blas, cudaStream_t stream, const __half *in_cthw,
    const __half *weight_oik, const __half *bias_o,
    const __half *residual_cthw, __half *out_cthw, __half *col_scratch,
    std::size_t col_scratch_elems, int c_in, int c_out, int t_in, int h_in,
    int w_in, int kt, int kh, int kw, int stride_t, int stride_s, int pad_t,
    int pad_top, int pad_bottom, int pad_left, int pad_right);

// Extract posterior mean channels [0..23] from moments [48, T, H, W] FP16
// and normalize: z[c, t, h, w] = (moments[c, t, h, w] - mean[c]) / std[c].
void minimax_h3_enc_norm_mean_f16_to_f32(cudaStream_t stream,
                                         const __half *moments_f16,
                                         const float *mean_c,
                                         const float *std_c, float *out_z_f32,
                                         int z_ch, int t, int h, int w);

// ============================================================================
// MiniMax H3 Audio VAE (BigVGAN 32 kHz Stereo Decoder, FP32)
// ============================================================================

// Denormalize audio latent [C=32, ch=2, T_a] -> [2, 32, T_a] FP32.
void minimax_h3_audio_denorm_and_transpose(cudaStream_t stream,
                                           const float *z_c2t,
                                           const float *mean_c,
                                           const float *std_c,
                                           float *out_2ct, int c, int audio_t);

// General 1D convolution (batch B, [B, C_in, L] -> [B, C_out, L_out]) FP32.
// Uses im2col + cuBLAS GEMM for high throughput on large channels.
void minimax_h3_conv1d_f32(cublasHandle_t blas, cudaStream_t stream,
                           const float *in_bcl, const float *w_oik,
                           const float *bias_o, float *out_bol,
                           float *col_scratch, int batch, int c_in, int c_out,
                           int len_in, int kernel_size, int stride, int padding,
                           int dilation);

// General 1D transposed convolution (batch B, [B, C_in, L] -> [B, C_out, L_out]) FP32.
// Weight layout matches PyTorch ConvTranspose1d: [C_in, C_out, K].
void minimax_h3_conv_transpose1d_f32(cublasHandle_t blas, cudaStream_t stream,
                                     const float *in_bcl, const float *w_iok,
                                     const float *bias_o, float *out_bol,
                                     float *col_scratch, int batch, int c_in,
                                     int c_out, int len_in, int kernel_size,
                                     int stride, int padding);

// Alias-free UpSample1d (ratio=2, k=12 Kaiser-sinc): [B, C, L] -> [B, C, 2*L].
void minimax_h3_audio_upsample1d_x2(cudaStream_t stream, const float *in_bcl,
                                    const float *filter_12, float *out_bcl2,
                                    int batch, int channels, int len_in);

// Alias-free DownSample1d (ratio=2, k=12 Kaiser-sinc): [B, C, 2*L] -> [B, C, L].
void minimax_h3_audio_downsample1d_x2(cudaStream_t stream, const float *in_bcl2,
                                      const float *filter_12, float *out_bcl,
                                      int batch, int channels, int len_out);

// SnakeBeta in-place on [B, C, L]: x += (1 / (exp(beta[c]) + 1e-9)) * sin(exp(alpha[c]) * x)^2.
void minimax_h3_snake_beta_inplace(cudaStream_t stream, float *x_bcl,
                                   const float *log_alpha_c,
                                   const float *log_beta_c, int batch,
                                   int channels, int length);

// Elementwise FP32 helpers for BigVGAN residual sum / average / clamp.
void minimax_h3_f32_add_inplace(cudaStream_t stream, float *dst,
                                const float *src, std::size_t count);
void minimax_h3_f32_scale_inplace(cudaStream_t stream, float *dst, float scale,
                                  std::size_t count);
void minimax_h3_f32_clamp_inplace(cudaStream_t stream, float *dst, float lo,
                                  float hi, std::size_t count);

// ============================================================================
// MiniMax H3 Audio VAE Encoder (DAC + CausalAttention AttnProjection, FP32)
// ============================================================================

// Snake1d in-place on [B, C, L]: x += (1 / (alpha[c] + 1e-9)) * sin(alpha[c] * x)^2.
void minimax_h3_snake1d_inplace_f32(cudaStream_t stream, float *x_bcl,
                                    const float *alpha_c, int batch,
                                    int channels, int length);

// FP32 LayerNorm on [rows, cols] with affine weight + bias.
void minimax_h3_layernorm_f32(cudaStream_t stream, const float *x,
                              const float *weight, const float *bias,
                              float *out, int rows, int cols, float eps);

// Causal self-attention on qkv [B, T, 3 * 8 * 256] FP32 -> mean over 8 heads
// -> adaptive_avg_pool1d(256 -> 32) -> out [B, T, 32] FP32.
void minimax_h3_audio_causal_attn_pool_f32(cudaStream_t stream,
                                           const float *qkv_bt3hd,
                                           float *out_bt32, int batch,
                                           int seq_len);

// GeGLU (tanh-approx GELU(a) * b) FP32.
void minimax_h3_geglu_tanh_f32(cudaStream_t stream, const float *a,
                               const float *b, float *out, std::size_t count);

// Transpose [B, C, L] <-> [B, L, C] FP32.
void minimax_h3_transpose_bcl_to_blc_f32(cudaStream_t stream, const float *in,
                                         float *out, int batch, int c, int l);
void minimax_h3_transpose_blc_to_bcl_f32(cudaStream_t stream, const float *in,
                                         float *out, int batch, int l, int c);

// Normalize [2, 32, T] FP32 with (z - mean[c]) / std[c] -> [32, 2, T] FP32.
void minimax_h3_audio_norm_and_pack_f32(cudaStream_t stream, const float *z_2ct,
                                        const float *mean_c, const float *std_c,
                                        float *out_c2t, int c, int audio_t);

} // namespace mdit::gpu
