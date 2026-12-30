#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

// Row-major FP32 linear: out[rows, out_f] = in[rows, in_f] @ w[out_f, in_f]^T + bias[out_f].
void minimax_h3_f32_linear(cublasHandle_t blas, cudaStream_t stream,
                           const float *in_f32, const float *w_f32,
                           const float *bias_f32, float *out_f32, int rows,
                           int in_features, int out_features);

// Evaluate pruned AdaLN curve projection for the 5 active MiniMax H3 segments:
//   seg 0 (text,        tag=1, t=t_v),
//   seg 1 (audio,       tag=2, t=t_a),
//   seg 2 (video/vis,   tag=0, t=t_v),
//   seg 3 (cond/ref v,  tag=0, t=t_cond_v),
//   seg 4 (cond/ref a,  tag=2, t=t_cond_a).
// `w_f16`: [3 * 6 * hidden, 8] F16, `b_f16`: [3 * 6 * hidden] F16.
// `t_4x8`: 4 * 8 floats on device [t_v, t_a, t_cond_v, t_cond_a].
// Writes `out_bf16`: [5, 6 * hidden] BF16.
void minimax_h3_adaln_proj_5seg(cudaStream_t stream, const __half *w_f16,
                                const __half *b_f16, const float *t_4x8,
                                __nv_bfloat16 *out_bf16, int hidden);

// Evaluate FinalLayer AdaLN projection [2 * hidden, 8] F16 for one timestep
// coordinate `t_8` -> `out_shift_f32 [hidden]`, `out_scale_f32 [hidden]`.
void minimax_h3_final_adaln_proj(cudaStream_t stream, const __half *w_f16,
                                 const __half *b_f16, const float *t_8,
                                 float *out_shift_f32, float *out_scale_f32,
                                 int hidden);

// Multi-segment RMSNorm + AdaLN modulation -> BF16 [rows, hidden]:
//   When `row_mod_ids != nullptr`, `seg = row_mod_ids[row_offset + r]` (0..4);
//   otherwise `seg = (g < seg1 ? 0 : g < seg2 ? 1 : 2)`.
void minimax_h3_3seg_rmsnorm_adaln(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const __nv_bfloat16 *mod_5seg,
    __nv_bfloat16 *out_bf16, int rows, int hidden, float eps, int seg1,
    int seg2, int sub_offset, int row_offset = 0,
    const std::uint8_t *row_mod_ids = nullptr);

// Multi-segment gated residual add in-place on `x_bf16[rows, hidden]`.
void minimax_h3_3seg_gated_residual_add(
    cudaStream_t stream, __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *residual_bf16, const __nv_bfloat16 *mod_5seg,
    int rows, int hidden, int seg1, int seg2, int gate_offset,
    int row_offset = 0, const std::uint8_t *row_mod_ids = nullptr);

// Split packed QKV [tokens, 3 * num_heads * 128] into contiguous Q, K, V
// [tokens, num_heads * 128], applying per-head 128-dim RMSNorm (q_norm, k_norm)
// and optional partial split-half 3D MM-RoPE on the first `rot_dim` (96) dims
// (pairs `(d, d + rot_dim/2)`, leaving dims `[rot_dim..128)` unchanged).
// When `rope_cos == nullptr`, RoPE is skipped (TokenRefiner mode).
void minimax_h3_qkv_split_rmsnorm_partial_rope(
    cudaStream_t stream, const __nv_bfloat16 *qkv_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    int head_dim, int rot_dim, float eps);

// FinalLayer RMSNorm + AdaLN modulation -> FP32 [rows, hidden]:
//   out[r, c] = rmsnorm(x[r], norm_w, eps)[c] * (1 + scale[c]) + shift[c].
void minimax_h3_final_norm_modulate_f32(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const float *shift_f32, const float *scale_f32,
    float *out_f32, int rows, int hidden, float eps);

// Video patchify [C=24, T, H, W] FP32 -> [T * (H/2) * (W/2), C * 4 = 96] FP32
// (exact ComfyUI `einsum("nctrhpwq->nthwcrpq")`, patch_size=(1, 2, 2)).
void minimax_h3_video_patchify(cudaStream_t stream, const float *latent_cthw,
                               float *rows_f32, int c, int t, int h, int w);

// Video unpatchify [T * (H/2) * (W/2), C * 4] FP32 -> [C, T, H, W] FP32
// with optional negation (`negate = true` matches ComfyUI CONST `-video_out`).
void minimax_h3_video_unpatchify(cudaStream_t stream, const float *rows_f32,
                                 float *latent_cthw, int c, int t, int h,
                                 int w, bool negate = false);

// Audio pack [C=32, ch=2, T_a] FP32 -> [2 * T_a, 32] FP32 (channel-major).
void minimax_h3_audio_pack(cudaStream_t stream, const float *audio_c2t,
                           float *rows_f32, int c, int audio_t);

// Audio unpack [2 * T_a, 32] FP32 -> [C=32, ch=2, T_a] FP32.
void minimax_h3_audio_unpack(cudaStream_t stream, const float *rows_f32,
                             float *audio_c2t, int c, int audio_t,
                             bool negate = false);

// In-place cyclic +16 row rotation on dims [48..111] of each 128-dim head
// across `num_heads_total` contiguous heads (each row has `row_bytes` bytes,
// divisible by 2). Maps MiniMax H3's partial-96 split-half layout
// ([0..47, 48..95, 96..127]) into standard 128-dim split-half layout
// ([0..47, 96..111, 48..95, 112..127]) so generic `flash_attention_d128_qkv`
// with `RopeLayout::SPLIT_HALF` and identity-padded `cos/sin[48..63]=(1,0)`
// computes mathematically identical attention with zero FA2 modifications.
void minimax_h3_permute_qk_partial96_rows(cudaStream_t stream, void *data,
                                          int num_heads_total,
                                          std::size_t row_bytes);

// Flow Euler step: x[i] += step_scale * v[i] (where step_scale = sigma - sigma_next
// when `v` is raw model output `data - noise`).
void minimax_h3_flow_axpy(cudaStream_t stream, float *x_f32,
                          const float *v_f32, float step_scale,
                          std::size_t count);

} // namespace mdit::gpu
