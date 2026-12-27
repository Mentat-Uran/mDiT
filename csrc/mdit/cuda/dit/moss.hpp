#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace mdit::gpu {

// Precompute MOSS-Image 4D centered RoPE (cos, sin) [lat_h*lat_w + text_len, 64] FP32
// (axes [32,32,32,32] -> (r, f, h, w), image centered on h/w at f=text_len, text at f=0..text_len-1).
void build_moss_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                            int lat_h, int lat_w, int text_len,
                            float theta = 10000.0F);

// Precompute MOSS-Image 4D centered RoPE segment for a single reference image
// [rh*rw, 64] FP32: coords = (r_index, 0, y - (rh-1)/2, x - (rw-1)/2).
void build_moss_rope_ref_segment(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int rh, int rw, int r_index,
                                 float theta = 10000.0F);

// Fused QKV split [tokens, 3*H] -> q[tokens, H], k[tokens, H], v[tokens, H]
// with per-head RMSNorm (head_dim=128) + SPLIT_HALF RoPE applied to Q and K.
void split_qkv_rmsnorm_rope_128(
    cudaStream_t stream, const __nv_bfloat16 *qkv_in,
    const __nv_bfloat16 *q_norm_w, const __nv_bfloat16 *k_norm_w,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    float eps);

// Elementwise SiTU activation on two separate [rows, ffn_dim] BF16 buffers:
//   out = (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))
void situ_split(cudaStream_t stream, const __nv_bfloat16 *hidden,
                     const __nv_bfloat16 *gate, __nv_bfloat16 *out, int rows,
                     int ffn_dim);

} // namespace mdit::gpu
