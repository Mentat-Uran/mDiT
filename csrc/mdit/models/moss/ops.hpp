#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace mdit::models::moss::ops {

// Precompute MOSS-Image 4D centered RoPE (cos, sin) [lat_h*lat_w + text_len, 64] FP32
// (axes [32,32,32,32] -> (r, f, h, w), image centered on h/w at f=text_len, text at f=0..text_len-1).
void build_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                            int lat_h, int lat_w, int text_len,
                            float theta = 10000.0F);

// Precompute MOSS-Image 4D centered RoPE segment for a single reference image
// [rh*rw, 64] FP32: coords = (r_index, 0, y - (rh-1)/2, x - (rw-1)/2).
void build_rope_ref_segment(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int rh, int rw, int r_index,
                                 float theta = 10000.0F);

// Elementwise SiTU activation on two separate [rows, ffn_dim] BF16 buffers:
//   out = (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))
void situ_split(cudaStream_t stream, const __nv_bfloat16 *hidden,
                     const __nv_bfloat16 *gate, __nv_bfloat16 *out, int rows,
                     int ffn_dim);

// Elementwise SiTU activation on concatenated [rows, 2 * ffn_dim] ([hidden | gate]) -> [rows, ffn_dim] BF16.
void situ_concat(cudaStream_t stream, const __nv_bfloat16 *up_gate,
                 __nv_bfloat16 *out, int rows, int ffn_dim);

} // namespace mdit::models::moss::ops
