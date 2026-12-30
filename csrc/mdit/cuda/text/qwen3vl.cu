#include "cuda/text/qwen3vl.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstdint>

namespace mdit::gpu {
namespace {

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
  }
  return v;
}

// ============================================================================
// Qwen3-VL per-head RMSNorm + Split-Half 1D RoPE + KV cache write (D = 128)
// ============================================================================
__global__ void qwen3vl_qk_rope_write_kv_kernel(
    __nv_bfloat16 *__restrict__ q, __nv_bfloat16 *__restrict__ k,
    const __nv_bfloat16 *__restrict__ v,
    const __nv_bfloat16 *__restrict__ q_norm,
    const __nv_bfloat16 *__restrict__ k_norm,
    __nv_bfloat16 *__restrict__ k_cache, __nv_bfloat16 *__restrict__ v_cache,
    int seq_len, int pos_offset, int num_heads, int num_kv_heads, float eps,
    float rope_theta) {
  constexpr int D = 128;
  // 1 warp handles 1 (tok, head) vector of 128 elements (4 elems per lane).
  const int warp_id =
      static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const int total_q = seq_len * num_heads;
  const int total_k = seq_len * num_kv_heads;
  if (warp_id >= total_q + total_k) {
    return;
  }

  const bool is_q = (warp_id < total_q);
  const int idx = is_q ? warp_id : (warp_id - total_q);
  const int h_cnt = is_q ? num_heads : num_kv_heads;
  const int tok = idx / h_cnt;
  const int head = idx % h_cnt;
  const int pos = pos_offset + tok;

  __nv_bfloat16 *vec =
      (is_q ? q : k) + (static_cast<std::size_t>(tok) * h_cnt + head) * D;
  const __nv_bfloat16 *nw = is_q ? q_norm : k_norm;

  // Split-half pairs: (lane, lane+64) and (lane+32, lane+96)
  const float x0 = __bfloat162float(vec[lane]);
  const float x1 = __bfloat162float(vec[lane + 32]);
  const float x2 = __bfloat162float(vec[lane + 64]);
  const float x3 = __bfloat162float(vec[lane + 96]);

  float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  sq = warp_reduce_sum_f32(sq);
  const float inv = rsqrtf(sq * (1.0F / static_cast<float>(D)) + eps);

  const float n0 = x0 * inv * __bfloat162float(nw[lane]);
  const float n1 = x1 * inv * __bfloat162float(nw[lane + 32]);
  const float n2 = x2 * inv * __bfloat162float(nw[lane + 64]);
  const float n3 = x3 * inv * __bfloat162float(nw[lane + 96]);

  const double inv_f0 =
      1.0 / pow(static_cast<double>(rope_theta),
                static_cast<double>(2 * lane) / static_cast<double>(D));
  const double inv_f1 =
      1.0 / pow(static_cast<double>(rope_theta),
                static_cast<double>(2 * (lane + 32)) / static_cast<double>(D));
  const float ang0 = static_cast<float>(static_cast<double>(pos) * inv_f0);
  const float ang1 = static_cast<float>(static_cast<double>(pos) * inv_f1);
  float s0, c0, s1, c1;
  sincosf(ang0, &s0, &c0);
  sincosf(ang1, &s1, &c1);

  const __nv_bfloat16 r0 = __float2bfloat16(n0 * c0 - n2 * s0);
  const __nv_bfloat16 r1 = __float2bfloat16(n1 * c1 - n3 * s1);
  const __nv_bfloat16 r2 = __float2bfloat16(n2 * c0 + n0 * s0);
  const __nv_bfloat16 r3 = __float2bfloat16(n3 * c1 + n1 * s1);

  vec[lane] = r0;
  vec[lane + 32] = r1;
  vec[lane + 64] = r2;
  vec[lane + 96] = r3;

  if (!is_q) {
    const std::size_t dst_off =
        (static_cast<std::size_t>(pos) * num_kv_heads + head) * D;
    k_cache[dst_off + lane] = r0;
    k_cache[dst_off + lane + 32] = r1;
    k_cache[dst_off + lane + 64] = r2;
    k_cache[dst_off + lane + 96] = r3;

    const __nv_bfloat16 *v_src =
        v + (static_cast<std::size_t>(tok) * num_kv_heads + head) * D;
    v_cache[dst_off + lane] = v_src[lane];
    v_cache[dst_off + lane + 32] = v_src[lane + 32];
    v_cache[dst_off + lane + 64] = v_src[lane + 64];
    v_cache[dst_off + lane + 96] = v_src[lane + 96];
  }
}

// ============================================================================
// Qwen3-VL Prefill Causal GQA Attention (D = 128, exact FP32 online softmax)
// Grid: (seq_len, num_heads), Block: 128 threads (4 warps).
// ============================================================================
__global__ void qwen3vl_prefill_attn_d128_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ k_cache,
    const __nv_bfloat16 *__restrict__ v_cache, __nv_bfloat16 *__restrict__ out,
    int num_heads, int num_kv_heads) {
  constexpr int D = 128;
  constexpr float INV_SQRT_D = 0.08838834764831845F; // 1 / sqrt(128)
  __shared__ float s_red[4];

  const int q_row = static_cast<int>(blockIdx.x);
  const int q_head = static_cast<int>(blockIdx.y);
  const int gqa = num_heads / num_kv_heads;
  const int kv_head = q_head / gqa;
  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const std::size_t q_off =
      (static_cast<std::size_t>(q_row) * num_heads + q_head) * D;
  const float q_val = __bfloat162float(q[q_off + tid]) * INV_SQRT_D;

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t kv_head_off = static_cast<std::size_t>(kv_head) * D;

  float m = -1.0e30F;
  float l = 0.0F;
  float o = 0.0F;

  for (int t = 0; t <= q_row; ++t) {
    const std::size_t base =
        static_cast<std::size_t>(t) * kv_stride + kv_head_off;
    float dot = q_val * __bfloat162float(k_cache[base + tid]);
    dot = warp_reduce_sum_f32(dot);
    if (lane == 0) {
      s_red[warp] = dot;
    }
    __syncthreads();
    const float score = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float new_m = fmaxf(m, score);
    const float scale_prev = (t == 0) ? 0.0F : expf(m - new_m);
    const float w = expf(score - new_m);
    l = l * scale_prev + w;
    o = o * scale_prev + w * __bfloat162float(v_cache[base + tid]);
    m = new_m;
    __syncthreads();
  }

  const float inv_l = (l > 0.0F) ? (1.0F / l) : 0.0F;
  out[q_off + tid] = __float2bfloat16(o * inv_l);
}

// ============================================================================
// Qwen3-VL Single-token GQA Decode Attention (D = 128, exact FP32 online softmax)
// Grid: (num_heads), Block: 128 threads (4 warps).
// Each thread owns 1 dim d = threadIdx.x (0..127) across all KV positions.
// ============================================================================
__global__ void qwen3vl_decode_attn_d128_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ k_cache,
    const __nv_bfloat16 *__restrict__ v_cache, __nv_bfloat16 *__restrict__ out,
    int kv_len, int num_heads, int num_kv_heads) {
  constexpr int D = 128;
  constexpr float INV_SQRT_D = 0.08838834764831845F; // 1 / sqrt(128)
  __shared__ float s_red[4];

  const int q_head = static_cast<int>(blockIdx.x);
  const int gqa = num_heads / num_kv_heads;
  const int kv_head = q_head / gqa;
  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float q_val =
      __bfloat162float(q[static_cast<std::size_t>(q_head) * D + tid]) *
      INV_SQRT_D;

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t kv_head_off = static_cast<std::size_t>(kv_head) * D;

  float m = -1.0e30F;
  float l = 0.0F;
  float o = 0.0F;

  for (int t = 0; t < kv_len; ++t) {
    const std::size_t base =
        static_cast<std::size_t>(t) * kv_stride + kv_head_off;
    float dot = q_val * __bfloat162float(k_cache[base + tid]);
    dot = warp_reduce_sum_f32(dot);
    if (lane == 0) {
      s_red[warp] = dot;
    }
    __syncthreads();
    const float score = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float new_m = fmaxf(m, score);
    const float scale_prev = (t == 0) ? 0.0F : expf(m - new_m);
    const float w = expf(score - new_m);
    l = l * scale_prev + w;
    o = o * scale_prev + w * __bfloat162float(v_cache[base + tid]);
    m = new_m;
    __syncthreads();
  }

  const float inv_l = (l > 0.0F) ? (1.0F / l) : 0.0F;
  out[static_cast<std::size_t>(q_head) * D + tid] = __float2bfloat16(o * inv_l);
}

// ============================================================================
// Qwen3-VL Vision Encoder kernels (LayerNorm, QKV+2D-RoPE, D=72 Attn, GELU, DeepStack)
// ============================================================================
__global__ void qwen3vl_layer_norm_kernel(const __nv_bfloat16 *__restrict__ x,
                                          const __nv_bfloat16 *__restrict__ w,
                                          const __nv_bfloat16 *__restrict__ b,
                                          __nv_bfloat16 *__restrict__ out,
                                          int cols, float eps) {
  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __nv_bfloat16 *xr = x + static_cast<std::size_t>(row) * cols;
  __nv_bfloat16 *orow = out + static_cast<std::size_t>(row) * cols;

  float sum = 0.0F;
  float sq = 0.0F;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sq += v * v;
  }
  sum = warp_reduce_sum_f32(sum);
  sq = warp_reduce_sum_f32(sq);
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float ts = (lane < nwarps) ? s_sum[lane] : 0.0F;
    float tq = (lane < nwarps) ? s_sq[lane] : 0.0F;
    ts = warp_reduce_sum_f32(ts);
    tq = warp_reduce_sum_f32(tq);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(cols);
      const float var = fmaxf(tq / static_cast<float>(cols) - mean * mean, 0.0F);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv = s_sq[0];
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = (__bfloat162float(xr[c]) - mean) * inv;
    const float y = v * __bfloat162float(w[c]) + __bfloat162float(b[c]);
    orow[c] = __float2bfloat16(y);
  }
}

__global__ void qwen3vl_vision_qkv_rope_kernel(
    const __nv_bfloat16 *__restrict__ qkv, const float *__restrict__ rope_cos,
    const float *__restrict__ rope_sin, __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ k_out, __nv_bfloat16 *__restrict__ v_out,
    int seq_len, int num_heads) {
  constexpr int D = 72;
  constexpr int HALF = 36;
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int total = seq_len * num_heads * HALF;
  if (idx >= total) {
    return;
  }
  const int d = idx % HALF;
  const int tmp = idx / HALF;
  const int h = tmp % num_heads;
  const int s = tmp / num_heads;

  const std::size_t qkv_base = static_cast<std::size_t>(s) * (3 * num_heads * D);
  const std::size_t h_off = static_cast<std::size_t>(h) * D;
  const std::size_t out_off =
      (static_cast<std::size_t>(s) * num_heads + h) * D;

  const float c = rope_cos[static_cast<std::size_t>(s) * HALF + d];
  const float sn = rope_sin[static_cast<std::size_t>(s) * HALF + d];

  const float q0 = __bfloat162float(qkv[qkv_base + 0 * (num_heads * D) + h_off + d]);
  const float q1 = __bfloat162float(qkv[qkv_base + 0 * (num_heads * D) + h_off + d + HALF]);
  q_out[out_off + d] = __float2bfloat16(q0 * c - q1 * sn);
  q_out[out_off + d + HALF] = __float2bfloat16(q1 * c + q0 * sn);

  const float k0 = __bfloat162float(qkv[qkv_base + 1 * (num_heads * D) + h_off + d]);
  const float k1 = __bfloat162float(qkv[qkv_base + 1 * (num_heads * D) + h_off + d + HALF]);
  k_out[out_off + d] = __float2bfloat16(k0 * c - k1 * sn);
  k_out[out_off + d + HALF] = __float2bfloat16(k1 * c + k0 * sn);

  v_out[out_off + d] = qkv[qkv_base + 2 * (num_heads * D) + h_off + d];
  v_out[out_off + d + HALF] = qkv[qkv_base + 2 * (num_heads * D) + h_off + d + HALF];
}

// SMEM-tiled exact FP32 online-softmax self-attention for D = 72.
// Block: 128 threads = 4 warps, each warp computes 1 query row.
// Tile: BKV = 32 KV rows loaded cooperatively into SMEM (~9.2 KB).
__global__ void qwen3vl_vision_attn_d72_kernel(
    const __nv_bfloat16 *__restrict__ q, const __nv_bfloat16 *__restrict__ k,
    const __nv_bfloat16 *__restrict__ v, __nv_bfloat16 *__restrict__ out,
    int seq_len, int num_heads) {
  constexpr int D = 72;
  constexpr int BKV = 32;
  constexpr float INV_SQRT_D = 0.11785113019775793F; // 1 / sqrt(72)

  __shared__ __nv_bfloat16 s_k[BKV * D];
  __shared__ __nv_bfloat16 s_v[BKV * D];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_row = static_cast<int>(blockIdx.x) * 4 + warp;
  const int head = static_cast<int>(blockIdx.y);
  const bool valid_q = (q_row < seq_len);

  const std::size_t row_stride = static_cast<std::size_t>(num_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;

  float q0 = 0.0F, q1 = 0.0F, q2 = 0.0F;
  if (valid_q) {
    const __nv_bfloat16 *qp = q + static_cast<std::size_t>(q_row) * row_stride + head_off;
    q0 = __bfloat162float(qp[lane]) * INV_SQRT_D;
    q1 = __bfloat162float(qp[lane + 32]) * INV_SQRT_D;
    if (lane < 8) {
      q2 = __bfloat162float(qp[lane + 64]) * INV_SQRT_D;
    }
  }

  float m = -1.0e30F;
  float l = 0.0F;
  float o0 = 0.0F, o1 = 0.0F, o2 = 0.0F;

  for (int kv_start = 0; kv_start < seq_len; kv_start += BKV) {
    const int tile_len = min(BKV, seq_len - kv_start);
    const int tile_elems = tile_len * D;
    for (int idx = tid; idx < tile_elems; idx += 128) {
      const int r = idx / D;
      const int d = idx - r * D;
      const std::size_t g_off =
          static_cast<std::size_t>(kv_start + r) * row_stride + head_off + d;
      s_k[idx] = k[g_off];
      s_v[idx] = v[g_off];
    }
    __syncthreads();

    if (valid_q) {
      for (int r = 0; r < tile_len; ++r) {
        const __nv_bfloat16 *kp = s_k + r * D;
        const __nv_bfloat16 *vp = s_v + r * D;
        float dot = q0 * __bfloat162float(kp[lane]) +
                    q1 * __bfloat162float(kp[lane + 32]);
        if (lane < 8) {
          dot += q2 * __bfloat162float(kp[lane + 64]);
        }
        const float score = warp_reduce_sum_f32(dot);
        const float new_m = fmaxf(m, score);
        const float scale_prev = (kv_start == 0 && r == 0) ? 0.0F : expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * scale_prev + w;
        o0 = o0 * scale_prev + w * __bfloat162float(vp[lane]);
        o1 = o1 * scale_prev + w * __bfloat162float(vp[lane + 32]);
        if (lane < 8) {
          o2 = o2 * scale_prev + w * __bfloat162float(vp[lane + 64]);
        }
        m = new_m;
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = (l > 0.0F) ? (1.0F / l) : 0.0F;
    __nv_bfloat16 *op = out + static_cast<std::size_t>(q_row) * row_stride + head_off;
    op[lane] = __float2bfloat16(o0 * inv_l);
    op[lane + 32] = __float2bfloat16(o1 * inv_l);
    if (lane < 8) {
      op[lane + 64] = __float2bfloat16(o2 * inv_l);
    }
  }
}

__global__ void qwen3vl_gelu_exact_inplace_kernel(__nv_bfloat16 *__restrict__ x,
                                                  std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = __bfloat162float(x[i]);
  const float y = 0.5F * v * (1.0F + erff(v * 0.70710678118654752440F));
  x[i] = __float2bfloat16(y);
}

__global__ void qwen3vl_add_indexed_rows_bf16_kernel(
    __nv_bfloat16 *__restrict__ dst, const __nv_bfloat16 *__restrict__ src,
    const int *__restrict__ indices, int num_rows, int hidden) {
  const int row_i = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (row_i >= num_rows || c >= hidden) {
    return;
  }
  const int dst_row = indices[row_i];
  const std::size_t d_off = static_cast<std::size_t>(dst_row) * hidden + c;
  const std::size_t s_off = static_cast<std::size_t>(row_i) * hidden + c;
  dst[d_off] = __float2bfloat16(__bfloat162float(dst[d_off]) +
                                __bfloat162float(src[s_off]));
}

} // namespace

void qwen3vl_qk_rope_write_kv(
    cudaStream_t stream, __nv_bfloat16 *q, __nv_bfloat16 *k,
    const __nv_bfloat16 *v, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, __nv_bfloat16 *k_cache, __nv_bfloat16 *v_cache,
    int seq_len, int pos_offset, int num_heads, int num_kv_heads, float eps,
    float rope_theta) {
  const int total_warps = seq_len * (num_heads + num_kv_heads);
  const int warps_per_block = 4;
  const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
  qwen3vl_qk_rope_write_kv_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
      q, k, v, q_norm, k_norm, k_cache, v_cache, seq_len, pos_offset, num_heads,
      num_kv_heads, eps, rope_theta);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_qk_rope_write_kv_kernel");
}

void qwen3vl_prefill_attn_d128(cudaStream_t stream, const __nv_bfloat16 *q,
                               const __nv_bfloat16 *k_cache,
                               const __nv_bfloat16 *v_cache, __nv_bfloat16 *out,
                               int seq_len, int num_heads, int num_kv_heads) {
  const dim3 grid(static_cast<unsigned>(seq_len),
                  static_cast<unsigned>(num_heads));
  qwen3vl_prefill_attn_d128_kernel<<<grid, 128, 0, stream>>>(
      q, k_cache, v_cache, out, num_heads, num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_prefill_attn_d128_kernel");
}

void qwen3vl_decode_attn_d128(cudaStream_t stream, const __nv_bfloat16 *q,
                              const __nv_bfloat16 *k_cache,
                              const __nv_bfloat16 *v_cache, __nv_bfloat16 *out,
                              int kv_len, int num_heads, int num_kv_heads) {
  qwen3vl_decode_attn_d128_kernel<<<num_heads, 128, 0, stream>>>(
      q, k_cache, v_cache, out, kv_len, num_heads, num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_decode_attn_d128_kernel");
}

void qwen3vl_layer_norm(cudaStream_t stream, const __nv_bfloat16 *x,
                        const __nv_bfloat16 *weight, const __nv_bfloat16 *bias,
                        __nv_bfloat16 *out, int rows, int cols, float eps) {
  if (rows <= 0) {
    return;
  }
  qwen3vl_layer_norm_kernel<<<rows, 256, 0, stream>>>(x, weight, bias, out,
                                                      cols, eps);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_layer_norm_kernel");
}

void qwen3vl_vision_qkv_rope(cudaStream_t stream, const __nv_bfloat16 *qkv_bf16,
                             const float *rope_cos, const float *rope_sin,
                             __nv_bfloat16 *q_out, __nv_bfloat16 *k_out,
                             __nv_bfloat16 *v_out, int seq_len, int num_heads) {
  const int total = seq_len * num_heads * 36;
  if (total <= 0) {
    return;
  }
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  qwen3vl_vision_qkv_rope_kernel<<<blocks, threads, 0, stream>>>(
      qkv_bf16, rope_cos, rope_sin, q_out, k_out, v_out, seq_len, num_heads);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_vision_qkv_rope_kernel");
}

void qwen3vl_vision_attn_d72(cudaStream_t stream, const __nv_bfloat16 *q,
                             const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                             __nv_bfloat16 *out, int seq_len, int num_heads) {
  if (seq_len <= 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>((seq_len + 3) / 4),
                  static_cast<unsigned>(num_heads));
  qwen3vl_vision_attn_d72_kernel<<<grid, 128, 0, stream>>>(
      q, k, v, out, seq_len, num_heads);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_vision_attn_d72_kernel");
}

void qwen3vl_gelu_exact_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                                std::size_t count) {
  if (count == 0) {
    return;
  }
  const int threads = 256;
  const int blocks = static_cast<int>((count + threads - 1) / threads);
  qwen3vl_gelu_exact_inplace_kernel<<<blocks, threads, 0, stream>>>(x, count);
  check_cuda(cudaPeekAtLastError(), "Launch qwen3vl_gelu_exact_inplace_kernel");
}

void qwen3vl_add_indexed_rows_bf16(cudaStream_t stream, __nv_bfloat16 *dst,
                                   const __nv_bfloat16 *src,
                                   const int *indices, int num_rows,
                                   int hidden) {
  if (num_rows <= 0 || hidden <= 0) {
    return;
  }
  const int threads = 256;
  const dim3 grid(static_cast<unsigned>((hidden + threads - 1) / threads),
                  static_cast<unsigned>(num_rows));
  qwen3vl_add_indexed_rows_bf16_kernel<<<grid, threads, 0, stream>>>(
      dst, src, indices, num_rows, hidden);
  check_cuda(cudaPeekAtLastError(),
             "Launch qwen3vl_add_indexed_rows_bf16_kernel");
}

} // namespace mdit::gpu
