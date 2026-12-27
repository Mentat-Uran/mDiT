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

} // namespace mdit::gpu
