#include "cuda/dit/moss.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstddef>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;

__global__ void build_moss_rope_tables_kernel(float *__restrict__ cos_out,
                                              float *__restrict__ sin_out,
                                              int lat_h, int lat_w,
                                              int text_len, float theta) {
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + text_len;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair >> 4; // 0:r, 1:f, 2:h, 3:w
  const int p = pair & 15;    // 0..15

  double pos = 0.0;
  if (tok < img_tokens) {
    if (axis == 1) {
      pos = static_cast<double>(text_len);
    } else if (axis == 2) {
      const int y = tok / lat_w;
      pos = static_cast<double>(y) - 0.5 * static_cast<double>(lat_h - 1);
    } else if (axis == 3) {
      const int x = tok % lat_w;
      pos = static_cast<double>(x) - 0.5 * static_cast<double>(lat_w - 1);
    }
  } else {
    if (axis == 1) {
      pos = static_cast<double>(tok - img_tokens);
    }
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 32.0);
  const double angle = pos * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_moss_rope_ref_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int rh, int rw,
    int r_index, float theta) {
  const int ref_tokens = rh * rw;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= ref_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair >> 4; // 0:r, 1:f, 2:h, 3:w
  const int p = pair & 15;    // 0..15

  double pos = 0.0;
  if (axis == 0) {
    pos = static_cast<double>(r_index);
  } else if (axis == 2) {
    const int y = tok / rw;
    pos = static_cast<double>(y) - 0.5 * static_cast<double>(rh - 1);
  } else if (axis == 3) {
    const int x = tok % rw;
    pos = static_cast<double>(x) - 0.5 * static_cast<double>(rw - 1);
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 32.0);
  const double angle = pos * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

// Grid: (ceil(tokens * num_heads / 8), 3) -> blockIdx.y = 0 (Q), 1 (K), 2 (V).
// One warp handles 1 (token, head) = 128 dims.
__global__ void split_qkv_rmsnorm_rope_128_kernel(
    const __nv_bfloat16 *__restrict__ qkv_in,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    __nv_bfloat16 *__restrict__ q_out, __nv_bfloat16 *__restrict__ k_out,
    __nv_bfloat16 *__restrict__ v_out, int tokens, int num_heads, float eps) {
  const int warp_id =
      (static_cast<int>(blockIdx.x) * (THREADS / 32)) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_heads = tokens * num_heads;
  if (warp_id >= total_heads) {
    return;
  }
  const int kind = static_cast<int>(blockIdx.y); // 0=Q, 1=K, 2=V
  const int tok = warp_id / num_heads;
  const int head = warp_id % num_heads;
  const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
  const __nv_bfloat16 *src = qkv_in + static_cast<std::size_t>(tok) * (3U * H) +
                             static_cast<std::size_t>(kind) * H +
                             static_cast<std::size_t>(head) * 128U;
  __nv_bfloat16 *dst =
      ((kind == 0) ? q_out : ((kind == 1) ? k_out : v_out)) +
      (static_cast<std::size_t>(tok) * num_heads + head) * 128U;

  if (kind == 2) {
    // Copy V directly with vectorized 8B (4 BF16) loads/stores.
    reinterpret_cast<uint2 *>(dst)[lane] =
        reinterpret_cast<const uint2 *>(src)[lane];
    return;
  }

  const __nv_bfloat16 *w = (kind == 0) ? q_norm_w : k_norm_w;
  const int i0 = lane;
  const int i1 = lane + 32;
  const int j0 = lane + 64;
  const int j1 = lane + 96;
  float a0 = __bfloat162float(src[i0]);
  float a1 = __bfloat162float(src[i1]);
  float b0 = __bfloat162float(src[j0]);
  float b1 = __bfloat162float(src[j1]);

  float sq = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
  a0 *= inv_rms * __bfloat162float(w[i0]);
  a1 *= inv_rms * __bfloat162float(w[i1]);
  b0 *= inv_rms * __bfloat162float(w[j0]);
  b1 *= inv_rms * __bfloat162float(w[j1]);

  const float c0 = rope_cos[static_cast<std::size_t>(tok) * 64U + i0];
  const float s0 = rope_sin[static_cast<std::size_t>(tok) * 64U + i0];
  const float c1 = rope_cos[static_cast<std::size_t>(tok) * 64U + i1];
  const float s1 = rope_sin[static_cast<std::size_t>(tok) * 64U + i1];

  dst[i0] = __float2bfloat16(a0 * c0 - b0 * s0);
  dst[j0] = __float2bfloat16(b0 * c0 + a0 * s0);
  dst[i1] = __float2bfloat16(a1 * c1 - b1 * s1);
  dst[j1] = __float2bfloat16(b1 * c1 + a1 * s1);
}

__global__ void situ_split_bf16_kernel(const __nv_bfloat16 *__restrict__ hidden,
                                       const __nv_bfloat16 *__restrict__ gate,
                                       __nv_bfloat16 *__restrict__ out,
                                       std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float h = __bfloat162float(hidden[idx]);
  const float g = __bfloat162float(gate[idx]);
  const float sig = 1.0F / (1.0F + __expf(-g));
  const float y = (4.0F * tanhf(g * 0.25F) * sig) * (25.0F * tanhf(h * 0.04F));
  out[idx] = __float2bfloat16(y);
}

} // namespace

void build_moss_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                            int lat_h, int lat_w, int text_len, float theta) {
  const int total = (lat_h * lat_w + text_len) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_moss_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, text_len, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_moss_rope_tables_kernel");
}

void build_moss_rope_ref_segment(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int rh, int rw, int r_index,
                                 float theta) {
  const int total = rh * rw * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_moss_rope_ref_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, rh, rw, r_index, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_moss_rope_ref_segment_kernel");
}

void split_qkv_rmsnorm_rope_128(
    cudaStream_t stream, const __nv_bfloat16 *qkv_in,
    const __nv_bfloat16 *q_norm_w, const __nv_bfloat16 *k_norm_w,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    float eps) {
  const int total_heads = tokens * num_heads;
  if (total_heads <= 0) {
    return;
  }
  const int warps_per_cta = THREADS / 32;
  const dim3 grid(
      static_cast<unsigned>((total_heads + warps_per_cta - 1) / warps_per_cta),
      3U);
  split_qkv_rmsnorm_rope_128_kernel<<<grid, THREADS, 0, stream>>>(
      qkv_in, q_norm_w, k_norm_w, rope_cos, rope_sin, q_out, k_out, v_out,
      tokens, num_heads, eps);
  check_cuda(cudaPeekAtLastError(), "Launch split_qkv_rmsnorm_rope_128_kernel");
}

void situ_split(cudaStream_t stream, const __nv_bfloat16 *hidden,
                     const __nv_bfloat16 *gate, __nv_bfloat16 *out, int rows,
                     int ffn_dim) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(ffn_dim);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  situ_split_bf16_kernel<<<grid, THREADS, 0, stream>>>(hidden, gate, out,
                                                       total);
  check_cuda(cudaPeekAtLastError(), "Launch situ_split_bf16_kernel");
}

} // namespace mdit::gpu
