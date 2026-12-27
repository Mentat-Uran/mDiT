#include "cuda/text/common.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

constexpr int ROPE_THREADS = 256;
constexpr int WARP_SIZE = 32;
constexpr int GEMV_WARPS = 4;
constexpr int GEMV_THREADS = GEMV_WARPS * WARP_SIZE; // 128

__device__ __forceinline__ float decode_fp8_e4m3_bits(std::uint8_t bits) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x80U) << 24;
  const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 3) & 0x0FU;
  const std::uint32_t mant = static_cast<std::uint32_t>(bits) & 0x07U;
  if (exp == 0U) {
    if (mant == 0U) {
      return __uint_as_float(sign);
    }
    const float v = static_cast<float>(mant) * (1.0F / 512.0F);
    return (sign != 0U) ? -v : v;
  }
  if (exp == 15U && mant == 7U) {
    return 0.0F;
  }
  const std::uint32_t f32_exp = (exp + 120U) << 23;
  const std::uint32_t f32_mant = mant << 20;
  return __uint_as_float(sign | f32_exp | f32_mant);
}

__device__ __forceinline__ void init_fp8_lut(float *s_lut) {
  for (int i = static_cast<int>(threadIdx.x); i < 256; i += blockDim.x) {
    s_lut[i] = decode_fp8_e4m3_bits(static_cast<std::uint8_t>(i));
  }
  __syncthreads();
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
  }
  return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
  }
  return v;
}

// ============================================================================
// 1D RoPE table builders
// ============================================================================
__global__ void build_1d_rope_tables_kernel(float *__restrict__ cos_out,
                                            float *__restrict__ sin_out,
                                            int seq_len, int half_dim,
                                            float theta) {
  const int idx = static_cast<int>(blockIdx.x) * ROPE_THREADS +
                  static_cast<int>(threadIdx.x);
  if (idx >= seq_len * half_dim) {
    return;
  }
  const int tok = idx / half_dim;
  const int p = idx % half_dim;
  const double omega =
      1.0 / pow(static_cast<double>(theta),
                static_cast<double>(2 * p) / static_cast<double>(2 * half_dim));
  const double angle = static_cast<double>(tok) * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_1d_rope_tables_padded_kernel(float *__restrict__ cos_out,
                                                   float *__restrict__ sin_out,
                                                   int seq_len, int valid_len,
                                                   int half_dim, float theta) {
  const int idx = static_cast<int>(blockIdx.x) * ROPE_THREADS +
                  static_cast<int>(threadIdx.x);
  if (idx >= seq_len * half_dim) {
    return;
  }
  const int tok = idx / half_dim;
  const int p = idx % half_dim;
  const int pos = (tok < valid_len) ? tok : 1;
  const double omega =
      1.0 / pow(static_cast<double>(theta),
                static_cast<double>(2 * p) / static_cast<double>(2 * half_dim));
  const double angle = static_cast<double>(pos) * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

// ============================================================================
// FP8 E4M3 M=1 GEMV (1 warp per output row, 16B vectorized weight loads)
// ============================================================================
__global__ void fp8_gemv_kernel(const __nv_bfloat16 *__restrict__ x,
                                const std::uint8_t *__restrict__ w_fp8,
                                float w_scale,
                                const __nv_bfloat16 *__restrict__ residual,
                                __nv_bfloat16 *__restrict__ out, int n, int k) {
  __shared__ float s_lut[256];
  init_fp8_lut(s_lut);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * GEMV_WARPS + warp;
  if (row >= n) {
    return;
  }

  const auto *w_row = reinterpret_cast<const uint4 *>(
      w_fp8 + static_cast<std::size_t>(row) * k);
  const auto *x_v8 = reinterpret_cast<const uint4 *>(x);
  const int chunks = k >> 4; // 16 elements per chunk

  float acc = 0.0F;
  for (int c = lane; c < chunks; c += WARP_SIZE) {
    const uint4 w16 = __ldg(w_row + c);
    const uint4 x_lo = __ldg(x_v8 + (c << 1));
    const uint4 x_hi = __ldg(x_v8 + (c << 1) + 1);

    auto dot4 = [&](std::uint32_t wb, std::uint32_t xb0, std::uint32_t xb1) {
      const float2 f0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&xb0));
      const float2 f1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&xb1));
      acc = __fmaf_rn(s_lut[wb & 0xFFU], f0.x, acc);
      acc = __fmaf_rn(s_lut[(wb >> 8) & 0xFFU], f0.y, acc);
      acc = __fmaf_rn(s_lut[(wb >> 16) & 0xFFU], f1.x, acc);
      acc = __fmaf_rn(s_lut[(wb >> 24) & 0xFFU], f1.y, acc);
    };

    dot4(w16.x, x_lo.x, x_lo.y);
    dot4(w16.y, x_lo.z, x_lo.w);
    dot4(w16.z, x_hi.x, x_hi.y);
    dot4(w16.w, x_hi.z, x_hi.w);
  }

  acc = warp_reduce_sum_f32(acc);
  if (lane == 0) {
    float val = acc * w_scale;
    if (residual != nullptr) {
      val += __bfloat162float(residual[row]);
    }
    out[row] = __float2bfloat16(val);
  }
}

// ============================================================================
// BF16 M=1 GEMV -> FP32 or BF16 (1 warp per output row, 16B vectorized loads)
// ============================================================================
template <bool OUT_F32>
__global__ void bf16_gemv_kernel(const __nv_bfloat16 *__restrict__ x_bf16,
                                 const __nv_bfloat16 *__restrict__ w_bf16,
                                 void *__restrict__ out_ptr, int n, int k) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * GEMV_WARPS + warp;
  if (row >= n) {
    return;
  }

  const auto *w_row = reinterpret_cast<const uint4 *>(
      w_bf16 + static_cast<std::size_t>(row) * k);
  const auto *x_v8 = reinterpret_cast<const uint4 *>(x_bf16);
  const int chunks = k >> 3; // 8 BF16 elements per uint4

  float acc = 0.0F;
  for (int c = lane; c < chunks; c += WARP_SIZE) {
    const uint4 w8 = __ldg(w_row + c);
    const uint4 x8 = __ldg(x_v8 + c);

    auto dot2 = [&](std::uint32_t wb, std::uint32_t xb) {
      const float2 wf = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&wb));
      const float2 xf = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&xb));
      acc = __fmaf_rn(wf.x, xf.x, acc);
      acc = __fmaf_rn(wf.y, xf.y, acc);
    };

    dot2(w8.x, x8.x);
    dot2(w8.y, x8.y);
    dot2(w8.z, x8.z);
    dot2(w8.w, x8.w);
  }

  acc = warp_reduce_sum_f32(acc);
  if (lane == 0) {
    if constexpr (OUT_F32) {
      static_cast<float *>(out_ptr)[row] = acc;
    } else {
      static_cast<__nv_bfloat16 *>(out_ptr)[row] = __float2bfloat16(acc);
    }
  }
}

// ============================================================================
// INT8 M=1 GEMV via __dp4a (1 warp per output row, 16B vectorized loads)
// ============================================================================
template <bool OUT_F32>
__global__ void int8_gemv_kernel(const std::int8_t *__restrict__ a_i8,
                                 const float *__restrict__ a_scale,
                                 const std::int8_t *__restrict__ w_i8,
                                 const float *__restrict__ w_scales,
                                 const __nv_bfloat16 *__restrict__ residual,
                                 void *__restrict__ out_ptr, int n, int k) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * GEMV_WARPS + warp;
  if (row >= n) {
    return;
  }

  const auto *w_row = reinterpret_cast<const int4 *>(
      w_i8 + static_cast<std::size_t>(row) * k);
  const auto *a_v16 = reinterpret_cast<const int4 *>(a_i8);
  const int chunks = k >> 4; // 16 INT8 elements per int4

  int acc = 0;
  for (int c = lane; c < chunks; c += WARP_SIZE) {
    const int4 w16 = __ldg(w_row + c);
    const int4 a16 = __ldg(a_v16 + c);
    acc = __dp4a(w16.x, a16.x, acc);
    acc = __dp4a(w16.y, a16.y, acc);
    acc = __dp4a(w16.z, a16.z, acc);
    acc = __dp4a(w16.w, a16.w, acc);
  }

  acc = warp_reduce_sum_i32(acc);
  if (lane == 0) {
    float val = static_cast<float>(acc) * (a_scale[0] * w_scales[row]);
    if constexpr (OUT_F32) {
      static_cast<float *>(out_ptr)[row] = val;
    } else {
      if (residual != nullptr) {
        val += __bfloat162float(residual[row]);
      }
      static_cast<__nv_bfloat16 *>(out_ptr)[row] = __float2bfloat16(val);
    }
  }
}

// ============================================================================
// Fused asym_w4a8_int8 M=1 GEMV (bit-exact with unpack_w4a8_asym_to_i8 + dp4a)
// ============================================================================
__global__ void w4a8_asym_gemv_kernel(
    const std::int8_t *__restrict__ a_i8, const float *__restrict__ a_scale,
    const std::int8_t *__restrict__ qdata,
    const std::uint8_t *__restrict__ s_rel_fp8,
    const float *__restrict__ codebook16, const float *__restrict__ w_scales,
    const __nv_bfloat16 *__restrict__ residual, __nv_bfloat16 *__restrict__ out,
    int n, int k) {
  __shared__ float s_lut[256];
  __shared__ float s_cb[16];
  init_fp8_lut(s_lut);
  if (threadIdx.x < 16) {
    s_cb[threadIdx.x] = codebook16[threadIdx.x];
  }
  __syncthreads();

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * GEMV_WARPS + warp;
  if (row >= n) {
    return;
  }

  const int groups = k >> 4; // group_size = 16
  const auto *q_row = reinterpret_cast<const uint2 *>(
      qdata + static_cast<std::size_t>(row) * (k >> 1));
  const std::uint8_t *sr_row =
      s_rel_fp8 + static_cast<std::size_t>(row) * groups;
  const auto *a_v16 = reinterpret_cast<const int4 *>(a_i8);

  int acc = 0;
  for (int g = lane; g < groups; g += WARP_SIZE) {
    const float sr = s_lut[__ldg(sr_row + g)];
    const uint2 raw = __ldg(q_row + g);
    const int4 a16 = __ldg(a_v16 + g);

    auto decode4 = [&](std::uint32_t two_bytes) -> int {
      const int i0 =
          max(-127, min(127, __float2int_rn(s_cb[two_bytes & 0x0FU] * sr)));
      const int i1 = max(
          -127, min(127, __float2int_rn(s_cb[(two_bytes >> 4) & 0x0FU] * sr)));
      const int i2 = max(
          -127, min(127, __float2int_rn(s_cb[(two_bytes >> 8) & 0x0FU] * sr)));
      const int i3 = max(
          -127, min(127, __float2int_rn(s_cb[(two_bytes >> 12) & 0x0FU] * sr)));
      return static_cast<int>((static_cast<std::uint32_t>(i0) & 0xFFU) |
                              ((static_cast<std::uint32_t>(i1) & 0xFFU) << 8) |
                              ((static_cast<std::uint32_t>(i2) & 0xFFU) << 16) |
                              ((static_cast<std::uint32_t>(i3) & 0xFFU) << 24));
    };

    acc = __dp4a(decode4(raw.x & 0xFFFFU), a16.x, acc);
    acc = __dp4a(decode4(raw.x >> 16), a16.y, acc);
    acc = __dp4a(decode4(raw.y & 0xFFFFU), a16.z, acc);
    acc = __dp4a(decode4(raw.y >> 16), a16.w, acc);
  }

  acc = warp_reduce_sum_i32(acc);
  if (lane == 0) {
    float val = static_cast<float>(acc) * (a_scale[0] * w_scales[row]);
    if (residual != nullptr) {
      val += __bfloat162float(residual[row]);
    }
    out[row] = __float2bfloat16(val);
  }
}

} // namespace

void build_1d_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                          int seq_len, int head_dim, float theta) {
  const int half_dim = head_dim / 2;
  const int total = seq_len * half_dim;
  const int grid = (total + ROPE_THREADS - 1) / ROPE_THREADS;
  build_1d_rope_tables_kernel<<<grid, ROPE_THREADS, 0, stream>>>(
      cos_out, sin_out, seq_len, half_dim, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_1d_rope_tables_kernel");
}

void build_1d_rope_tables_padded(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int seq_len, int valid_len,
                                 int head_dim, float theta) {
  const int half_dim = head_dim / 2;
  const int total = seq_len * half_dim;
  const int grid = (total + ROPE_THREADS - 1) / ROPE_THREADS;
  build_1d_rope_tables_padded_kernel<<<grid, ROPE_THREADS, 0, stream>>>(
      cos_out, sin_out, seq_len, valid_len, half_dim, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_1d_rope_tables_padded_kernel");
}

void fp8_gemv(cudaStream_t stream, const __nv_bfloat16 *x,
              const std::uint8_t *w_fp8, float w_scale,
              const __nv_bfloat16 *residual, __nv_bfloat16 *out, int n, int k) {
  if (n <= 0 || k <= 0 || (k & 15) != 0) {
    throw std::invalid_argument("fp8_gemv requires n>0, k>0, k%16==0");
  }
  const int blocks = (n + GEMV_WARPS - 1) / GEMV_WARPS;
  fp8_gemv_kernel<<<blocks, GEMV_THREADS, 0, stream>>>(x, w_fp8, w_scale,
                                                       residual, out, n, k);
  check_cuda(cudaPeekAtLastError(), "Launch fp8_gemv_kernel");
}

void bf16_gemv(cudaStream_t stream, const __nv_bfloat16 *x,
               const __nv_bfloat16 *w, float *out, int n, int k) {
  if (n <= 0 || k <= 0 || (k & 7) != 0) {
    throw std::invalid_argument("bf16_gemv requires n>0, k>0, k%8==0");
  }
  const int blocks = (n + GEMV_WARPS - 1) / GEMV_WARPS;
  bf16_gemv_kernel<true><<<blocks, GEMV_THREADS, 0, stream>>>(x, w, out, n, k);
  check_cuda(cudaPeekAtLastError(), "Launch bf16_gemv_kernel<f32>");
}

void bf16_gemv(cudaStream_t stream, const __nv_bfloat16 *x,
               const __nv_bfloat16 *w, __nv_bfloat16 *out, int n, int k) {
  if (n <= 0 || k <= 0 || (k & 7) != 0) {
    throw std::invalid_argument("bf16_gemv requires n>0, k>0, k%8==0");
  }
  const int blocks = (n + GEMV_WARPS - 1) / GEMV_WARPS;
  bf16_gemv_kernel<false><<<blocks, GEMV_THREADS, 0, stream>>>(x, w, out, n, k);
  check_cuda(cudaPeekAtLastError(), "Launch bf16_gemv_kernel<bf16>");
}

void int8_gemv(cudaStream_t stream, const std::int8_t *a_i8,
               const float *a_scale, const std::int8_t *w_i8,
               const float *w_scales, const __nv_bfloat16 *residual,
               __nv_bfloat16 *out, int n, int k) {
  if (n <= 0 || k <= 0 || (k & 15) != 0) {
    throw std::invalid_argument("int8_gemv requires n>0, k>0, k%16==0");
  }
  const int blocks = (n + GEMV_WARPS - 1) / GEMV_WARPS;
  int8_gemv_kernel<false><<<blocks, GEMV_THREADS, 0, stream>>>(
      a_i8, a_scale, w_i8, w_scales, residual, out, n, k);
  check_cuda(cudaPeekAtLastError(), "Launch int8_gemv_kernel<bf16>");
}

void int8_gemv(cudaStream_t stream, const std::int8_t *a_i8,
               const float *a_scale, const std::int8_t *w_i8,
               const float *w_scales, float *out, int n, int k) {
  if (n <= 0 || k <= 0 || (k & 15) != 0) {
    throw std::invalid_argument("int8_gemv requires n>0, k>0, k%16==0");
  }
  const int blocks = (n + GEMV_WARPS - 1) / GEMV_WARPS;
  int8_gemv_kernel<true><<<blocks, GEMV_THREADS, 0, stream>>>(
      a_i8, a_scale, w_i8, w_scales, nullptr, out, n, k);
  check_cuda(cudaPeekAtLastError(), "Launch int8_gemv_kernel<f32>");
}

void w4a8_asym_gemv(cudaStream_t stream, const std::int8_t *a_i8,
                    const float *a_scale, const std::int8_t *qdata,
                    const std::uint8_t *s_rel_fp8, const float *codebook16,
                    const float *w_scales, const __nv_bfloat16 *residual,
                    __nv_bfloat16 *out, int n, int k) {
  if (n <= 0 || k <= 0 || (k & 15) != 0) {
    throw std::invalid_argument("w4a8_asym_gemv requires n>0, k>0, k%16==0");
  }
  const int blocks = (n + GEMV_WARPS - 1) / GEMV_WARPS;
  w4a8_asym_gemv_kernel<<<blocks, GEMV_THREADS, 0, stream>>>(
      a_i8, a_scale, qdata, s_rel_fp8, codebook16, w_scales, residual, out, n,
      k);
  check_cuda(cudaPeekAtLastError(), "Launch w4a8_asym_gemv_kernel");
}

} // namespace mdit::gpu
