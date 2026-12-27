#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mdit::gpu::detail {

constexpr float FP8_E4M3_MAX = 448.0F;
constexpr float FP8_ACT_RANGE = 16.0F;
constexpr float NVFP4_E2M1_MAX = 6.0F;

struct Maximum {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__device__ __forceinline__ float decode_e4m3_nonneg_scale(std::uint8_t bits) {
  const std::uint16_t h_bits = static_cast<std::uint16_t>(bits) << 7;
  return __half2float(__ushort_as_half(h_bits)) * 256.0F;
}

__device__ __forceinline__ std::uint32_t quantize_i8x4(float2 p0, float2 p1,
                                                       float inv_scale) {
  const int q0 = max(-127, min(127, __float2int_rn(p0.x * inv_scale)));
  const int q1 = max(-127, min(127, __float2int_rn(p0.y * inv_scale)));
  const int q2 = max(-127, min(127, __float2int_rn(p1.x * inv_scale)));
  const int q3 = max(-127, min(127, __float2int_rn(p1.y * inv_scale)));
  return (static_cast<std::uint32_t>(q0) & 0xFFU) |
         ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8) |
         ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16) |
         ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24);
}

__device__ __forceinline__ std::uint32_t quantize_fp8x4(float2 p0, float2 p1,
                                                        float inv_scale) {
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(p0.x * inv_scale, p0.y * inv_scale),
                               __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi =
      __nv_cvt_float2_to_fp8x2(make_float2(p1.x * inv_scale, p1.y * inv_scale),
                               __NV_SATFINITE, __NV_E4M3);
  return static_cast<std::uint32_t>(lo) |
         (static_cast<std::uint32_t>(hi) << 16);
}

__device__ __forceinline__ std::uint16_t
quantize_nvfp4_group16(float2 p0, float2 p1, float row_scale_2, float inv_6_s2,
                       std::uint8_t &out_block_scale) {
  float bmax =
      fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y)));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFU, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFU, bmax, 2));

  std::uint8_t e4m3_bits = 0U;
  float inv_eff = 0.0F;
  if (bmax > 0.0F && row_scale_2 > 0.0F) {
    e4m3_bits = static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(bmax * inv_6_s2, __NV_SATFINITE, __NV_E4M3));
    const float eff_scale = decode_e4m3_nonneg_scale(e4m3_bits) * row_scale_2;
    if (eff_scale > 0.0F) {
      inv_eff = 1.0F / eff_scale;
    }
  }
  out_block_scale = e4m3_bits;

  const __nv_fp4x2_storage_t b0 = __nv_cvt_float2_to_fp4x2(
      make_float2(p0.x * inv_eff, p0.y * inv_eff), __NV_E2M1, cudaRoundNearest);
  const __nv_fp4x2_storage_t b1 = __nv_cvt_float2_to_fp4x2(
      make_float2(p1.x * inv_eff, p1.y * inv_eff), __NV_E2M1, cudaRoundNearest);
  return static_cast<std::uint16_t>(static_cast<std::uint8_t>(b0)) |
         (static_cast<std::uint16_t>(static_cast<std::uint8_t>(b1)) << 8);
}

__device__ __forceinline__ void
store_nvfp4_k128_scales(uint2 *__restrict__ out_blk_u2, int k128_idx,
                        std::size_t row, std::size_t rows,
                        std::uint8_t blk_scale) {
  const unsigned s = static_cast<unsigned>(blk_scale);
  const unsigned b0 = __shfl_sync(0xFFFFFFFFU, s, 0);
  const unsigned b1 = __shfl_sync(0xFFFFFFFFU, s, 4);
  const unsigned b2 = __shfl_sync(0xFFFFFFFFU, s, 8);
  const unsigned b3 = __shfl_sync(0xFFFFFFFFU, s, 12);
  const unsigned b4 = __shfl_sync(0xFFFFFFFFU, s, 16);
  const unsigned b5 = __shfl_sync(0xFFFFFFFFU, s, 20);
  const unsigned b6 = __shfl_sync(0xFFFFFFFFU, s, 24);
  const unsigned b7 = __shfl_sync(0xFFFFFFFFU, s, 28);
  if ((threadIdx.x & 31) == 0) {
    const std::size_t row_stride = (rows + 1U) & ~static_cast<std::size_t>(1U);
    const std::uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const std::uint32_t hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    out_blk_u2[static_cast<std::size_t>(k128_idx) * row_stride + row] =
        make_uint2(lo, hi);
    if ((rows & 1U) != 0U && row + 1U == rows) {
      out_blk_u2[static_cast<std::size_t>(k128_idx) * row_stride + rows] =
          make_uint2(0U, 0U);
    }
  }
}

__device__ __forceinline__ float silu_f32(float x) {
  return x * __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float SQRT_2_OVER_PI = 0.7978845608028654F;
  constexpr float GELU_COEFF = 0.044715F;
  constexpr float NEG_TWO_LOG2_E = -2.8853900817779268F;
  const float inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
  const float u = fmaxf(-10.0F, fminf(10.0F, inner));
  float exp_term;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp_term) : "f"(NEG_TWO_LOG2_E * u));
  return x * __frcp_rn(1.0F + exp_term);
}

__device__ __forceinline__ void load_bf16x4(const uint2 *ptr, float2 &p0,
                                            float2 &p1) {
  const uint2 raw = *ptr;
  p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
  p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
}

__device__ __forceinline__ uint2 pack_bf16x4(float2 p0, float2 p1) {
  const __nv_bfloat162 b0 = __float22bfloat162_rn(p0);
  const __nv_bfloat162 b1 = __float22bfloat162_rn(p1);
  return make_uint2(*reinterpret_cast<const std::uint32_t *>(&b0),
                    *reinterpret_cast<const std::uint32_t *>(&b1));
}

// Single-pass dual NVFP4 + FP8 activation quant epilogue reading BF16 values
// staged in shared memory (`s_staged[hidden_dim / 4]`). `row_max` need only be
// valid on thread 0 (straight out of BlockReduce).
template <int BLOCK_THREADS>
__device__ __forceinline__ void quantize_staged_dual_nvfp4_fp8(
    const uint2 *__restrict__ s_staged, float row_max, std::size_t row,
    int rows, int hidden_dim, void *__restrict__ out_nv4_data,
    std::uint8_t *__restrict__ out_nv4_block_scales,
    float *__restrict__ out_nv4_row_scales, void *__restrict__ out_fp8_data,
    float *__restrict__ out_fp8_row_scales) {
  __shared__ float nv4_scale_shared;
  __shared__ float fp8_scale_shared;
  if (threadIdx.x == 0) {
    nv4_scale_shared = (row_max > 0.0F)
                           ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                           : 1.0F;
    fp8_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    out_nv4_row_scales[row] = nv4_scale_shared;
    out_fp8_row_scales[row] = fp8_scale_shared;
  }
  __syncthreads();

  const int vec_cols = hidden_dim >> 2;
  const float s2 = nv4_scale_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
  const float inv_fp8 = 1.0F / fp8_scale_shared;
  const int k128_groups = (hidden_dim + 127) >> 7;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  auto *out_u16 =
      reinterpret_cast<std::uint16_t *>(out_nv4_data) + row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_nv4_block_scales);
  auto *out_fp8_v =
      reinterpret_cast<std::uint32_t *>(out_fp8_data) + row * vec_cols;

  const int aligned_vec_cols =
      ((vec_cols + BLOCK_THREADS - 1) / BLOCK_THREADS) * BLOCK_THREADS;
  for (int base = 0; base < aligned_vec_cols; base += BLOCK_THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(s_staged + col4, p0, p1);
      out_fp8_v[col4] = quantize_fp8x4(p0, p1, inv_fp8);
    }
    std::uint8_t blk_scale = 0U;
    const std::uint16_t packed4 =
        quantize_nvfp4_group16(p0, p1, s2, inv_6_s2, blk_scale);
    if (active) {
      out_u16[col4] = packed4;
    } else {
      blk_scale = 0U;
    }
    const int k128_idx = (base >> 5) + warp;
    if (k128_idx < k128_groups) {
      store_nvfp4_k128_scales(out_blk_u2, k128_idx, row,
                              static_cast<std::size_t>(rows), blk_scale);
    }
  }
}

} // namespace mdit::gpu::detail
