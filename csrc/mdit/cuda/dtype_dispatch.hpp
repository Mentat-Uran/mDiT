#pragma once

#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {

// 16-bit floating-point storage / Tensor Core precision selection for VAE ops.
// Architectures with native BF16 TC (SM86 / SM89 / SM120) default to BF16;
// architectures without BF16 TC (e.g. SM75) can select FP16 via ArchTraits.
enum class HalfDType : std::uint8_t {
  BF16 = 0,
  FP16 = 1,
};

inline constexpr const char *half_dtype_name(HalfDType dtype) noexcept {
  return (dtype == HalfDType::FP16) ? "FP16" : "BF16";
}

// Quantized activation format consumed by quantized linear GEMMs.
enum class ActFormat : std::uint8_t {
  INT8,  // SM86 W4A8: int8[M, K] + per-row float[M]
  FP8,   // SM89/120 W4A8: fp8_e4m3[M, K] + per-row float[M]
  NVFP4, // SM120 W4A4: u8[M, K/2] + ue4m3[M, K/16] + per-row float[M]
};

template <typename T> struct HalfTraits;

template <> struct HalfTraits<__nv_bfloat16> {
  using Elem = __nv_bfloat16;
  using Vec2 = __nv_bfloat162;
  static constexpr HalfDType DTYPE = HalfDType::BF16;
  static constexpr cudaDataType_t CUDA_DTYPE = CUDA_R_16BF;
  static constexpr const char *NAME = "BF16";

  static std::uint16_t host_from_float_bits(float v) noexcept {
    return float_to_bf16_bits(v);
  }
  static float host_to_float(std::uint16_t bits) noexcept {
    return bf16_bits_to_float(bits);
  }

#ifdef __CUDACC__
  __device__ __forceinline__ static float to_float(Elem x) {
    return __bfloat162float(x);
  }
  __device__ __forceinline__ static Elem from_float(float x) {
    return __float2bfloat16(x);
  }
  __device__ __forceinline__ static float2 to_float2(Vec2 v) {
    return __bfloat1622float2(v);
  }
  __device__ __forceinline__ static Vec2 from_float2(float a, float b) {
    return __floats2bfloat162_rn(a, b);
  }
#endif
};

template <> struct HalfTraits<__half> {
  using Elem = __half;
  using Vec2 = __half2;
  static constexpr HalfDType DTYPE = HalfDType::FP16;
  static constexpr cudaDataType_t CUDA_DTYPE = CUDA_R_16F;
  static constexpr const char *NAME = "FP16";

  static std::uint16_t host_from_float_bits(float v) noexcept {
    return float_to_f16_bits(v);
  }
  static float host_to_float(std::uint16_t bits) noexcept {
    return f16_bits_to_float(bits);
  }

#ifdef __CUDACC__
  __device__ __forceinline__ static float to_float(Elem x) {
    return __half2float(x);
  }
  __device__ __forceinline__ static Elem from_float(float x) {
    const float clamped = fminf(65504.0F, fmaxf(-65504.0F, x));
    return __float2half_rn(clamped);
  }
  __device__ __forceinline__ static float2 to_float2(Vec2 v) {
    return __half22float2(v);
  }
  __device__ __forceinline__ static Vec2 from_float2(float a, float b) {
    const float ca = fminf(65504.0F, fmaxf(-65504.0F, a));
    const float cb = fminf(65504.0F, fmaxf(-65504.0F, b));
    return __floats2half2_rn(ca, cb);
  }
#endif
};

template <typename Fn>
decltype(auto) dispatch_half_dtype(HalfDType dtype, Fn &&fn) {
  switch (dtype) {
  case HalfDType::BF16:
    return fn.template operator()<__nv_bfloat16>();
  case HalfDType::FP16:
    return fn.template operator()<__half>();
  }
  throw std::invalid_argument("Unsupported HalfDType.");
}

template <typename Fn>
decltype(auto) dispatch_act_format(ActFormat format, Fn &&fn) {
  switch (format) {
  case ActFormat::INT8:
    return fn.template operator()<ActFormat::INT8>();
  case ActFormat::FP8:
    return fn.template operator()<ActFormat::FP8>();
  case ActFormat::NVFP4:
    return fn.template operator()<ActFormat::NVFP4>();
  }
  throw std::invalid_argument("Unsupported ActFormat.");
}

} // namespace mdit::gpu
