#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit {

class CancelledError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

using DeviceId = std::uint8_t;

enum class TensorDType : std::uint8_t {
  BF16,
  F16,
  F32,
  F64,
  U8,
  I8,
  I32,
  I64,
  F8_E4M3,
  F8_E5M2,
  BOOL,
  UNKNOWN,
};

struct LoraSpec {
  std::filesystem::path path;
  float strength = 1.0F;
};

// Host-side bit-exact IEEE-754 round-to-nearest-even converters between FP32
// and BF16 / FP16 (pure C++, zero CUDA/cuBLAS header dependencies).
inline std::uint16_t float_to_bf16_bits(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
  }
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_bits_to_float(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0F;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline float f16_bits_to_float(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  std::uint32_t f = 0;
  if (exp == 0U) {
    if (mant == 0U) {
      f = sign;
    } else {
      const float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31U) {
    f = sign | 0x7F800000U | (mant << 13);
  } else {
    f = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

inline std::uint16_t float_to_f16_bits(float v) noexcept {
  constexpr float FP16_MAX = 65504.0F;
  if (std::isfinite(v)) {
    v = std::clamp(v, -FP16_MAX, FP16_MAX);
  }
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000U);
  const std::uint32_t abs_u = u & 0x7FFFFFFFU;
  if (abs_u > 0x7F800000U) {
    return static_cast<std::uint16_t>(sign | 0x7E00U); // qNaN
  }
  if (abs_u == 0x7F800000U) {
    return static_cast<std::uint16_t>(sign | 0x7C00U); // Inf
  }
  const int exp = static_cast<int>((abs_u >> 23) & 0xFFU) - 127;
  const std::uint32_t mant = abs_u & 0x007FFFFFU;
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7BFFU); // saturate +/-65504
  }
  if (exp >= -14) {
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t mant_round = mant + 0x00000FFFU + ((mant >> 13) & 1U);
    if (mant_round >= 0x00800000U) {
      const std::uint32_t next_exp = h_exp + 1U;
      if (next_exp >= 31U) {
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
      }
      return static_cast<std::uint16_t>(sign | (next_exp << 10));
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10) |
                                      (mant_round >> 13));
  }
  if (exp >= -25) {
    const std::uint32_t sig = 0x00800000U | mant;
    const int shift = -14 - exp + 13; // 14..24
    const std::uint32_t half_ulp = 1U << (shift - 1);
    const std::uint32_t lsb = (sig >> shift) & 1U;
    const std::uint32_t rounded = (sig + half_ulp - 1U + lsb) >> shift;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  return sign;
}

} // namespace mdit
