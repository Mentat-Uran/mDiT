#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mdit::gpu {

// ============================================================================
// Common SM80+ (Ampere and newer) PTX / Tensor Core primitives
// Shared by SM80/SM86, SM89, SM120, and generic CUDA kernels.
// ============================================================================

__device__ __forceinline__ float fast_exp2f(float x) {
  // Hardware SFU exp2 (1 MUFU.EX2 instruction, flushes x < -126 to +0.0F).
  // Safe for online softmax where x = score - row_max <= 0.0F.
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ std::uint32_t smem_addr_u32(const void *ptr) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swizzle_chunk_16b(int row, int chunk) {
  // Bijective XOR swizzle on 16-byte chunks eliminates both STS.128 and LDSM
  // bank conflicts.
  return chunk ^ (row & 7);
}

__device__ __forceinline__ void
cp_async_ca_16(void *smem_dst, const void *gmem_src, bool in_bounds) {
  // SM80+ async global -> shared copy; src_size=0 zero-fills out-of-bounds
  // tails in hardware.
  const std::uint32_t addr = smem_addr_u32(smem_dst);
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_dst,
                                               const void *gmem_src) {
  const std::uint32_t addr = smem_addr_u32(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(addr), "l"(gmem_src));
}

__device__ __forceinline__ void
cp_async_cg_16_pred(void *smem_dst, const void *gmem_src, bool in_bounds) {
  const std::uint32_t addr = smem_addr_u32(smem_dst);
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_addr(std::uint32_t smem_addr,
                                                    const void *gmem_src,
                                                    bool in_bounds) {
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void
ldmatrix_x4(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
            std::uint32_t &r3, const void *smem_ptr) {
  const std::uint32_t addr = smem_addr_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void
ldmatrix_x4_addr(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
                 std::uint32_t &r3, std::uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void
ldmatrix_x4_trans(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
                  std::uint32_t &r3, const void *smem_ptr) {
  const std::uint32_t addr = smem_addr_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void
mma_m16n8k16_bf16_f32(float &d0, float &d1, float &d2, float &d3,
                      std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                      std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void
mma_m16n8k16_f16_f32(float &d0, float &d1, float &d2, float &d3,
                     std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                     std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename HalfT>
__device__ __forceinline__ void
mma_m16n8k16_f32(float &d0, float &d1, float &d2, float &d3, std::uint32_t a0,
                 std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                 std::uint32_t b0, std::uint32_t b1);

template <>
__device__ __forceinline__ void
mma_m16n8k16_f32<__nv_bfloat16>(float &d0, float &d1, float &d2, float &d3,
                                std::uint32_t a0, std::uint32_t a1,
                                std::uint32_t a2, std::uint32_t a3,
                                std::uint32_t b0, std::uint32_t b1) {
  mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

template <>
__device__ __forceinline__ void
mma_m16n8k16_f32<__half>(float &d0, float &d1, float &d2, float &d3,
                         std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                         std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

// SM80+ signed INT8 Tensor Core MMA (INT32 accumulate):
// D[16x8] = A[16x32] * B[32x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k32_s8_s32(std::int32_t &d0, std::int32_t &d1, std::int32_t &d2,
                    std::int32_t &d3, std::uint32_t a0, std::uint32_t a1,
                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                    std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

namespace sm80 {

// SM80+ unsigned-A x signed-B INT8 Tensor Core MMA (INT32 accumulate):
// D[16x8] = A_u8[16x32] * B_s8[32x8] + C[16x8] (used by SM80/SM86 SageAttention P@V).
__device__ __forceinline__ void
mma_m16n8k32_u8_s8_s32(std::int32_t &d0, std::int32_t &d1, std::int32_t &d2,
                       std::int32_t &d3, std::uint32_t a0, std::uint32_t a1,
                       std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                       std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Bit-exact signed FP8 E4M3x2 -> BF16x2 scaled by 2^(-8) (all 254 finite E4M3
// encodings including +/-0.0 and subnormals map exactly without rounding error;
// multiply epilogue accumulator by `w_scale * 256.0F` once).
__device__ __forceinline__ std::uint32_t
decode_e4m3_pair_to_bf16x2_x2m8(std::uint16_t pair2) {
  const std::uint32_t b0 = static_cast<std::uint32_t>(pair2 & 0xFFU);
  const std::uint32_t b1 = static_cast<std::uint32_t>(pair2 >> 8);
  const std::uint32_t h0 = ((b0 & 0x80U) << 8) | ((b0 & 0x7FU) << 7);
  const std::uint32_t h1 = ((b1 & 0x80U) << 8) | ((b1 & 0x7FU) << 7);
  const std::uint32_t h2_bits = h0 | (h1 << 16);
  const __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_bits);
  const float2 f2 = __half22float2(h2);
  const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f2.x, f2.y);
  return *reinterpret_cast<const std::uint32_t *>(&bf2);
}

} // namespace sm80
} // namespace mdit::gpu
