#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit/common.hpp"
#include "cuda/quant/nvfp4_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

enum class GateMode : int {
  NONE = 0,
  PER_ELEMENT = 1,
};

// Reusable workspace for arch-dispatched FlashAttention-2 KV storage:
// - SM89/SM120: FP8 K [B, H_kv, padded_kv, 128] + FP8 V_t + V_sc[B*H_kv, 128]
// - SM86:       INT8 K/V_t + packed [V_sc | K_mean | V_mean] in `v_sc` (3x128)
struct AttentionWorkspace {
  std::uint8_t *k_fp8 = nullptr;   // [batch * num_kv_heads * padded_kv * 128]
  float *k_sc = nullptr;           // [batch * num_kv_heads * num_kv_tiles]
  std::uint8_t *v_fp8_t = nullptr; // [batch * num_kv_heads * num_kv_tiles * 128 * 64]
  float *v_sc = nullptr;           // SM89/120: [B*H_kv, 128]; SM86: [3, B*H_kv, 128]

  static std::size_t k_fp8_bytes(int batch, int kv_tokens, int num_kv_heads) {
    const std::size_t padded_kv =
        static_cast<std::size_t>((kv_tokens + 63) / 64) * 64U;
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * padded_kv * 128U;
  }
  static std::size_t k_sc_bytes(int batch, int kv_tokens, int num_kv_heads) {
    const std::size_t tiles = static_cast<std::size_t>((kv_tokens + 63) / 64);
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * tiles * sizeof(float);
  }
  static std::size_t v_fp8_t_bytes(int batch, int kv_tokens, int num_kv_heads) {
    const std::size_t tiles = static_cast<std::size_t>((kv_tokens + 63) / 64);
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * tiles * 128U * 64U;
  }
  static std::size_t v_sc_bytes(int batch, int kv_tokens, int num_kv_heads,
                                GpuArch arch);
};

// FlashAttention-2 (D=128) producing BF16 output [batch, q_tokens, num_heads, 128].
// On SM89/SM120: if prequantized_kv == false, K/V are FP8-quantized into ws first.
// On SM86: if prequantized_kv == false and kv_tokens < 256, runs exact BF16->FP32
// FA2 directly on k_bf16/v_bf16; otherwise runs Full-INT8 SageAttention via ws.
void flash_attention_d128(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream);

// Fused per-head QK RMSNorm + RoPE + D=128 FlashAttention-2 (causal or non-causal).
// Dispatches to the optimal arch-specific fusion path:
// - SM89/SM120: fused K RMSNorm+RoPE->FP8 + V->FP8 + FA2 (with fused Q-RoPE when non-causal INTERLEAVED)
// - SM86 (non-causal, kv >= 256, INTERLEAVED): fused K-RoPE KV-stats + SageAttention Q-RoPE
// - Fallback (causal / short seq / non-interleaved): in-place QK RMSNorm+RoPE + FA2
void flash_attention_d128_qk_rope(
    __nv_bfloat16 *q_bf16, __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    RopeLayout rope_layout, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, cudaStream_t stream);

// Arch-specific hooks (defined in arch/sm{86,89,120}/flash_attention.cu).
template <GpuArch Arch>
std::size_t attention_v_sc_bytes_arch(int batch, int kv_tokens,
                                      int num_kv_heads);

template <GpuArch Arch>
void prequant_kv_fp8_arch(const __nv_bfloat16 *k_bf16,
                          const __nv_bfloat16 *v_bf16,
                          const AttentionWorkspace &ws, int batch,
                          int kv_tokens, int num_kv_heads, cudaStream_t stream);

template <GpuArch Arch>
void flash_attention_d128_arch(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream);

template <GpuArch Arch>
void flash_attention_d128_qk_rope_arch(
    __nv_bfloat16 *q_bf16, __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    RopeLayout rope_layout, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, cudaStream_t stream);

} // namespace mdit::gpu
