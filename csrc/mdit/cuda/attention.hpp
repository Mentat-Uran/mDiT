#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit/common.hpp"
#include "cuda/quant/nvfp4_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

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

// Opaque architecture-owned multi-layer reference KV cache for D=128 FA2.
// Concrete storage layouts stay private to each `arch/smXX/` translation unit:
// - SM89 / SM120: pre-quantized FP8 K/V + scales per layer (2x less VRAM,
//                 zero per-step D2D copy and zero ref re-quantization).
// - SM86:         post-RoPE BF16 K/V per layer.
class AttentionKVCache {
public:
  AttentionKVCache() = default;
  ~AttentionKVCache() { reset(); }

  AttentionKVCache(const AttentionKVCache &) = delete;
  AttentionKVCache &operator=(const AttentionKVCache &) = delete;

  AttentionKVCache(AttentionKVCache &&other) noexcept
      : payload_(other.payload_), deleter_(other.deleter_),
        num_layers_(other.num_layers_), kv_tokens_(other.kv_tokens_),
        num_kv_heads_(other.num_kv_heads_), bytes_(other.bytes_) {
    other.payload_ = nullptr;
    other.deleter_ = nullptr;
    other.num_layers_ = 0;
    other.kv_tokens_ = 0;
    other.num_kv_heads_ = 0;
    other.bytes_ = 0;
  }

  AttentionKVCache &operator=(AttentionKVCache &&other) noexcept {
    if (this != &other) {
      reset();
      payload_ = other.payload_;
      deleter_ = other.deleter_;
      num_layers_ = other.num_layers_;
      kv_tokens_ = other.kv_tokens_;
      num_kv_heads_ = other.num_kv_heads_;
      bytes_ = other.bytes_;
      other.payload_ = nullptr;
      other.deleter_ = nullptr;
      other.num_layers_ = 0;
      other.kv_tokens_ = 0;
      other.num_kv_heads_ = 0;
      other.bytes_ = 0;
    }
    return *this;
  }

  template <typename T>
  static AttentionKVCache make(std::unique_ptr<T> ptr, int num_layers,
                               int kv_tokens, int num_kv_heads,
                               std::size_t bytes) noexcept {
    return AttentionKVCache(
        ptr.release(), [](void *raw) noexcept { delete static_cast<T *>(raw); },
        num_layers, kv_tokens, num_kv_heads, bytes);
  }

  void reset() noexcept {
    if (payload_ != nullptr && deleter_ != nullptr) {
      deleter_(payload_);
    }
    payload_ = nullptr;
    deleter_ = nullptr;
    num_layers_ = 0;
    kv_tokens_ = 0;
    num_kv_heads_ = 0;
    bytes_ = 0;
  }

  const void *payload() const noexcept { return payload_; }
  void *payload_mut() noexcept { return payload_; }
  int num_layers() const noexcept { return num_layers_; }
  int kv_tokens() const noexcept { return kv_tokens_; }
  int num_kv_heads() const noexcept { return num_kv_heads_; }
  std::size_t allocated_bytes() const noexcept { return bytes_; }
  bool empty() const noexcept {
    return payload_ == nullptr || kv_tokens_ <= 0;
  }

private:
  AttentionKVCache(void *payload, void (*deleter)(void *) noexcept,
                   int num_layers, int kv_tokens, int num_kv_heads,
                   std::size_t bytes) noexcept
      : payload_(payload), deleter_(deleter), num_layers_(num_layers),
        kv_tokens_(kv_tokens), num_kv_heads_(num_kv_heads), bytes_(bytes) {}

  void *payload_ = nullptr;
  void (*deleter_)(void *) noexcept = nullptr;
  int num_layers_ = 0;
  int kv_tokens_ = 0;
  int num_kv_heads_ = 0;
  std::size_t bytes_ = 0;
};

// Allocate a multi-layer reference KV cache in the device architecture's optimal
// layout (`SM89`/`SM120`: pre-quantized FP8; `SM86`: post-RoPE BF16).
AttentionKVCache allocate_attention_kv_cache(DeviceId device, int num_layers,
                                             int kv_tokens, int num_kv_heads);

// Scratch bytes required by `flash_attention_d128_qkv` and
// `cache_qkv_attention_layer_d128` (excluding the caller's packed
// `qkv_bf16[max_tokens, 3*H]` input buffer).
std::size_t flash_attention_d128_qkv_scratch_bytes(int max_tokens,
                                                   int max_ref_tokens,
                                                   int num_heads, GpuArch arch);

// Populate `cache[layer]` from packed `qkv_bf16[tokens, 3*H]` (applying K
// RMSNorm + RoPE). When `self_attn_out != nullptr`, also computes non-causal
// self-attention over the just-cached layer KV into `self_attn_out`.
void cache_qkv_attention_layer_d128(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout rope_layout, AttentionKVCache &cache, int layer,
    __nv_bfloat16 *self_attn_out, void *scratch, int tokens, int num_heads,
    cudaStream_t stream);

// Non-causal D=128 FlashAttention-2 directly from packed `qkv_bf16[tokens, 3*H]`
// with per-head QK RMSNorm + RoPE and optional cached reference KV (`ref_cache`
// at `ref_layer`).
void flash_attention_d128_qkv(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout rope_layout, __nv_bfloat16 *out_bf16,
    void *scratch, const AttentionKVCache *ref_cache, int ref_layer, int tokens,
    int num_heads, cudaStream_t stream, int batch = 1);

// Arch-specific packed-QKV + reference KV cache hooks (`arch/sm{86,89,120}/`).
template <GpuArch Arch>
AttentionKVCache allocate_attention_kv_cache_arch(DeviceId device,
                                                  int num_layers, int kv_tokens,
                                                  int num_kv_heads);

template <GpuArch Arch>
std::size_t flash_attention_d128_qkv_scratch_bytes_arch(int max_tokens,
                                                        int max_ref_tokens,
                                                        int num_heads);

template <GpuArch Arch>
void cache_qkv_attention_layer_d128_arch(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout rope_layout, AttentionKVCache &cache, int layer,
    __nv_bfloat16 *self_attn_out, void *scratch, int tokens, int num_heads,
    cudaStream_t stream);

template <GpuArch Arch>
void flash_attention_d128_qkv_arch(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout rope_layout, __nv_bfloat16 *out_bf16,
    void *scratch, const AttentionKVCache *ref_cache, int ref_layer, int tokens,
    int num_heads, cudaStream_t stream);

} // namespace mdit::gpu
