#include "cuda/attention.hpp"
#include "cuda/runtime.hpp"

#include <stdexcept>

namespace mdit::gpu {

std::size_t AttentionWorkspace::v_sc_bytes(int batch, int kv_tokens,
                                           int num_kv_heads, GpuArch arch) {
  return dispatch_gpu_arch(arch, [&]<GpuArch Arch>() -> std::size_t {
    return attention_v_sc_bytes_arch<Arch>(batch, kv_tokens, num_kv_heads);
  });
}

void flash_attention_d128(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream) {
  if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument(
        "flash_attention_d128: num_heads must be a positive multiple of "
        "num_kv_heads");
  }
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    flash_attention_d128_arch<Arch>(
        q_bf16, k_bf16, v_bf16, gate_logits, out_bf16, ws, batch, q_tokens,
        kv_tokens, num_heads, num_kv_heads, gate_mode, causal, prequantized_kv,
        stream);
  });
}

void flash_attention_d128_qk_rope(
    __nv_bfloat16 *q_bf16, __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    RopeLayout rope_layout, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, cudaStream_t stream) {
  if (batch <= 0) {
    throw std::invalid_argument(
        "flash_attention_d128_qk_rope requires batch >= 1");
  }
  if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument(
        "flash_attention_d128_qk_rope: num_heads must be a positive "
        "multiple of num_kv_heads");
  }
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    flash_attention_d128_qk_rope_arch<Arch>(
        q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_cos, rope_sin, norm_eps,
        rope_layout, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, gate_mode, causal, stream);
  });
}

AttentionKVCache allocate_attention_kv_cache(DeviceId device, int num_layers,
                                             int kv_tokens, int num_kv_heads) {
  if (num_layers <= 0 || kv_tokens <= 0 || num_kv_heads <= 0) {
    throw std::invalid_argument(
        "allocate_attention_kv_cache requires positive dimensions");
  }
  return dispatch_gpu_arch(
      query_device_arch(device), [&]<GpuArch Arch>() -> AttentionKVCache {
        return allocate_attention_kv_cache_arch<Arch>(device, num_layers,
                                                      kv_tokens, num_kv_heads);
      });
}

std::size_t flash_attention_d128_qkv_scratch_bytes(int max_tokens,
                                                   int max_ref_tokens,
                                                   int num_heads,
                                                   GpuArch arch) {
  if (max_tokens <= 0 || max_ref_tokens < 0 || num_heads <= 0) {
    throw std::invalid_argument(
        "flash_attention_d128_qkv_scratch_bytes requires valid dimensions");
  }
  return dispatch_gpu_arch(arch, [&]<GpuArch Arch>() -> std::size_t {
    return flash_attention_d128_qkv_scratch_bytes_arch<Arch>(
        max_tokens, max_ref_tokens, num_heads);
  });
}

void cache_qkv_attention_layer_d128(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout rope_layout, AttentionKVCache &cache, int layer,
    __nv_bfloat16 *self_attn_out, void *scratch, int tokens, int num_heads,
    cudaStream_t stream) {
  if (rope_layout != RopeLayout::SPLIT_HALF) {
    throw std::invalid_argument(
        "cache_qkv_attention_layer_d128 currently requires "
        "RopeLayout::SPLIT_HALF");
  }
  if (cache.empty() || layer < 0 || layer >= cache.num_layers() ||
      tokens != cache.kv_tokens() || num_heads != cache.num_kv_heads()) {
    throw std::invalid_argument(
        "cache_qkv_attention_layer_d128: AttentionKVCache shape mismatch");
  }
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    cache_qkv_attention_layer_d128_arch<Arch>(
        qkv_bf16, q_norm, k_norm, rope_cos, rope_sin, norm_eps, rope_layout,
        cache, layer, self_attn_out, scratch, tokens, num_heads, stream);
  });
}

void flash_attention_d128_qkv(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout rope_layout, __nv_bfloat16 *out_bf16,
    void *scratch, const AttentionKVCache *ref_cache, int ref_layer, int tokens,
    int num_heads, cudaStream_t stream, int batch) {
  if (rope_layout != RopeLayout::SPLIT_HALF) {
    throw std::invalid_argument(
        "flash_attention_d128_qkv currently requires RopeLayout::SPLIT_HALF");
  }
  if (tokens <= 0 || num_heads <= 0 || batch <= 0) {
    throw std::invalid_argument(
        "flash_attention_d128_qkv requires positive tokens, num_heads, and "
        "batch");
  }
  const AttentionKVCache *active_ref =
      (ref_cache != nullptr && !ref_cache->empty()) ? ref_cache : nullptr;
  if (active_ref != nullptr &&
      (ref_layer < 0 || ref_layer >= active_ref->num_layers() ||
       num_heads != active_ref->num_kv_heads())) {
    throw std::invalid_argument(
        "flash_attention_d128_qkv: reference AttentionKVCache shape mismatch");
  }
  const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
  const std::size_t qkv_batch_elems =
      static_cast<std::size_t>(tokens) * 3U * H;
  const std::size_t out_batch_elems = static_cast<std::size_t>(tokens) * H;
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    for (int b = 0; b < batch; ++b) {
      flash_attention_d128_qkv_arch<Arch>(
          qkv_bf16 + static_cast<std::size_t>(b) * qkv_batch_elems, q_norm,
          k_norm, rope_cos, rope_sin, norm_eps, rope_layout,
          out_bf16 + static_cast<std::size_t>(b) * out_batch_elems, scratch,
          active_ref, ref_layer, tokens, num_heads, stream);
    }
  });
}

} // namespace mdit::gpu
