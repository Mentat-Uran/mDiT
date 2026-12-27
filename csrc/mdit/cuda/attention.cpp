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
  if (batch != 1) {
    throw std::invalid_argument(
        "flash_attention_d128_qk_rope currently requires batch == 1");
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

} // namespace mdit::gpu
