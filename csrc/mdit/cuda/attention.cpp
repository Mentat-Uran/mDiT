#include "cuda/attention.hpp"
#include "cuda/autotune.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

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

void benchmark_attention_candidates(DeviceId device, int q_tokens,
                                    int kv_tokens, int num_heads,
                                    std::uint32_t flags, int warmup, int iters,
                                    AttentionConfig &out_best,
                                    float &out_best_ms,
                                    float &out_baseline_ms) {
  DeviceGuard guard(device);
  const DeviceProfile &prof = query_device_profile(device);
  const GpuArch arch = query_device_arch(device);
  Stream stream(device);

  const bool causal = (flags & 1U) != 0U;
  const std::size_t q_elems =
      static_cast<std::size_t>(q_tokens) * num_heads * 128U;
  const std::size_t kv_elems =
      static_cast<std::size_t>(kv_tokens) * num_heads * 128U;

  DeviceBuffer<__nv_bfloat16> d_q(device, q_elems);
  DeviceBuffer<__nv_bfloat16> d_k(device, kv_elems);
  DeviceBuffer<__nv_bfloat16> d_v(device, kv_elems);
  DeviceBuffer<__nv_bfloat16> d_o(device, q_elems);

  DeviceBuffer<std::uint8_t> d_k_fp8(
      device, AttentionWorkspace::k_fp8_bytes(1, kv_tokens, num_heads));
  DeviceBuffer<float> d_k_sc(
      device,
      AttentionWorkspace::k_sc_bytes(1, kv_tokens, num_heads) / sizeof(float));
  DeviceBuffer<std::uint8_t> d_v_fp8(
      device, AttentionWorkspace::v_fp8_t_bytes(1, kv_tokens, num_heads));
  DeviceBuffer<float> d_v_sc(
      device,
      AttentionWorkspace::v_sc_bytes(1, kv_tokens, num_heads, arch) /
          sizeof(float));

  check_cuda(cudaMemsetAsync(d_q.data(), 0, d_q.bytes(), stream.get()),
             "Init bench FA2 Q");
  check_cuda(cudaMemsetAsync(d_k.data(), 0, d_k.bytes(), stream.get()),
             "Init bench FA2 K");
  check_cuda(cudaMemsetAsync(d_v.data(), 0, d_v.bytes(), stream.get()),
             "Init bench FA2 V");
  check_cuda(cudaMemsetAsync(d_o.data(), 0, d_o.bytes(), stream.get()),
             "Init bench FA2 O");

  AttentionWorkspace ws{d_k_fp8.data(), d_k_sc.data(), d_v_fp8.data(),
                        d_v_sc.data()};

  std::vector<AttentionConfig> candidates;
  if (prof.arch == 80 || prof.arch == 86) {
    const int padded_kv = ((kv_tokens + 63) / 64) * 64;
    const int max_split = padded_kv / 16;
    const std::array<std::uint8_t, 3> splits = {4U, 8U, 16U};
    const bool allow_br128 = (!causal) && (kv_tokens <= 65536);
    for (std::uint8_t sp : splits) {
      if (static_cast<int>(sp) > max_split) {
        continue;
      }
      candidates.push_back(AttentionConfig{sp, 0U});
      if (allow_br128) {
        candidates.push_back(AttentionConfig{sp, 1U});
      }
    }
  } else {
    const std::array<std::uint8_t, 4> reds = {8U, 16U, 32U, 64U};
    const int chunks = std::max(1, (kv_tokens + 63) / 64);
    for (std::uint8_t rb : reds) {
      if (static_cast<int>(rb) > chunks && rb != 8U) {
        continue;
      }
      candidates.push_back(AttentionConfig{rb, 0U});
    }
  }
  const AttentionConfig base_cfg =
      heuristic_attention(prof, q_tokens, kv_tokens, num_heads, flags);

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  check_cuda(cudaEventCreate(&ev0), "Create FA2 tune ev0");
  check_cuda(cudaEventCreate(&ev1), "Create FA2 tune ev1");

  auto measure = [&](AttentionConfig cfg) -> float {
    ScopedAttentionOverride ov(cfg);
    for (int w = 0; w < warmup; ++w) {
      flash_attention_d128(d_q.data(), d_k.data(), d_v.data(), nullptr,
                           d_o.data(), ws, 1, q_tokens, kv_tokens, num_heads,
                           num_heads, GateMode::NONE, causal, false,
                           stream.get());
    }
    stream.synchronize();
    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int it = 0; it < iters; ++it) {
      check_cuda(cudaEventRecord(ev0, stream.get()), "Record FA2 tune ev0");
      flash_attention_d128(d_q.data(), d_k.data(), d_v.data(), nullptr,
                           d_o.data(), ws, 1, q_tokens, kv_tokens, num_heads,
                           num_heads, GateMode::NONE, causal, false,
                           stream.get());
      check_cuda(cudaEventRecord(ev1, stream.get()), "Record FA2 tune ev1");
      check_cuda(cudaEventSynchronize(ev1), "Sync FA2 tune ev1");
      float ms = 0.0F;
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "Elapsed FA2 tune time");
      samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  float best_ms = 1.0e30F;
  float base_ms = -1.0F;
  AttentionConfig best_cfg = base_cfg;

  for (const auto &cfg : candidates) {
    const float ms = measure(cfg);
    if (cfg.v_red_blocks == base_cfg.v_red_blocks &&
        cfg.variant == base_cfg.variant) {
      base_ms = ms;
    }
    if (ms < best_ms) {
      best_ms = ms;
      best_cfg = cfg;
    }
  }
  if (base_ms < 0.0F) {
    base_ms = measure(base_cfg);
    if (base_ms < best_ms) {
      best_ms = base_ms;
      best_cfg = base_cfg;
    }
  }

  (void)cudaEventDestroy(ev0);
  (void)cudaEventDestroy(ev1);

  out_best = best_cfg;
  out_best_ms = best_ms;
  out_baseline_ms = base_ms;
}

} // namespace mdit::gpu
