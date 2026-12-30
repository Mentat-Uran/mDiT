#pragma once

#include "models/llm_sampler.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mdit::models {

struct Qwen3VLConfig {
  int vocab_size = 151936;
  int hidden_size = 2560;
  int intermediate_size = 9728;
  int num_layers_to_run = 35; // Layers 0..34 produce all 12 Krea2 taps [2..35]
  int total_layers = 36;      // Full LM depth for autoregressive generate()
  int num_heads = 32;
  int num_kv_heads = 8;
  int head_dim = 128;
  float rms_norm_eps = 1.0e-6F;
  float rope_theta = 5000000.0F;
  bool load_lm_head = false; // If true, preload final_norm + tied lm_head on GPU
  std::vector<int> tap_layers = {2,  5,  8,  11, 14, 17,
                                 20, 23, 26, 29, 32, 35};

  static Qwen3VLConfig qwen3vl_32b_minimax_h3() {
    Qwen3VLConfig cfg;
    cfg.vocab_size = 151936;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 25600;
    cfg.num_layers_to_run = 50;
    cfg.total_layers = 50;
    cfg.num_heads = 64;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.rms_norm_eps = 1.0e-6F;
    cfg.rope_theta = 5000000.0F;
    cfg.load_lm_head = false;
    cfg.tap_layers = {50};
    return cfg;
  }
};

class Qwen3VLEncoder {
public:
  Qwen3VLEncoder(DeviceId dev, cudaStream_t stream,
                 const std::string &safetensors_path,
                 Qwen3VLConfig cfg = Qwen3VLConfig{});
  ~Qwen3VLEncoder() = default;

  Qwen3VLEncoder(const Qwen3VLEncoder &) = delete;
  Qwen3VLEncoder &operator=(const Qwen3VLEncoder &) = delete;

  // Encode token_ids [seq_len], strip first `strip_prefix` tokens, and return
  // [out_len, tap_layers.size(), 2560] BF16 stacked hidden states on GPU.
  // When `valid_len >= 0 && valid_len < seq_len`, tokens `[valid_len..seq_len)`
  // use RoPE position 1 and are masked out as attention keys (Flux3 convention).
  gpu::DeviceBuffer<__nv_bfloat16>
  encode(cudaStream_t stream, std::span<const std::int32_t> token_ids,
         int strip_prefix, int valid_len = -1);

  // Autoregressive text generation (prefill + KV-cached M=1 FP8 GEMV decode).
  // Reuses any resident layers and temporarily loads missing tail layers /
  // final_norm / tied embed_tokens lm_head when constructed in encode-only mode.
  LlmGenerateResult generate(cudaStream_t stream,
                             std::span<const std::int32_t> prompt_ids,
                             const LlmGenerateParams &params,
                             const LlmTokenCallback &on_token = nullptr,
                             const LlmCancelCheck &is_cancelled = nullptr);

  // Release any lazily cached LM tail layers / final_norm / lm_head weights
  // (reclaims ~0.8-1.1 GB VRAM before diffusion starts).
  void release_lm_head();

  const Qwen3VLConfig &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct LayerWeights {
    gpu::DeviceBuffer<__nv_bfloat16> input_ln;
    gpu::DeviceBuffer<__nv_bfloat16> post_attn_ln;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    // Official FP8 E4M3 weights (from qwen3vl_4b_fp8_scaled)
    Fp8LinearWeight fp8_q;
    Fp8LinearWeight fp8_k;
    Fp8LinearWeight fp8_v;
    Fp8LinearWeight fp8_o;
    Fp8LinearWeight fp8_gate;
    Fp8LinearWeight fp8_up;
    Fp8LinearWeight fp8_down;

    std::size_t allocated_bytes() const noexcept {
      return input_ln.bytes() + post_attn_ln.bytes() + q_norm.bytes() +
             k_norm.bytes() + fp8_q.allocated_bytes() +
             fp8_k.allocated_bytes() + fp8_v.allocated_bytes() +
             fp8_o.allocated_bytes() + fp8_gate.allocated_bytes() +
             fp8_up.allocated_bytes() + fp8_down.allocated_bytes();
    }
  };

  LayerWeights load_layer(cudaStream_t stream, int layer_idx,
                          WeightLoadScratch &scratch);
  gpu::DeviceBuffer<__nv_bfloat16>
  encode_nvfp4_streaming(cudaStream_t stream,
                         std::span<const std::int32_t> token_ids,
                         int strip_prefix, int valid_len);

  DeviceId dev_;
  Qwen3VLConfig cfg_;
  SafeTensorsFile st_; // kept open for CPU-mmap embed_tokens lookup
  bool is_nvfp4_streaming_ = false;
  std::vector<LayerWeights> layers_;
  std::vector<LayerWeights> extra_layers_; // lazily cached tail layers for generate()
  gpu::DeviceBuffer<__nv_bfloat16> final_norm_; // [2560]
  gpu::DeviceBuffer<__nv_bfloat16> lm_head_;    // [151936, 2560]
  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
