#pragma once

#include "cuda/attention.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mdit::models {

struct MossDiTConfig {
  int dim = 3072;
  int ffn_dim = 8192;
  int num_heads = 24;
  int head_dim = 128;
  int num_layers = 42;
  int text_dim = 4096;
  int latent_channels = 128;
  float rope_theta = 10000.0F;
  float norm_eps = 1.0e-6F;
};

// Precomputed per-prompt conditioning (text_embedder output + 4D split-half RoPE).
struct MossConditioning {
  int txt_len = 0;
  int lat_h = 0;
  int lat_w = 0;
  gpu::DeviceBuffer<__nv_bfloat16> txt_emb; // [txt_len, 3072]
  gpu::DeviceBuffer<float> rope_cos;        // [lat_h*lat_w + txt_len, 64]
  gpu::DeviceBuffer<float> rope_sin;        // [lat_h*lat_w + txt_len, 64]
};

// Non-owning view of one FLUX.2-encoded reference latent [128, lat_h, lat_w] FP32.
struct MossRefLatentView {
  const float *data_nchw_f32 = nullptr;
  int lat_h = 0;
  int lat_w = 0;
};

// Precomputed t=0 per-layer reference KV cache for 1..N reference images.
// Shared across both conditional and unconditional CFG passes and all denoising steps.
struct MossRefKV {
  int ref_tokens = 0;
  int num_layers = 0;
  int dim = 0;
  gpu::AttentionKVCache cache;

  std::size_t allocated_bytes() const noexcept {
    return cache.allocated_bytes();
  }
};

// Static pre-allocated workspace for MOSS-Image DiT denoising loop (CUDA Graph safe).
struct MossDiTWorkspace {
  int max_img_tokens = 0;
  int max_total_tokens = 0;
  int max_batch_size = 1;
  int padded_total_tokens = 0;
  int max_ref_tokens = 0;
  int max_kv_tokens = 0;

  gpu::DeviceBuffer<__nv_bfloat16> joint;    // [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> attn_out; // [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> lat_io;   // [max_img_tokens, 128]

  // Quantized ConvRot256 INT8 activation scratch (shared by dim=3072 and ffn_dim=8192)
  gpu::DeviceBuffer<std::int8_t> act_i8;     // [padded_total_tokens, 8192]
  gpu::DeviceBuffer<float> act_scales;       // [padded_total_tokens]

  // Aliased phase scratch:
  //   Attention phase: qkv_buf [max_total_tokens, 3*D] + arch attention scratch
  //   MLP phase:       up_gate_buf [max_total_tokens, 16384]
  gpu::DeviceBuffer<std::byte> shared_scratch;

  __nv_bfloat16 *qkv_buf = nullptr;
  void *attn_scratch = nullptr;
  __nv_bfloat16 *up_gate_buf = nullptr;

  // Timestep & shared modulation buffers (tiny, fixed size)
  gpu::DeviceBuffer<__nv_bfloat16> t_emb;    // [256]
  gpu::DeviceBuffer<__nv_bfloat16> t_hidden; // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> vec;      // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> mod6;     // [18432] = 6 x 3072
  gpu::DeviceBuffer<__nv_bfloat16> head_mod; // [6144]  = 2 x 3072

  // Exact BF16 runtime LoRA scratch (allocated only when LoRAs are loaded;
  // 0 bytes when no LoRAs are active, 100% CUDA Graph safe).
  gpu::DeviceBuffer<__nv_bfloat16> lora_x;   // [max_total_rows, max(D, F)]
  gpu::DeviceBuffer<__nv_bfloat16> lora_mid; // [max_total_rows, max_lora_rank]
  gpu::DeviceBuffer<__nv_bfloat16> lora_out; // [max_total_rows, D]

  std::size_t total_bytes = 0;
};

class MossImageDiT {
public:
  MossImageDiT(DeviceId dev, cudaStream_t stream,
               const std::string &safetensors_path,
               MossDiTConfig cfg = MossDiTConfig{},
               cublasHandle_t blas = nullptr,
               const std::vector<LoraSpec> &loras = {});
  ~MossImageDiT() = default;

  MossImageDiT(const MossImageDiT &) = delete;
  MossImageDiT &operator=(const MossImageDiT &) = delete;

  MossDiTWorkspace allocate_workspace(int max_txt_len, int lat_h, int lat_w,
                                      int max_ref_tokens = 0,
                                      int max_batch_size = 1) const;

  // Precompute 4D split-half RoPE and run text_embedder (proj + 2 BF16 TextBlocks)
  // once per prompt (independent of timestep and noisy latent).
  MossConditioning prepare_conditioning(cublasHandle_t blas,
                                        cudaStream_t stream,
                                        const __nv_bfloat16 *qwen_hidden,
                                        int txt_len, int lat_h,
                                        int lat_w) const;

  // Precompute t=0 per-layer reference K/V cache once per request
  // (Moss-Image-Edit `index_timestep_zero_text_start` contract).
  MossRefKV preprocess_refs(cublasHandle_t blas, cudaStream_t stream,
                            const std::vector<MossRefLatentView> &refs) const;

  // Single denoising forward pass (100% CUDA Graph safe):
  //   d_timestep_x1000[0] = sigma * 1000.0F
  //   skip_layer >= 0 skips that single-stream block (for SkipLayerGuidance).
  //   ref_kv != nullptr appends precomputed reference K/V in every layer's attention.
  void forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                        const float *latent_in_f32,
                        const float *d_timestep_x1000,
                        const MossConditioning &cond, MossDiTWorkspace &ws,
                        float *velocity_out_f32, int skip_layer = -1,
                        const MossRefKV *ref_kv = nullptr,
                        int batch_size = 1) const;

  const MossDiTConfig &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }
  std::size_t lora_patch_count() const { return lora_patch_count_; }

private:
  struct Int8ConvRotLinear {
    int n = 0;
    int k = 0;
    gpu::DeviceBuffer<std::int8_t> weight; // [n, k]
    gpu::DeviceBuffer<float> scale;        // [n]
    std::size_t allocated_bytes() const noexcept {
      return weight.bytes() + scale.bytes();
    }
  };

  struct TextBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> norm1;
    gpu::DeviceBuffer<__nv_bfloat16> norm2;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    gpu::DeviceBuffer<__nv_bfloat16> qkv_w;
    gpu::DeviceBuffer<__nv_bfloat16> qkv_b;
    gpu::DeviceBuffer<__nv_bfloat16> proj_w;
    gpu::DeviceBuffer<__nv_bfloat16> proj_b;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_up_w;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_up_b;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_gate_w;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_gate_b;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_down_w;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_down_b;
  };

  struct DiTBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> norm1;
    gpu::DeviceBuffer<__nv_bfloat16> norm2;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    Int8ConvRotLinear qkv;         // [9216, 3072]
    Int8ConvRotLinear o;           // [3072, 3072]
    Int8ConvRotLinear ffn_up_gate; // [16384, 3072]
    Int8ConvRotLinear ffn_down;    // [3072, 8192]

    // Exact BF16 runtime LoRA bypasses (never merged/re-quantized into INT8).
    std::vector<Bf16LoraPatch> qkv_loras;
    std::vector<Bf16LoraPatch> o_loras;
    std::vector<Bf16LoraPatch> ffn_up_gate_loras;
    std::vector<Bf16LoraPatch> ffn_down_loras;
  };

  MossDiTWorkspace allocate_workspace_tokens(int max_total_tokens,
                                             int max_img_tokens,
                                             int max_ref_tokens,
                                             int max_batch_size = 1) const;

  void run_dit_block_o_and_ffn(cublasHandle_t blas, cudaStream_t stream,
                               const DiTBlockWeights &blk,
                               MossDiTWorkspace &ws, const __nv_bfloat16 *gate1,
                               const __nv_bfloat16 *shift2,
                               const __nv_bfloat16 *scale2,
                               const __nv_bfloat16 *gate2, int rows,
                               int padded_rows) const;

  DeviceId dev_;
  MossDiTConfig cfg_;
  gpu::GpuArch arch_;
  std::size_t total_weight_bytes_ = 0;
  std::size_t lora_patch_count_ = 0;
  int max_lora_rank_ = 0;
  bool has_ffn_down_lora_ = false;
  bool has_residual_lora_ = false;

  // Non-layer BF16 projections & modulations
  gpu::DeviceBuffer<__nv_bfloat16> video_embedder_w_;
  gpu::DeviceBuffer<__nv_bfloat16> video_embedder_b_;
  gpu::DeviceBuffer<__nv_bfloat16> text_proj_w_;
  gpu::DeviceBuffer<__nv_bfloat16> text_proj_b_;
  TextBlockWeights text_blocks_[2];

  gpu::DeviceBuffer<__nv_bfloat16> time_emb_w0_;
  gpu::DeviceBuffer<__nv_bfloat16> time_emb_b0_;
  gpu::DeviceBuffer<__nv_bfloat16> time_emb_w2_;
  gpu::DeviceBuffer<__nv_bfloat16> time_emb_b2_;
  gpu::DeviceBuffer<__nv_bfloat16> shared_mod_w_;
  gpu::DeviceBuffer<__nv_bfloat16> shared_mod_b_;
  gpu::DeviceBuffer<__nv_bfloat16> head_mod_w_;
  gpu::DeviceBuffer<__nv_bfloat16> head_mod_b_;
  gpu::DeviceBuffer<__nv_bfloat16> final_norm_w_;
  gpu::DeviceBuffer<__nv_bfloat16> final_linear_w_;

  std::vector<DiTBlockWeights> layers_;
};

} // namespace mdit::models
