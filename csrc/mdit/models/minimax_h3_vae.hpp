#pragma once

#include "cuda/runtime.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mdit::models {

struct MiniMaxH3VideoVAEConfig {
  int in_channels = 24;
  int out_channels = 3;
  int hidden_dim = 2048;
  int num_layers = 36; // auto-detected from checkpoint (24 for Sol-H3-VAE, 36 for stock)
  int num_heads = 32;
  int head_dim = 64;
  int rot_dim = 48; // 0.75 * 64, 3 axes x 8 freqs x 2
  int ffn_dim = 8192;
  int num_register_tokens = 4;
  int vae_ratio = 16;
  int vae_ratio_t = 4;
  int clip_length = 17;
  int token_drop = 3;
  int tile_size = 256;
  int tile_overlap_min = 64;
  // Sol-H3-VAE (NonCausalViT3DDecoder) geometry constants
  int sol_window = 16;
  int sol_block = 5;
  int sol_time_shift = 2;
  int sol_frames_to_trim = 3;
  float rope_theta = 100.0F;
  float norm_eps = 1e-5F;
};

struct DecodedVideoFrames {
  int frames = 0;
  int height = 0;
  int width = 0;
  // Packed RGB8 frames: [frames, height, width, 3].
  std::vector<std::uint8_t> rgb8;
};

// MiniMax H3 Video VAE Decoder supporting BOTH:
//   - Official Sol-H3-VAE 24-layer NonCausalViT3DDecoder (full-clip windowed
//     attention, no spatial tiling or temporal overlap recompute — 4-5x faster),
//   - Stock 36-layer ViT3DDecoder (spatial tiling + temporal chunking),
// with automatic per-layer INT8 ConvRot256 / BF16 dispatch.
class MiniMaxH3VideoVAE {
public:
  MiniMaxH3VideoVAE(DeviceId dev, cudaStream_t stream,
                    const std::string &safetensors_path,
                    MiniMaxH3VideoVAEConfig cfg = {});

  const MiniMaxH3VideoVAEConfig &config() const { return cfg_; }
  bool is_sol_vae() const noexcept { return noncausal_; }
  std::size_t allocated_bytes() const noexcept { return weight_bytes_; }

  // Compute expected output frame count for a given latent_t.
  int output_frame_count(int lat_t) const;

  // Decode normalized video latent [24, lat_t, lat_h, lat_w] FP32 (on GPU)
  // into RGB8 frames [out_frames, lat_h * 16, lat_w * 16, 3] on host.
  DecodedVideoFrames
  decode(cublasHandle_t blas, cudaStream_t stream, const float *z_cthw_f32,
         int lat_t, int lat_h, int lat_w,
         const std::function<bool()> &is_cancelled = {},
         const std::function<void(int, int)> &on_chunk_progress = {});

private:
  struct VaeLinear {
    bool is_int8 = false;
    int n = 0;
    int k = 0;
    gpu::DeviceBuffer<__nv_bfloat16> w_bf16;
    gpu::DeviceBuffer<std::int8_t> w_i8;
    gpu::DeviceBuffer<float> w_scale;
    gpu::DeviceBuffer<__nv_bfloat16> bias;

    std::size_t bytes() const noexcept {
      return w_bf16.bytes() + w_i8.bytes() + w_scale.bytes() + bias.bytes();
    }
  };

  struct TransformerBlock {
    gpu::DeviceBuffer<__nv_bfloat16> norm1_w;
    gpu::DeviceBuffer<__nv_bfloat16> scale1;
    VaeLinear to_qkv;
    VaeLinear to_out;

    gpu::DeviceBuffer<__nv_bfloat16> norm2_w;
    gpu::DeviceBuffer<__nv_bfloat16> scale2;
    VaeLinear ff_w1;
    VaeLinear ff_w2;
  };

  struct TileScratch {
    int max_seq = 0;
    int max_patches = 0;
    std::size_t max_out_elems = 0;
    gpu::DeviceBuffer<float> z_tile;
    gpu::DeviceBuffer<__nv_bfloat16> tokens_in;
    gpu::DeviceBuffer<__nv_bfloat16> post_q;
    gpu::DeviceBuffer<__nv_bfloat16> h;
    gpu::DeviceBuffer<__nv_bfloat16> norm_buf;
    gpu::DeviceBuffer<__nv_bfloat16> qkv;
    gpu::DeviceBuffer<__nv_bfloat16> q;
    gpu::DeviceBuffer<__nv_bfloat16> k;
    gpu::DeviceBuffer<__nv_bfloat16> v;
    gpu::DeviceBuffer<__nv_bfloat16> attn_out;
    gpu::DeviceBuffer<__nv_bfloat16> proj_out;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_up;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_act;
    gpu::DeviceBuffer<std::int8_t> act_i8;
    gpu::DeviceBuffer<float> act_scales;
    gpu::DeviceBuffer<__nv_bfloat16> patches;
    gpu::DeviceBuffer<float> out_f32;
    gpu::DeviceBuffer<float> rope_cos;
    gpu::DeviceBuffer<float> rope_sin;
    int cached_t = 0;
    int cached_h = 0;
    int cached_w = 0;
  };

  VaeLinear load_linear(cudaStream_t stream, const SafeTensorsFile &st,
                        const std::string &prefix);

  // Linear dispatch helpers (handle both BF16 and ConvRot256 INT8 seamlessly).
  void run_rmsnorm_linear(cublasHandle_t blas, cudaStream_t stream,
                          const VaeLinear &lin, const __nv_bfloat16 *x,
                          const __nv_bfloat16 *norm_w, __nv_bfloat16 *norm_tmp,
                          std::int8_t *act_i8, float *act_scales,
                          __nv_bfloat16 *out, int rows) const;
  void run_linear(cublasHandle_t blas, cudaStream_t stream,
                  const VaeLinear &lin, const __nv_bfloat16 *x,
                  std::int8_t *act_i8, float *act_scales, __nv_bfloat16 *out,
                  int rows) const;
  void run_linear_gated_residual(cublasHandle_t blas, cudaStream_t stream,
                                 const VaeLinear &lin, const __nv_bfloat16 *x,
                                 const __nv_bfloat16 *gate,
                                 __nv_bfloat16 *proj_tmp, std::int8_t *act_i8,
                                 float *act_scales, __nv_bfloat16 *residual_io,
                                 int rows) const;
  void run_swiglu_linear_gated_residual(
      cublasHandle_t blas, cudaStream_t stream, const VaeLinear &lin,
      const __nv_bfloat16 *gate_up, const __nv_bfloat16 *gate,
      __nv_bfloat16 *act_tmp, __nv_bfloat16 *proj_tmp, std::int8_t *act_i8,
      float *act_scales, __nv_bfloat16 *residual_io, int rows) const;

  void ensure_tile_scratch(int tile_t, int tile_h, int tile_w);
  void ensure_rope(cudaStream_t stream, int tile_t, int tile_h, int tile_w);

  // Stock 36-layer ViT3DDecoder tiled decode path.
  void decode_tile_host(cublasHandle_t blas, cudaStream_t stream,
                        const std::vector<float> &z_tile_host, int tile_t,
                        int tile_h, int tile_w,
                        std::vector<float> &tile_out_host);
  void decode_clip_tiled(cublasHandle_t blas, cudaStream_t stream,
                         const std::vector<float> &clip_z_host, int clip_t,
                         int lat_h, int lat_w,
                         std::vector<float> &clip_out_host,
                         const std::function<bool()> &is_cancelled);

  // Sol-H3-VAE 24-layer NonCausalViT3DDecoder full-clip decode path.
  DecodedVideoFrames
  decode_noncausal(cublasHandle_t blas, cudaStream_t stream,
                   const float *z_cthw_f32, int lat_t, int lat_h, int lat_w,
                   const std::function<bool()> &is_cancelled,
                   const std::function<void(int, int)> &on_chunk_progress);

  DeviceId dev_;
  MiniMaxH3VideoVAEConfig cfg_;
  bool noncausal_ = false;
  std::size_t weight_bytes_ = 0;

  // Derived temporal chunking constants (stock ViT3DDecoder).
  int frame_pre_padding_ = 3;
  int tokens_chunk_size_ = 5;
  int token_overlap_ = 2;
  int frame_overlap_ = 5;

  gpu::DeviceBuffer<float> latents_mean_;
  gpu::DeviceBuffer<float> latents_std_;
  gpu::DeviceBuffer<__nv_bfloat16> post_quant_w_;
  gpu::DeviceBuffer<__nv_bfloat16> post_quant_b_;
  gpu::DeviceBuffer<__nv_bfloat16> x_embed_w_;
  gpu::DeviceBuffer<__nv_bfloat16> x_embed_b_;
  gpu::DeviceBuffer<__nv_bfloat16> register_tokens_;
  std::vector<TransformerBlock> blocks_;
  gpu::DeviceBuffer<__nv_bfloat16> norm_out_w_;
  gpu::DeviceBuffer<__nv_bfloat16> norm_out_b_;
  VaeLinear proj_out_;

  TileScratch scratch_;
};

// Lightweight MiniMax H3 Video VAE 3D Causal CNN Encoder (~140 MB FP16 VRAM).
// Loads ONLY `encoder.*`, `quant_conv.*`, `latents_mean`, `latents_std` from
// either `minimax_h3_sol_vae_int8_convrot.safetensors` or
// `minimax_h3_video_vae_fp16.safetensors` so encoding never loads the decoder.
class MiniMaxH3VideoVAEEncoder {
public:
  MiniMaxH3VideoVAEEncoder(DeviceId dev, cudaStream_t stream,
                           const std::string &safetensors_path);

  std::size_t allocated_bytes() const noexcept { return weight_bytes_; }

  // Encode RGB8 frames [frames, height, width, 3] (frames == 1 for single image,
  // or frames >= 5 for multi-frame video clips; height & width divisible by 16)
  // into normalized FP32 latent [24, out_lat_t, height/16, width/16] on host.
  std::vector<float> encode_rgb8(cublasHandle_t blas, cudaStream_t stream,
                                 const std::uint8_t *rgb8, int frames,
                                 int height, int width, int &out_lat_t);

private:
  struct Conv3dF16 {
    gpu::DeviceBuffer<__half> weight;
    gpu::DeviceBuffer<__half> bias;
    int c_in = 0;
    int c_out = 0;
    int kt = 1;
    int kh = 1;
    int kw = 1;
    std::size_t bytes() const noexcept { return weight.bytes() + bias.bytes(); }
  };

  struct GroupNormF16 {
    gpu::DeviceBuffer<__half> weight;
    gpu::DeviceBuffer<__half> bias;
    int channels = 0;
    std::size_t bytes() const noexcept { return weight.bytes() + bias.bytes(); }
  };

  struct ResBlock3D {
    bool shortcut_only = false;
    bool has_shortcut = false;
    GroupNormF16 norm1;
    GroupNormF16 norm2;
    Conv3dF16 conv1;
    Conv3dF16 conv2;
    Conv3dF16 nin_shortcut;
  };

  struct DownLevel {
    std::array<ResBlock3D, 2> blocks;
    bool has_downsample = false;
    int time_stride = 1;
    int space_stride = 1;
    Conv3dF16 downsample;
  };

  Conv3dF16 load_conv3d(cudaStream_t stream, const SafeTensorsFile &st,
                        const std::string &prefix);
  GroupNormF16 load_gn(cudaStream_t stream, const SafeTensorsFile &st,
                       const std::string &prefix);

  // Encode a single normalized FP16 spatial tile [3, clip_t, tile_h, tile_w]
  // -> moments [48, lat_t, tile_h/16, tile_w/16] FP32 on host.
  std::vector<float> encode_moments_tile(cublasHandle_t blas,
                                         cudaStream_t stream,
                                         const std::vector<__half> &tile_f16,
                                         int clip_t, int tile_h, int tile_w,
                                         gpu::DeviceBuffer<__half> &col_scratch,
                                         int &out_lat_t);

  // Spatially tiled moments encode of [3, clip_t, H, W] FP16 -> [48, lat_t, H/16, W/16] FP32.
  std::vector<float> encode_moments_tiled(cublasHandle_t blas,
                                          cudaStream_t stream,
                                          const std::vector<__half> &clip_f16,
                                          int clip_t, int height, int width,
                                          gpu::DeviceBuffer<__half> &col_scratch,
                                          int &out_lat_t);

  DeviceId dev_;
  std::size_t weight_bytes_ = 0;

  std::array<float, 24> latents_mean_host_{};
  std::array<float, 24> latents_std_host_{};

  Conv3dF16 conv_in_;
  std::array<DownLevel, 6> levels_;
  GroupNormF16 norm_out_;
  Conv3dF16 conv_out_;
  Conv3dF16 quant_conv_;
};

} // namespace mdit::models
