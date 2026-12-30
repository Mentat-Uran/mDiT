#pragma once

#include "cuda/runtime.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <string>
#include <vector>

namespace mdit::models {

struct MiniMaxH3UpscalerConfig {
  int in_channels = 24;
  int channels = 512;
  int emb_channels = 64;
  int num_in_blocks = 12;
  int num_out_blocks = 12;
  int temporal_kernel = 5;
  float gn_eps = 1.0e-5F;
};

// Official MiniMax H3 3D Latent Upscaler (~691 MB BF16).
// Upscales normalized H3 video latents [24, T, H_in, W_in] -> [24, T, H_out, W_out]
// (spatial factor in [1.0, 2.0]) with 12 ResBlockEmb3D + 6 TemporalConv at input
// resolution, bilinear spatial resize, and 12 ResBlockEmb3D + 6 TemporalConv at
// output resolution.
class MiniMaxH3LatentUpscaler {
public:
  MiniMaxH3LatentUpscaler(DeviceId dev, cudaStream_t stream,
                          const std::string &safetensors_path,
                          MiniMaxH3UpscalerConfig cfg = {});

  std::size_t allocated_bytes() const noexcept { return weight_bytes_; }

  // Upscale normalized H3 video latent [24, T, in_h, in_w] FP32 (on GPU)
  // into newly allocated [24, T, out_h, out_w] FP32 (on GPU).
  gpu::DeviceBuffer<float> upscale(cublasHandle_t blas, cudaStream_t stream,
                                   const float *z_in_cthw_f32, int t, int in_h,
                                   int in_w, int out_h, int out_w) const;

private:
  struct ResBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> in_norm_w;
    gpu::DeviceBuffer<__nv_bfloat16> in_norm_b;
    gpu::DeviceBuffer<__nv_bfloat16> in_conv_w; // [C, 27, C]
    gpu::DeviceBuffer<__nv_bfloat16> in_conv_b;

    // Host FP32 copy of small emb_layers.1 [2*C, 64] + [2*C] for instant CPU FiLM eval
    std::vector<float> emb_w;
    std::vector<float> emb_b;

    gpu::DeviceBuffer<__nv_bfloat16> out_norm_w;
    gpu::DeviceBuffer<__nv_bfloat16> out_norm_b;
    gpu::DeviceBuffer<__nv_bfloat16> out_conv_w; // [C, 27, C]
    gpu::DeviceBuffer<__nv_bfloat16> out_conv_b;
  };

  struct TemporalConvWeights {
    gpu::DeviceBuffer<__nv_bfloat16> norm_w;
    gpu::DeviceBuffer<__nv_bfloat16> norm_b;
    gpu::DeviceBuffer<__nv_bfloat16> dw_w; // [C, 5]
    gpu::DeviceBuffer<__nv_bfloat16> dw_b; // [C]
    gpu::DeviceBuffer<__nv_bfloat16> pw_w; // [C, C]
    gpu::DeviceBuffer<__nv_bfloat16> pw_b; // [C]
  };

  struct StageBlock {
    bool is_temporal = false;
    ResBlockWeights res;
    TemporalConvWeights temp;
  };

  gpu::DeviceBuffer<__nv_bfloat16>
  load_conv3d_3x3x3(cudaStream_t stream, const SafeTensorsFile &st,
                    const std::string &key, int c_out, int c_in);
  std::vector<StageBlock> load_stage_blocks(cudaStream_t stream,
                                            const SafeTensorsFile &st,
                                            const std::string &prefix,
                                            int num_res_blocks);

  void run_stage(cublasHandle_t blas, cudaStream_t stream,
                 const std::vector<StageBlock> &blocks,
                 const __nv_bfloat16 *d_stage_film, __nv_bfloat16 *x_thwc,
                 __nv_bfloat16 *h_thwc, __nv_bfloat16 *norm_thwc,
                 __nv_bfloat16 *col_scratch, float *stats_buf, int t, int h,
                 int w) const;

  DeviceId dev_;
  MiniMaxH3UpscalerConfig cfg_;
  std::size_t weight_bytes_ = 0;

  gpu::DeviceBuffer<float> latents_mean_;
  gpu::DeviceBuffer<float> latents_std_;

  gpu::DeviceBuffer<__nv_bfloat16> conv_in_w_; // [512, 27, 24]
  gpu::DeviceBuffer<__nv_bfloat16> conv_in_b_; // [512]

  // Host FP32 copies of tiny `embed` MLP (1 -> 64 -> 64)
  std::vector<float> embed_w0_;
  std::vector<float> embed_b0_;
  std::vector<float> embed_w2_;
  std::vector<float> embed_b2_;

  std::vector<StageBlock> in_blocks_;
  std::vector<StageBlock> out_blocks_;

  gpu::DeviceBuffer<__nv_bfloat16> norm_out_w_;
  gpu::DeviceBuffer<__nv_bfloat16> norm_out_b_;
  gpu::DeviceBuffer<__nv_bfloat16> conv_out_w_; // [24, 27, 512]
  gpu::DeviceBuffer<__nv_bfloat16> conv_out_b_; // [24]
};

} // namespace mdit::models
