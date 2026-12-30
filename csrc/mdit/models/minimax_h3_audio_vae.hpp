#pragma once

#include "cuda/runtime.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace mdit::models {

struct DecodedAudioWaveform {
  int sample_rate = 32000;
  int channels = 2;
  int num_samples = 0; // per channel
  // Interleaved stereo FP32 PCM in [-1, 1]: [L0, R0, L1, R1, ...].
  std::vector<float> pcm_interleaved;
};

// MiniMax H3 Audio VAE (BigVGAN 32 kHz Stereo Decoder, FP32).
// Loads only decoder weights (~250 MB VRAM).
class MiniMaxH3AudioVAE {
public:
  MiniMaxH3AudioVAE(DeviceId dev, cudaStream_t stream,
                    const std::string &safetensors_path);

  std::size_t allocated_bytes() const noexcept { return weight_bytes_; }

  // Decode normalized audio latent [32, 2, audio_t] FP32 (on GPU)
  // into interleaved 32 kHz stereo PCM [2 * audio_t * 800] FP32 on host.
  DecodedAudioWaveform decode(cublasHandle_t blas, cudaStream_t stream,
                              const float *z_c2t_f32, int audio_t);

private:
  struct Conv1dWeights {
    gpu::DeviceBuffer<float> weight;
    gpu::DeviceBuffer<float> bias;
    int c_in = 0;
    int c_out = 0;
    int kernel = 0;
    int stride = 1;
    int padding = 0;
    int dilation = 1;
  };

  struct Activation1dWeights {
    gpu::DeviceBuffer<float> log_alpha;
    gpu::DeviceBuffer<float> log_beta;
    gpu::DeviceBuffer<float> up_filter;
    gpu::DeviceBuffer<float> down_filter;
  };

  struct AMPBlockWeights {
    std::array<Conv1dWeights, 3> convs1;
    std::array<Conv1dWeights, 3> convs2;
    std::array<Activation1dWeights, 6> acts;
  };

  void run_activation1d(cudaStream_t stream, const Activation1dWeights &act,
                        const float *in_bcl, float *out_bcl, float *up_scratch,
                        int batch, int channels, int length);

  DeviceId dev_;
  std::size_t weight_bytes_ = 0;

  gpu::DeviceBuffer<float> latents_mean_;
  gpu::DeviceBuffer<float> latents_std_;
  Conv1dWeights dec_in_proj_;
  Conv1dWeights conv_pre_;

  static constexpr int NUM_UPSAMPLES = 7;
  static constexpr int NUM_KERNELS = 3;
  std::array<Conv1dWeights, NUM_UPSAMPLES> ups_;
  std::array<AMPBlockWeights, NUM_UPSAMPLES * NUM_KERNELS> resblocks_;

  Activation1dWeights activation_post_;
  Conv1dWeights conv_post_;
};

} // namespace mdit::models
