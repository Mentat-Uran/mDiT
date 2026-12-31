#pragma once

#include "cuda/dtype_dispatch.hpp"

#include <cuda_runtime.h>

namespace mdit::models::flux2::ops {

// FLUX.2 VAE BatchNorm denormalization + 2x2 unpatchify:
//   [128, H, W] FP32 -> [2H, 2W, 32] NHWC HalfT.
template <typename HalfT>
void bn_unpatchify_nchw_to_nhwc(cudaStream_t stream,
                                      const float *latent_nchw,
                                      const float *bn_mean, const float *bn_var,
                                      float bn_eps, HalfT *out_nhwc, int lat_h,
                                      int lat_w);

// Finalize FLUX.2 accumulated mu [32, 2*lat_h, 2*lat_w] -> 2x2 patchified &
// BatchNorm-normalized latent [128, lat_h, lat_w] FP32.
void finalize_latent(cudaStream_t stream, const float *unp_accum_nchw,
                               const float *weight_accum, const float *bn_mean,
                               const float *bn_var, float bn_eps,
                               float *latent_nchw_out, int lat_h, int lat_w);

} // namespace mdit::models::flux2::ops
