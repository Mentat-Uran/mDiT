#pragma once

#include "cuda/dtype_dispatch.hpp"

#include <cuda_runtime.h>

namespace mdit::models::wan21::ops {

// Wan2.1 latent unscale + NCHW FP32 [16, H, W] -> NHWC HalfT [H, W, 16].
template <typename HalfT>
void unscale_nchw_to_nhwc(cudaStream_t stream, const float *latent_nchw,
                              HalfT *out_nhwc, int h, int w);

// Wan2.1 RMS_norm along channel axis C (NHWC) with optional fused SiLU:
//   y[c] = (x[c] / max(||x||_2, 1e-12)) * sqrt(C) * gamma[c]
template <typename HalfT>
void rmsnorm_nhwc(cudaStream_t stream, const HalfT *x, const HalfT *gamma,
                      HalfT *out, int pixels, int channels, bool apply_silu);

// Finalize Wan2.1 accumulated mu [16, lat_h, lat_w] -> normalized latent:
//   out[c, y, x] = (accum[c, y, x] / weight[y, x] - WAN21_MEAN[c]) / WAN21_STD[c]
void finalize_latent(cudaStream_t stream, const float *lat_accum_nchw,
                             const float *weight_accum, float *latent_nchw_out,
                             int lat_h, int lat_w);

} // namespace mdit::models::wan21::ops
