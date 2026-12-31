#include "models/flux2/ops.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstddef>

namespace mdit::models::flux2::ops {

using namespace mdit::gpu;
namespace {

constexpr int THREADS = 256;

// FLUX.2 VAE BatchNorm denorm + 2x2 unpatchify:
//   [128, lat_h, lat_w] FP32 -> [2*lat_h, 2*lat_w, 32] NHWC HalfT
template <typename HalfT>
__global__ void bn_unpatchify_nchw_to_nhwc_kernel(
    const float *__restrict__ latent_nchw, const float *__restrict__ bn_mean,
    const float *__restrict__ bn_var, float bn_eps,
    HalfT *__restrict__ out_nhwc, int lat_h, int lat_w) {
  using HT = HalfTraits<HalfT>;
  const int out_h = lat_h * 2;
  const int out_w = lat_w * 2;
  const int total = out_h * out_w * 32;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c_out = idx & 31;
  const int pix = idx >> 5;
  const int oy = pix / out_w;
  const int ox = pix - oy * out_w;
  const int ly = oy >> 1;
  const int lx = ox >> 1;
  const int ph = oy & 1;
  const int pw = ox & 1;
  // PyTorch: z.reshape(b, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, 32, 2h, 2w)
  const int c_in = (c_out * 2 + ph) * 2 + pw;
  const std::size_t in_off =
      (static_cast<std::size_t>(c_in) * lat_h + ly) * lat_w + lx;
  const float std_v = sqrtf(bn_var[c_in] + bn_eps);
  const float val = latent_nchw[in_off] * std_v + bn_mean[c_in];
  out_nhwc[idx] = HT::from_float(val);
}

__global__ void finalize_latent_f32_kernel(
    const float *__restrict__ unp_accum_nchw,
    const float *__restrict__ weight_accum, const float *__restrict__ bn_mean,
    const float *__restrict__ bn_var, float bn_eps,
    float *__restrict__ latent_nchw_out, int lat_h, int lat_w) {
  const int hw = lat_h * lat_w;
  const int total = hw * 128;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c_out = idx / hw;
  const int lpix = idx - c_out * hw;
  const int ly = lpix / lat_w;
  const int lx = lpix - ly * lat_w;

  // Inverse of unpatchify: c_out = (c_in * 2 + ph) * 2 + pw
  const int pw = c_out & 1;
  const int ph = (c_out >> 1) & 1;
  const int c_in = c_out >> 2;

  const int unp_h = lat_h * 2;
  const int unp_w = lat_w * 2;
  const int uy = (ly << 1) + ph;
  const int ux = (lx << 1) + pw;
  const std::size_t unp_hw = static_cast<std::size_t>(unp_h) * unp_w;
  const std::size_t upix = static_cast<std::size_t>(uy) * unp_w + ux;
  const float inv_w = 1.0F / fmaxf(weight_accum[upix], 1.0e-6F);
  const float mu =
      unp_accum_nchw[static_cast<std::size_t>(c_in) * unp_hw + upix] * inv_w;
  const float inv_std = rsqrtf(bn_var[c_out] + bn_eps);
  latent_nchw_out[idx] = (mu - bn_mean[c_out]) * inv_std;
}

} // namespace

template <typename HalfT>
void bn_unpatchify_nchw_to_nhwc(cudaStream_t stream,
                                      const float *latent_nchw,
                                      const float *bn_mean, const float *bn_var,
                                      float bn_eps, HalfT *out_nhwc, int lat_h,
                                      int lat_w) {
  const int total = (lat_h * 2) * (lat_w * 2) * 32;
  const int grid = (total + THREADS - 1) / THREADS;
  bn_unpatchify_nchw_to_nhwc_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      latent_nchw, bn_mean, bn_var, bn_eps, out_nhwc, lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(),
             "Launch bn_unpatchify_nchw_to_nhwc_kernel");
}

void finalize_latent(cudaStream_t stream, const float *unp_accum_nchw,
                               const float *weight_accum, const float *bn_mean,
                               const float *bn_var, float bn_eps,
                               float *latent_nchw_out, int lat_h, int lat_w) {
  const int total = lat_h * lat_w * 128;
  const int grid = (total + THREADS - 1) / THREADS;
  finalize_latent_f32_kernel<<<grid, THREADS, 0, stream>>>(
      unp_accum_nchw, weight_accum, bn_mean, bn_var, bn_eps, latent_nchw_out,
      lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(), "Launch finalize_latent_f32_kernel");
}

#define MDIT_INSTANTIATE_FLUX2_VAE_OPS(T)                                      \
  template void bn_unpatchify_nchw_to_nhwc<T>(                           \
      cudaStream_t, const float *, const float *, const float *, float, T *,   \
      int, int);

MDIT_INSTANTIATE_FLUX2_VAE_OPS(__nv_bfloat16)
MDIT_INSTANTIATE_FLUX2_VAE_OPS(__half)
#undef MDIT_INSTANTIATE_FLUX2_VAE_OPS

} // namespace mdit::models::flux2::ops
