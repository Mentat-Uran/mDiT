#include "models/wan21/ops.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstddef>

namespace mdit::models::wan21::ops {

using namespace mdit::gpu;
namespace {

constexpr int THREADS = 256;

__constant__ float WAN21_MEAN[16] = {
    -0.7571F, -0.7089F, -0.9113F, 0.1075F,  -0.1745F, 0.9653F,
    -0.1517F, 1.5508F,  0.4134F,  -0.0715F, 0.5517F,  -0.3632F,
    -0.1922F, -0.9497F, 0.2503F,  -0.2921F};

__constant__ float WAN21_STD[16] = {
    2.8184F, 1.4541F, 2.3275F, 2.6558F, 1.2196F, 1.7708F, 2.6052F, 2.0743F,
    3.2687F, 2.1526F, 2.8652F, 1.5579F, 1.6382F, 1.1253F, 2.8251F, 1.9160F};

template <typename HalfT>
__global__ void unscale_nchw_to_nhwc_kernel(
    const float *__restrict__ latent_nchw, HalfT *__restrict__ out_nhwc, int h,
    int w) {
  using HT = HalfTraits<HalfT>;
  const int hw = h * w;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= hw * 16) {
    return;
  }
  const int pix = idx >> 4;
  const int c = idx & 15;
  const float val = latent_nchw[static_cast<std::size_t>(c) * hw + pix] *
                        WAN21_STD[c] +
                    WAN21_MEAN[c];
  out_nhwc[idx] = HT::from_float(val);
}

// 1 warp (32 threads) per pixel for Wan2.1 C in {96, 192, 384}.
// Single-read register-cached Vec2 path with shared-memory gamma.
template <typename HalfT, bool APPLY_SILU>
__global__ void rmsnorm_nhwc_kernel(const HalfT *__restrict__ x,
                                        const HalfT *__restrict__ gamma,
                                        HalfT *__restrict__ out, int pixels,
                                        int channels) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;
  __shared__ float s_gamma[512];
  for (int c = static_cast<int>(threadIdx.x); c < channels; c += THREADS) {
    s_gamma[c] = HT::to_float(gamma[c]);
  }
  __syncthreads();

  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int pix =
      static_cast<int>(blockIdx.x) * WARPS_PER_CTA + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pix >= pixels) {
    return;
  }
  const HalfT *x_row = x + static_cast<std::size_t>(pix) * channels;
  HalfT *o_row = out + static_cast<std::size_t>(pix) * channels;

  if ((channels & 1) == 0 && channels <= 384) {
    const int c_pairs = channels >> 1;
    const auto *x2 = reinterpret_cast<const Vec2 *>(x_row);
    auto *o2 = reinterpret_cast<Vec2 *>(o_row);
    float2 vals[6];
    float sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const int p = lane + i * 32;
      if (p < c_pairs) {
        const float2 f = HT::to_float2(x2[p]);
        vals[i] = f;
        sq = __fmaf_rn(f.x, f.x, __fmaf_rn(f.y, f.y, sq));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    const float norm = fmaxf(sqrtf(sq), 1.0e-12F);
    const float scale = sqrtf(static_cast<float>(channels)) / norm;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const int p = lane + i * 32;
      if (p < c_pairs) {
        const int c0 = p << 1;
        float v0 = vals[i].x * scale * s_gamma[c0];
        float v1 = vals[i].y * scale * s_gamma[c0 + 1];
        if constexpr (APPLY_SILU) {
          v0 = v0 * __frcp_rn(1.0F + __expf(-v0));
          v1 = v1 * __frcp_rn(1.0F + __expf(-v1));
        }
        o2[p] = HT::from_float2(v0, v1);
      }
    }
    return;
  }

  float sq = 0.0F;
  for (int c = lane; c < channels; c += 32) {
    const float v = HT::to_float(x_row[c]);
    sq = __fmaf_rn(v, v, sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  const float norm = fmaxf(sqrtf(sq), 1.0e-12F);
  const float scale = sqrtf(static_cast<float>(channels)) / norm;

  for (int c = lane; c < channels; c += 32) {
    float v = HT::to_float(x_row[c]) * scale * s_gamma[c];
    if constexpr (APPLY_SILU) {
      v = v * __frcp_rn(1.0F + __expf(-v));
    }
    o_row[c] = HT::from_float(v);
  }
}

__global__ void finalize_latent_f32_kernel(
    const float *__restrict__ lat_accum_nchw,
    const float *__restrict__ weight_accum, float *__restrict__ latent_nchw_out,
    int lat_h, int lat_w) {
  const int hw = lat_h * lat_w;
  const int total = hw * 16;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c = idx / hw;
  const int pix = idx - c * hw;
  const float inv_w = 1.0F / fmaxf(weight_accum[pix], 1.0e-6F);
  const float mu = lat_accum_nchw[idx] * inv_w;
  latent_nchw_out[idx] = (mu - WAN21_MEAN[c]) / WAN21_STD[c];
}

} // namespace

template <typename HalfT>
void unscale_nchw_to_nhwc(cudaStream_t stream, const float *latent_nchw,
                              HalfT *out_nhwc, int h, int w) {
  const int total = h * w * 16;
  const int grid = (total + THREADS - 1) / THREADS;
  unscale_nchw_to_nhwc_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      latent_nchw, out_nhwc, h, w);
  check_cuda(cudaPeekAtLastError(), "Launch unscale_nchw_to_nhwc_kernel");
}

template <typename HalfT>
void rmsnorm_nhwc(cudaStream_t stream, const HalfT *x, const HalfT *gamma,
                      HalfT *out, int pixels, int channels, bool apply_silu) {
  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int grid = (pixels + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  if (apply_silu) {
    rmsnorm_nhwc_kernel<HalfT, true><<<grid, THREADS, 0, stream>>>(
        x, gamma, out, pixels, channels);
  } else {
    rmsnorm_nhwc_kernel<HalfT, false><<<grid, THREADS, 0, stream>>>(
        x, gamma, out, pixels, channels);
  }
  check_cuda(cudaPeekAtLastError(), "Launch rmsnorm_nhwc_kernel");
}

void finalize_latent(cudaStream_t stream, const float *lat_accum_nchw,
                             const float *weight_accum, float *latent_nchw_out,
                             int lat_h, int lat_w) {
  const int total = lat_h * lat_w * 16;
  const int grid = (total + THREADS - 1) / THREADS;
  finalize_latent_f32_kernel<<<grid, THREADS, 0, stream>>>(
      lat_accum_nchw, weight_accum, latent_nchw_out, lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(), "Launch finalize_latent_f32_kernel");
}

#define MDIT_INSTANTIATE_WAN_VAE_OPS(T)                                        \
  template void unscale_nchw_to_nhwc<T>(cudaStream_t, const float *, T *,  \
                                            int, int);                         \
  template void rmsnorm_nhwc<T>(cudaStream_t, const T *, const T *, T *,   \
                                    int, int, bool);

MDIT_INSTANTIATE_WAN_VAE_OPS(__nv_bfloat16)
MDIT_INSTANTIATE_WAN_VAE_OPS(__half)
#undef MDIT_INSTANTIATE_WAN_VAE_OPS

} // namespace mdit::models::wan21::ops
