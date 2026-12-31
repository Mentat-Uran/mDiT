#include "models/minimax_h3/ops/upscaler.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstdint>

namespace mdit::models::minimax_h3::ops {

using namespace mdit::gpu;
namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float2 bf16x2_to_f2(std::uint32_t u) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u));
}

__device__ __forceinline__ std::uint32_t f2_to_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const std::uint32_t *>(&v);
}

__global__ void upscaler_in_norm_kernel(const float *__restrict__ z_cthw,
                                        const float *__restrict__ mean_c,
                                        const float *__restrict__ std_c,
                                        __nv_bfloat16 *__restrict__ out_thwc,
                                        int c, std::size_t voxels) {
  const std::size_t total = static_cast<std::size_t>(c) * voxels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int ch = static_cast<int>(idx % c);
  const std::size_t v = idx / c;
  const float val =
      (z_cthw[static_cast<std::size_t>(ch) * voxels + v] - mean_c[ch]) /
      std_c[ch];
  out_thwc[idx] = __float2bfloat16(val);
}

__global__ void upscaler_out_denorm_kernel(
    const __nv_bfloat16 *__restrict__ in_thwc, const float *__restrict__ mean_c,
    const float *__restrict__ std_c, float *__restrict__ out_cthw, int c,
    std::size_t voxels) {
  const std::size_t total = static_cast<std::size_t>(c) * voxels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int ch = static_cast<int>(idx % c);
  const std::size_t v = idx / c;
  const float val = __bfloat162float(in_thwc[idx]) * std_c[ch] + mean_c[ch];
  out_cthw[static_cast<std::size_t>(ch) * voxels + v] = val;
}

// Vectorized 128-bit (uint4 = 8 BF16) clip-wide GroupNorm32 stats accumulation.
// Requires (channels / 32) % 8 == 0 (e.g. channels == 512 -> g_v8 == 2).
__global__ void gn32_accum_stats_v8_kernel(const __nv_bfloat16 *__restrict__ x,
                                           float *__restrict__ stats,
                                           int voxels, int c_v8, int g_v8) {
  const int g = static_cast<int>(blockIdx.y); // 0..31
  const int ch_v8_base = g * g_v8;
  const auto *x_v8 = reinterpret_cast<const uint4 *>(x);

  const std::size_t n_group_v8 = static_cast<std::size_t>(voxels) * g_v8;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * THREADS;
  std::size_t pos =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;

  float s1 = 0.0F;
  float s2 = 0.0F;
  for (; pos < n_group_v8; pos += stride) {
    const std::size_t v = pos / g_v8;
    const int lc = static_cast<int>(pos - v * g_v8);
    const uint4 raw =
        x_v8[v * static_cast<std::size_t>(c_v8) + (ch_v8_base + lc)];
    const float2 f0 = bf16x2_to_f2(raw.x);
    const float2 f1 = bf16x2_to_f2(raw.y);
    const float2 f2 = bf16x2_to_f2(raw.z);
    const float2 f3 = bf16x2_to_f2(raw.w);
    s1 += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
    s2 = __fmaf_rn(f0.x, f0.x,
                   __fmaf_rn(f0.y, f0.y,
                             __fmaf_rn(f1.x, f1.x,
                                       __fmaf_rn(f1.y, f1.y, s2))));
    s2 = __fmaf_rn(f2.x, f2.x,
                   __fmaf_rn(f2.y, f2.y,
                             __fmaf_rn(f3.x, f3.x,
                                       __fmaf_rn(f3.y, f3.y, s2))));
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_down_sync(0xFFFFFFFFU, s1, off);
    s2 += __shfl_down_sync(0xFFFFFFFFU, s2, off);
  }
  __shared__ float smem1[THREADS / 32];
  __shared__ float smem2[THREADS / 32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem1[wid] = s1;
    smem2[wid] = s2;
  }
  __syncthreads();
  if (wid == 0) {
    s1 = (lane < (THREADS / 32)) ? smem1[lane] : 0.0F;
    s2 = (lane < (THREADS / 32)) ? smem2[lane] : 0.0F;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s1 += __shfl_down_sync(0xFFFFFFFFU, s1, off);
      s2 += __shfl_down_sync(0xFFFFFFFFU, s2, off);
    }
    if (lane == 0) {
      atomicAdd(&stats[g], s1);
      atomicAdd(&stats[32 + g], s2);
    }
  }
}

__global__ void gn32_accum_stats_kernel(const __nv_bfloat16 *__restrict__ x,
                                        float *__restrict__ stats, int voxels,
                                        int channels) {
  const int g = static_cast<int>(blockIdx.y); // 0..31
  const int g_ch = channels >> 5;
  const int ch_base = g * g_ch;

  const std::size_t n_group = static_cast<std::size_t>(voxels) * g_ch;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * THREADS;
  std::size_t pos =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;

  float s1 = 0.0F;
  float s2 = 0.0F;
  for (; pos < n_group; pos += stride) {
    const std::size_t v = pos / g_ch;
    const int lc = static_cast<int>(pos - v * g_ch);
    const float val = __bfloat162float(
        x[v * static_cast<std::size_t>(channels) + (ch_base + lc)]);
    s1 += val;
    s2 = __fmaf_rn(val, val, s2);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_down_sync(0xFFFFFFFFU, s1, off);
    s2 += __shfl_down_sync(0xFFFFFFFFU, s2, off);
  }
  __shared__ float smem1[THREADS / 32];
  __shared__ float smem2[THREADS / 32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem1[wid] = s1;
    smem2[wid] = s2;
  }
  __syncthreads();
  if (wid == 0) {
    s1 = (lane < (THREADS / 32)) ? smem1[lane] : 0.0F;
    s2 = (lane < (THREADS / 32)) ? smem2[lane] : 0.0F;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s1 += __shfl_down_sync(0xFFFFFFFFU, s1, off);
      s2 += __shfl_down_sync(0xFFFFFFFFU, s2, off);
    }
    if (lane == 0) {
      atomicAdd(&stats[g], s1);
      atomicAdd(&stats[32 + g], s2);
    }
  }
}

// Vectorized 128-bit (uint4 = 8 BF16) GroupNorm32 + optional FiLM + SiLU.
template <bool HAS_FILM>
__global__ void gn32_apply_silu_v8_kernel(
    const __nv_bfloat16 *__restrict__ x, const float *__restrict__ stats,
    const __nv_bfloat16 *__restrict__ weight,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, __nv_bfloat16 *__restrict__ out,
    int voxels, int c_v8, int g_v8, float eps) {
  const std::size_t total_v8 =
      static_cast<std::size_t>(voxels) * static_cast<std::size_t>(c_v8);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_v8) {
    return;
  }
  const int cv = static_cast<int>(idx % c_v8);
  const int g = cv / g_v8;
  const float inv_n =
      1.0F / (static_cast<float>(voxels) * static_cast<float>(g_v8 << 3));
  const float mean = __ldg(stats + g) * inv_n;
  const float var = fmaxf(0.0F, __ldg(stats + 32 + g) * inv_n - mean * mean);
  const float inv_std = rsqrtf(var + eps);

  const uint4 rx = reinterpret_cast<const uint4 *>(x)[idx];
  const uint4 rw = __ldg(reinterpret_cast<const uint4 *>(weight) + cv);
  const uint4 rb = __ldg(reinterpret_cast<const uint4 *>(bias) + cv);
  uint4 rsc = make_uint4(0U, 0U, 0U, 0U);
  uint4 rsh = make_uint4(0U, 0U, 0U, 0U);
  if constexpr (HAS_FILM) {
    rsc = __ldg(reinterpret_cast<const uint4 *>(mod_scale) + cv);
    rsh = __ldg(reinterpret_cast<const uint4 *>(mod_shift) + cv);
  }

  auto eval2 = [&](std::uint32_t ux, std::uint32_t uw, std::uint32_t ub,
                   std::uint32_t usc, std::uint32_t ush) -> std::uint32_t {
    const float2 fx = bf16x2_to_f2(ux);
    const float2 fw = bf16x2_to_f2(uw);
    const float2 fb = bf16x2_to_f2(ub);
    float a = __fmaf_rn((fx.x - mean) * inv_std, fw.x, fb.x);
    float b = __fmaf_rn((fx.y - mean) * inv_std, fw.y, fb.y);
    if constexpr (HAS_FILM) {
      const float2 fsc = bf16x2_to_f2(usc);
      const float2 fsh = bf16x2_to_f2(ush);
      a = __fmaf_rn(a, 1.0F + fsc.x, fsh.x);
      b = __fmaf_rn(b, 1.0F + fsc.y, fsh.y);
    }
    a = a / (1.0F + __expf(-a));
    b = b / (1.0F + __expf(-b));
    return f2_to_bf16x2(a, b);
  };

  uint4 ro;
  ro.x = eval2(rx.x, rw.x, rb.x, rsc.x, rsh.x);
  ro.y = eval2(rx.y, rw.y, rb.y, rsc.y, rsh.y);
  ro.z = eval2(rx.z, rw.z, rb.z, rsc.z, rsh.z);
  ro.w = eval2(rx.w, rw.w, rb.w, rsc.w, rsh.w);
  reinterpret_cast<uint4 *>(out)[idx] = ro;
}

__global__ void gn32_apply_silu_kernel(
    const __nv_bfloat16 *__restrict__ x, const float *__restrict__ stats,
    const __nv_bfloat16 *__restrict__ weight,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, __nv_bfloat16 *__restrict__ out,
    int voxels, int channels, float eps) {
  const std::size_t total =
      static_cast<std::size_t>(voxels) * static_cast<std::size_t>(channels);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  const int g_ch = channels >> 5;
  const int g = c / g_ch;
  const float inv_n =
      1.0F / (static_cast<float>(voxels) * static_cast<float>(g_ch));
  const float mean = stats[g] * inv_n;
  const float var = fmaxf(0.0F, stats[32 + g] * inv_n - mean * mean);
  const float inv_std = rsqrtf(var + eps);

  float v = (__bfloat162float(x[idx]) - mean) * inv_std;
  v = v * __bfloat162float(weight[c]) + __bfloat162float(bias[c]);
  if (mod_scale != nullptr && mod_shift != nullptr) {
    v = v * (1.0F + __bfloat162float(mod_scale[c])) +
        __bfloat162float(mod_shift[c]);
  }
  v = v / (1.0F + __expf(-v));
  out[idx] = __float2bfloat16(v);
}

// Vectorized 128-bit (uint4 = 8 BF16) per-frame 2D 3x3 spatial im2col.
// Requires c_in % 8 == 0 (holds for both c_in = 24 and c_in = 512!).
// Produces [h * w, 9 * c_in] BF16 (3x smaller than 3D im2col; fits in L2 across
// all 3 temporal GEMMs for dt in {-1, 0, +1}).
__global__ void im2col_2d_frame_v8_kernel(
    const __nv_bfloat16 *__restrict__ in_frame_hwc,
    __nv_bfloat16 *__restrict__ col_out, int h, int w, int c_v8) {
  const int hw = h * w;
  const std::size_t k_v8 = static_cast<std::size_t>(9) * c_v8;
  const std::size_t total = static_cast<std::size_t>(hw) * k_v8;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int cv = static_cast<int>(idx % c_v8);
  const std::size_t rem = idx / c_v8;
  const int tap = static_cast<int>(rem % 9);
  const int pix = static_cast<int>(rem / 9);
  const int y = pix / w;
  const int x = pix - y * w;

  const int sy = y + (tap / 3) - 1;
  const int sx = x + (tap % 3) - 1;

  uint4 val = make_uint4(0U, 0U, 0U, 0U);
  if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
    const std::size_t src_v8 =
        (static_cast<std::size_t>(sy) * w + sx) * c_v8 + cv;
    val = __ldg(reinterpret_cast<const uint4 *>(in_frame_hwc) + src_v8);
  }
  reinterpret_cast<uint4 *>(col_out)[idx] = val;
}

__global__ void im2col_2d_frame_kernel(
    const __nv_bfloat16 *__restrict__ in_frame_hwc,
    __nv_bfloat16 *__restrict__ col_out, int h, int w, int c_in) {
  const int hw = h * w;
  const std::size_t k_dim = static_cast<std::size_t>(9) * c_in;
  const std::size_t total = static_cast<std::size_t>(hw) * k_dim;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % c_in);
  const std::size_t rem = idx / c_in;
  const int tap = static_cast<int>(rem % 9);
  const int pix = static_cast<int>(rem / 9);
  const int y = pix / w;
  const int x = pix - y * w;

  const int sy = y + (tap / 3) - 1;
  const int sx = x + (tap % 3) - 1;

  __nv_bfloat16 val = __float2bfloat16(0.0F);
  if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
    const std::size_t src_off =
        (static_cast<std::size_t>(sy) * w + sx) * c_in + c;
    val = in_frame_hwc[src_off];
  }
  col_out[idx] = val;
}

template <bool HAS_BIAS, bool HAS_RES>
__global__ void add_bias_and_residual_bf16_v8_kernel(
    __nv_bfloat16 *__restrict__ out, const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual, std::size_t rows, int c_v8) {
  const std::size_t total_v8 = rows * static_cast<std::size_t>(c_v8);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_v8) {
    return;
  }
  const int cv = static_cast<int>(idx % c_v8);
  uint4 ro = reinterpret_cast<const uint4 *>(out)[idx];
  uint4 rb = make_uint4(0U, 0U, 0U, 0U);
  uint4 rr = make_uint4(0U, 0U, 0U, 0U);
  if constexpr (HAS_BIAS) {
    rb = __ldg(reinterpret_cast<const uint4 *>(bias) + cv);
  }
  if constexpr (HAS_RES) {
    rr = reinterpret_cast<const uint4 *>(residual)[idx];
  }
  auto add2 = [](std::uint32_t uo, std::uint32_t ub,
                 std::uint32_t ur) -> std::uint32_t {
    float2 fo = bf16x2_to_f2(uo);
    if constexpr (HAS_BIAS) {
      const float2 fb = bf16x2_to_f2(ub);
      fo.x += fb.x;
      fo.y += fb.y;
    }
    if constexpr (HAS_RES) {
      const float2 fr = bf16x2_to_f2(ur);
      fo.x += fr.x;
      fo.y += fr.y;
    }
    return f2_to_bf16x2(fo.x, fo.y);
  };
  ro.x = add2(ro.x, rb.x, rr.x);
  ro.y = add2(ro.y, rb.y, rr.y);
  ro.z = add2(ro.z, rb.z, rr.z);
  ro.w = add2(ro.w, rb.w, rr.w);
  reinterpret_cast<uint4 *>(out)[idx] = ro;
}

__global__ void add_bias_and_residual_bf16_kernel(
    __nv_bfloat16 *__restrict__ out, const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual, std::size_t rows, int cols) {
  const std::size_t total = rows * static_cast<std::size_t>(cols);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % cols);
  float v = __bfloat162float(out[idx]);
  if (bias != nullptr) {
    v += __bfloat162float(bias[c]);
  }
  if (residual != nullptr) {
    v += __bfloat162float(residual[idx]);
  }
  out[idx] = __float2bfloat16(v);
}

// Temporal-sweep vectorized 128-bit (uint4 = 8 BF16) depthwise temporal conv (k=5).
// Each thread owns one (pix, cv) across ALL frames t=0..t_total-1 using a 5-frame
// sliding register window -> reads every input voxel from DRAM EXACTLY ONCE (5x less reads!).
__global__ void temporal_dwconv5_v8_kernel(
    const __nv_bfloat16 *__restrict__ in_thwc,
    const __nv_bfloat16 *__restrict__ dw_w,
    const __nv_bfloat16 *__restrict__ dw_b, __nv_bfloat16 *__restrict__ out_thwc,
    int t_total, int hw, int c_v8) {
  const std::size_t total_spatial =
      static_cast<std::size_t>(hw) * static_cast<std::size_t>(c_v8);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_spatial) {
    return;
  }
  const int cv = static_cast<int>(idx % c_v8);
  const int c0 = cv << 3;

  const uint4 rb = __ldg(reinterpret_cast<const uint4 *>(dw_b) + cv);
  const float2 b0 = bf16x2_to_f2(rb.x);
  const float2 b1 = bf16x2_to_f2(rb.y);
  const float2 b2 = bf16x2_to_f2(rb.z);
  const float2 b3 = bf16x2_to_f2(rb.w);

  const auto *in_v8 = reinterpret_cast<const uint4 *>(in_thwc);
  auto *out_v8 = reinterpret_cast<uint4 *>(out_thwc);
  const std::size_t frame_stride_v8 = total_spatial;

  const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
  uint4 w0 = z4;
  uint4 w1 = z4;
  uint4 w2 = (t_total > 0) ? __ldg(in_v8 + idx) : z4;
  uint4 w3 = (t_total > 1) ? __ldg(in_v8 + frame_stride_v8 + idx) : z4;

  auto accum_tap = [&](float acc[8], uint4 rx, int k) {
    const float2 x0 = bf16x2_to_f2(rx.x);
    const float2 x1 = bf16x2_to_f2(rx.y);
    const float2 x2 = bf16x2_to_f2(rx.z);
    const float2 x3 = bf16x2_to_f2(rx.w);
    acc[0] = __fmaf_rn(x0.x, __bfloat162float(__ldg(dw_w + (c0 + 0) * 5 + k)), acc[0]);
    acc[1] = __fmaf_rn(x0.y, __bfloat162float(__ldg(dw_w + (c0 + 1) * 5 + k)), acc[1]);
    acc[2] = __fmaf_rn(x1.x, __bfloat162float(__ldg(dw_w + (c0 + 2) * 5 + k)), acc[2]);
    acc[3] = __fmaf_rn(x1.y, __bfloat162float(__ldg(dw_w + (c0 + 3) * 5 + k)), acc[3]);
    acc[4] = __fmaf_rn(x2.x, __bfloat162float(__ldg(dw_w + (c0 + 4) * 5 + k)), acc[4]);
    acc[5] = __fmaf_rn(x2.y, __bfloat162float(__ldg(dw_w + (c0 + 5) * 5 + k)), acc[5]);
    acc[6] = __fmaf_rn(x3.x, __bfloat162float(__ldg(dw_w + (c0 + 6) * 5 + k)), acc[6]);
    acc[7] = __fmaf_rn(x3.y, __bfloat162float(__ldg(dw_w + (c0 + 7) * 5 + k)), acc[7]);
  };

  for (int t = 0; t < t_total; ++t) {
    const uint4 w4 =
        (t + 2 < t_total)
            ? __ldg(in_v8 + static_cast<std::size_t>(t + 2) * frame_stride_v8 + idx)
            : z4;
    float acc[8] = {b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y};
    if (t >= 2) accum_tap(acc, w0, 0);
    if (t >= 1) accum_tap(acc, w1, 1);
    accum_tap(acc, w2, 2);
    if (t + 1 < t_total) accum_tap(acc, w3, 3);
    if (t + 2 < t_total) accum_tap(acc, w4, 4);

    uint4 ro;
    ro.x = f2_to_bf16x2(acc[0], acc[1]);
    ro.y = f2_to_bf16x2(acc[2], acc[3]);
    ro.z = f2_to_bf16x2(acc[4], acc[5]);
    ro.w = f2_to_bf16x2(acc[6], acc[7]);
    out_v8[static_cast<std::size_t>(t) * frame_stride_v8 + idx] = ro;

    w0 = w1;
    w1 = w2;
    w2 = w3;
    w3 = w4;
  }
}

__global__ void temporal_dwconv5_kernel(const __nv_bfloat16 *__restrict__ in_thwc,
                                        const __nv_bfloat16 *__restrict__ dw_w,
                                        const __nv_bfloat16 *__restrict__ dw_b,
                                        __nv_bfloat16 *__restrict__ out_thwc,
                                        int t_total, int hw, int channels) {
  const std::size_t total =
      static_cast<std::size_t>(t_total) * hw * static_cast<std::size_t>(channels);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  const std::size_t v = idx / channels;
  const int t = static_cast<int>(v / hw);
  const int pix = static_cast<int>(v - static_cast<std::size_t>(t) * hw);

  float acc = __bfloat162float(dw_b[c]);
  const std::size_t frame_stride = static_cast<std::size_t>(hw) * channels;
  const std::size_t pix_off = static_cast<std::size_t>(pix) * channels + c;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int st = t + k - 2;
    if (st >= 0 && st < t_total) {
      const float x_val = __bfloat162float(
          in_thwc[static_cast<std::size_t>(st) * frame_stride + pix_off]);
      const float w_val = __bfloat162float(dw_w[c * 5 + k]);
      acc = __fmaf_rn(x_val, w_val, acc);
    }
  }
  out_thwc[idx] = __float2bfloat16(acc);
}

// Vectorized 128-bit (uint4 = 8 BF16) spatial bilinear resize (align_corners=False).
__global__ void bilinear_thwc_v8_kernel(
    const __nv_bfloat16 *__restrict__ in_thwc,
    __nv_bfloat16 *__restrict__ out_thwc, int t_total, int in_h, int in_w,
    int out_h, int out_w, int c_v8) {
  const std::size_t total_v8 = static_cast<std::size_t>(t_total) * out_h *
                               out_w * static_cast<std::size_t>(c_v8);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_v8) {
    return;
  }
  const int cv = static_cast<int>(idx % c_v8);
  std::size_t rem = idx / c_v8;
  const int ox = static_cast<int>(rem % out_w);
  rem /= out_w;
  const int oy = static_cast<int>(rem % out_h);
  const int t = static_cast<int>(rem / out_h);

  float fy = (static_cast<float>(oy) + 0.5F) *
                 (static_cast<float>(in_h) / static_cast<float>(out_h)) -
             0.5F;
  float fx = (static_cast<float>(ox) + 0.5F) *
                 (static_cast<float>(in_w) / static_cast<float>(out_w)) -
             0.5F;
  fy = fmaxf(0.0F, fminf(static_cast<float>(in_h - 1), fy));
  fx = fmaxf(0.0F, fminf(static_cast<float>(in_w - 1), fx));

  const int y0 = static_cast<int>(floorf(fy));
  const int x0 = static_cast<int>(floorf(fx));
  const int y1 = min(y0 + 1, in_h - 1);
  const int x1 = min(x0 + 1, in_w - 1);
  const float wy = fy - static_cast<float>(y0);
  const float wx = fx - static_cast<float>(x0);

  const auto *in_v8 = reinterpret_cast<const uint4 *>(in_thwc);
  const std::size_t t_base = static_cast<std::size_t>(t) * in_h * in_w * c_v8;
  const uint4 r00 =
      __ldg(in_v8 + t_base + (static_cast<std::size_t>(y0) * in_w + x0) * c_v8 + cv);
  const uint4 r01 =
      __ldg(in_v8 + t_base + (static_cast<std::size_t>(y0) * in_w + x1) * c_v8 + cv);
  const uint4 r10 =
      __ldg(in_v8 + t_base + (static_cast<std::size_t>(y1) * in_w + x0) * c_v8 + cv);
  const uint4 r11 =
      __ldg(in_v8 + t_base + (static_cast<std::size_t>(y1) * in_w + x1) * c_v8 + cv);

  auto lerp2 = [&](std::uint32_t u00, std::uint32_t u01, std::uint32_t u10,
                   std::uint32_t u11) -> std::uint32_t {
    const float2 f00 = bf16x2_to_f2(u00);
    const float2 f01 = bf16x2_to_f2(u01);
    const float2 f10 = bf16x2_to_f2(u10);
    const float2 f11 = bf16x2_to_f2(u11);
    const float top_x = f00.x + (f01.x - f00.x) * wx;
    const float bot_x = f10.x + (f11.x - f10.x) * wx;
    const float top_y = f00.y + (f01.y - f00.y) * wx;
    const float bot_y = f10.y + (f11.y - f10.y) * wx;
    return f2_to_bf16x2(top_x + (bot_x - top_x) * wy,
                        top_y + (bot_y - top_y) * wy);
  };

  uint4 ro;
  ro.x = lerp2(r00.x, r01.x, r10.x, r11.x);
  ro.y = lerp2(r00.y, r01.y, r10.y, r11.y);
  ro.z = lerp2(r00.z, r01.z, r10.z, r11.z);
  ro.w = lerp2(r00.w, r01.w, r10.w, r11.w);
  reinterpret_cast<uint4 *>(out_thwc)[idx] = ro;
}

__global__ void bilinear_thwc_kernel(const __nv_bfloat16 *__restrict__ in_thwc,
                                     __nv_bfloat16 *__restrict__ out_thwc,
                                     int t_total, int in_h, int in_w, int out_h,
                                     int out_w, int channels) {
  const std::size_t total = static_cast<std::size_t>(t_total) * out_h * out_w *
                            static_cast<std::size_t>(channels);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  std::size_t rem = idx / channels;
  const int ox = static_cast<int>(rem % out_w);
  rem /= out_w;
  const int oy = static_cast<int>(rem % out_h);
  const int t = static_cast<int>(rem / out_h);

  float fy = (static_cast<float>(oy) + 0.5F) *
                 (static_cast<float>(in_h) / static_cast<float>(out_h)) -
             0.5F;
  float fx = (static_cast<float>(ox) + 0.5F) *
                 (static_cast<float>(in_w) / static_cast<float>(out_w)) -
             0.5F;
  fy = fmaxf(0.0F, fminf(static_cast<float>(in_h - 1), fy));
  fx = fmaxf(0.0F, fminf(static_cast<float>(in_w - 1), fx));

  const int y0 = static_cast<int>(floorf(fy));
  const int x0 = static_cast<int>(floorf(fx));
  const int y1 = min(y0 + 1, in_h - 1);
  const int x1 = min(x0 + 1, in_w - 1);
  const float wy = fy - static_cast<float>(y0);
  const float wx = fx - static_cast<float>(x0);

  const std::size_t t_base =
      static_cast<std::size_t>(t) * in_h * in_w * channels;
  const float v00 = __bfloat162float(
      in_thwc[t_base + (static_cast<std::size_t>(y0) * in_w + x0) * channels + c]);
  const float v01 = __bfloat162float(
      in_thwc[t_base + (static_cast<std::size_t>(y0) * in_w + x1) * channels + c]);
  const float v10 = __bfloat162float(
      in_thwc[t_base + (static_cast<std::size_t>(y1) * in_w + x0) * channels + c]);
  const float v11 = __bfloat162float(
      in_thwc[t_base + (static_cast<std::size_t>(y1) * in_w + x1) * channels + c]);

  const float top = v00 + (v01 - v00) * wx;
  const float bot = v10 + (v11 - v10) * wx;
  out_thwc[idx] = __float2bfloat16(top + (bot - top) * wy);
}

} // namespace

void upscaler_in_norm(cudaStream_t stream, const float *z_cthw,
                                 const float *mean_c, const float *std_c,
                                 __nv_bfloat16 *out_thwc, int c, int t, int h,
                                 int w) {
  const std::size_t voxels =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * w;
  const std::size_t total = static_cast<std::size_t>(c) * voxels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  upscaler_in_norm_kernel<<<grid, THREADS, 0, stream>>>(z_cthw, mean_c, std_c,
                                                        out_thwc, c, voxels);
  check_cuda(cudaGetLastError(), "Launch upscaler_in_norm_kernel");
}

void upscaler_out_denorm(cudaStream_t stream,
                                    const __nv_bfloat16 *in_thwc,
                                    const float *mean_c, const float *std_c,
                                    float *out_cthw, int c, int t, int h,
                                    int w) {
  const std::size_t voxels =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * w;
  const std::size_t total = static_cast<std::size_t>(c) * voxels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  upscaler_out_denorm_kernel<<<grid, THREADS, 0, stream>>>(
      in_thwc, mean_c, std_c, out_cthw, c, voxels);
  check_cuda(cudaGetLastError(), "Launch upscaler_out_denorm_kernel");
}

void upscaler_gn32_silu(cudaStream_t stream, const __nv_bfloat16 *x,
                                   const __nv_bfloat16 *weight,
                                   const __nv_bfloat16 *bias,
                                   const __nv_bfloat16 *mod_scale,
                                   const __nv_bfloat16 *mod_shift,
                                   __nv_bfloat16 *out, float *stats_buf,
                                   int voxels, int channels, float eps) {
  check_cuda(cudaMemsetAsync(stats_buf, 0, 64U * sizeof(float), stream),
             "Zero H3 upscaler GN32 stats");
  const int blocks_x = 16;
  dim3 grid_stats(blocks_x, 32);
  const int g_ch = channels >> 5;
  if ((g_ch & 7) == 0 && (channels & 255) == 0) {
    const int c_v8 = channels >> 3;
    const int g_v8 = g_ch >> 3;
    gn32_accum_stats_v8_kernel<<<grid_stats, THREADS, 0, stream>>>(
        x, stats_buf, voxels, c_v8, g_v8);
    check_cuda(cudaGetLastError(), "Launch gn32_accum_stats_v8_kernel");

    const std::size_t total_v8 =
        static_cast<std::size_t>(voxels) * static_cast<std::size_t>(c_v8);
    const int grid_apply = static_cast<int>((total_v8 + THREADS - 1) / THREADS);
    if (mod_scale != nullptr && mod_shift != nullptr) {
      gn32_apply_silu_v8_kernel<true><<<grid_apply, THREADS, 0, stream>>>(
          x, stats_buf, weight, bias, mod_scale, mod_shift, out, voxels, c_v8,
          g_v8, eps);
    } else {
      gn32_apply_silu_v8_kernel<false><<<grid_apply, THREADS, 0, stream>>>(
          x, stats_buf, weight, bias, nullptr, nullptr, out, voxels, c_v8, g_v8,
          eps);
    }
    check_cuda(cudaGetLastError(), "Launch gn32_apply_silu_v8_kernel");
  } else {
    gn32_accum_stats_kernel<<<grid_stats, THREADS, 0, stream>>>(x, stats_buf,
                                                                voxels, channels);
    check_cuda(cudaGetLastError(), "Launch gn32_accum_stats_kernel");

    const std::size_t total =
        static_cast<std::size_t>(voxels) * static_cast<std::size_t>(channels);
    const int grid_apply = static_cast<int>((total + THREADS - 1) / THREADS);
    gn32_apply_silu_kernel<<<grid_apply, THREADS, 0, stream>>>(
        x, stats_buf, weight, bias, mod_scale, mod_shift, out, voxels, channels,
        eps);
    check_cuda(cudaGetLastError(), "Launch gn32_apply_silu_kernel");
  }
}

void upscaler_conv3d_3x3x3(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *in_thwc,
    const __nv_bfloat16 *w_3_o_9_i, const __nv_bfloat16 *bias_o,
    const __nv_bfloat16 *residual_thwc, __nv_bfloat16 *out_thwc,
    __nv_bfloat16 *col_scratch, int t, int h, int w, int c_in, int c_out) {
  const int hw = h * w;
  const int k_dim = 9 * c_in;
  const std::size_t w_tap_stride =
      static_cast<std::size_t>(c_out) * static_cast<std::size_t>(k_dim);
  check_cublas(cublasSetStream(blas, stream),
               "Bind cuBLAS stream for H3 upscaler conv3d");
  const bool inplace_res =
      (residual_thwc != nullptr && residual_thwc == out_thwc);
  const float alpha = 1.0F;

  const bool use_v8_col = ((c_in & 7) == 0);
  const int c_in_v8 = c_in >> 3;
  const std::size_t col_items = use_v8_col
                                    ? (static_cast<std::size_t>(hw) * 9U * c_in_v8)
                                    : (static_cast<std::size_t>(hw) * k_dim);
  const int col_grid = static_cast<int>((col_items + THREADS - 1) / THREADS);

  // Build 2D spatial im2col ONCE per input frame `ft` (3x smaller, L2-resident!)
  // and accumulate into out[ft + 1] (dt=-1), out[ft] (dt=0), out[ft - 1] (dt=+1).
  for (int ft = 0; ft < t; ++ft) {
    const __nv_bfloat16 *in_frame =
        in_thwc + static_cast<std::size_t>(ft) * hw * c_in;
    if (use_v8_col) {
      im2col_2d_frame_v8_kernel<<<col_grid, THREADS, 0, stream>>>(
          in_frame, col_scratch, h, w, c_in_v8);
      check_cuda(cudaGetLastError(), "Launch im2col_2d_frame_v8_kernel");
    } else {
      im2col_2d_frame_kernel<<<col_grid, THREADS, 0, stream>>>(
          in_frame, col_scratch, h, w, c_in);
      check_cuda(cudaGetLastError(), "Launch im2col_2d_frame_kernel");
    }

    for (int dt_idx = 0; dt_idx < 3; ++dt_idx) {
      const int dt = dt_idx - 1;
      const int ot = ft - dt;
      if (ot < 0 || ot >= t) {
        continue;
      }
      const bool first_write =
          !inplace_res && ((ot == 0 && dt == 0) || (ot > 0 && dt == -1));
      const float beta = first_write ? 0.0F : 1.0F;
      const __nv_bfloat16 *w_tap = w_3_o_9_i + dt_idx * w_tap_stride;
      __nv_bfloat16 *out_frame =
          out_thwc + static_cast<std::size_t>(ot) * hw * c_out;
      check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, c_out, hw,
                                k_dim, &alpha, w_tap, CUDA_R_16BF, k_dim,
                                col_scratch, CUDA_R_16BF, k_dim, &beta,
                                out_frame, CUDA_R_16BF, c_out,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                   "H3 upscaler conv3d BF16 GEMM");
    }
  }

  const __nv_bfloat16 *epilogue_res = inplace_res ? nullptr : residual_thwc;
  if (bias_o != nullptr || epilogue_res != nullptr) {
    const std::size_t rows = static_cast<std::size_t>(t) * hw;
    if ((c_out & 7) == 0) {
      const int c_out_v8 = c_out >> 3;
      const std::size_t total_v8 = rows * static_cast<std::size_t>(c_out_v8);
      const int grid = static_cast<int>((total_v8 + THREADS - 1) / THREADS);
      const bool hb = (bias_o != nullptr);
      const bool hr = (epilogue_res != nullptr);
      if (hb && hr) {
        add_bias_and_residual_bf16_v8_kernel<true, true>
            <<<grid, THREADS, 0, stream>>>(out_thwc, bias_o, epilogue_res, rows,
                                           c_out_v8);
      } else if (hb) {
        add_bias_and_residual_bf16_v8_kernel<true, false>
            <<<grid, THREADS, 0, stream>>>(out_thwc, bias_o, nullptr, rows,
                                           c_out_v8);
      } else {
        add_bias_and_residual_bf16_v8_kernel<false, true>
            <<<grid, THREADS, 0, stream>>>(out_thwc, nullptr, epilogue_res, rows,
                                           c_out_v8);
      }
      check_cuda(cudaGetLastError(),
                 "Launch add_bias_and_residual_bf16_v8_kernel");
    } else {
      const std::size_t total = rows * static_cast<std::size_t>(c_out);
      const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
      add_bias_and_residual_bf16_kernel<<<grid, THREADS, 0, stream>>>(
          out_thwc, bias_o, epilogue_res, rows, c_out);
      check_cuda(cudaGetLastError(), "Launch add_bias_and_residual_bf16_kernel");
    }
  }
}

void upscaler_temporal_dwconv5(cudaStream_t stream,
                                          const __nv_bfloat16 *in_thwc,
                                          const __nv_bfloat16 *dw_w_ck,
                                          const __nv_bfloat16 *dw_b_c,
                                          __nv_bfloat16 *out_thwc, int t, int h,
                                          int w, int channels) {
  const int hw = h * w;
  if ((channels & 7) == 0) {
    const int c_v8 = channels >> 3;
    const std::size_t total_spatial =
        static_cast<std::size_t>(hw) * static_cast<std::size_t>(c_v8);
    const int grid = static_cast<int>((total_spatial + THREADS - 1) / THREADS);
    temporal_dwconv5_v8_kernel<<<grid, THREADS, 0, stream>>>(
        in_thwc, dw_w_ck, dw_b_c, out_thwc, t, hw, c_v8);
    check_cuda(cudaGetLastError(), "Launch temporal_dwconv5_v8_kernel");
  } else {
    const std::size_t total =
        static_cast<std::size_t>(t) * hw * static_cast<std::size_t>(channels);
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    temporal_dwconv5_kernel<<<grid, THREADS, 0, stream>>>(
        in_thwc, dw_w_ck, dw_b_c, out_thwc, t, hw, channels);
    check_cuda(cudaGetLastError(), "Launch temporal_dwconv5_kernel");
  }
}

void upscaler_bilinear_thwc(cudaStream_t stream,
                                       const __nv_bfloat16 *in_thwc,
                                       __nv_bfloat16 *out_thwc, int t, int in_h,
                                       int in_w, int out_h, int out_w,
                                       int channels) {
  if ((channels & 7) == 0) {
    const int c_v8 = channels >> 3;
    const std::size_t total_v8 = static_cast<std::size_t>(t) * out_h * out_w *
                                 static_cast<std::size_t>(c_v8);
    const int grid = static_cast<int>((total_v8 + THREADS - 1) / THREADS);
    bilinear_thwc_v8_kernel<<<grid, THREADS, 0, stream>>>(
        in_thwc, out_thwc, t, in_h, in_w, out_h, out_w, c_v8);
    check_cuda(cudaGetLastError(), "Launch bilinear_thwc_v8_kernel");
  } else {
    const std::size_t total = static_cast<std::size_t>(t) * out_h * out_w *
                              static_cast<std::size_t>(channels);
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    bilinear_thwc_kernel<<<grid, THREADS, 0, stream>>>(
        in_thwc, out_thwc, t, in_h, in_w, out_h, out_w, channels);
    check_cuda(cudaGetLastError(), "Launch bilinear_thwc_kernel");
  }
}

} // namespace mdit::models::minimax_h3::ops
