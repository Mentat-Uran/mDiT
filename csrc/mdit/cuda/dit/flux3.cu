#include "cuda/dit/flux3.hpp"
#include "cuda/quant/device.cuh"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

using namespace detail;

constexpr int THREADS = 256;

template <bool HAS_RESIDUAL>
__global__ void layernorm_adaln_spans_bf16_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate_a,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ scale_a,
    const __nv_bfloat16 *__restrict__ shift_a, int split_row,
    const __nv_bfloat16 *__restrict__ scale_b,
    const __nv_bfloat16 *__restrict__ shift_b, int split_row2,
    const __nv_bfloat16 *__restrict__ prev_gate_c,
    const __nv_bfloat16 *__restrict__ scale_c,
    const __nv_bfloat16 *__restrict__ shift_c,
    __nv_bfloat16 *__restrict__ out_bf16, int hidden_dim, float eps,
    int seq_len) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float mean_shared;
  __shared__ float inv_std_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const int eff_row = (seq_len > 0) ? (static_cast<int>(row) % seq_len)
                                    : static_cast<int>(row);
  const bool use_c =
      (scale_c != nullptr) && (split_row2 >= 0) && (eff_row >= split_row2);
  const bool use_b = !use_c && (eff_row >= split_row);
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *res_v =
      HAS_RESIDUAL ? (reinterpret_cast<const uint2 *>(residual) + row * vec_cols)
                   : nullptr;
  const __nv_bfloat16 *pg = nullptr;
  if constexpr (HAS_RESIDUAL) {
    if (use_c && prev_gate_c != nullptr) {
      pg = prev_gate_c;
    } else if (use_b && prev_gate_b != nullptr) {
      pg = prev_gate_b;
    } else {
      pg = prev_gate_a;
    }
  }
  const auto *pg_v = reinterpret_cast<const uint2 *>(pg);
  const auto *sc_v = reinterpret_cast<const uint2 *>(
      use_c ? scale_c : ((scale_b != nullptr && use_b) ? scale_b : scale_a));
  const auto *sh_v = reinterpret_cast<const uint2 *>(
      use_c ? shift_c : ((shift_b != nullptr && use_b) ? shift_b : shift_a));
  auto *out_v = reinterpret_cast<uint2 *>(out_bf16) + row * vec_cols;

  float sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(x_v + col4, p0, p1);
    if constexpr (HAS_RESIDUAL) {
      float2 rp0, rp1;
      load_bf16x4(res_v + col4, rp0, rp1);
      if (pg_v != nullptr) {
        float2 gp0, gp1;
        load_bf16x4(pg_v + col4, gp0, gp1);
        p0.x += rp0.x * gp0.x;
        p0.y += rp0.y * gp0.y;
        p1.x += rp1.x * gp1.x;
        p1.y += rp1.y * gp1.y;
      } else {
        p0.x += rp0.x;
        p0.y += rp0.y;
        p1.x += rp1.x;
        p1.y += rp1.y;
      }
      const uint2 updated = pack_bf16x4(p0, p1);
      x_v[col4] = updated;
      s_staged[col4] = updated;
      load_bf16x4(&updated, p0, p1);
    } else {
      s_staged[col4] = x_v[col4];
    }
    sum += p0.x + p0.y + p1.x + p1.y;
  }
  const float total_sum = BlockReduce(reduction).Sum(sum);
  if (threadIdx.x == 0) {
    mean_shared = total_sum / static_cast<float>(hidden_dim);
  }
  __syncthreads();
  const float mean = mean_shared;

  float var_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(s_staged + col4, p0, p1);
    const float d0 = p0.x - mean;
    const float d1 = p0.y - mean;
    const float d2 = p1.x - mean;
    const float d3 = p1.y - mean;
    var_sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
  const float total_var = BlockReduce(reduction).Sum(var_sum);
  if (threadIdx.x == 0) {
    inv_std_shared = rsqrtf(total_var / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_std = inv_std_shared;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, scp0, scp1, shp0, shp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * ((p0.x - mean) * inv_std) + shp0.x;
    p0.y = (1.0F + scp0.y) * ((p0.y - mean) * inv_std) + shp0.y;
    p1.x = (1.0F + scp1.x) * ((p1.x - mean) * inv_std) + shp1.x;
    p1.y = (1.0F + scp1.y) * ((p1.y - mean) * inv_std) + shp1.y;
    out_v[col4] = pack_bf16x4(p0, p1);
  }
}

template <ActFormat FORMAT, bool HAS_RESIDUAL, bool DUAL_FP8 = false>
__global__ void fused_layernorm_adaln_quant_spans_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate_a,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ scale_a,
    const __nv_bfloat16 *__restrict__ shift_a, int split_row,
    const __nv_bfloat16 *__restrict__ scale_b,
    const __nv_bfloat16 *__restrict__ shift_b, int split_row2,
    const __nv_bfloat16 *__restrict__ prev_gate_c,
    const __nv_bfloat16 *__restrict__ scale_c,
    const __nv_bfloat16 *__restrict__ shift_c, void *__restrict__ out_data,
    std::uint8_t *__restrict__ out_block_scales,
    float *__restrict__ out_row_scales, void *__restrict__ out_fp8_data,
    float *__restrict__ out_fp8_row_scales, int rows, int hidden_dim, float eps,
    int seq_len) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float mean_shared;
  __shared__ float inv_std_shared;
  __shared__ float row_scale_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const int eff_row = (seq_len > 0) ? (static_cast<int>(row) % seq_len)
                                    : static_cast<int>(row);
  const bool use_c =
      (scale_c != nullptr) && (split_row2 >= 0) && (eff_row >= split_row2);
  const bool use_b = !use_c && (eff_row >= split_row);
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *res_v =
      HAS_RESIDUAL ? (reinterpret_cast<const uint2 *>(residual) + row * vec_cols)
                   : nullptr;
  const __nv_bfloat16 *pg = nullptr;
  if constexpr (HAS_RESIDUAL) {
    if (use_c && prev_gate_c != nullptr) {
      pg = prev_gate_c;
    } else if (use_b && prev_gate_b != nullptr) {
      pg = prev_gate_b;
    } else {
      pg = prev_gate_a;
    }
  }
  const auto *pg_v = reinterpret_cast<const uint2 *>(pg);
  const auto *sc_v = reinterpret_cast<const uint2 *>(
      use_c ? scale_c : ((scale_b != nullptr && use_b) ? scale_b : scale_a));
  const auto *sh_v = reinterpret_cast<const uint2 *>(
      use_c ? shift_c : ((shift_b != nullptr && use_b) ? shift_b : shift_a));

  float sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(x_v + col4, p0, p1);
    if constexpr (HAS_RESIDUAL) {
      float2 rp0, rp1;
      load_bf16x4(res_v + col4, rp0, rp1);
      if (pg_v != nullptr) {
        float2 gp0, gp1;
        load_bf16x4(pg_v + col4, gp0, gp1);
        p0.x += rp0.x * gp0.x;
        p0.y += rp0.y * gp0.y;
        p1.x += rp1.x * gp1.x;
        p1.y += rp1.y * gp1.y;
      } else {
        p0.x += rp0.x;
        p0.y += rp0.y;
        p1.x += rp1.x;
        p1.y += rp1.y;
      }
      const uint2 updated = pack_bf16x4(p0, p1);
      x_v[col4] = updated;
      s_staged[col4] = updated;
      load_bf16x4(&updated, p0, p1);
    } else {
      s_staged[col4] = x_v[col4];
    }
    sum += p0.x + p0.y + p1.x + p1.y;
  }
  const float total_sum = BlockReduce(reduction).Sum(sum);
  if (threadIdx.x == 0) {
    mean_shared = total_sum / static_cast<float>(hidden_dim);
  }
  __syncthreads();
  const float mean = mean_shared;

  float var_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(s_staged + col4, p0, p1);
    const float d0 = p0.x - mean;
    const float d1 = p0.y - mean;
    const float d2 = p1.x - mean;
    const float d3 = p1.y - mean;
    var_sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
  const float total_var = BlockReduce(reduction).Sum(var_sum);
  if (threadIdx.x == 0) {
    inv_std_shared = rsqrtf(total_var / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_std = inv_std_shared;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, scp0, scp1, shp0, shp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * ((p0.x - mean) * inv_std) + shp0.x;
    p0.y = (1.0F + scp0.y) * ((p0.y - mean) * inv_std) + shp0.y;
    p1.x = (1.0F + scp1.x) * ((p1.x - mean) * inv_std) + shp1.x;
    p1.y = (1.0F + scp1.y) * ((p1.y - mean) * inv_std) + shp1.y;
    s_staged[col4] = pack_bf16x4(p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if constexpr (DUAL_FP8) {
    quantize_staged_dual_nvfp4_fp8<THREADS>(
        s_staged, row_max, row, rows, hidden_dim, out_data, out_block_scales,
        out_row_scales, out_fp8_data, out_fp8_row_scales);
    return;
  }
  if (threadIdx.x == 0) {
    if constexpr (FORMAT == ActFormat::INT8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / 127.0F;
    } else if constexpr (FORMAT == ActFormat::FP8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    } else {
      row_scale_shared = (row_max > 0.0F)
                             ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    }
    out_row_scales[row] = row_scale_shared;
  }
  __syncthreads();

  if constexpr (FORMAT == ActFormat::INT8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_i8x4(p0, p1, inv_s);
    }
  } else if constexpr (FORMAT == ActFormat::FP8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_fp8x4(p0, p1, inv_s);
    }
  } else {
    const float s2 = row_scale_shared;
    const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
    const int k128_groups = (hidden_dim + 127) >> 7;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    auto *out_u16 =
        reinterpret_cast<std::uint16_t *>(out_data) + row * vec_cols;
    auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_block_scales);
    const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
    for (int base = 0; base < aligned_vec_cols; base += THREADS) {
      const int col4 = base + static_cast<int>(threadIdx.x);
      const bool active = col4 < vec_cols;
      float2 p0 = make_float2(0.0F, 0.0F);
      float2 p1 = make_float2(0.0F, 0.0F);
      if (active) {
        load_bf16x4(s_staged + col4, p0, p1);
      }
      std::uint8_t blk_scale = 0U;
      const std::uint16_t packed4 =
          quantize_nvfp4_group16(p0, p1, s2, inv_6_s2, blk_scale);
      if (active) {
        out_u16[col4] = packed4;
      } else {
        blk_scale = 0U;
      }
      const int k128_idx = (base >> 5) + warp;
      if (k128_idx < k128_groups) {
        store_nvfp4_k128_scales(out_blk_u2, k128_idx, row,
                                static_cast<std::size_t>(rows), blk_scale);
      }
    }
  }
}

// FLUX.3 4D RoPE (t, row, col, l), axes_dim = [32, 32, 32, 32] (16 pairs/axis).
// Image tokens first: (0, row * image_rope_scale, col * image_rope_scale, 0);
// Text tokens second: (0, 0, 0, tok_idx).
__global__ void build_flux3_rope_tables_kernel(float *__restrict__ cos_out,
                                               float *__restrict__ sin_out,
                                               int lat_h, int lat_w,
                                               int text_len, float theta,
                                               float image_rope_scale) {
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + text_len;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair / 16; // 0:t, 1:row, 2:col, 3:l
  const int band = pair % 16;

  double coord = 0.0;
  if (tok < img_tokens) {
    if (axis == 1) {
      coord = static_cast<double>(tok / lat_w) *
              static_cast<double>(image_rope_scale);
    } else if (axis == 2) {
      coord = static_cast<double>(tok % lat_w) *
              static_cast<double>(image_rope_scale);
    }
  } else {
    if (axis == 3) {
      coord = static_cast<double>(tok - img_tokens);
    }
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * band) / 32.0);
  const double angle = coord * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_flux3_rope_image_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int lat_h,
    int lat_w, float l_index, float theta, float image_rope_scale) {
  const int tokens = lat_h * lat_w;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair / 16; // 0:t, 1:row, 2:col, 3:l
  const int band = pair % 16;

  double coord = 0.0;
  if (axis == 1) {
    coord = static_cast<double>(tok / lat_w) *
            static_cast<double>(image_rope_scale);
  } else if (axis == 2) {
    coord = static_cast<double>(tok % lat_w) *
            static_cast<double>(image_rope_scale);
  } else if (axis == 3) {
    coord = static_cast<double>(l_index);
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * band) / 32.0);
  const double angle = coord * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_flux3_rope_text_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int text_len,
    float theta) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= text_len * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair / 16;
  const int band = pair % 16;
  const double coord = (axis == 3) ? static_cast<double>(tok) : 0.0;
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * band) / 32.0);
  const double angle = coord * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

} // namespace

void layernorm_adaln_spans(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    __nv_bfloat16 *out_bf16, int rows, int hidden_dim, float eps,
    int split_row2, const __nv_bfloat16 *prev_gate_c,
    const __nv_bfloat16 *scale_c, const __nv_bfloat16 *shift_c, int seq_len) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  if (residual != nullptr) {
    layernorm_adaln_spans_bf16_kernel<true>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, residual, prev_gate_a, prev_gate_b, scale_a, shift_a, split_row,
            scale_b, shift_b, split_row2, prev_gate_c, scale_c, shift_c,
            out_bf16, hidden_dim, eps, seq_len);
  } else {
    layernorm_adaln_spans_bf16_kernel<false>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, nullptr, nullptr, nullptr, scale_a, shift_a, split_row, scale_b,
            shift_b, split_row2, nullptr, scale_c, shift_c, out_bf16,
            hidden_dim, eps, seq_len);
  }
  check_cuda(cudaPeekAtLastError(), "Launch layernorm_adaln_spans_bf16_kernel");
}

void fused_layernorm_adaln_quant_spans(
    cudaStream_t stream, ActFormat format, __nv_bfloat16 *x,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *prev_gate_a,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *scale_a,
    const __nv_bfloat16 *shift_a, int split_row, const __nv_bfloat16 *scale_b,
    const __nv_bfloat16 *shift_b, QuantizedActView out_act, int rows,
    int hidden_dim, float eps, int split_row2,
    const __nv_bfloat16 *prev_gate_c, const __nv_bfloat16 *scale_c,
    const __nv_bfloat16 *shift_c, int seq_len) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_act.block_scales);
  const bool has_res = residual != nullptr;
  auto launch = [&]<ActFormat F>() {
    if (has_res) {
      fused_layernorm_adaln_quant_spans_kernel<F, true>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, residual, prev_gate_a, prev_gate_b, scale_a, shift_a,
              split_row, scale_b, shift_b, split_row2, prev_gate_c, scale_c,
              shift_c, out_act.data, blk, out_act.row_scales, nullptr, nullptr,
              rows, hidden_dim, eps, seq_len);
    } else {
      fused_layernorm_adaln_quant_spans_kernel<F, false>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, nullptr, nullptr, nullptr, scale_a, shift_a, split_row,
              scale_b, shift_b, split_row2, nullptr, scale_c, shift_c,
              out_act.data, blk, out_act.row_scales, nullptr, nullptr, rows,
              hidden_dim, eps, seq_len);
    }
  };
  dispatch_act_format(format, launch);
  check_cuda(cudaPeekAtLastError(),
             "Launch fused_layernorm_adaln_quant_spans_kernel");
}

void fused_layernorm_adaln_quant_spans_dual(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    QuantizedActView out_nv4, QuantizedActView out_fp8, int rows,
    int hidden_dim, float eps, int split_row2,
    const __nv_bfloat16 *prev_gate_c, const __nv_bfloat16 *scale_c,
    const __nv_bfloat16 *shift_c, int seq_len) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_nv4.block_scales);
  if (residual != nullptr) {
    fused_layernorm_adaln_quant_spans_kernel<ActFormat::NVFP4, true, true>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, residual, prev_gate_a, prev_gate_b, scale_a, shift_a, split_row,
            scale_b, shift_b, split_row2, prev_gate_c, scale_c, shift_c,
            out_nv4.data, blk, out_nv4.row_scales, out_fp8.data,
            out_fp8.row_scales, rows, hidden_dim, eps, seq_len);
  } else {
    fused_layernorm_adaln_quant_spans_kernel<ActFormat::NVFP4, false, true>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, nullptr, nullptr, nullptr, scale_a, shift_a, split_row, scale_b,
            shift_b, split_row2, nullptr, scale_c, shift_c, out_nv4.data, blk,
            out_nv4.row_scales, out_fp8.data, out_fp8.row_scales, rows,
            hidden_dim, eps, seq_len);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch fused_layernorm_adaln_quant_spans_dual_kernel");
}

void build_flux3_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int lat_h, int lat_w, int text_len,
                             float theta, float image_rope_scale) {
  const int total = (lat_h * lat_w + text_len) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_flux3_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, text_len, theta, image_rope_scale);
  check_cuda(cudaPeekAtLastError(), "Launch build_flux3_rope_tables_kernel");
}

void build_flux3_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int lat_h, int lat_w,
                                    float l_index, float theta,
                                    float image_rope_scale) {
  const int total = lat_h * lat_w * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_flux3_rope_image_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, l_index, theta, image_rope_scale);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_flux3_rope_image_segment_kernel");
}

void build_flux3_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int text_len, float theta) {
  const int total = text_len * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_flux3_rope_text_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, text_len, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_flux3_rope_text_segment_kernel");
}

} // namespace mdit::gpu
