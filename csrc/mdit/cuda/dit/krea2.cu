#include "cuda/dit/krea2.hpp"
#include "cuda/quant/device.cuh"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <cmath>
#include <cstdint>

namespace mdit::gpu {
namespace {

using namespace detail;

constexpr int THREADS = 256;

template <bool HAS_RESIDUAL>
__global__ void fused_rmsnorm_adaln_quant_dual_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, int split_row,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ mod_scale_b,
    const __nv_bfloat16 *__restrict__ mod_shift_b,
    void *__restrict__ out_nv4_data,
    std::uint8_t *__restrict__ out_nv4_block_scales,
    float *__restrict__ out_nv4_row_scales, void *__restrict__ out_fp8_data,
    float *__restrict__ out_fp8_row_scales, int rows, int hidden_dim,
    float eps, int seq_len, int row_offset) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float inv_rms_shared;
  __shared__ float nv4_scale_shared;
  __shared__ float fp8_scale_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const int eff_row =
      (seq_len > 0) ? ((static_cast<int>(row) + row_offset) % seq_len)
                    : static_cast<int>(row);
  const bool use_b = (split_row >= 0) && (eff_row >= split_row);
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *res_v =
      HAS_RESIDUAL ? (reinterpret_cast<const uint2 *>(residual) + row * vec_cols)
                   : nullptr;
  const auto *pg_v =
      HAS_RESIDUAL
          ? reinterpret_cast<const uint2 *>(
                (use_b && prev_gate_b != nullptr) ? prev_gate_b : prev_gate)
          : nullptr;
  const auto *w_v = reinterpret_cast<const uint2 *>(norm_weight);
  const auto *sc_v = reinterpret_cast<const uint2 *>(
      (use_b && mod_scale_b != nullptr) ? mod_scale_b : mod_scale);
  const auto *sh_v = reinterpret_cast<const uint2 *>(
      (use_b && mod_shift_b != nullptr) ? mod_shift_b : mod_shift);

  float sq_sum = 0.0F;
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
    sq_sum += p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
  }
  const float total_sq = BlockReduce(reduction).Sum(sq_sum);
  if (threadIdx.x == 0) {
    inv_rms_shared = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_rms = inv_rms_shared;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, wp0, wp1, scp0, scp1, shp0, shp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(w_v + col4, wp0, wp1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * (p0.x * inv_rms * wp0.x) + shp0.x;
    p0.y = (1.0F + scp0.y) * (p0.y * inv_rms * wp0.y) + shp0.y;
    p1.x = (1.0F + scp1.x) * (p1.x * inv_rms * wp1.x) + shp1.x;
    p1.y = (1.0F + scp1.y) * (p1.y * inv_rms * wp1.y) + shp1.y;
    s_staged[col4] = pack_bf16x4(p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    nv4_scale_shared = (row_max > 0.0F)
                           ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                           : 1.0F;
    fp8_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    out_nv4_row_scales[row] = nv4_scale_shared;
    out_fp8_row_scales[row] = fp8_scale_shared;
  }
  __syncthreads();

  const float s2 = nv4_scale_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
  const float inv_fp8 = 1.0F / fp8_scale_shared;
  const int k128_groups = (hidden_dim + 127) >> 7;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  auto *out_u16 =
      reinterpret_cast<std::uint16_t *>(out_nv4_data) + row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_nv4_block_scales);
  auto *out_fp8_v =
      reinterpret_cast<std::uint32_t *>(out_fp8_data) + row * vec_cols;

  const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
  for (int base = 0; base < aligned_vec_cols; base += THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(s_staged + col4, p0, p1);
      out_fp8_v[col4] = quantize_fp8x4(p0, p1, inv_fp8);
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

__global__ void weighted_sum_axis1_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ weights, __nv_bfloat16 *__restrict__ out,
    int batch, int n, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  const std::size_t total =
      static_cast<std::size_t>(batch) * static_cast<std::size_t>(dim);
  if (idx >= total) {
    return;
  }
  const int b = static_cast<int>(idx / dim);
  const int d = static_cast<int>(idx % dim);
  float acc = 0.0F;
  const __nv_bfloat16 *base =
      x + static_cast<std::size_t>(b) * static_cast<std::size_t>(n) * dim + d;
  for (int k = 0; k < n; ++k) {
    acc += __bfloat162float(base[static_cast<std::size_t>(k) * dim]) *
           __bfloat162float(weights[k]);
  }
  out[idx] = __float2bfloat16(acc);
}

__global__ void krea2_patchify_kernel(const float *__restrict__ latent_nchw,
                                      __nv_bfloat16 *__restrict__ tokens_bf16,
                                      int h, int w) {
  const int hp = h / 2;
  const int wp = w / 2;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  const int total = hp * wp * 64;
  if (idx >= total) {
    return;
  }
  const int tok = idx / 64;
  const int feat = idx % 64;
  const int py = tok / wp;
  const int px = tok % wp;
  const int c = feat / 4;
  const int ph = (feat % 4) / 2;
  const int pw = feat % 2;
  const int y = py * 2 + ph;
  const int x = px * 2 + pw;
  tokens_bf16[idx] = __float2bfloat16(
      latent_nchw[(static_cast<std::size_t>(c) * h + y) * w + x]);
}

__global__ void krea2_unpatchify_kernel(
    const __nv_bfloat16 *__restrict__ tokens_bf16, float *__restrict__ out_nchw,
    int h, int w) {
  const int hp = h / 2;
  const int wp = w / 2;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  const int total = hp * wp * 64;
  if (idx >= total) {
    return;
  }
  const int tok = idx / 64;
  const int feat = idx % 64;
  const int py = tok / wp;
  const int px = tok % wp;
  const int c = feat / 4;
  const int ph = (feat % 4) / 2;
  const int pw = feat % 2;
  const int y = py * 2 + ph;
  const int x = px * 2 + pw;
  out_nchw[(static_cast<std::size_t>(c) * h + y) * w + x] =
      __bfloat162float(tokens_bf16[idx]);
}

// Krea 2 3-axis RoPE: head_dim=128 -> axes [32, 48, 48] -> pairs [16, 24, 24] = 64.
__global__ void build_krea2_rope_tables_kernel(float *__restrict__ cos_out,
                                               float *__restrict__ sin_out,
                                               int txt_len, int h_patches,
                                               int w_patches, float theta) {
  const int total_tokens = txt_len + h_patches * w_patches;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  float pos0 = 0.0F;
  float pos1 = 0.0F;
  float pos2 = 0.0F;
  if (tok >= txt_len) {
    const int img_i = tok - txt_len;
    pos1 = static_cast<float>(img_i / w_patches);
    pos2 = static_cast<float>(img_i % w_patches);
  }
  double angle = 0.0;
  if (pair < 16) {
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * pair) / 32.0);
    angle = static_cast<double>(pos0) * omega;
  } else if (pair < 40) {
    const int p = pair - 16;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(pos1) * omega;
  } else {
    const int p = pair - 40;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(pos2) * omega;
  }
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_krea2_rope_image_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int h_patches,
    int w_patches, float index, float theta) {
  const int tokens = h_patches * w_patches;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  double angle = 0.0;
  if (pair < 16) {
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * pair) / 32.0);
    angle = static_cast<double>(index) * omega;
  } else if (pair < 40) {
    const int p = pair - 16;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(tok / w_patches) * omega;
  } else {
    const int p = pair - 40;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(tok % w_patches) * omega;
  }
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_krea2_rope_text_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int txt_len) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= txt_len * 64) {
    return;
  }
  cos_out[idx] = 1.0F;
  sin_out[idx] = 0.0F;
}

} // namespace

void fused_residual_rmsnorm_adaln_quant_dual(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *mod_scale, const __nv_bfloat16 *mod_shift,
    QuantizedActView out_nvfp4, QuantizedActView out_fp8, int rows,
    int hidden_dim, float eps, int split_row,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *mod_scale_b,
    const __nv_bfloat16 *mod_shift_b, int seq_len, int row_offset) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  auto *nv4_blk = static_cast<std::uint8_t *>(out_nvfp4.block_scales);
  if (residual != nullptr) {
    fused_rmsnorm_adaln_quant_dual_kernel<true>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, residual, prev_gate, norm_weight, mod_scale, mod_shift,
            split_row, prev_gate_b, mod_scale_b, mod_shift_b, out_nvfp4.data,
            nv4_blk, out_nvfp4.row_scales, out_fp8.data, out_fp8.row_scales,
            rows, hidden_dim, eps, seq_len, row_offset);
  } else {
    fused_rmsnorm_adaln_quant_dual_kernel<false>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, nullptr, nullptr, norm_weight, mod_scale, mod_shift, split_row,
            nullptr, mod_scale_b, mod_shift_b, out_nvfp4.data, nv4_blk,
            out_nvfp4.row_scales, out_fp8.data, out_fp8.row_scales, rows,
            hidden_dim, eps, seq_len, row_offset);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch fused_rmsnorm_adaln_quant_dual_kernel");
}

void weighted_sum_axis1(cudaStream_t stream, const __nv_bfloat16 *x,
                             const __nv_bfloat16 *weights, __nv_bfloat16 *out,
                             int batch, int n, int dim) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * static_cast<std::size_t>(dim);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  weighted_sum_axis1_bf16_kernel<<<grid, THREADS, 0, stream>>>(
      x, weights, out, batch, n, dim);
  check_cuda(cudaPeekAtLastError(), "Launch weighted_sum_axis1_bf16_kernel");
}

void krea2_patchify(cudaStream_t stream, const float *latent_nchw,
                                __nv_bfloat16 *tokens_bf16, int h, int w) {
  const int total = (h / 2) * (w / 2) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  krea2_patchify_kernel<<<grid, THREADS, 0, stream>>>(latent_nchw, tokens_bf16,
                                                      h, w);
  check_cuda(cudaPeekAtLastError(), "Launch krea2_patchify_kernel");
}

void krea2_unpatchify(cudaStream_t stream,
                                  const __nv_bfloat16 *tokens_bf16,
                                  float *out_nchw, int h, int w) {
  const int total = (h / 2) * (w / 2) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  krea2_unpatchify_kernel<<<grid, THREADS, 0, stream>>>(tokens_bf16, out_nchw,
                                                        h, w);
  check_cuda(cudaPeekAtLastError(), "Launch krea2_unpatchify_kernel");
}

void build_krea2_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int txt_len, int h_patches,
                             int w_patches, float theta) {
  const int total = (txt_len + h_patches * w_patches) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_krea2_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, txt_len, h_patches, w_patches, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_krea2_rope_tables_kernel");
}

void build_krea2_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int h_patches,
                                    int w_patches, float index, float theta) {
  const int total = h_patches * w_patches * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_krea2_rope_image_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, h_patches, w_patches, index, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_krea2_rope_image_segment_kernel");
}

void build_krea2_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int txt_len) {
  const int total = txt_len * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_krea2_rope_text_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, txt_len);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_krea2_rope_text_segment_kernel");
}

} // namespace mdit::gpu
