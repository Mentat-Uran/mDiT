#include "cuda/quant/act.hpp"
#include "cuda/quant/device.cuh"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

using namespace detail;

constexpr int THREADS = 256;

__global__ void quantize_rows_i8_vec4(const __nv_bfloat16 *__restrict__ input,
                                      std::int8_t *__restrict__ quantized,
                                      float *__restrict__ scales, int columns) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale;

  const int vec_cols = columns >> 2;
  const std::size_t row_vec_offset =
      static_cast<std::size_t>(blockIdx.x) * vec_cols;
  const auto *in_vec = reinterpret_cast<const uint2 *>(input) + row_vec_offset;
  auto *out_vec = reinterpret_cast<std::uint32_t *>(quantized) + row_vec_offset;

  // Single-pass DRAM read for common DiT hidden widths (<= 8192 -> <= 8 uint2/thread).
  constexpr int MAX_CACHED = 8;
  if (vec_cols <= THREADS * MAX_CACHED) {
    uint2 cached[MAX_CACHED];
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < MAX_CACHED; ++i) {
      const int col4 = static_cast<int>(threadIdx.x) + i * THREADS;
      if (col4 < vec_cols) {
        const uint2 raw = in_vec[col4];
        cached[i] = raw;
        float2 p0, p1;
        load_bf16x4(&raw, p0, p1);
        maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
        maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
      }
    }
    const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
    if (threadIdx.x == 0) {
      row_scale = fmaxf(row_maximum, 1.0e-8F) / 127.0F;
      scales[blockIdx.x] = row_scale;
    }
    __syncthreads();
    const float inv_s = 1.0F / row_scale;
#pragma unroll
    for (int i = 0; i < MAX_CACHED; ++i) {
      const int col4 = static_cast<int>(threadIdx.x) + i * THREADS;
      if (col4 < vec_cols) {
        float2 p0, p1;
        load_bf16x4(&cached[i], p0, p1);
        out_vec[col4] = quantize_i8x4(p0, p1, inv_s);
      }
    }
    return;
  }

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale = fmaxf(row_maximum, 1.0e-8F) / 127.0F;
    scales[blockIdx.x] = row_scale;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    out_vec[col4] = quantize_i8x4(p0, p1, inv_s);
  }
}

// Single-HBM-read row-wise FP8 quantization using uint4 (8 BF16s) + dynamic
// SMEM staging (for cols % 8 == 0 && cols <= 8192 -> 33% less HBM traffic).
__global__ void quantize_rows_fp8_vec8_smem(
    const __nv_bfloat16 *__restrict__ input, std::uint8_t *__restrict__ quantized,
    float *__restrict__ scales, int columns) {
  extern __shared__ uint4 s_row_u4[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale;

  const int vec8_cols = columns >> 3;
  const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * vec8_cols;
  const auto *in_v8 = reinterpret_cast<const uint4 *>(input) + row_off;
  auto *out_v8 = reinterpret_cast<uint2 *>(quantized) + row_off;

  float maximum = 0.0F;
  for (int col8 = threadIdx.x; col8 < vec8_cols; col8 += THREADS) {
    const uint4 raw = in_v8[col8];
    s_row_u4[col8] = raw;
    const float2 p0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 p1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    const float2 p2 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
    const float2 p3 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
    maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                                   fmaxf(fabsf(p1.x), fabsf(p1.y))));
    maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)),
                                   fmaxf(fabsf(p3.x), fabsf(p3.y))));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale = fmaxf(row_maximum, 1.0e-8F) / FP8_ACT_RANGE;
    scales[blockIdx.x] = row_scale;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale;

  for (int col8 = threadIdx.x; col8 < vec8_cols; col8 += THREADS) {
    const uint4 raw = s_row_u4[col8];
    const float2 p0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 p1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    const float2 p2 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
    const float2 p3 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
    out_v8[col8] =
        make_uint2(quantize_fp8x4(p0, p1, inv_s), quantize_fp8x4(p2, p3, inv_s));
  }
}

__global__ void quantize_rows_fp8_vec4(const __nv_bfloat16 *__restrict__ input,
                                       std::uint8_t *__restrict__ quantized,
                                       float *__restrict__ scales,
                                       int columns) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale;

  const int vec_cols = columns >> 2;
  const std::size_t row_vec_offset =
      static_cast<std::size_t>(blockIdx.x) * vec_cols;
  const auto *in_vec = reinterpret_cast<const uint2 *>(input) + row_vec_offset;
  auto *out_vec = reinterpret_cast<std::uint32_t *>(quantized) + row_vec_offset;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale = fmaxf(row_maximum, 1.0e-8F) / FP8_ACT_RANGE;
    scales[blockIdx.x] = row_scale;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    out_vec[col4] = quantize_fp8x4(p0, p1, inv_s);
  }
}

__global__ void quantize_rows_fp8_prescaled_vec8(
    const __nv_bfloat16 *__restrict__ input, std::uint8_t *__restrict__ quantized,
    const float *__restrict__ scales, int rows, int columns) {
  const int vec8_cols = columns >> 3;
  const std::size_t total = static_cast<std::size_t>(rows) * vec8_cols;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int row = static_cast<int>(idx / vec8_cols);
  const float s = fmaxf(scales[row], 1.0e-8F);
  const float inv_s = 1.0F / s;
  const uint4 raw = reinterpret_cast<const uint4 *>(input)[idx];
  const float2 p0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
  const float2 p1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
  const float2 p2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
  const float2 p3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
  const std::uint32_t lo = quantize_fp8x4(p0, p1, inv_s);
  const std::uint32_t hi = quantize_fp8x4(p2, p3, inv_s);
  reinterpret_cast<uint2 *>(quantized)[idx] = make_uint2(lo, hi);
}

__global__ void
quantize_rows_nvfp4_vec4(const __nv_bfloat16 *__restrict__ input,
                         std::uint8_t *__restrict__ quantized,
                         std::uint8_t *__restrict__ block_scales,
                         float *__restrict__ row_scales, int rows,
                         int columns) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_2_shared;

  const int vec_cols = columns >> 2;
  const int k128_groups = (columns + 127) >> 7;
  const std::size_t row = blockIdx.x;
  const auto *in_vec = reinterpret_cast<const uint2 *>(input) + row * vec_cols;
  auto *out_u16 = reinterpret_cast<std::uint16_t *>(quantized) + row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(block_scales);

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale_2_shared = (row_maximum > 0.0F)
                             ? (row_maximum / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    row_scales[row] = row_scale_2_shared;
  }
  __syncthreads();
  const float s2 = row_scale_2_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
  for (int base = 0; base < aligned_vec_cols; base += THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(in_vec + col4, p0, p1);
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

template <ActFormat FORMAT>
__global__ void split_quantize_rows_w4a8_kernel(
    const __nv_bfloat16 *__restrict__ src_bf16,
    std::uint8_t *__restrict__ dst_data_base,
    float *__restrict__ dst_scales_base, int rows, int total_splits,
    int split_begin, int split_cols) {
  constexpr int Q_THREADS = 64;
  using BlockReduce = cub::BlockReduce<float, Q_THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_shared;

  const std::size_t row = blockIdx.x;
  const int s_out = static_cast<int>(blockIdx.y);
  const int s_in = split_begin + s_out;
  const int vec_cols = split_cols >> 2;
  const std::size_t total_vec_cols =
      static_cast<std::size_t>(total_splits) * static_cast<std::size_t>(vec_cols);
  const auto *in_v = reinterpret_cast<const uint2 *>(src_bf16) +
                     row * total_vec_cols +
                     static_cast<std::size_t>(s_in) * vec_cols;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += Q_THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    if constexpr (FORMAT == ActFormat::INT8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / 127.0F;
    } else {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    }
    dst_scales_base[static_cast<std::size_t>(s_out) * rows + row] =
        row_scale_shared;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale_shared;
  auto *out_v = reinterpret_cast<std::uint32_t *>(
                    dst_data_base +
                    static_cast<std::size_t>(s_out) * rows * split_cols) +
                row * vec_cols;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += Q_THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    if constexpr (FORMAT == ActFormat::INT8) {
      out_v[col4] = quantize_i8x4(p0, p1, inv_s);
    } else {
      out_v[col4] = quantize_fp8x4(p0, p1, inv_s);
    }
  }
}

__global__ void split_quantize_rows_nvfp4_kernel(
    const __nv_bfloat16 *__restrict__ src_bf16,
    std::uint8_t *__restrict__ dst_packed_base,
    std::uint8_t *__restrict__ dst_blk_scales_base,
    float *__restrict__ dst_row_scales_base, int rows, int total_splits,
    int split_begin, int split_cols) {
  constexpr int Q_THREADS = 64;
  using BlockReduce = cub::BlockReduce<float, Q_THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_2_shared;

  const std::size_t row = blockIdx.x;
  const int s_out = static_cast<int>(blockIdx.y);
  const int s_in = split_begin + s_out;
  const int vec_cols = split_cols >> 2;
  const int k128_groups = split_cols >> 7;
  const std::size_t rows_even =
      (static_cast<std::size_t>(rows) + 1U) & ~static_cast<std::size_t>(1U);
  const std::size_t total_vec_cols =
      static_cast<std::size_t>(total_splits) * static_cast<std::size_t>(vec_cols);
  const auto *in_v = reinterpret_cast<const uint2 *>(src_bf16) +
                     row * total_vec_cols +
                     static_cast<std::size_t>(s_in) * vec_cols;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += Q_THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale_2_shared = (row_max > 0.0F)
                             ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    dst_row_scales_base[static_cast<std::size_t>(s_out) * rows + row] =
        row_scale_2_shared;
  }
  __syncthreads();
  const float s2 = row_scale_2_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  auto *out_u16 =
      reinterpret_cast<std::uint16_t *>(
          dst_packed_base +
          static_cast<std::size_t>(s_out) * rows * (split_cols >> 1)) +
      row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(
      dst_blk_scales_base + static_cast<std::size_t>(s_out) *
                                static_cast<std::size_t>(k128_groups) *
                                rows_even * 8U);

  const int aligned_vec_cols = ((vec_cols + Q_THREADS - 1) / Q_THREADS) * Q_THREADS;
  for (int base = 0; base < aligned_vec_cols; base += Q_THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(in_v + col4, p0, p1);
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

} // namespace

QuantizedActScratch allocate_act_scratch(DeviceId device, ActFormat format,
                                         int max_rows, int max_cols) {
  QuantizedActScratch scratch;
  const std::size_t elems =
      static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(max_cols);
  switch (format) {
  case ActFormat::INT8: {
    const std::size_t padded_rows =
        (static_cast<std::size_t>(max_rows) + 127U) &
        ~static_cast<std::size_t>(127U);
    scratch.data = DeviceBuffer<std::byte>(
        device, padded_rows * static_cast<std::size_t>(max_cols));
    scratch.row_scales =
        DeviceBuffer<float>(device, static_cast<std::size_t>(max_rows));
    scratch.row_padded_128 = true;
    return scratch;
  }
  case ActFormat::FP8:
    scratch.data = DeviceBuffer<std::byte>(device, elems);
    scratch.row_scales =
        DeviceBuffer<float>(device, static_cast<std::size_t>(max_rows));
    return scratch;
  case ActFormat::NVFP4: {
    if ((max_cols % 16) != 0) {
      throw std::invalid_argument(
          "NVFP4 activation scratch requires max_cols % 16 == 0.");
    }
    const std::size_t rows_even = (static_cast<std::size_t>(max_rows) + 1U) &
                                  ~static_cast<std::size_t>(1U);
    const std::size_t k128_groups =
        static_cast<std::size_t>((max_cols + 127) / 128);
    scratch.data = DeviceBuffer<std::byte>(device, elems / 2);
    scratch.block_scales =
        DeviceBuffer<std::byte>(device, k128_groups * rows_even * 8U);
    scratch.row_scales =
        DeviceBuffer<float>(device, static_cast<std::size_t>(max_rows));
    return scratch;
  }
  }
  throw std::invalid_argument("Unsupported ActFormat.");
}

void quantize_rows(cudaStream_t stream, ActFormat format,
                        const __nv_bfloat16 *input, QuantizedActView out_act,
                        int rows, int cols) {
  if (rows <= 0 || cols <= 0 || (cols % 16) != 0) {
    throw std::invalid_argument("quantize_rows requires cols % 16 == 0.");
  }
  if (format == ActFormat::INT8) {
    quantize_rows_i8_vec4<<<rows, THREADS, 0, stream>>>(
        input, static_cast<std::int8_t *>(out_act.data), out_act.row_scales,
        cols);
  } else if (format == ActFormat::FP8) {
    if ((cols % 8) == 0 && cols <= 8192) {
      const std::size_t smem_bytes =
          static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
      quantize_rows_fp8_vec8_smem<<<rows, THREADS, smem_bytes, stream>>>(
          input, static_cast<std::uint8_t *>(out_act.data), out_act.row_scales,
          cols);
    } else {
      quantize_rows_fp8_vec4<<<rows, THREADS, 0, stream>>>(
          input, static_cast<std::uint8_t *>(out_act.data), out_act.row_scales,
          cols);
    }
  } else if (format == ActFormat::NVFP4) {
    quantize_rows_nvfp4_vec4<<<rows, THREADS, 0, stream>>>(
        input, static_cast<std::uint8_t *>(out_act.data),
        static_cast<std::uint8_t *>(out_act.block_scales), out_act.row_scales,
        rows, cols);
  } else {
    throw std::invalid_argument("Unsupported ActFormat in quantize_rows.");
  }
  check_cuda(cudaPeekAtLastError(), "Launch quantize_rows");
}

void quantize_rows_fp8_prescaled(cudaStream_t stream,
                                 const __nv_bfloat16 *input,
                                 QuantizedActView out_act, int rows, int cols) {
  if (rows <= 0 || cols <= 0 || (cols % 8) != 0) {
    throw std::invalid_argument(
        "quantize_rows_fp8_prescaled requires cols % 8 == 0.");
  }
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 3);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  quantize_rows_fp8_prescaled_vec8<<<grid, THREADS, 0, stream>>>(
      input, static_cast<std::uint8_t *>(out_act.data), out_act.row_scales, rows,
      cols);
  check_cuda(cudaPeekAtLastError(), "Launch quantize_rows_fp8_prescaled");
}

void split_quantize_rows_w4a8(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *src_bf16,
                              void *dst_data_base, float *dst_scales_base,
                              int rows, int total_splits, int split_begin,
                              int split_count, int split_cols) {
  if ((split_cols % 4) != 0) {
    throw std::invalid_argument(
        "split_quantize_rows_w4a8 requires split_cols % 4 == 0.");
  }
  const dim3 grid(static_cast<unsigned int>(rows),
                  static_cast<unsigned int>(split_count));
  auto *dst_u8 = static_cast<std::uint8_t *>(dst_data_base);
  if (format == ActFormat::INT8) {
    split_quantize_rows_w4a8_kernel<ActFormat::INT8><<<grid, 64, 0, stream>>>(
        src_bf16, dst_u8, dst_scales_base, rows, total_splits, split_begin,
        split_cols);
  } else if (format == ActFormat::FP8) {
    split_quantize_rows_w4a8_kernel<ActFormat::FP8><<<grid, 64, 0, stream>>>(
        src_bf16, dst_u8, dst_scales_base, rows, total_splits, split_begin,
        split_cols);
  } else {
    throw std::invalid_argument(
        "split_quantize_rows_w4a8 supports ActFormat::INT8 or ActFormat::FP8.");
  }
  check_cuda(cudaPeekAtLastError(), "Launch split_quantize_rows_w4a8_kernel");
}

void split_quantize_rows_nvfp4(cudaStream_t stream,
                               const __nv_bfloat16 *src_bf16,
                               std::uint8_t *dst_packed_base,
                               std::uint8_t *dst_blk_scales_base,
                               float *dst_row_scales_base, int rows,
                               int total_splits, int split_begin,
                               int split_count, int split_cols) {
  if ((split_cols % 128) != 0) {
    throw std::invalid_argument(
        "split_quantize_rows_nvfp4 requires split_cols % 128 == 0.");
  }
  const dim3 grid(static_cast<unsigned int>(rows),
                  static_cast<unsigned int>(split_count));
  split_quantize_rows_nvfp4_kernel<<<grid, 64, 0, stream>>>(
      src_bf16, dst_packed_base, dst_blk_scales_base, dst_row_scales_base, rows,
      total_splits, split_begin, split_cols);
  check_cuda(cudaPeekAtLastError(), "Launch split_quantize_rows_nvfp4_kernel");
}

} // namespace mdit::gpu
