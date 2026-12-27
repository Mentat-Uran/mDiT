#pragma once

#include "cuda/dtype_dispatch.hpp"
#include "cuda/runtime.hpp"
#include "types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

struct QuantizedActView {
  void *data = nullptr;
  void *block_scales = nullptr;
  float *row_scales = nullptr;
  // True when `data` has at least `align_up(rows, 128)` rows allocated,
  // enabling unconditional 128-row-tile cp.async loads on SM86.
  bool row_padded_128 = false;
};

struct QuantizedActScratch {
  DeviceBuffer<std::byte> data;
  DeviceBuffer<std::byte> block_scales;
  DeviceBuffer<float> row_scales;
  bool row_padded_128 = false;

  QuantizedActView view() noexcept {
    return QuantizedActView{
        data.empty() ? nullptr : data.data(),
        block_scales.empty() ? nullptr : block_scales.data(),
        row_scales.empty() ? nullptr : row_scales.data(),
        row_padded_128,
    };
  }

  std::size_t allocated_bytes() const noexcept {
    return data.bytes() + block_scales.bytes() + row_scales.bytes();
  }
};

QuantizedActScratch allocate_act_scratch(DeviceId device, ActFormat format,
                                         int max_rows, int max_cols);

// Dynamic row-wise BF16 activation quantization into `out_act` (`cols % 16 == 0`).
void quantize_rows(cudaStream_t stream, ActFormat format,
                        const __nv_bfloat16 *input, QuantizedActView out_act,
                        int rows, int cols);

// Single-pass row-wise BF16 -> FP8 quantization using precomputed `out_act.row_scales`
// (`cols % 8 == 0`, e.g. emitted by a fused GEMM+SwiGLU epilogue).
void quantize_rows_fp8_prescaled(cudaStream_t stream,
                                 const __nv_bfloat16 *input,
                                 QuantizedActView out_act, int rows, int cols);

// Split-and-quantize a slice [split_begin .. split_begin + split_count) of
// [rows, total_splits * split_cols] BF16 into contiguous W4A8 buffers
// (`ActFormat::FP8` on SM89/SM120, `ActFormat::INT8` on SM86).
void split_quantize_rows_w4a8(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *src_bf16,
                              void *dst_data_base, float *dst_scales_base,
                              int rows, int total_splits, int split_begin,
                              int split_count, int split_cols);

// Split-and-quantize a slice [split_begin .. split_begin + split_count) of
// [rows, total_splits * split_cols] BF16 into contiguous NVFP4 buffers
// (`split_cols % 128 == 0`, k128-major block scales for SM120 W4A4).
void split_quantize_rows_nvfp4(cudaStream_t stream,
                               const __nv_bfloat16 *src_bf16,
                               std::uint8_t *dst_packed_base,
                               std::uint8_t *dst_blk_scales_base,
                               float *dst_row_scales_base, int rows,
                               int total_splits, int split_begin,
                               int split_count, int split_cols);

} // namespace mdit::gpu
