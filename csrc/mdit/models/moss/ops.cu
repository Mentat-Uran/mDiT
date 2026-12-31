#include "models/moss/ops.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstddef>

namespace mdit::models::moss::ops {

using namespace mdit::gpu;
namespace {

constexpr int THREADS = 256;

__global__ void build_rope_tables_kernel(float *__restrict__ cos_out,
                                              float *__restrict__ sin_out,
                                              int lat_h, int lat_w,
                                              int text_len, float theta) {
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + text_len;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair >> 4; // 0:r, 1:f, 2:h, 3:w
  const int p = pair & 15;    // 0..15

  double pos = 0.0;
  if (tok < img_tokens) {
    if (axis == 1) {
      pos = static_cast<double>(text_len);
    } else if (axis == 2) {
      const int y = tok / lat_w;
      pos = static_cast<double>(y) - 0.5 * static_cast<double>(lat_h - 1);
    } else if (axis == 3) {
      const int x = tok % lat_w;
      pos = static_cast<double>(x) - 0.5 * static_cast<double>(lat_w - 1);
    }
  } else {
    if (axis == 1) {
      pos = static_cast<double>(tok - img_tokens);
    }
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 32.0);
  const double angle = pos * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_rope_ref_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int rh, int rw,
    int r_index, float theta) {
  const int ref_tokens = rh * rw;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= ref_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair >> 4; // 0:r, 1:f, 2:h, 3:w
  const int p = pair & 15;    // 0..15

  double pos = 0.0;
  if (axis == 0) {
    pos = static_cast<double>(r_index);
  } else if (axis == 2) {
    const int y = tok / rw;
    pos = static_cast<double>(y) - 0.5 * static_cast<double>(rh - 1);
  } else if (axis == 3) {
    const int x = tok % rw;
    pos = static_cast<double>(x) - 0.5 * static_cast<double>(rw - 1);
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 32.0);
  const double angle = pos * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void situ_split_bf16_kernel(const __nv_bfloat16 *__restrict__ hidden,
                                       const __nv_bfloat16 *__restrict__ gate,
                                       __nv_bfloat16 *__restrict__ out,
                                       std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float h = __bfloat162float(hidden[idx]);
  const float g = __bfloat162float(gate[idx]);
  const float sig = 1.0F / (1.0F + __expf(-g));
  const float y = (4.0F * tanhf(g * 0.25F) * sig) * (25.0F * tanhf(h * 0.04F));
  out[idx] = __float2bfloat16(y);
}

__global__ void situ_concat_bf16_kernel(
    const __nv_bfloat16 *__restrict__ up_gate, __nv_bfloat16 *__restrict__ out,
    int rows, int ffn_dim) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(ffn_dim);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int r = static_cast<int>(idx / static_cast<std::size_t>(ffn_dim));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(ffn_dim));
  const __nv_bfloat16 *row_ptr =
      up_gate +
      static_cast<std::size_t>(r) * static_cast<std::size_t>(2 * ffn_dim);
  const float h = __bfloat162float(row_ptr[c]);
  const float g = __bfloat162float(row_ptr[c + ffn_dim]);
  const float sig = 1.0F / (1.0F + __expf(-g));
  const float y = (4.0F * tanhf(g * 0.25F) * sig) * (25.0F * tanhf(h * 0.04F));
  out[idx] = __float2bfloat16(y);
}

} // namespace

void build_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                            int lat_h, int lat_w, int text_len, float theta) {
  const int total = (lat_h * lat_w + text_len) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, text_len, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_rope_tables_kernel");
}

void build_rope_ref_segment(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int rh, int rw, int r_index,
                                 float theta) {
  const int total = rh * rw * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_rope_ref_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, rh, rw, r_index, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_rope_ref_segment_kernel");
}

void situ_split(cudaStream_t stream, const __nv_bfloat16 *hidden,
                     const __nv_bfloat16 *gate, __nv_bfloat16 *out, int rows,
                     int ffn_dim) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(ffn_dim);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  situ_split_bf16_kernel<<<grid, THREADS, 0, stream>>>(hidden, gate, out,
                                                       total);
  check_cuda(cudaPeekAtLastError(), "Launch situ_split_bf16_kernel");
}

void situ_concat(cudaStream_t stream, const __nv_bfloat16 *up_gate,
                 __nv_bfloat16 *out, int rows, int ffn_dim) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(ffn_dim);
  if (total == 0) {
    return;
  }
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  situ_concat_bf16_kernel<<<grid, THREADS, 0, stream>>>(up_gate, out, rows,
                                                        ffn_dim);
  check_cuda(cudaPeekAtLastError(), "Launch situ_concat_bf16_kernel");
}

} // namespace mdit::models::moss::ops
