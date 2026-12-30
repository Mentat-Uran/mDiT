#include "cuda/sampler.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstdint>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ uint4 philox4x32_10(std::uint32_t c0,
                                               std::uint32_t c1,
                                               std::uint32_t k0,
                                               std::uint32_t k1) {
  std::uint32_t ctr0 = c0, ctr1 = c1, ctr2 = 0U, ctr3 = 0U;
  constexpr std::uint32_t M0 = 0xD2511F53U;
  constexpr std::uint32_t M1 = 0xCD9E8D57U;
  constexpr std::uint32_t W0 = 0x9E3779B9U;
  constexpr std::uint32_t W1 = 0xBB67AE85U;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const std::uint32_t hi0 = __umulhi(M0, ctr0);
    const std::uint32_t lo0 = M0 * ctr0;
    const std::uint32_t hi1 = __umulhi(M1, ctr2);
    const std::uint32_t lo1 = M1 * ctr2;
    ctr0 = hi1 ^ ctr1 ^ k0;
    ctr1 = lo1;
    ctr2 = hi0 ^ ctr3 ^ k1;
    ctr3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  return make_uint4(ctr0, ctr1, ctr2, ctr3);
}

__global__ void fill_seeded_normal_f32_kernel(float *__restrict__ output,
                                              std::size_t count,
                                              std::uint64_t seed) {
  const std::size_t q_idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  const std::size_t base = q_idx * 4U;
  if (base >= count) {
    return;
  }
  const std::uint32_t k0 = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
  const std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32);
  const uint4 r = philox4x32_10(static_cast<std::uint32_t>(q_idx),
                                static_cast<std::uint32_t>(q_idx >> 32), k0, k1);
  constexpr float INV_2P32 = 2.3283064365386963e-10F;
  constexpr float TWO_PI = 6.2831853071795865F;
  const float u0 = (static_cast<float>(r.x) + 0.5F) * INV_2P32;
  const float u1 = (static_cast<float>(r.y) + 0.5F) * INV_2P32;
  const float u2 = (static_cast<float>(r.z) + 0.5F) * INV_2P32;
  const float u3 = (static_cast<float>(r.w) + 0.5F) * INV_2P32;
  const float r0 = sqrtf(-2.0F * logf(u0));
  const float r1 = sqrtf(-2.0F * logf(u2));
  float s0, c0, s1, c1;
  sincosf(TWO_PI * u1, &s0, &c0);
  sincosf(TWO_PI * u3, &s1, &c1);
  if (base + 0 < count) output[base + 0] = r0 * c0;
  if (base + 1 < count) output[base + 1] = r0 * s0;
  if (base + 2 < count) output[base + 2] = r1 * c1;
  if (base + 3 < count) output[base + 3] = r1 * s1;
}

__global__ void flow_init_sdedit_f32_kernel(float *__restrict__ latent,
                                            const float *__restrict__ noise,
                                            std::size_t count, float sigma) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    const float one_minus = 1.0F - sigma;
    latent[idx] = sigma * noise[idx] + one_minus * latent[idx];
  }
}

__global__ void flow_euler_step_f32_kernel(float *__restrict__ x,
                                           const float *__restrict__ model_out,
                                           std::size_t count, float dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] += dt * model_out[idx];
  }
}

__global__ void flow_euler_step_ptr_f32_kernel(
    float *__restrict__ x, const float *__restrict__ model_out,
    std::size_t count, const float *__restrict__ d_dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] += d_dt[0] * model_out[idx];
  }
}

__global__ void flow_euler_cfg_step_f32_kernel(
    float *__restrict__ x, const float *__restrict__ v_cond,
    const float *__restrict__ v_uncond, std::size_t count, float cfg_scale,
    float dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    const float vu = v_uncond[idx];
    const float v = vu + cfg_scale * (v_cond[idx] - vu);
    x[idx] += dt * v;
  }
}

__global__ void flow_euler_cfg_step_ptr_f32_kernel(
    float *__restrict__ x, const float *__restrict__ v_cond,
    const float *__restrict__ v_uncond, std::size_t count, float cfg_scale,
    const float *__restrict__ d_dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    const float vu = v_uncond[idx];
    const float v = vu + cfg_scale * (v_cond[idx] - vu);
    x[idx] += d_dt[0] * v;
  }
}

__global__ void er_sde_cfg_step_f32_kernel(
    float *__restrict__ x, const float *__restrict__ v_cond,
    const float *__restrict__ v_uncond, float *__restrict__ old_denoised,
    float *__restrict__ old_denoised_d, const float *__restrict__ noise,
    std::size_t count, float sigma, float cfg_scale, bool is_final,
    int stage_used, float c_x, float c_d0, float c_d1, float inv_dl1,
    float c_d2, float inv_dl2_half, float c_noise) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const float xi = x[idx];
  const float v =
      (v_uncond != nullptr)
          ? (v_uncond[idx] + cfg_scale * (v_cond[idx] - v_uncond[idx]))
          : v_cond[idx];
  const float d0 = xi - sigma * v;
  if (is_final) {
    x[idx] = d0;
    return;
  }
  float x_next = c_x * xi + c_d0 * d0;
  if (stage_used >= 2) {
    const float dd = (d0 - old_denoised[idx]) * inv_dl1;
    x_next += c_d1 * dd;
    if (stage_used >= 3) {
      const float du = (dd - old_denoised_d[idx]) * inv_dl2_half;
      x_next += c_d2 * du;
    }
    old_denoised_d[idx] = dd;
  }
  if (c_noise != 0.0F && noise != nullptr) {
    x_next += c_noise * noise[idx];
  }
  old_denoised[idx] = d0;
  x[idx] = x_next;
}

__global__ void res_multistep_flow_step_f32_kernel(
    float *__restrict__ x, const float *__restrict__ vel,
    float *__restrict__ old_denoised, std::size_t count, float sigma, float c_x,
    float c_d0, float c_dold, bool has_old) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const float xi = x[idx];
  const float d0 = xi + sigma * vel[idx];
  if (c_x == 0.0F) {
    x[idx] = d0;
  } else if (!has_old) {
    x[idx] = c_x * xi + (1.0F - c_x) * d0;
  } else {
    x[idx] = c_x * xi + c_d0 * d0 + c_dold * old_denoised[idx];
  }
  old_denoised[idx] = d0;
}

} // namespace

void fill_seeded_normal(cudaStream_t stream, float *output,
                            std::size_t count, std::uint64_t seed) {
  const std::size_t quads = (count + 3U) / 4U;
  const int grid = static_cast<int>((quads + THREADS - 1) / THREADS);
  fill_seeded_normal_f32_kernel<<<grid, THREADS, 0, stream>>>(output, count,
                                                              seed);
  check_cuda(cudaPeekAtLastError(), "Launch fill_seeded_normal_f32_kernel");
}

void flow_init_sdedit(cudaStream_t stream, float *latent,
                          const float *noise, std::size_t count, float sigma) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_init_sdedit_f32_kernel<<<grid, THREADS, 0, stream>>>(latent, noise,
                                                            count, sigma);
  check_cuda(cudaPeekAtLastError(), "Launch flow_init_sdedit_f32_kernel");
}

void flow_euler_step(cudaStream_t stream, float *x, const float *model_out,
                         std::size_t count, float dt) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_step_f32_kernel<<<grid, THREADS, 0, stream>>>(x, model_out, count,
                                                           dt);
  check_cuda(cudaPeekAtLastError(), "Launch flow_euler_step_f32_kernel");
}

void flow_euler_step_ptr(cudaStream_t stream, float *x,
                             const float *model_out, std::size_t count,
                             const float *d_dt_f32) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_step_ptr_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, model_out, count, d_dt_f32);
  check_cuda(cudaPeekAtLastError(), "Launch flow_euler_step_ptr_f32_kernel");
}

void flow_euler_cfg_step(cudaStream_t stream, float *x,
                             const float *v_cond, const float *v_uncond,
                             std::size_t count, float cfg_scale, float dt) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_cfg_step_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, v_cond, v_uncond, count, cfg_scale, dt);
  check_cuda(cudaPeekAtLastError(), "Launch flow_euler_cfg_step_f32_kernel");
}

void flow_euler_cfg_step_ptr(cudaStream_t stream, float *x,
                                 const float *v_cond, const float *v_uncond,
                                 std::size_t count, float cfg_scale,
                                 const float *d_dt_f32) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_cfg_step_ptr_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, v_cond, v_uncond, count, cfg_scale, d_dt_f32);
  check_cuda(cudaPeekAtLastError(),
             "Launch flow_euler_cfg_step_ptr_f32_kernel");
}

void er_sde_cfg_step(cudaStream_t stream, float *x, const float *v_cond,
                         const float *v_uncond, float *old_denoised,
                         float *old_denoised_d, const float *noise,
                         std::size_t count, float sigma, float cfg_scale,
                         bool is_final, int stage_used, float c_x, float c_d0,
                         float c_d1, float inv_dl1, float c_d2,
                         float inv_dl2_half, float c_noise) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  er_sde_cfg_step_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, v_cond, v_uncond, old_denoised, old_denoised_d, noise, count, sigma,
      cfg_scale, is_final, stage_used, c_x, c_d0, c_d1, inv_dl1, c_d2,
      inv_dl2_half, c_noise);
  check_cuda(cudaPeekAtLastError(), "Launch er_sde_cfg_step_f32_kernel");
}

void res_multistep_flow_step(cudaStream_t stream, float *x, const float *vel,
                             float *old_denoised, std::size_t count,
                             float sigma, float c_x, float c_d0, float c_dold,
                             bool has_old) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  res_multistep_flow_step_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, vel, old_denoised, count, sigma, c_x, c_d0, c_dold, has_old);
  check_cuda(cudaPeekAtLastError(), "Launch res_multistep_flow_step_f32_kernel");
}

} // namespace mdit::gpu
