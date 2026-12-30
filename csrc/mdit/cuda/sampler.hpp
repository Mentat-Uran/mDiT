#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

// Deterministic Philox4x32-10 normal noise N(0, 1) -> FP32 [count].
void fill_seeded_normal(cudaStream_t stream, float *output,
                            std::size_t count, std::uint64_t seed);

// Rectified Flow SDEdit initialization (ComfyUI CONST::noise_scaling):
//   latent[i] = sigma * noise[i] + (1.0F - sigma) * latent[i]
void flow_init_sdedit(cudaStream_t stream, float *latent,
                          const float *noise, std::size_t count, float sigma);

// Flow-matching Euler step (in FP32 latent space):
//   x[i] += dt * model_out[i]
void flow_euler_step(cudaStream_t stream, float *x, const float *model_out,
                         std::size_t count, float dt);

// Device-parameterized flow-matching Euler step reading `dt` from `d_dt_f32[0]`.
void flow_euler_step_ptr(cudaStream_t stream, float *x,
                             const float *model_out, std::size_t count,
                             const float *d_dt_f32);

// Flow-matching CFG Euler step in FP32:
//   v = v_uncond + cfg_scale * (v_cond - v_uncond); x[i] += dt * v.
void flow_euler_cfg_step(cudaStream_t stream, float *x,
                             const float *v_cond, const float *v_uncond,
                             std::size_t count, float cfg_scale, float dt);

// Device-parameterized flow-matching CFG Euler step reading `dt` from `d_dt_f32[0]`.
void flow_euler_cfg_step_ptr(cudaStream_t stream, float *x,
                                 const float *v_cond, const float *v_uncond,
                                 std::size_t count, float cfg_scale,
                                 const float *d_dt_f32);

// VP ER-SDE-Solver-3 step with fused CONST denoised + CFG velocity combination.
void er_sde_cfg_step(cudaStream_t stream, float *x, const float *v_cond,
                         const float *v_uncond, float *old_denoised,
                         float *old_denoised_d, const float *noise,
                         std::size_t count, float sigma, float cfg_scale,
                         bool is_final, int stage_used, float c_x, float c_d0,
                         float c_d1, float inv_dl1, float c_d2,
                         float inv_dl2_half, float c_noise);

// Deterministic 2nd-order exponential Adams-Bashforth (`res_multistep`) step
// for Rectified Flow with raw velocity `v = data - noise` (`denoised = x + sigma * v`):
//   is_final (c_x == 0): x = d0
//   !has_old:            x = c_x * x + (1 - c_x) * d0
//   has_old:             x = c_x * x + c_d0 * d0 + c_dold * old_denoised
// Updates `old_denoised = d0` in-place.
void res_multistep_flow_step(cudaStream_t stream, float *x, const float *vel,
                             float *old_denoised, std::size_t count,
                             float sigma, float c_x, float c_d0, float c_dold,
                             bool has_old);

} // namespace mdit::gpu
