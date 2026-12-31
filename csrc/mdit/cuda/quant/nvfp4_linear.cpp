#include "cuda/quant/nvfp4_linear.hpp"

#include "cuda/autotune.hpp"
#include "cuda/quant/act.hpp"
#include "cuda/quant/nvfp4.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace mdit::gpu {

ActFormat nvfp4_act_format(GpuArch arch, Nvfp4LinearMode mode) {
  return dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() -> ActFormat {
    return Nvfp4ArchOps<ARCH>::act_format(mode);
  });
}

Nvfp4PreparedWeight
prepare_nvfp4_weight(DeviceId device, cudaStream_t stream, Nvfp4LinearMode mode,
                     DeviceBuffer<std::uint8_t> &packed,
                     DeviceBuffer<std::uint8_t> &scales_e4m3, float scale_2,
                     int in_features, int out_features) {
  if (in_features <= 0 || out_features <= 0 ||
      (in_features % NVFP4_BLOCK_SIZE) != 0 ||
      (out_features % NVFP4_BLOCK_SIZE) != 0) {
    throw std::invalid_argument(
        "prepare_nvfp4_weight requires positive dims and in/out_features % 16 "
        "== 0.");
  }
  return dispatch_gpu_arch(
      query_device_arch(device), [&]<GpuArch ARCH>() -> Nvfp4PreparedWeight {
        return Nvfp4ArchOps<ARCH>::prepare_weight(device, stream, mode, packed,
                                                  scales_e4m3, scale_2,
                                                  in_features, out_features);
      });
}

void benchmark_nvfp4_gemm_candidates(DeviceId device, AutotuneOp op, int m,
                                     int n, int k, int warmup, int iters,
                                     Nvfp4GemmConfig &out_best,
                                     float &out_best_ms,
                                     float &out_baseline_ms) {
  DeviceGuard guard(device);
  const DeviceProfile &prof = query_device_profile(device);
  const GpuArch arch = query_device_arch(device);
  Stream stream(device);

  const Nvfp4LinearMode mode = (op == AutotuneOp::NVFP4_W4A4 && prof.arch >= 120)
                                   ? Nvfp4LinearMode::W4A4
                                   : Nvfp4LinearMode::W4A8;
  const ActFormat fmt = nvfp4_act_format(arch, mode);

  DeviceBuffer<std::uint8_t> w_packed(
      device, static_cast<std::size_t>(n) * (static_cast<std::size_t>(k) / 2U));
  DeviceBuffer<std::uint8_t> w_scales(
      device, static_cast<std::size_t>(n) *
                  (static_cast<std::size_t>(k) / NVFP4_BLOCK_SIZE));
  check_cuda(cudaMemsetAsync(w_packed.data(), 0x11, w_packed.bytes(),
                             stream.get()),
             "Init bench NVFP4 W packed");
  check_cuda(cudaMemsetAsync(w_scales.data(), 0x38, w_scales.bytes(),
                             stream.get()),
             "Init bench NVFP4 W scales");

  const Nvfp4PreparedWeight prepared = prepare_nvfp4_weight(
      device, stream.get(), mode, w_packed, w_scales, 1.0F, k, n);

  DeviceBuffer<__nv_bfloat16> x_bf16(device, static_cast<std::size_t>(m) * k);
  DeviceBuffer<__nv_bfloat16> d_out(device, static_cast<std::size_t>(m) * n);
  check_cuda(cudaMemsetAsync(x_bf16.data(), 0x3F, x_bf16.bytes(), stream.get()),
             "Init bench NVFP4 x");
  check_cuda(cudaMemsetAsync(d_out.data(), 0, d_out.bytes(), stream.get()),
             "Init bench NVFP4 out");
  auto act = allocate_act_scratch(device, fmt, m, k);
  quantize_rows(stream.get(), fmt, x_bf16.data(), act.view(), m, k);
  const QuantizedActView x_act = act.view();

  const int tiles_m = std::max(1, (m + 127) / 128);
  const std::array<std::uint8_t, 4> group_cands = {1U, 4U, 8U, 16U};
  std::vector<Nvfp4GemmConfig> candidates;
  for (std::uint8_t g : group_cands) {
    if (g > 1U && static_cast<int>(g) > tiles_m * 2) {
      continue;
    }
    candidates.push_back(Nvfp4GemmConfig{g});
  }
  const Nvfp4GemmConfig base_cfg = heuristic_nvfp4_gemm(prof, op, m, n, k);

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  check_cuda(cudaEventCreate(&ev0), "Create NVFP4 tune ev0");
  check_cuda(cudaEventCreate(&ev1), "Create NVFP4 tune ev1");

  auto run_once = [&]() {
    dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() {
      Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream.get(), mode, x_act, prepared, nullptr, d_out.data(), m, k, n);
    });
  };

  auto measure = [&](Nvfp4GemmConfig cfg) -> float {
    ScopedNvfp4Override ov(cfg);
    for (int w = 0; w < warmup; ++w) {
      run_once();
    }
    stream.synchronize();
    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int it = 0; it < iters; ++it) {
      check_cuda(cudaEventRecord(ev0, stream.get()), "Record NVFP4 tune ev0");
      run_once();
      check_cuda(cudaEventRecord(ev1, stream.get()), "Record NVFP4 tune ev1");
      check_cuda(cudaEventSynchronize(ev1), "Sync NVFP4 tune ev1");
      float ms = 0.0F;
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1),
                 "Elapsed NVFP4 tune time");
      samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  float best_ms = 1.0e30F;
  float base_ms = -1.0F;
  Nvfp4GemmConfig best_cfg = base_cfg;

  for (const auto &cfg : candidates) {
    const float ms = measure(cfg);
    if (cfg.cta_group_m == base_cfg.cta_group_m) {
      base_ms = ms;
    }
    if (ms < best_ms) {
      best_ms = ms;
      best_cfg = cfg;
    }
  }
  if (base_ms < 0.0F) {
    base_ms = measure(base_cfg);
    if (base_ms < best_ms) {
      best_ms = base_ms;
      best_cfg = base_cfg;
    }
  }

  (void)cudaEventDestroy(ev0);
  (void)cudaEventDestroy(ev1);

  out_best = best_cfg;
  out_best_ms = best_ms;
  out_baseline_ms = base_ms;
}

} // namespace mdit::gpu
