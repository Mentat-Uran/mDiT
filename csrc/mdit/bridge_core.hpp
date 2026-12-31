#pragma once

namespace mdit::ffi {
class LlmSessionHandle;
} // namespace mdit::ffi

#include "mdit/src/ffi/core.rs.h"
#include "models/llm_sampler.hpp"
#include "rust/cxx.h"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace mdit::models::qwen3vl {
class Encoder;
} // namespace mdit::models::qwen3vl

namespace mdit::models::qwen35 {
class Encoder;
} // namespace mdit::models::qwen35

namespace mdit::ffi {

std::int32_t cuda_device_count();
std::int32_t query_device_arch(std::int32_t device_id);
DeviceProfileFfi query_device_profile(std::int32_t device_id);

void autotune_set_mode(std::uint8_t mode);
std::size_t autotune_load_entries(rust::Slice<const AutotuneEntryFfi> entries);
rust::Vec<AutotuneEntryFfi> autotune_export_entries();
bool autotune_take_dirty_flag();
rust::Vec<TuneCaseResultFfi>
run_device_autotune(std::int32_t device_id, rust::Str scope, bool quick,
                    std::int32_t warmup, std::int32_t iters,
                    TuneProgressSink &sink);
float verify_int8_gemm_tiles(std::int32_t device_id);

Nvfp4QuantOut quantize_fp8_to_nvfp4(std::int32_t device_id,
                                    rust::Slice<const std::uint8_t> fp8_bytes,
                                    float weight_scale, std::int32_t rows,
                                    std::int32_t cols,
                                    bool comfy_blocked_scales);

Nvfp4QuantOut quantize_bf16_to_nvfp4(std::int32_t device_id,
                                     rust::Slice<const std::uint8_t> bf16_bytes,
                                     std::int32_t rows, std::int32_t cols,
                                     bool comfy_blocked_scales);

GemmBenchOut bench_nvfp4_gemm(std::int32_t device_id, std::int32_t rows,
                              std::int32_t in_features,
                              std::int32_t out_features, rust::Str mode,
                              std::int32_t warmup, std::int32_t iters);

rust::String llm_detect_arch(rust::Str model_path);

// Persistent GPU LLM session keeping Qwen3-VL or Qwen3.5 weights + lm_head
// resident across consecutive prompt polish/translate calls until explicitly
// dropped (e.g. before image generation or recipe load/unload).
class LlmSessionHandle {
public:
  LlmSessionHandle(DeviceId dev, std::string model_path, std::string arch);
  ~LlmSessionHandle();

  LlmSessionHandle(const LlmSessionHandle &) = delete;
  LlmSessionHandle &operator=(const LlmSessionHandle &) = delete;

  rust::String arch() const;
  double load_ms() const noexcept { return load_ms_; }
  LlmGenerateOutFfi generate(const LlmGenerateReqFfi &req, LlmTokenSink &sink);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string arch_;
  double load_ms_ = 0.0;
};

std::unique_ptr<LlmSessionHandle>
create_llm_session(std::int32_t device_id, rust::Str model_path);

// Shared C++ helpers for recipes to reuse an already-resident text encoder
// (or temporarily load it on demand) without duplicating FFI plumbing.
LlmGenerateOutFfi llm_generate_qwen3vl(
    DeviceId dev, cudaStream_t stream, models::qwen3vl::Encoder *resident,
    const std::string &model_path, const LlmGenerateReqFfi &req,
    const models::LlmTokenCallback &on_tok,
    const models::LlmCancelCheck &on_cancel);

LlmGenerateOutFfi llm_generate_qwen35(
    DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
    models::qwen35::Encoder *resident, const std::string &model_path,
    const LlmGenerateReqFfi &req, const models::LlmTokenCallback &on_tok,
    const models::LlmCancelCheck &on_cancel);

} // namespace mdit::ffi
