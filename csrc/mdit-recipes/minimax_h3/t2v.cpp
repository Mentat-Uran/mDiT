#include "mdit-recipes/minimax_h3/t2v.hpp"

#include "cuda/dit/minimax_h3.hpp"
#include "cuda/runtime.hpp"
#include "cuda/sampler.hpp"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mdit::recipes::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int VIDEO_FPS = 24;
constexpr int AUDIO_LATENT_FPS = 40;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct NvtxScope {
  explicit NvtxScope(const char *name) { nvtxRangePushA(name); }
  ~NvtxScope() { nvtxRangePop(); }
};

void emit_progress(const ProgressCallback &cb, const std::string &stage,
                   int step, int total_steps, double step_ms,
                   Clock::time_point t_start, double progress,
                   int video_index = 0, int batch_size = 1) {
  if (!cb) {
    return;
  }
  cb(ProgressEvent{stage, step, total_steps, step_ms,
                   elapsed_ms(t_start, Clock::now()), progress, video_index,
                   batch_size});
}

void check_cancel(gpu::Stream &stream, const CancelCheck &is_cancelled,
                  const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
}

void step_stream(cudaStream_t stream, bool use_res_multistep, float *x,
                 const float *vel, float *old_denoised, std::size_t count,
                 float s, float s_next, float s_prev, bool has_old) {
  if (!use_res_multistep) {
    gpu::minimax_h3_flow_axpy(stream, x, vel, s - s_next, count);
    return;
  }
  if (s_next <= 0.0F) {
    gpu::res_multistep_flow_step(stream, x, vel, old_denoised, count, s, 0.0F,
                                 1.0F, 0.0F, false);
    return;
  }
  const double c_x = static_cast<double>(s_next) / static_cast<double>(s);
  if (!has_old) {
    gpu::res_multistep_flow_step(stream, x, vel, old_denoised, count, s,
                                 static_cast<float>(c_x),
                                 static_cast<float>(1.0 - c_x), 0.0F, false);
    return;
  }
  const double t = -std::log(static_cast<double>(s));
  const double t_next = -std::log(static_cast<double>(s_next));
  const double t_prev = -std::log(static_cast<double>(s_prev));
  const double h = t_next - t;
  const double h_last = t - t_prev;
  const double a1 = 1.0 - c_x;
  const double c_diff = (h_last > 1.0e-8) ? ((h - a1) / h_last) : 0.0;
  const double c_d0 = a1 + c_diff;
  const double c_dold = -c_diff;
  gpu::res_multistep_flow_step(stream, x, vel, old_denoised, count, s,
                               static_cast<float>(c_x),
                               static_cast<float>(c_d0),
                               static_cast<float>(c_dold), true);
}

} // namespace

int align_frame_count(int n) {
  int f = std::max(5, n);
  while (f % 17 != 5) {
    ++f;
  }
  return f;
}

int video_latent_t_for_frames(int aligned_frames) {
  if (aligned_frames <= 5) {
    return 2;
  }
  return ((aligned_frames - 5) / 17) * 5 + 2;
}

int audio_latent_t_for_frames(int aligned_frames) {
  const double duration =
      static_cast<double>(aligned_frames) / static_cast<double>(VIDEO_FPS);
  return static_cast<int>(
      std::llround(duration * static_cast<double>(AUDIO_LATENT_FPS)));
}

std::vector<float> compute_shifted_sigmas(int steps, float shift) {
  if (steps <= 0) {
    throw std::invalid_argument("steps must be > 0");
  }
  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1U, 0.0F);
  const double s = static_cast<double>(shift);
  for (int k = 0; k < steps; ++k) {
    const double b =
        1.0 - static_cast<double>(k) / static_cast<double>(steps);
    const double denom = 1.0 + (s - 1.0) * b;
    sigmas[static_cast<std::size_t>(k)] =
        static_cast<float>((denom > 0.0) ? (s * b / denom) : b);
  }
  sigmas[static_cast<std::size_t>(steps)] = 0.0F;
  return sigmas;
}

T2VRecipe::T2VRecipe(DeviceId dev, T2VRecipeConfig config)
    : dev_(dev), cfg_(std::move(config)), stream_(dev), blas_(dev) {
  NvtxScope nvtx("mdit::minimax_h3::T2VRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::MiniMaxH3DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

T2VResult T2VRecipe::generate(const T2VRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled,
                              const VideoCallback &on_video) {
  NvtxScope total_nvtx("mdit::minimax_h3::T2VRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel(stream_, is_cancelled, "before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 32) != 0 ||
      (req.height % 32) != 0) {
    throw std::invalid_argument(
        "MiniMax H3 T2V requires positive width and height divisible by 32");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("MiniMax H3 T2V requires steps > 0");
  }
  if (req.token_ids.empty()) {
    throw std::invalid_argument("MiniMax H3 T2V requires non-empty token_ids");
  }

  const bool use_res_multistep = (req.sampler != "euler");
  const float uf = std::clamp(req.upscale_factor, 1.0F, 2.0F);
  int final_w = req.width;
  int final_h = req.height;
  bool do_upscale = false;
  if (uf > 1.01F) {
    final_w =
        std::max(32, static_cast<int>(std::ceil(req.width * uf / 32.0F)) * 32);
    final_h =
        std::max(32, static_cast<int>(std::ceil(req.height * uf / 32.0F)) * 32);
    if (final_w != req.width || final_h != req.height) {
      if (cfg_.latent_upscaler_path.empty()) {
        throw std::invalid_argument(
            "upscale_factor > 1.0 requires a loaded MiniMax H3 3D Latent Upscaler model "
            "(minimax_h3_latent_upscaler_3d_v1_bf16.safetensors)");
      }
      do_upscale = true;
    }
  }
  const bool do_pass2 = do_upscale && req.upscale_refine && req.steps >= 2;

  const std::vector<std::uint64_t> active_seeds =
      req.seeds.empty() ? std::vector<std::uint64_t>{req.seed} : req.seeds;
  const int batch_size = static_cast<int>(active_seeds.size());

  const int aligned_frames = align_frame_count(req.frames);
  const int lat_t = video_latent_t_for_frames(aligned_frames);
  const int lat_h = req.height / 16;
  const int lat_w = req.width / 16;
  const int final_lat_h = final_h / 16;
  const int final_lat_w = final_w / 16;
  const int audio_t = audio_latent_t_for_frames(aligned_frames);

  const bool has_first_frame = !req.first_frame_rgb8.empty();
  const bool has_last_frame = !req.last_frame_rgb8.empty();
  const bool has_keyframes = has_first_frame || has_last_frame;
  const std::size_t expected_base_rgb =
      static_cast<std::size_t>(req.height) * req.width * 3U;
  if (has_first_frame && req.first_frame_rgb8.size() != expected_base_rgb) {
    throw std::invalid_argument("first_frame_rgb8 size mismatch");
  }
  if (has_last_frame && req.last_frame_rgb8.size() != expected_base_rgb) {
    throw std::invalid_argument("last_frame_rgb8 size mismatch");
  }
  const std::size_t expected_p2_rgb =
      static_cast<std::size_t>(final_h) * final_w * 3U;
  if (do_pass2 && has_first_frame && !req.first_frame_p2_rgb8.empty() &&
      req.first_frame_p2_rgb8.size() != expected_p2_rgb) {
    throw std::invalid_argument("first_frame_p2_rgb8 size mismatch");
  }
  if (do_pass2 && has_last_frame && !req.last_frame_p2_rgb8.empty() &&
      req.last_frame_p2_rgb8.size() != expected_p2_rgb) {
    throw std::invalid_argument("last_frame_p2_rgb8 size mismatch");
  }

  const std::size_t video_elems =
      static_cast<std::size_t>(24) * lat_t * lat_h * lat_w;
  const std::size_t final_video_elems =
      static_cast<std::size_t>(24) * lat_t * final_lat_h * final_lat_w;
  const std::size_t audio_elems =
      static_cast<std::size_t>(32) * 2U * static_cast<std::size_t>(audio_t);

  const std::vector<float> sigmas_v =
      compute_shifted_sigmas(req.steps, req.shift_video);
  const std::vector<float> sigmas_a =
      compute_shifted_sigmas(req.steps, req.shift_audio);

  gpu::DeviceGuard guard(dev_);

  T2VResult result;
  result.width = final_w;
  result.height = final_h;
  result.frames = aligned_frames;
  result.fps = VIDEO_FPS;
  result.audio_sample_rate = 32000;
  result.audio_channels = 2;

  // ---------------------------------------------------------------------------
  // Stage 1: Qwen3-VL-32B NVFP4-AWQ streaming encoder (text-only or multimodal)
  // ---------------------------------------------------------------------------
  const models::PromptCacheKey prompt_key{req.token_ids, 0, 0};
  emit_progress(on_progress, "text_encode", 0, req.steps, 0.0, t_total0, 0.02,
                0, batch_size);
  gpu::DeviceBuffer<__nv_bfloat16> qwen_hidden;
  std::vector<__nv_bfloat16> qwen_hidden_p2_host;
  std::vector<std::uint8_t> token_tags;
  int eff_txt_len = static_cast<int>(req.token_ids.size());
  {
    if (!has_keyframes) {
      if (!prompt_cache_.try_fetch(prompt_key, dev_, stream_.get(),
                                   qwen_hidden)) {
        check_cancel(stream_, is_cancelled, "before text encoder load");
        const auto t_load0 = Clock::now();
        models::Qwen3VLEncoder qwen(
            dev_, stream_.get(), cfg_.qwen3vl_path,
            models::Qwen3VLConfig::qwen3vl_32b_minimax_h3());
        result.timings.load_text_ms = elapsed_ms(t_load0, Clock::now());

        check_cancel(stream_, is_cancelled, "before text encode");
        const auto t_enc0 = Clock::now();
        qwen_hidden = qwen.encode(stream_.get(), req.token_ids, 0);
        stream_.synchronize();
        result.timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());
        prompt_cache_.store(prompt_key, stream_.get(), qwen_hidden);
      }
    } else {
      check_cancel(stream_, is_cancelled, "before multimodal encoder load");
      const auto t_load0 = Clock::now();
      models::Qwen3VLEncoder qwen(
          dev_, stream_.get(), cfg_.qwen3vl_path,
          models::Qwen3VLConfig::qwen3vl_32b_minimax_h3());
      result.timings.load_text_ms = elapsed_ms(t_load0, Clock::now());

      std::vector<models::Qwen3VLVisualItem> visuals;
      if (has_first_frame) {
        visuals.push_back(
            models::Qwen3VLVisualItem{req.first_frame_rgb8, 1, req.width, req.height});
      }
      if (has_last_frame) {
        visuals.push_back(
            models::Qwen3VLVisualItem{req.last_frame_rgb8, 1, req.width, req.height});
      }

      check_cancel(stream_, is_cancelled, "before multimodal encode");
      const auto t_enc0 = Clock::now();
      models::Qwen3VLMultimodalOutput mm =
          qwen.encode_multimodal(stream_.get(), req.token_ids, visuals);
      stream_.synchronize();
      result.timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());

      qwen_hidden = std::move(mm.hidden);
      token_tags = std::move(mm.token_tags);
      eff_txt_len = mm.seq_len;

      if (do_pass2) {
        qwen_hidden_p2_host.resize(qwen_hidden.size());
        gpu::check_cuda(
            cudaMemcpyAsync(qwen_hidden_p2_host.data(), qwen_hidden.data(),
                            qwen_hidden.bytes(), cudaMemcpyDeviceToHost,
                            stream_.get()),
            "Backup multimodal Qwen3-VL hidden states for Pass-2 refine");
        stream_.synchronize();
      }
    }
  }
  check_cancel(stream_, is_cancelled, "after text encode");

  // ---------------------------------------------------------------------------
  // Stage 1.5 (Optional FL2VA): Encode start/end keyframe images via 3D Causal
  //            CNN Video VAE Encoder (~140 MB VRAM, freed before DiT)
  // ---------------------------------------------------------------------------
  std::vector<models::MiniMaxH3KeyframeInput> p1_keyframes;
  std::vector<models::MiniMaxH3KeyframeInput> p2_keyframes;
  if (has_keyframes) {
    NvtxScope s15_nvtx("Stage1_5::MiniMaxH3VideoVAEEncoder");
    check_cancel(stream_, is_cancelled, "before keyframe vae encode");
    const auto t_kf0 = Clock::now();
    models::MiniMaxH3VideoVAEEncoder vae_enc(dev_, stream_.get(),
                                             cfg_.video_vae_path);
    auto encode_kf = [&](const std::vector<std::uint8_t> &rgb, int w, int h,
                         int frame_idx) -> models::MiniMaxH3KeyframeInput {
      models::MiniMaxH3KeyframeInput kf;
      kf.resolved_frame_index = frame_idx;
      kf.video_latent = vae_enc.encode_rgb8(blas_.get(), stream_.get(),
                                            rgb.data(), 1, h, w, kf.latent_t);
      return kf;
    };
    if (has_first_frame) {
      p1_keyframes.push_back(
          encode_kf(req.first_frame_rgb8, req.width, req.height, 0));
      if (do_pass2 && !req.first_frame_p2_rgb8.empty()) {
        p2_keyframes.push_back(
            encode_kf(req.first_frame_p2_rgb8, final_w, final_h, 0));
      }
    }
    if (has_last_frame) {
      p1_keyframes.push_back(encode_kf(req.last_frame_rgb8, req.width,
                                       req.height, aligned_frames - 1));
      if (do_pass2 && !req.last_frame_p2_rgb8.empty()) {
        p2_keyframes.push_back(encode_kf(req.last_frame_p2_rgb8, final_w,
                                         final_h, aligned_frames - 1));
      }
    }
    result.timings.encode_keyframe_ms = elapsed_ms(t_kf0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after keyframe vae encode");

  // ---------------------------------------------------------------------------
  // Stage 2: Pass-1 MiniMax H3 50-layer INT8 ConvRot DiT joint video+audio denoise
  // ---------------------------------------------------------------------------
  struct SampledLatents {
    std::uint64_t seed = 0;
    std::vector<float> video_host;
    std::vector<float> audio_host;
  };
  std::vector<SampledLatents> sampled(static_cast<std::size_t>(batch_size));

  const double p1_end_frac = do_pass2 ? 0.50 : (do_upscale ? 0.76 : 0.80);

  {
    NvtxScope s2_nvtx("Stage2::MiniMaxH3DiT::Pass1");
    std::unique_ptr<models::MiniMaxH3DiT> local_dit;
    models::MiniMaxH3DiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      const auto t_load0 = Clock::now();
      local_dit = std::make_unique<models::MiniMaxH3DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
      dit_ptr = local_dit.get();
      result.timings.load_dit_ms = elapsed_ms(t_load0, Clock::now());
    }

    emit_progress(on_progress, "prepare_cond", 0, req.steps, 0.0, t_total0,
                  0.06, 0, batch_size);
    const auto t_cond0 = Clock::now();
    models::MiniMaxH3Conditioning cond = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_hidden.data(), eff_txt_len, lat_t,
        lat_h, lat_w, audio_t, token_tags, p1_keyframes, {}, active_seeds[0]);
    qwen_hidden.reset();
    models::MiniMaxH3DiTWorkspace ws = dit_ptr->allocate_workspace(
        blas_.get(), stream_.get(), eff_txt_len, lat_t, lat_h, lat_w, audio_t,
        cond.cond_tokens);
    stream_.synchronize();
    result.timings.prepare_cond_ms = elapsed_ms(t_cond0, Clock::now());
    result.timings.dit_resident_blocks = dit_ptr->resident_blocks();

    gpu::DeviceBuffer<float> video_lat(dev_, video_elems);
    gpu::DeviceBuffer<float> audio_lat(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_vel(dev_, video_elems);
    gpu::DeviceBuffer<float> audio_vel(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_old_d;
    gpu::DeviceBuffer<float> audio_old_d;
    if (use_res_multistep) {
      video_old_d = gpu::DeviceBuffer<float>(dev_, video_elems);
      audio_old_d = gpu::DeviceBuffer<float>(dev_, audio_elems);
    }

    const auto t_den0 = Clock::now();
    const int total_denoise_steps = batch_size * req.steps;
    for (int bi = 0; bi < batch_size; ++bi) {
      const std::uint64_t seed = active_seeds[static_cast<std::size_t>(bi)];
      gpu::fill_seeded_normal(stream_.get(), video_lat.data(), video_elems,
                              seed);
      gpu::fill_seeded_normal(stream_.get(), audio_lat.data(), audio_elems,
                              seed ^ 0x9E3779B97F4A7C15ULL);

      for (int s = 0; s < req.steps; ++s) {
        check_cancel(stream_, is_cancelled, "during denoise");
        const auto t_step0 = Clock::now();

        const float sv = sigmas_v[static_cast<std::size_t>(s)];
        const float sv_next = sigmas_v[static_cast<std::size_t>(s + 1)];
        const float sv_prev =
            (s > 0) ? sigmas_v[static_cast<std::size_t>(s - 1)] : sv;
        const float sa = sigmas_a[static_cast<std::size_t>(s)];
        const float sa_next = sigmas_a[static_cast<std::size_t>(s + 1)];
        const float sa_prev =
            (s > 0) ? sigmas_a[static_cast<std::size_t>(s - 1)] : sa;

        dit_ptr->forward_step(blas_.get(), stream_.get(), video_lat.data(),
                              audio_lat.data(), sv, sa, cond, ws,
                              video_vel.data(), audio_vel.data());

        step_stream(stream_.get(), use_res_multistep, video_lat.data(),
                    video_vel.data(), video_old_d.data(), video_elems, sv,
                    sv_next, sv_prev, s > 0);
        step_stream(stream_.get(), use_res_multistep, audio_lat.data(),
                    audio_vel.data(), audio_old_d.data(), audio_elems, sa,
                    sa_next, sa_prev, s > 0);

        stream_.synchronize();
        const double step_ms = elapsed_ms(t_step0, Clock::now());
        const int global_step = bi * req.steps + s + 1;
        const double frac =
            0.08 + (p1_end_frac - 0.08) *
                       (static_cast<double>(global_step) /
                        static_cast<double>(total_denoise_steps));
        emit_progress(on_progress, "denoise", s + 1, req.steps, step_ms,
                      t_total0, frac, bi, batch_size);
      }

      auto &item = sampled[static_cast<std::size_t>(bi)];
      item.seed = seed;
      item.video_host.resize(video_elems);
      item.audio_host.resize(audio_elems);
      gpu::check_cuda(
          cudaMemcpyAsync(item.video_host.data(), video_lat.data(),
                          video_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "Download denoised H3 video latent");
      gpu::check_cuda(
          cudaMemcpyAsync(item.audio_host.data(), audio_lat.data(),
                          audio_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "Download denoised H3 audio latent");
      stream_.synchronize();
    }
    result.timings.denoise_ms = elapsed_ms(t_den0, Clock::now());
  }
  // Pass-1 local_dit, cond, ws, latents freed here!
  check_cancel(stream_, is_cancelled, "after pass1 denoise");

  // ---------------------------------------------------------------------------
  // Stage 2.5 (Optional): Official 3D Latent Upscaler (~1.1 GB peak VRAM)
  // ---------------------------------------------------------------------------
  if (do_upscale) {
    NvtxScope s25_nvtx("Stage2_5::MiniMaxH3LatentUpscaler");
    emit_progress(on_progress, "latent_upscale", 0, batch_size, 0.0, t_total0,
                  p1_end_frac + 0.01, 0, batch_size);
    const auto t_load0 = Clock::now();
    models::MiniMaxH3LatentUpscaler upscaler(dev_, stream_.get(),
                                             cfg_.latent_upscaler_path);
    result.timings.load_upscaler_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_lo(dev_, video_elems);
    const auto t_up0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel(stream_, is_cancelled, "during latent upscale");
      auto &item = sampled[static_cast<std::size_t>(bi)];
      gpu::check_cuda(cudaMemcpyAsync(z_lo.data(), item.video_host.data(),
                                      video_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_.get()),
                      "Upload H3 video latent for 3D upscale");
      gpu::DeviceBuffer<float> z_hi =
          upscaler.upscale(blas_.get(), stream_.get(), z_lo.data(), lat_t,
                           lat_h, lat_w, final_lat_h, final_lat_w);
      item.video_host.resize(final_video_elems);
      gpu::check_cuda(cudaMemcpyAsync(item.video_host.data(), z_hi.data(),
                                      final_video_elems * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_.get()),
                      "Download upscaled H3 video latent");
      stream_.synchronize();
      emit_progress(on_progress, "latent_upscale", bi + 1, batch_size, 0.0,
                    t_total0,
                    p1_end_frac + 0.04 * (static_cast<double>(bi + 1) /
                                          static_cast<double>(batch_size)),
                    bi, batch_size);
    }
    result.timings.upscale_ms = elapsed_ms(t_up0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after latent upscale");

  // ---------------------------------------------------------------------------
  // Stage 2.6 (Optional): Pass-2 SplitSigmas High-Res Refine at (final_w, final_h)
  // ---------------------------------------------------------------------------
  if (do_pass2) {
    NvtxScope s26_nvtx("Stage2_6::MiniMaxH3DiT::Pass2Refine");
    const float ratio = std::clamp(req.upscale_refine_ratio, 0.1F, 0.9F);
    const int k0 = std::clamp(
        static_cast<int>(std::lround(req.steps * (1.0F - ratio))), 0,
        req.steps - 1);
    const int pass2_steps = req.steps - k0;
    emit_progress(on_progress, "refine", 0, pass2_steps, 0.0, t_total0, 0.55,
                  0, batch_size);

    std::unique_ptr<models::MiniMaxH3DiT> local_dit;
    models::MiniMaxH3DiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      const auto t_load0 = Clock::now();
      local_dit = std::make_unique<models::MiniMaxH3DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
      dit_ptr = local_dit.get();
      result.timings.load_dit_ms += elapsed_ms(t_load0, Clock::now());
    }

    gpu::DeviceBuffer<__nv_bfloat16> qwen_p2;
    if (!has_keyframes) {
      if (!prompt_cache_.try_fetch(prompt_key, dev_, stream_.get(), qwen_p2)) {
        throw std::runtime_error(
            "MiniMax H3 Pass-2 refine missing cached prompt hidden states");
      }
    } else {
      qwen_p2 =
          gpu::DeviceBuffer<__nv_bfloat16>(dev_, qwen_hidden_p2_host.size());
      gpu::check_cuda(
          cudaMemcpyAsync(qwen_p2.data(), qwen_hidden_p2_host.data(),
                          qwen_hidden_p2_host.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice, stream_.get()),
          "Re-upload multimodal Qwen3-VL hidden states for Pass-2 refine");
      qwen_hidden_p2_host.clear();
      qwen_hidden_p2_host.shrink_to_fit();
    }
    models::MiniMaxH3Conditioning cond = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_p2.data(), eff_txt_len, lat_t,
        final_lat_h, final_lat_w, audio_t, token_tags, p2_keyframes, {},
        active_seeds[0]);
    qwen_p2.reset();
    models::MiniMaxH3DiTWorkspace ws = dit_ptr->allocate_workspace(
        blas_.get(), stream_.get(), eff_txt_len, lat_t, final_lat_h,
        final_lat_w, audio_t, cond.cond_tokens);
    stream_.synchronize();
    result.timings.dit_resident_blocks = dit_ptr->resident_blocks();

    gpu::DeviceBuffer<float> video_lat(dev_, final_video_elems);
    gpu::DeviceBuffer<float> audio_lat(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_vel(dev_, final_video_elems);
    gpu::DeviceBuffer<float> audio_vel(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_old_d;
    gpu::DeviceBuffer<float> audio_old_d;
    if (use_res_multistep) {
      video_old_d = gpu::DeviceBuffer<float>(dev_, final_video_elems);
      audio_old_d = gpu::DeviceBuffer<float>(dev_, audio_elems);
    }

    const auto t_p20 = Clock::now();
    const int total_p2_steps = batch_size * pass2_steps;
    for (int bi = 0; bi < batch_size; ++bi) {
      auto &item = sampled[static_cast<std::size_t>(bi)];
      gpu::check_cuda(
          cudaMemcpyAsync(video_lat.data(), item.video_host.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyHostToDevice, stream_.get()),
          "Upload upscaled video latent for Pass-2 refine");
      gpu::check_cuda(
          cudaMemcpyAsync(audio_lat.data(), item.audio_host.data(),
                          audio_elems * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload Pass-1 audio latent for Pass-2 refine");

      // Re-noise both streams to sigmas[k0] (reuse vel buffers as noise scratch).
      gpu::fill_seeded_normal(stream_.get(), video_vel.data(),
                              final_video_elems,
                              item.seed ^ 0x517CC1B727220A95ULL);
      gpu::flow_init_sdedit(stream_.get(), video_lat.data(), video_vel.data(),
                            final_video_elems,
                            sigmas_v[static_cast<std::size_t>(k0)]);

      gpu::fill_seeded_normal(stream_.get(), audio_vel.data(), audio_elems,
                              item.seed ^ 0xA5A5A5A55A5A5A5AULL);
      gpu::flow_init_sdedit(stream_.get(), audio_lat.data(), audio_vel.data(),
                            audio_elems,
                            sigmas_a[static_cast<std::size_t>(k0)]);

      for (int s = k0; s < req.steps; ++s) {
        check_cancel(stream_, is_cancelled, "during pass2 refine");
        const auto t_step0 = Clock::now();

        const float sv = sigmas_v[static_cast<std::size_t>(s)];
        const float sv_next = sigmas_v[static_cast<std::size_t>(s + 1)];
        const float sv_prev =
            (s > k0) ? sigmas_v[static_cast<std::size_t>(s - 1)] : sv;
        const float sa = sigmas_a[static_cast<std::size_t>(s)];
        const float sa_next = sigmas_a[static_cast<std::size_t>(s + 1)];
        const float sa_prev =
            (s > k0) ? sigmas_a[static_cast<std::size_t>(s - 1)] : sa;

        dit_ptr->forward_step(blas_.get(), stream_.get(), video_lat.data(),
                              audio_lat.data(), sv, sa, cond, ws,
                              video_vel.data(), audio_vel.data());

        step_stream(stream_.get(), use_res_multistep, video_lat.data(),
                    video_vel.data(), video_old_d.data(), final_video_elems, sv,
                    sv_next, sv_prev, s > k0);
        step_stream(stream_.get(), use_res_multistep, audio_lat.data(),
                    audio_vel.data(), audio_old_d.data(), audio_elems, sa,
                    sa_next, sa_prev, s > k0);

        stream_.synchronize();
        const double step_ms = elapsed_ms(t_step0, Clock::now());
        const int local_s = s - k0 + 1;
        const int global_s = bi * pass2_steps + local_s;
        const double frac =
            0.55 + 0.25 * (static_cast<double>(global_s) /
                           static_cast<double>(total_p2_steps));
        emit_progress(on_progress, "refine", local_s, pass2_steps, step_ms,
                      t_total0, frac, bi, batch_size);
      }

      gpu::check_cuda(
          cudaMemcpyAsync(item.video_host.data(), video_lat.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyDeviceToHost, stream_.get()),
          "Download Pass-2 refined H3 video latent");
      gpu::check_cuda(
          cudaMemcpyAsync(item.audio_host.data(), audio_lat.data(),
                          audio_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "Download Pass-2 refined H3 audio latent");
      stream_.synchronize();
    }
    result.timings.pass2_denoise_ms = elapsed_ms(t_p20, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after pass2 refine");

  // ---------------------------------------------------------------------------
  // Stage 3: MiniMax H3 Video VAE (Sol-H3-VAE 24L INT8 or stock 36L ViT3D)
  // ---------------------------------------------------------------------------
  std::vector<models::DecodedVideoFrames> decoded_videos(
      static_cast<std::size_t>(batch_size));
  {
    NvtxScope s3_nvtx("Stage3::MiniMaxH3VideoVAE");
    emit_progress(on_progress, "vae_decode", 0, batch_size, 0.0, t_total0, 0.82,
                  0, batch_size);
    const auto t_load0 = Clock::now();
    models::MiniMaxH3VideoVAE vae(dev_, stream_.get(), cfg_.video_vae_path);
    result.timings.load_video_vae_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_vid_dev(dev_, final_video_elems);
    const auto t_dec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel(stream_, is_cancelled, "before video vae decode");
      gpu::check_cuda(
          cudaMemcpyAsync(z_vid_dev.data(),
                          sampled[static_cast<std::size_t>(bi)].video_host.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyHostToDevice, stream_.get()),
          "Upload H3 video latent for VAE decode");
      decoded_videos[static_cast<std::size_t>(bi)] = vae.decode(
          blas_.get(), stream_.get(), z_vid_dev.data(), lat_t, final_lat_h,
          final_lat_w, is_cancelled, [&](int chunk_i, int num_chunks) {
            const double sub =
                (static_cast<double>(bi) +
                 static_cast<double>(chunk_i) /
                     static_cast<double>(std::max(1, num_chunks))) /
                static_cast<double>(batch_size);
            emit_progress(on_progress, "vae_decode", chunk_i, num_chunks, 0.0,
                          t_total0, 0.82 + 0.13 * sub, bi, batch_size);
          });
      sampled[static_cast<std::size_t>(bi)].video_host.clear();
      sampled[static_cast<std::size_t>(bi)].video_host.shrink_to_fit();
    }
    result.timings.video_vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after video vae decode");

  // ---------------------------------------------------------------------------
  // Stage 4: MiniMax H3 Audio VAE (BigVGAN 32 kHz Stereo, ~0.7 GB peak VRAM)
  // ---------------------------------------------------------------------------
  {
    NvtxScope s4_nvtx("Stage4::MiniMaxH3AudioVAE");
    emit_progress(on_progress, "audio_decode", 0, batch_size, 0.0, t_total0,
                  0.96, 0, batch_size);
    const auto t_load0 = Clock::now();
    models::MiniMaxH3AudioVAE audio_vae(dev_, stream_.get(),
                                        cfg_.audio_vae_path);
    result.timings.load_audio_vae_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_aud_dev(dev_, audio_elems);
    const auto t_dec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel(stream_, is_cancelled, "before audio vae decode");
      gpu::check_cuda(
          cudaMemcpyAsync(z_aud_dev.data(),
                          sampled[static_cast<std::size_t>(bi)].audio_host.data(),
                          audio_elems * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload H3 audio latent for BigVGAN decode");
      models::DecodedAudioWaveform wav =
          audio_vae.decode(blas_.get(), stream_.get(), z_aud_dev.data(), audio_t);
      sampled[static_cast<std::size_t>(bi)].audio_host.clear();
      sampled[static_cast<std::size_t>(bi)].audio_host.shrink_to_fit();

      auto &vid = decoded_videos[static_cast<std::size_t>(bi)];
      result.frames = vid.frames;
      if (on_video) {
        on_video(bi, sampled[static_cast<std::size_t>(bi)].seed, vid.width,
                 vid.height, vid.frames, VIDEO_FPS, wav.sample_rate,
                 wav.channels, std::move(vid.rgb8),
                 std::move(wav.pcm_interleaved));
      }
      emit_progress(on_progress, "audio_decode", bi + 1, batch_size, 0.0,
                    t_total0,
                    0.96 + 0.04 * (static_cast<double>(bi + 1) /
                                   static_cast<double>(batch_size)),
                    bi, batch_size);
    }
    result.timings.audio_vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }

  result.timings.total_ms = elapsed_ms(t_total0, Clock::now());
  return result;
}

} // namespace mdit::recipes::minimax_h3
