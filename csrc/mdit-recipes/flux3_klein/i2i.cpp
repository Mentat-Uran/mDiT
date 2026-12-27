#include "mdit-recipes/flux3_klein/i2i.hpp"

#include "cuda/runtime.hpp"
#include "cuda/sampler.hpp"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mdit::recipes::flux3_klein {
namespace {

using Clock = std::chrono::steady_clock;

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
                   int image_index = 0, int batch_size = 1) {
  if (!cb) {
    return;
  }
  cb(ProgressEvent{stage, step, total_steps, step_ms,
                   elapsed_ms(t_start, Clock::now()), progress, image_index,
                   batch_size});
}

void check_cancel_i2i(gpu::Stream &stream, const CancelCheck &is_cancelled,
                      const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
}

models::Qwen3VLConfig flux3_qwen3vl_config() {
  models::Qwen3VLConfig cfg;
  cfg.num_layers_to_run = 32;
  cfg.tap_layers = {4, 8, 12, 16, 20, 24, 28, 32};
  return cfg;
}

models::Flux3DiTConfig flux3_i2i_dit_config() {
  models::Flux3DiTConfig cfg;
  cfg.load_image_cond = true;
  return cfg;
}

void validate_image(const ImageInput &img, const char *label) {
  if (img.width <= 0 || img.height <= 0 || (img.width % 16) != 0 ||
      (img.height % 16) != 0) {
    throw std::invalid_argument(
        std::string(label) +
        " requires positive width and height divisible by 16");
  }
  const std::size_t expected =
      static_cast<std::size_t>(img.width) * img.height * 3U;
  if (img.rgb_u8.size() != expected) {
    throw std::invalid_argument(std::string(label) +
                                " RGB buffer size mismatch");
  }
}

} // namespace

std::vector<float> compute_flux3_sigmas_denoise(int steps, float alpha,
                                                float denoise) {
  if (steps <= 0) {
    throw std::invalid_argument("steps must be > 0");
  }
  if (!std::isfinite(denoise) || denoise <= 0.0F || denoise > 1.0F) {
    throw std::invalid_argument("denoise must be in (0.0, 1.0]");
  }
  if (denoise > 0.9999F) {
    return compute_flux3_sigmas(steps, alpha);
  }
  const int new_steps = std::max(
      steps, static_cast<int>(static_cast<double>(steps) /
                              static_cast<double>(denoise)));
  auto full = compute_flux3_sigmas(new_steps, alpha);
  return std::vector<float>(
      full.end() - static_cast<std::ptrdiff_t>(steps + 1), full.end());
}

I2IRecipe::I2IRecipe(DeviceId dev, T2IRecipeConfig config)
    : dev_(dev), cfg_(std::move(config)), stream_(dev), blas_(dev) {
  NvtxScope nvtx("mdit::flux3_klein::I2IRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::ALL_RESIDENT) {
    qwen_ = std::make_unique<models::Qwen3VLEncoder>(
        dev_, stream_.get(), cfg_.qwen3vl_path, flux3_qwen3vl_config());
    dit_ = std::make_unique<models::Flux3DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path,
        flux3_i2i_dit_config());
    vae_ = std::make_unique<models::Flux2VAE>(
        dev_, stream_.get(), cfg_.vae_path, 1.0e-4F, std::nullopt,
        /*load_encoder=*/true);
  } else if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::Flux3DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path,
        flux3_i2i_dit_config());
    vae_ = std::make_unique<models::Flux2VAE>(
        dev_, stream_.get(), cfg_.vae_path, 1.0e-4F, std::nullopt,
        /*load_encoder=*/true);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

I2IResult I2IRecipe::generate(const I2IRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled,
                              const ImageCallback &on_image) {
  NvtxScope total_nvtx("mdit::flux3_klein::I2IRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel_i2i(stream_, is_cancelled, "before start");

  const std::vector<std::uint64_t> active_seeds =
      req.seeds.empty() ? std::vector<std::uint64_t>{req.seed} : req.seeds;
  const int batch_size = static_cast<int>(active_seeds.size());

  if (req.width <= 0 || req.height <= 0 || (req.width % 16) != 0 ||
      (req.height % 16) != 0) {
    throw std::invalid_argument(
        "FLUX.3 Klein I2I requires positive width and height divisible by 16");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("FLUX.3 Klein I2I requires steps > 0");
  }
  if (!std::isfinite(req.denoise) || req.denoise <= 0.0F ||
      req.denoise > 1.0F) {
    throw std::invalid_argument("FLUX.3 Klein I2I requires denoise in (0, 1]");
  }
  if (req.ref_images.empty()) {
    throw std::invalid_argument(
        "FLUX.3 Klein I2I requires at least one reference image");
  }
  for (const auto &ri : req.ref_images) {
    validate_image(ri, "reference_image");
  }
  const bool need_sdedit = req.denoise <= 0.9999F;
  if (need_sdedit && !req.reuse_first_ref_as_init) {
    validate_image(req.init_image, "init_image");
    if (req.init_image.width != req.width ||
        req.init_image.height != req.height) {
      throw std::invalid_argument(
          "FLUX.3 Klein I2I init_image dimensions must match output size");
    }
  }
  const int txt_len = static_cast<int>(req.token_ids.size());
  if (txt_len <= 0) {
    throw std::invalid_argument(
        "FLUX.3 Klein I2I requires non-empty token_ids");
  }
  const int valid_len =
      (req.valid_len > 0 && req.valid_len <= txt_len) ? req.valid_len : txt_len;

  const int lat_h = req.height / 16;
  const int lat_w = req.width / 16;
  const std::size_t latent_elems =
      128ULL * static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);

  gpu::DeviceGuard guard(dev_);
  I2ITimings timings;

  // ==========================================================================
  // Stage 0: FLUX.2 VAE Encode (reference images -> image_cond latents)
  // ==========================================================================
  emit_progress(on_progress, "vae_encode", 0, req.steps, 0.0, t_total0, 0.02, 0,
                batch_size);
  std::vector<gpu::DeviceBuffer<float>> ref_latents;
  std::vector<std::pair<int, int>> ref_lat_shapes;
  gpu::DeviceBuffer<float> init_latent;
  {
    NvtxScope nvtx("stage0_flux2_vae_encode");
    std::unique_ptr<models::Flux2VAE> local_vae;
    models::Flux2VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Flux2VAE>(
          dev_, stream_.get(), cfg_.vae_path, 1.0e-4F, std::nullopt,
          /*load_encoder=*/true);
      timings.load_vae_ms += elapsed_ms(t0, Clock::now());
      vae_ptr = local_vae.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after Flux2VAE encode load");

    const auto t_enc0 = Clock::now();
    ref_latents.reserve(req.ref_images.size());
    ref_lat_shapes.reserve(req.ref_images.size());
    for (const auto &img : req.ref_images) {
      check_cancel_i2i(stream_, is_cancelled, "during Flux2VAE ref encode");
      ref_latents.push_back(vae_ptr->encode_tiled_from_rgb_u8(
          blas_.get(), stream_.get(), img.rgb_u8.data(), img.height, img.width,
          req.vae_tile_size, req.vae_tile_overlap, is_cancelled));
      ref_lat_shapes.emplace_back(img.height / 16, img.width / 16);
    }
    if (need_sdedit) {
      if (req.reuse_first_ref_as_init && ref_lat_shapes[0].first == lat_h &&
          ref_lat_shapes[0].second == lat_w) {
        init_latent = gpu::DeviceBuffer<float>(dev_, ref_latents[0].size());
        gpu::check_cuda(
            cudaMemcpyAsync(init_latent.data(), ref_latents[0].data(),
                            init_latent.bytes(), cudaMemcpyDeviceToDevice,
                            stream_.get()),
            "Clone ref_latent[0] to init_latent");
        stream_.synchronize();
      } else {
        init_latent = vae_ptr->encode_tiled_from_rgb_u8(
            blas_.get(), stream_.get(), req.init_image.rgb_u8.data(),
            req.init_image.height, req.init_image.width, req.vae_tile_size,
            req.vae_tile_overlap, is_cancelled);
      }
    }
    timings.vae_encode_ms = elapsed_ms(t_enc0, Clock::now());
  }
  check_cancel_i2i(stream_, is_cancelled, "after VAE encode");

  // ==========================================================================
  // Stage 1: Qwen3-VL-4B text encoding (8 layer taps -> [txt_len, 20480] BF16)
  // ==========================================================================
  emit_progress(on_progress, "text_encode", 0, req.steps,
                timings.vae_encode_ms, t_total0, 0.06, 0, batch_size);
  gpu::DeviceBuffer<__nv_bfloat16> qwen_taps;
  {
    NvtxScope nvtx("stage1_qwen3vl");
    const auto t_cache0 = Clock::now();
    const models::PromptCacheKey key{req.token_ids, 0, valid_len};
    if (prompt_cache_.try_fetch(key, dev_, stream_.get(), qwen_taps)) {
      timings.encode_text_ms = elapsed_ms(t_cache0, Clock::now());
    } else {
      std::unique_ptr<models::Qwen3VLEncoder> local_qwen;
      models::Qwen3VLEncoder *qwen_ptr = qwen_.get();
      if (qwen_ptr == nullptr) {
        const auto t0 = Clock::now();
        local_qwen = std::make_unique<models::Qwen3VLEncoder>(
            dev_, stream_.get(), cfg_.qwen3vl_path, flux3_qwen3vl_config());
        timings.load_text_ms = elapsed_ms(t0, Clock::now());
        qwen_ptr = local_qwen.get();
      }
      check_cancel_i2i(stream_, is_cancelled, "after Qwen3-VL load");
      const auto t_enc0 = Clock::now();
      qwen_taps = qwen_ptr->encode(stream_.get(), req.token_ids,
                                   /*strip_prefix=*/0, valid_len);
      prompt_cache_.store(key, stream_.get(), qwen_taps);
      timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());
    }
  }
  check_cancel_i2i(stream_, is_cancelled, "after text encode");
  emit_progress(on_progress, "prepare_cond", 0, req.steps,
                timings.encode_text_ms, t_total0, 0.10, 0, batch_size);

  // ==========================================================================
  // Stage 2: Flux3DiT (image + image_cond + txt) + Single Static CUDA Graph
  // ==========================================================================
  gpu::DeviceBuffer<float> latent(dev_, latent_elems);
  std::vector<std::vector<float>> finished_latents;
  if (batch_size > 1) {
    finished_latents.resize(static_cast<std::size_t>(batch_size));
  }
  {
    NvtxScope nvtx("stage2_flux3_dit_i2i");
    std::unique_ptr<models::Flux3DiT> local_dit;
    models::Flux3DiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_dit = std::make_unique<models::Flux3DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path,
          flux3_i2i_dit_config());
      timings.load_dit_ms = elapsed_ms(t0, Clock::now());
      dit_ptr = local_dit.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after Flux3DiT load");

    std::vector<models::Flux3RefLatentView> ref_views;
    ref_views.reserve(ref_latents.size());
    for (std::size_t i = 0; i < ref_latents.size(); ++i) {
      ref_views.push_back(models::Flux3RefLatentView{
          ref_latents[i].data(), ref_lat_shapes[i].first,
          ref_lat_shapes[i].second});
    }

    const auto t_prep0 = Clock::now();
    auto cond = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_taps.data(), txt_len, lat_h, lat_w,
        ref_views);
    qwen_taps.reset();
    ref_latents.clear();

    auto ws = dit_ptr->allocate_workspace(txt_len, lat_h, lat_w,
                                          cond.ref_tokens);
    gpu::DeviceBuffer<float> velocity(dev_, latent_elems);
    gpu::DeviceBuffer<float> d_step_params(dev_, 4);
    gpu::PinnedBuffer<float> h_step_params(4);
    stream_.synchronize();
    timings.prepare_cond_ms = elapsed_ms(t_prep0, Clock::now());

    const std::vector<float> sigmas =
        compute_flux3_sigmas_denoise(req.steps, req.alpha, req.denoise);

    const bool has_kernel_timeout = gpu::device_has_kernel_timeout(dev_);
    bool use_graph = req.use_cuda_graph && (req.steps >= 2 || batch_size >= 2);

    auto upload_step_params = [&](int step_idx) {
      const float sigma = sigmas[static_cast<std::size_t>(step_idx)];
      const float target = sigmas[static_cast<std::size_t>(step_idx + 1)];
      h_step_params.data()[0] = sigma * 1000.0F;
      h_step_params.data()[1] = target * 1000.0F;
      h_step_params.data()[2] = 0.0F;
      h_step_params.data()[3] = target - sigma;
      gpu::check_cuda(
          cudaMemcpyAsync(d_step_params.data(), h_step_params.data(),
                          4U * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload FLUX.3 I2I step params");
    };

    auto run_step_ops = [&]() {
      dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent.data(),
                                d_step_params.data(), cond, ws,
                                velocity.data());
      gpu::flow_euler_step_ptr(stream_.get(), latent.data(),
                                   velocity.data(), latent_elems,
                                   d_step_params.data() + 3);
    };

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    struct GraphGuard {
      cudaGraph_t &g;
      cudaGraphExec_t &ge;
      ~GraphGuard() {
        if (ge != nullptr) cudaGraphExecDestroy(ge);
        if (g != nullptr) cudaGraphDestroy(g);
      }
    } graph_guard{graph, graph_exec};

    const int total_denoise_steps = batch_size * req.steps;
    const auto t_den0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel_i2i(stream_, is_cancelled, "before batch item denoise");
      const std::uint64_t cur_seed =
          active_seeds[static_cast<std::size_t>(bi)];
      if (need_sdedit) {
        gpu::check_cuda(
            cudaMemcpyAsync(latent.data(), init_latent.data(), latent.bytes(),
                            cudaMemcpyDeviceToDevice, stream_.get()),
            "Copy FLUX.3 init_latent");
        gpu::fill_seeded_normal(stream_.get(), velocity.data(), latent_elems,
                                cur_seed);
        gpu::flow_init_sdedit(stream_.get(), latent.data(), velocity.data(),
                              latent_elems, sigmas[0]);
      } else {
        gpu::fill_seeded_normal(stream_.get(), latent.data(), latent_elems,
                                cur_seed);
      }
      stream_.synchronize();

      for (int s = 0; s < req.steps; ++s) {
        check_cancel_i2i(stream_, is_cancelled, "during denoise");
        const auto ts0 = Clock::now();
        upload_step_params(s);

        const bool warmup_step = (bi == 0 && s == 0);
        if (warmup_step || !use_graph) {
          run_step_ops();
          stream_.synchronize();
        } else {
          if (graph_exec == nullptr) {
            const auto tc0 = Clock::now();
            gpu::check_cuda(
                cudaStreamBeginCapture(stream_.get(),
                                       cudaStreamCaptureModeThreadLocal),
                "Begin FLUX.3 I2I CUDA Graph capture");
            run_step_ops();
            gpu::check_cuda(cudaStreamEndCapture(stream_.get(), &graph),
                            "End FLUX.3 I2I CUDA Graph capture");
            gpu::check_cuda(
                cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
                "Instantiate FLUX.3 I2I CUDA Graph");
            timings.graph_capture_ms = elapsed_ms(tc0, Clock::now());
          }
          gpu::check_cuda(cudaGraphLaunch(graph_exec, stream_.get()),
                          "Launch FLUX.3 I2I CUDA Graph");
          stream_.synchronize();
        }

        const double step_ms = elapsed_ms(ts0, Clock::now());
        if (warmup_step && use_graph && has_kernel_timeout &&
            step_ms >= gpu::KERNEL_TIMEOUT_CUDA_GRAPH_MAX_MS) {
          use_graph = false;
        }
        const int done_steps = bi * req.steps + s + 1;
        const double prog =
            0.12 + 0.80 * (static_cast<double>(done_steps) /
                           static_cast<double>(total_denoise_steps));
        emit_progress(on_progress, "denoise", s + 1, req.steps, step_ms,
                      t_total0, prog, bi, batch_size);
      }

      if (batch_size > 1) {
        auto &dst = finished_latents[static_cast<std::size_t>(bi)];
        dst.resize(latent_elems);
        gpu::check_cuda(
            cudaMemcpyAsync(dst.data(), latent.data(), latent.bytes(),
                            cudaMemcpyDeviceToHost, stream_.get()),
            "Copy finished FLUX.3 I2I latent to host");
        stream_.synchronize();
      }
    }
    timings.denoise_ms = elapsed_ms(t_den0, Clock::now());
  }
  init_latent.reset();

  check_cancel_i2i(stream_, is_cancelled, "after denoise");

  // ==========================================================================
  // Stage 3: FLUX.2 VAE tiled decode -> [H, W, 3] RGB8
  // ==========================================================================
  std::vector<std::uint8_t> first_rgb;
  {
    NvtxScope nvtx("stage3_flux2_vae_decode");
    std::unique_ptr<models::Flux2VAE> local_vae;
    models::Flux2VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Flux2VAE>(dev_, stream_.get(),
                                                     cfg_.vae_path);
      timings.load_vae_ms += elapsed_ms(t0, Clock::now());
      vae_ptr = local_vae.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after Flux2VAE decode load");
    const auto t_dec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel_i2i(stream_, is_cancelled, "before Flux2VAE item decode");
      const double frac =
          0.93 + 0.06 * (static_cast<double>(bi) /
                         static_cast<double>(batch_size));
      emit_progress(on_progress, "vae_decode", bi + 1, batch_size, 0.0,
                    t_total0, frac, bi, batch_size);
      if (batch_size > 1) {
        const auto &src = finished_latents[static_cast<std::size_t>(bi)];
        gpu::check_cuda(
            cudaMemcpyAsync(latent.data(), src.data(), latent.bytes(),
                            cudaMemcpyHostToDevice, stream_.get()),
            "Upload FLUX.3 I2I latent for VAE decode");
        stream_.synchronize();
      }
      auto rgb = vae_ptr->decode_tiled_to_rgb_u8(
          blas_.get(), stream_.get(), latent.data(), lat_h, lat_w,
          req.vae_tile_size, req.vae_tile_overlap, is_cancelled);
      if (on_image) {
        on_image(bi, active_seeds[static_cast<std::size_t>(bi)], req.width,
                 req.height, std::move(rgb));
      } else if (bi == 0) {
        first_rgb = std::move(rgb);
      }
    }
    timings.vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }

  timings.total_ms = elapsed_ms(t_total0, Clock::now());
  emit_progress(on_progress, "vae_decode", batch_size, batch_size,
                timings.vae_decode_ms, t_total0, 1.0, batch_size - 1,
                batch_size);

  I2IResult result;
  result.width = req.width;
  result.height = req.height;
  result.rgb_u8 = std::move(first_rgb);
  result.timings = timings;
  return result;
}

} // namespace mdit::recipes::flux3_klein
