#include "models/flux3_dit.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit/flux3.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <stdexcept>

namespace mdit::models {
namespace {

void bf16_linear_add(cublasHandle_t blas, cudaStream_t stream,
                     const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                     __nv_bfloat16 *output, int rows, int in_features,
                     int out_features) {
  gpu::check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream");
  const float alpha = 1.0F;
  const float beta = 1.0F;
  gpu::check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_features,
                                 rows, in_features, &alpha, weights,
                                 CUDA_R_16BF, in_features, input, CUDA_R_16BF,
                                 in_features, &beta, output, CUDA_R_16BF,
                                 out_features, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "BF16 linear accumulate GEMM");
}

// Normalize ComfyUI / Diffusers / native FLUX.3 Klein LoRA base key to
// canonical flux3_image_klein_nvfp4 base key (without ".weight").
std::string normalize_flux3_lora_key(const std::string &raw_base) {
  std::string k = raw_base;
  if (k.starts_with("diffusion_model.")) {
    k.erase(0, 16);
  } else if (k.starts_with("transformer.")) {
    k.erase(0, 12);
  } else if (k.starts_with("model.")) {
    k.erase(0, 6);
  }

  if (k.starts_with("single_transformer_blocks.")) {
    k.replace(0, 26, "single_blocks.");
  }

  if (k.ends_with(".attn.to_q")) {
    k.replace(k.size() - 10, 10, ".q_proj");
  } else if (k.ends_with(".attn.to_k")) {
    k.replace(k.size() - 10, 10, ".k_proj");
  } else if (k.ends_with(".attn.to_v")) {
    k.replace(k.size() - 10, 10, ".v_proj");
  } else if (k.ends_with(".attn.to_out.0")) {
    k.replace(k.size() - 14, 14, ".attn_out");
  } else if (k.ends_with(".attn.to_out")) {
    k.replace(k.size() - 12, 12, ".attn_out");
  } else if (k.ends_with(".to_q")) {
    k.replace(k.size() - 5, 5, ".q_proj");
  } else if (k.ends_with(".to_k")) {
    k.replace(k.size() - 5, 5, ".k_proj");
  } else if (k.ends_with(".to_v")) {
    k.replace(k.size() - 5, 5, ".v_proj");
  } else if (k.ends_with(".to_out.0")) {
    k.replace(k.size() - 9, 9, ".attn_out");
  } else if (k.ends_with(".to_out")) {
    k.replace(k.size() - 7, 7, ".attn_out");
  } else if (k.ends_with(".ff.net.0.proj")) {
    k.replace(k.size() - 14, 14, ".mlp_in");
  } else if (k.ends_with(".mlp.in_proj")) {
    k.replace(k.size() - 12, 12, ".mlp_in");
  } else if (k.ends_with(".ff.net.2")) {
    k.replace(k.size() - 9, 9, ".mlp_out");
  } else if (k.ends_with(".mlp.out_proj")) {
    k.replace(k.size() - 13, 13, ".mlp_out");
  }
  return k;
}

} // namespace

Flux3DiT::BlockWeights Flux3DiT::load_block(cublasHandle_t blas,
                                            cudaStream_t stream,
                                            const SafeTensorsFile &st,
                                            const std::string &prefix,
                                            const LoraIndex *loras,
                                            WeightLoadScratch &scratch) {
  BlockWeights blk;
  blk.q_norm = load_bf16_tensor(dev_, stream, st, prefix + ".norm.query_norm.scale");
  blk.k_norm = load_bf16_tensor(dev_, stream, st, prefix + ".norm.key_norm.scale");
  total_weight_bytes_ += blk.q_norm.bytes() + blk.k_norm.bytes();

  blk.is_nvfp4 = st.has(prefix + ".q_proj.weight_scale");
  if (blk.is_nvfp4) {
    // SM120: Hybrid W4A4/W4A8-FP8; SM89: W4A8-FP8; SM86: W4A8-INT8.
    const gpu::Nvfp4LinearMode main_mode = policy_.nvfp4_smooth_mode;
    constexpr gpu::Nvfp4LinearMode out_mode = gpu::Nvfp4LinearMode::W4A8;
    const int H = cfg_.hidden_size;
    const int M = cfg_.mlp_hidden_dim;
    blk.w_q = load_nvfp4_linear(dev_, blas, stream, st, prefix + ".q_proj",
                                nullptr, main_mode, scratch);
    blk.w_k = load_nvfp4_linear(dev_, blas, stream, st, prefix + ".k_proj",
                                nullptr, main_mode, scratch);
    blk.w_v = load_nvfp4_linear(dev_, blas, stream, st, prefix + ".v_proj",
                                nullptr, main_mode, scratch);
    blk.w_mlp_in = load_nvfp4_linear(dev_, blas, stream, st,
                                     prefix + ".mlp_in", nullptr, main_mode,
                                     scratch);
    blk.w_attn_out = load_nvfp4_linear(dev_, blas, stream, st,
                                       prefix + ".attn_out", nullptr, out_mode,
                                       scratch);
    blk.w_mlp_out = load_nvfp4_linear(dev_, blas, stream, st,
                                      prefix + ".mlp_out", nullptr, out_mode,
                                      scratch);

    // Independent balanced LoRA bypasses matched to each base layer's mode
    // so LoRA-B fuses directly into the Base GEMM K-loop (zero RMW HBM traffic).
    blk.lora_qkv_mlp = load_nvfp4_lora_group4(
        dev_, stream,
        {prefix + ".q_proj", prefix + ".k_proj", prefix + ".v_proj",
         prefix + ".mlp_in"},
        H, {H, H, H, 2 * M}, {main_mode, main_mode, main_mode, main_mode},
        loras, scratch);
    blk.lora_attn_out = load_nvfp4_lora_layer(
        dev_, stream, prefix + ".attn_out", H, H, out_mode, loras, scratch);
    blk.lora_mlp_out = load_nvfp4_lora_layer(
        dev_, stream, prefix + ".mlp_out", M, H, out_mode, loras, scratch);
    max_lora_rank_ =
        std::max({max_lora_rank_, blk.lora_qkv_mlp.padded_rank,
                  blk.lora_attn_out.padded_rank, blk.lora_mlp_out.padded_rank});

    total_weight_bytes_ += blk.w_q.allocated_bytes() +
                           blk.w_k.allocated_bytes() +
                           blk.w_v.allocated_bytes() +
                           blk.w_mlp_in.allocated_bytes() +
                           blk.w_attn_out.allocated_bytes() +
                           blk.w_mlp_out.allocated_bytes() +
                           blk.lora_qkv_mlp.allocated_bytes() +
                           blk.lora_attn_out.allocated_bytes() +
                           blk.lora_mlp_out.allocated_bytes();
  } else {
    blk.bf16_q = load_bf16_linear_with_loras(dev_, blas, stream, st,
                                             prefix + ".q_proj", loras, scratch);
    blk.bf16_k = load_bf16_linear_with_loras(dev_, blas, stream, st,
                                             prefix + ".k_proj", loras, scratch);
    blk.bf16_v = load_bf16_linear_with_loras(dev_, blas, stream, st,
                                             prefix + ".v_proj", loras, scratch);
    blk.bf16_mlp_in = load_bf16_linear_with_loras(
        dev_, blas, stream, st, prefix + ".mlp_in", loras, scratch);
    blk.bf16_attn_out = load_bf16_linear_with_loras(
        dev_, blas, stream, st, prefix + ".attn_out", loras, scratch);
    blk.bf16_mlp_out = load_bf16_linear_with_loras(
        dev_, blas, stream, st, prefix + ".mlp_out", loras, scratch);
    total_weight_bytes_ += blk.bf16_q.bytes() + blk.bf16_k.bytes() +
                           blk.bf16_v.bytes() + blk.bf16_mlp_in.bytes() +
                           blk.bf16_attn_out.bytes() + blk.bf16_mlp_out.bytes();
  }
  return blk;
}

Flux3DiT::Flux3DiT(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
                   const std::string &safetensors_path, Flux3DiTConfig cfg,
                   const std::vector<LoraSpec> &loras)
    : dev_(dev), cfg_(cfg), arch_(gpu::query_device_arch(dev)),
      policy_(gpu::arch_precision_policy(arch_)) {
  SafeTensorsFile st(safetensors_path);
  LoraIndex lora_index(loras, normalize_flux3_lora_key);
  const LoraIndex *lptr = lora_index.empty() ? nullptr : &lora_index;
  WeightLoadScratch scratch;

  cfg_.flow_map = st.has("ref_time_in.in_layer.weight");

  auto load_lin = [&](const std::string &base_key) {
    auto buf = load_bf16_linear_with_loras(dev_, blas, stream, st, base_key,
                                           lptr, scratch);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };

  emb_in_image_ = load_lin("emb_in.image");
  txt_in_ = load_lin("txt_in");
  time_in_w0_ = load_lin("time_in.in_layer");
  time_in_w1_ = load_lin("time_in.out_layer");
  if (cfg_.flow_map) {
    ref_time_in_w0_ = load_lin("ref_time_in.in_layer");
    ref_time_in_w1_ = load_lin("ref_time_in.out_layer");
  }
  early_mod_img_lin_ = load_lin("early_stream_modulations.image.lin");
  early_mod_txt_lin_ = load_lin("early_stream_modulations.txt.lin");
  single_mod_img_lin_ = load_lin("single_stream_modulations.image.lin");
  single_mod_txt_lin_ = load_lin("single_stream_modulations.txt.lin");
  final_mod_lin_ = load_lin("final_layer.image.adaLN_modulation.1");
  final_linear_ = load_lin("final_layer.image.linear");

  img_early_blocks_.reserve(static_cast<std::size_t>(cfg_.depth));
  for (int i = 0; i < cfg_.depth; ++i) {
    img_early_blocks_.push_back(load_block(
        blas, stream, st, "content_mode_blocks.image." + std::to_string(i),
        lptr, scratch));
  }

  if (cfg_.load_image_cond) {
    emb_in_image_cond_ = load_lin("emb_in.image_cond");
    early_mod_cond_lin_ = load_lin("early_stream_modulations.image_cond.lin");
    single_mod_cond_lin_ = load_lin("single_stream_modulations.image_cond.lin");
    img_cond_early_blocks_.reserve(static_cast<std::size_t>(cfg_.depth));
    for (int i = 0; i < cfg_.depth; ++i) {
      img_cond_early_blocks_.push_back(load_block(
          blas, stream, st,
          "content_mode_blocks.image_cond." + std::to_string(i), lptr,
          scratch));
    }
  }

  txt_early_blocks_.reserve(static_cast<std::size_t>(cfg_.depth));
  for (int i = 0; i < cfg_.depth; ++i) {
    txt_early_blocks_.push_back(load_block(
        blas, stream, st, "txt_mode_blocks." + std::to_string(i), lptr,
        scratch));
  }

  single_blocks_.reserve(static_cast<std::size_t>(cfg_.depth_single_blocks));
  for (int i = 0; i < cfg_.depth_single_blocks; ++i) {
    single_blocks_.push_back(load_block(
        blas, stream, st, "single_blocks." + std::to_string(i), lptr,
        scratch));
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux3DiT weight load");
}

Flux3DiTWorkspace Flux3DiT::allocate_workspace(int max_txt_len, int lat_h,
                                               int lat_w,
                                               int max_ref_tokens,
                                               int max_batch_size) const {
  if (max_batch_size <= 0) {
    throw std::invalid_argument("Flux3DiT requires max_batch_size >= 1");
  }
  Flux3DiTWorkspace ws;
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + max_ref_tokens + max_txt_len;
  const int total_rows = total_tokens * max_batch_size;
  const int H = cfg_.hidden_size;
  const int M = cfg_.mlp_hidden_dim;

  ws.max_txt_len = max_txt_len;
  ws.max_img_tokens = img_tokens;
  ws.max_total_tokens = total_tokens;
  ws.max_batch_size = max_batch_size;

  ws.joint = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_rows) * H);
  ws.out_buf = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_rows) * H);
  ws.x_mod_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_rows) * H);
  ws.attn_out_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_rows) * H);
  ws.lat_io = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(img_tokens) * cfg_.in_channels);

  // Attention phase layout inside shared_scratch: q, k, v, k_fp8, k_sc, v_fp8_t, v_sc
  const std::size_t qkv_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_rows) * H * sizeof(__nv_bfloat16));
  const std::size_t k_fp8_b = gpu::align_up_256(
      gpu::AttentionWorkspace::k_fp8_bytes(max_batch_size, total_tokens,
                                           cfg_.num_heads));
  const std::size_t k_sc_b = gpu::align_up_256(
      gpu::AttentionWorkspace::k_sc_bytes(max_batch_size, total_tokens,
                                          cfg_.num_heads));
  const std::size_t v_fp8_b = gpu::align_up_256(
      gpu::AttentionWorkspace::v_fp8_t_bytes(max_batch_size, total_tokens,
                                             cfg_.num_heads));
  const std::size_t v_sc_b = gpu::align_up_256(
      gpu::AttentionWorkspace::v_sc_bytes(max_batch_size, total_tokens,
                                          cfg_.num_heads, arch_));
  const std::size_t attn_scratch_bytes =
      3U * qkv_bytes + k_fp8_b + k_sc_b + v_fp8_b + v_sc_b;

  // MLP phase layout inside shared_scratch: mlp_in_bf16 [total_rows, 2*M] + mlp_act_bf16 [total_rows, M]
  const std::size_t mlp_in_b = gpu::align_up_256(
      static_cast<std::size_t>(total_rows) * (2U * M) * sizeof(__nv_bfloat16));
  const std::size_t mlp_act_b = gpu::align_up_256(
      static_cast<std::size_t>(total_rows) * M * sizeof(__nv_bfloat16));
  const std::size_t mlp_scratch_bytes = mlp_in_b + mlp_act_b;

  ws.shared_scratch = gpu::DeviceBuffer<std::byte>(
      dev_, std::max(attn_scratch_bytes, mlp_scratch_bytes));
  std::byte *base = ws.shared_scratch.data();

  std::byte *p = base;
  ws.q_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  p += qkv_bytes;
  ws.k_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  p += qkv_bytes;
  ws.v_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  p += qkv_bytes;
  ws.k_fp8 = reinterpret_cast<std::uint8_t *>(p);
  p += k_fp8_b;
  ws.k_sc = reinterpret_cast<float *>(p);
  p += k_sc_b;
  ws.v_fp8_t = reinterpret_cast<std::uint8_t *>(p);
  p += v_fp8_b;
  ws.v_sc = reinterpret_cast<float *>(p);

  ws.mlp_in_bf16 = reinterpret_cast<__nv_bfloat16 *>(base);
  ws.mlp_act_bf16 = reinterpret_cast<__nv_bfloat16 *>(base + mlp_in_b);

  ws.act_hidden = gpu::allocate_act_scratch(
      dev_, policy_.nvfp4_smooth_act_fmt, total_rows, H);
  ws.act_out_attn = gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt,
                                              total_rows, H);
  ws.act_out_mlp = gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt,
                                             total_rows, M);

  if (max_lora_rank_ > 0) {
    const std::size_t max_r = static_cast<std::size_t>(max_lora_rank_);
    const std::size_t fp8_splits = policy_.is_hybrid_w4a4() ? 1U : 4U;
    if (policy_.is_hybrid_w4a4()) {
      ws.act_hidden_w4a8 = gpu::allocate_act_scratch(
          dev_, policy_.w4a8_act_fmt, total_rows, H);
    }
    ws.lora_h_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(total_rows) * 4U * max_r);
    ws.lora_h_fp8 = gpu::DeviceBuffer<std::uint8_t>(
        dev_,
        (fp8_splits * static_cast<std::size_t>(total_rows) + 128U) * max_r);
    ws.lora_h_fp8_scales = gpu::DeviceBuffer<float>(
        dev_, fp8_splits * static_cast<std::size_t>(total_rows));
    if (policy_.is_hybrid_w4a4()) {
      const std::size_t rows_even =
          (static_cast<std::size_t>(total_rows) + 1U) &
          ~static_cast<std::size_t>(1U);
      ws.lora_h_nv4_packed = gpu::DeviceBuffer<std::uint8_t>(
          dev_, 4U * static_cast<std::size_t>(total_rows) * (max_r / 2U));
      ws.lora_h_nv4_blk = gpu::DeviceBuffer<std::uint8_t>(
          dev_, 4U * (max_r / 128U) * rows_even * 8U);
      ws.lora_h_nv4_row_scales = gpu::DeviceBuffer<float>(
          dev_, 4U * static_cast<std::size_t>(total_rows));
    }
  }

  ws.t_emb = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 256);
  ws.t_hidden = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_zero = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_target = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_silu = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.early_mod_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.early_mod_cond = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.early_mod_txt = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.single_mod_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.single_mod_cond = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.single_mod_txt = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.final_mod_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 2U * H);

  ws.total_bytes = ws.joint.bytes() + ws.out_buf.bytes() + ws.x_mod_bf16.bytes() +
                   ws.attn_out_bf16.bytes() + ws.lat_io.bytes() +
                   ws.shared_scratch.bytes() +
                   ws.act_hidden.allocated_bytes() +
                   ws.act_hidden_w4a8.allocated_bytes() +
                   ws.act_out_attn.allocated_bytes() +
                   ws.act_out_mlp.allocated_bytes() +
                   ws.lora_h_bf16.bytes() + ws.lora_h_fp8.bytes() +
                   ws.lora_h_fp8_scales.bytes() + ws.lora_h_nv4_packed.bytes() +
                   ws.lora_h_nv4_blk.bytes() + ws.lora_h_nv4_row_scales.bytes() +
                   ws.t_emb.bytes() + ws.t_hidden.bytes() + ws.vec_img.bytes() +
                   ws.vec_zero.bytes() + ws.vec_target.bytes() +
                   ws.vec_silu.bytes() + ws.early_mod_img.bytes() +
                   ws.early_mod_cond.bytes() + ws.early_mod_txt.bytes() +
                   ws.single_mod_img.bytes() + ws.single_mod_cond.bytes() +
                   ws.single_mod_txt.bytes() + ws.final_mod_img.bytes();
  return ws;
}

Flux3Conditioning Flux3DiT::prepare_conditioning(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *qwen_taps,
    int txt_len, int lat_h, int lat_w,
    const std::vector<Flux3RefLatentView> &refs) const {
  Flux3Conditioning cond;
  cond.txt_len = txt_len;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;

  int ref_tokens = 0;
  for (const auto &r : refs) {
    ref_tokens += r.lat_h * r.lat_w;
  }
  cond.ref_tokens = ref_tokens;
  if (ref_tokens > 0 && !cfg_.load_image_cond) {
    throw std::runtime_error(
        "Flux3DiT was constructed with load_image_cond=false but received "
        "reference latents");
  }

  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + ref_tokens + txt_len;
  cond.txt_emb = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(txt_len) * cfg_.hidden_size);
  cond.rope_cos = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);
  cond.rope_sin = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);

  gpu::bf16_linear(blas, stream, qwen_taps, txt_in_.data(), nullptr,
                   cond.txt_emb.data(), txt_len, cfg_.txt_in_dim,
                   cfg_.hidden_size);

  if (ref_tokens == 0) {
    gpu::build_flux3_rope_tables(stream, cond.rope_cos.data(),
                                 cond.rope_sin.data(), lat_h, lat_w, txt_len,
                                 cfg_.rope_theta, cfg_.image_rope_scale);
  } else {
    cond.ref_emb = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(ref_tokens) * cfg_.hidden_size);

    // 1. Project each reference latent via emb_in.image_cond -> cond.ref_emb
    int max_ref_tok = 0;
    for (const auto &r : refs) {
      max_ref_tok = std::max(max_ref_tok, r.lat_h * r.lat_w);
    }
    gpu::DeviceBuffer<__nv_bfloat16> ref_nhwc(
        dev_, static_cast<std::size_t>(max_ref_tok) * cfg_.in_channels);
    std::size_t tok_off = 0;
    for (const auto &r : refs) {
      const int r_tok = r.lat_h * r.lat_w;
      gpu::nchw_to_nhwc(stream, r.data_nchw_f32, ref_nhwc.data(),
                                 cfg_.in_channels, r.lat_h, r.lat_w);
      gpu::bf16_linear(blas, stream, ref_nhwc.data(), emb_in_image_cond_.data(),
                       nullptr,
                       cond.ref_emb.data() + tok_off * cfg_.hidden_size, r_tok,
                       cfg_.in_channels, cfg_.hidden_size);
      tok_off += static_cast<std::size_t>(r_tok);
    }

    // 2. Build 4D RoPE segments: [image (l=0), ref_0 (l=-1), ref_1 (l=-2)..., txt]
    gpu::build_flux3_rope_image_segment(
        stream, cond.rope_cos.data(), cond.rope_sin.data(), lat_h, lat_w, 0.0F,
        cfg_.rope_theta, cfg_.image_rope_scale);
    std::size_t rope_tok_off = static_cast<std::size_t>(img_tokens);
    for (std::size_t i = 0; i < refs.size(); ++i) {
      const auto &r = refs[i];
      const int r_tok = r.lat_h * r.lat_w;
      gpu::build_flux3_rope_image_segment(
          stream, cond.rope_cos.data() + rope_tok_off * 64U,
          cond.rope_sin.data() + rope_tok_off * 64U, r.lat_h, r.lat_w,
          static_cast<float>(-1 - static_cast<int>(i)), cfg_.rope_theta,
          cfg_.image_rope_scale);
      rope_tok_off += static_cast<std::size_t>(r_tok);
    }
    gpu::build_flux3_rope_text_segment(
        stream, cond.rope_cos.data() + rope_tok_off * 64U,
        cond.rope_sin.data() + rope_tok_off * 64U, txt_len, cfg_.rope_theta);
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync Flux3DiT prepare_conditioning");
  return cond;
}

void Flux3DiT::run_block(
    cublasHandle_t blas, cudaStream_t stream, const BlockWeights &blk,
    __nv_bfloat16 *x, const __nv_bfloat16 *prev_res,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    const float *rope_cos, const float *rope_sin, int seq_len,
    Flux3DiTWorkspace &ws, int split_row2, const __nv_bfloat16 *prev_gate_c,
    const __nv_bfloat16 *scale_c, const __nv_bfloat16 *shift_c,
    int batch) const {
  const int H = cfg_.hidden_size;
  const int M = cfg_.mlp_hidden_dim;
  const int rows = seq_len * batch;
  const int span_seq_len = (batch > 1) ? seq_len : 0;
  const gpu::AttentionWorkspace attn_ws = ws.attn_ws();

  auto run_attention = [&]() {
    gpu::flash_attention_d128_qk_rope(
        ws.q_buf, ws.k_buf, ws.v_buf, blk.q_norm.data(), blk.k_norm.data(),
        rope_cos, rope_sin, cfg_.norm_eps, gpu::RopeLayout::INTERLEAVED,
        nullptr, ws.attn_out_bf16.data(), attn_ws, batch, seq_len, seq_len,
        cfg_.num_heads, cfg_.num_heads, gpu::GateMode::NONE, /*causal=*/false,
        stream);
  };

  if (!blk.is_nvfp4) {
    // Native BF16 block (first image block, all 5 text blocks, last 4 single blocks)
    gpu::layernorm_adaln_spans(
        stream, x, prev_res, prev_gate_a, prev_gate_b, scale_a, shift_a,
        split_row, scale_b, shift_b, ws.x_mod_bf16.data(), rows, H,
        cfg_.norm_eps, split_row2, prev_gate_c, scale_c, shift_c,
        span_seq_len);

    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_q.data(),
                     nullptr, ws.q_buf, rows, H, H);
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_k.data(),
                     nullptr, ws.k_buf, rows, H, H);
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_v.data(),
                     nullptr, ws.v_buf, rows, H, H);

    run_attention();

    gpu::bf16_linear(blas, stream, ws.attn_out_bf16.data(),
                     blk.bf16_attn_out.data(), nullptr, ws.out_buf.data(), rows,
                     H, H);

    // Attention scratch is now dead; run SwiGLU MLP using aliased mlp_in/mlp_act.
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_mlp_in.data(),
                     nullptr, ws.mlp_in_bf16, rows, H, 2 * M);
    gpu::swiglu_concat(stream, ws.mlp_in_bf16, ws.mlp_act_bf16, rows, M);
    bf16_linear_add(blas, stream, ws.mlp_act_bf16, blk.bf16_mlp_out.data(),
                    ws.out_buf.data(), rows, M, H);
    return;
  }

  // NVFP4 block (content_mode_blocks.image.1..4, image_cond.0..4, single_blocks.0..23):
  // SM120: Hybrid W4A4/W4A8-FP8; SM89: W4A8-FP8; SM86: W4A8-INT8.
  const gpu::Nvfp4LinearMode main_mode = policy_.nvfp4_smooth_mode;
  const gpu::ActFormat main_fmt = policy_.nvfp4_smooth_act_fmt;
  constexpr gpu::Nvfp4LinearMode out_mode = gpu::Nvfp4LinearMode::W4A8;
  const gpu::ActFormat out_fmt = policy_.w4a8_act_fmt;
  const bool hybrid = policy_.is_hybrid_w4a4();

  auto h_fp8_view = [&]() -> gpu::QuantizedActView {
    return gpu::QuantizedActView{ws.lora_h_fp8.data(), nullptr,
                                 ws.lora_h_fp8_scales.data(), true};
  };
  auto h_fp8_split_view = [&](int split_idx, int r_rows,
                              int r_cols) -> gpu::QuantizedActView {
    return gpu::QuantizedActView{
        ws.lora_h_fp8.data() +
            static_cast<std::size_t>(split_idx) * r_rows * r_cols,
        nullptr,
        ws.lora_h_fp8_scales.data() +
            static_cast<std::size_t>(split_idx) * r_rows,
        true};
  };
  auto h_nv4_view = [&](int split_idx, int r_rows,
                        int r_cols) -> gpu::QuantizedActView {
    const std::size_t rows_even =
        (static_cast<std::size_t>(r_rows) + 1U) & ~static_cast<std::size_t>(1U);
    const std::size_t k128 = static_cast<std::size_t>(r_cols / 128);
    return gpu::QuantizedActView{
        ws.lora_h_nv4_packed.data() +
            static_cast<std::size_t>(split_idx) * r_rows * (r_cols / 2),
        ws.lora_h_nv4_blk.data() +
            static_cast<std::size_t>(split_idx) * k128 * rows_even * 8U,
        ws.lora_h_nv4_row_scales.data() +
            static_cast<std::size_t>(split_idx) * r_rows};
  };

  if (hybrid && !blk.lora_qkv_mlp.empty()) {
    // SM120 with Q/K/V/MLP-in LoRA: single-pass dual NVFP4 (base W4A4) + FP8 (LoRA-A W4A8).
    gpu::fused_layernorm_adaln_quant_spans_dual(
        stream, x, prev_res, prev_gate_a, prev_gate_b, scale_a, shift_a,
        split_row, scale_b, shift_b, ws.act_hidden.view(),
        ws.act_hidden_w4a8.view(), rows, H, cfg_.norm_eps, split_row2,
        prev_gate_c, scale_c, shift_c, span_seq_len);
  } else {
    gpu::fused_layernorm_adaln_quant_spans(
        stream, main_fmt, x, prev_res, prev_gate_a, prev_gate_b, scale_a,
        shift_a, split_row, scale_b, shift_b, ws.act_hidden.view(), rows, H,
        cfg_.norm_eps, split_row2, prev_gate_c, scale_c, shift_c,
        span_seq_len);
  }

  const gpu::QuantizedActView x_act = ws.act_hidden.view();

  if (!blk.lora_qkv_mlp.empty()) {
    const int R = blk.lora_qkv_mlp.padded_rank;
    const gpu::QuantizedActView x_lora_act =
        hybrid ? ws.act_hidden_w4a8.view() : x_act;
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream, out_mode, x_lora_act, blk.lora_qkv_mlp.a_fused, nullptr,
          ws.lora_h_bf16.data(), rows, H, 4 * R);
    });
    if (hybrid) {
      gpu::split_quantize_rows_nvfp4(
          stream, ws.lora_h_bf16.data(), ws.lora_h_nv4_packed.data(),
          ws.lora_h_nv4_blk.data(), ws.lora_h_nv4_row_scales.data(), rows, 4,
          0, 4, R);
    } else {
      gpu::split_quantize_rows_w4a8(stream, out_fmt, ws.lora_h_bf16.data(),
                                    ws.lora_h_fp8.data(),
                                    ws.lora_h_fp8_scales.data(), rows, 4, 0, 4,
                                    R);
    }
    auto h_split = [&](int idx) -> gpu::QuantizedActView {
      return hybrid ? h_nv4_view(idx, rows, R) : h_fp8_split_view(idx, rows, R);
    };
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      using Ops = gpu::Nvfp4ArchOps<ARCH>;
      if (blk.lora_qkv_mlp.active[0]) {
        Ops::linear_prequantized_with_lora(stream, main_mode, x_act, blk.w_q,
                                           h_split(0), blk.lora_qkv_mlp.b[0], R,
                                           ws.q_buf, rows, H, H);
      } else {
        Ops::linear_prequantized(stream, main_mode, x_act, blk.w_q, nullptr,
                                 ws.q_buf, rows, H, H);
      }
      if (blk.lora_qkv_mlp.active[1]) {
        Ops::linear_prequantized_with_lora(stream, main_mode, x_act, blk.w_k,
                                           h_split(1), blk.lora_qkv_mlp.b[1], R,
                                           ws.k_buf, rows, H, H);
      } else {
        Ops::linear_prequantized(stream, main_mode, x_act, blk.w_k, nullptr,
                                 ws.k_buf, rows, H, H);
      }
      if (blk.lora_qkv_mlp.active[2]) {
        Ops::linear_prequantized_with_lora(stream, main_mode, x_act, blk.w_v,
                                           h_split(2), blk.lora_qkv_mlp.b[2], R,
                                           ws.v_buf, rows, H, H);
      } else {
        Ops::linear_prequantized(stream, main_mode, x_act, blk.w_v, nullptr,
                                 ws.v_buf, rows, H, H);
      }
    });
  } else {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      using Ops = gpu::Nvfp4ArchOps<ARCH>;
      Ops::linear_prequantized(stream, main_mode, x_act, blk.w_q, nullptr,
                               ws.q_buf, rows, H, H);
      Ops::linear_prequantized(stream, main_mode, x_act, blk.w_k, nullptr,
                               ws.k_buf, rows, H, H);
      Ops::linear_prequantized(stream, main_mode, x_act, blk.w_v, nullptr,
                               ws.v_buf, rows, H, H);
    });
  }

  run_attention();

  // Attention scratch (q/k/v) is now dead, while lora_qkv_mlp split 3 is still
  // intact in ws.lora_h_{nv4,fp8}. Compute w_mlp_in before lora_attn_out
  // reuses ws.lora_h_{bf16,fp8}.
  bool fused_mlp = false;
  gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
    using Ops = gpu::Nvfp4ArchOps<ARCH>;
    if (!blk.lora_qkv_mlp.active[3] && out_fmt == gpu::ActFormat::FP8 &&
        Ops::linear_prequantized_swiglu(
            stream, main_mode, x_act, blk.w_mlp_in, ws.mlp_act_bf16,
            ws.act_out_mlp.view().row_scales, rows, H, M)) {
      fused_mlp = true;
    } else if (blk.lora_qkv_mlp.active[3]) {
      const int R = blk.lora_qkv_mlp.padded_rank;
      const gpu::QuantizedActView h3 =
          hybrid ? h_nv4_view(3, rows, R) : h_fp8_split_view(3, rows, R);
      Ops::linear_prequantized_with_lora(stream, main_mode, x_act, blk.w_mlp_in,
                                         h3, blk.lora_qkv_mlp.b[3], R,
                                         ws.mlp_in_bf16, rows, H, 2 * M);
    } else {
      Ops::linear_prequantized(stream, main_mode, x_act, blk.w_mlp_in, nullptr,
                               ws.mlp_in_bf16, rows, H, 2 * M);
    }
  });

  const gpu::QuantizedActView attn_act = ws.act_out_attn.view();
  gpu::quantize_rows(stream, out_fmt, ws.attn_out_bf16.data(), attn_act,
                     rows, H);

  if (!blk.lora_attn_out.empty()) {
    const int R = blk.lora_attn_out.padded_rank;
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream, out_mode, attn_act, blk.lora_attn_out.a, nullptr,
          ws.lora_h_bf16.data(), rows, H, R);
    });
    gpu::split_quantize_rows_w4a8(stream, out_fmt, ws.lora_h_bf16.data(),
                                  ws.lora_h_fp8.data(),
                                  ws.lora_h_fp8_scales.data(), rows, 1, 0, 1,
                                  R);
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_with_lora(
          stream, out_mode, attn_act, blk.w_attn_out, h_fp8_view(),
          blk.lora_attn_out.b, R, ws.out_buf.data(), rows, H, H);
    });
  } else {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream, out_mode, attn_act, blk.w_attn_out, nullptr,
          ws.out_buf.data(), rows, H, H);
    });
  }

  if (fused_mlp) {
    gpu::quantize_rows_fp8_prescaled(stream, ws.mlp_act_bf16,
                                     ws.act_out_mlp.view(), rows, M);
  } else {
    gpu::fused_swiglu_quant(stream, out_fmt, ws.mlp_in_bf16,
                            ws.act_out_mlp.view(), rows, M);
  }

  gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
    using Ops = gpu::Nvfp4ArchOps<ARCH>;
    Ops::linear_prequantized_add(stream, out_mode, ws.act_out_mlp.view(),
                                 blk.w_mlp_out, ws.out_buf.data(), rows, M, H);
  });
  if (!blk.lora_mlp_out.empty()) {
    const int R = blk.lora_mlp_out.padded_rank;
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream, out_mode, ws.act_out_mlp.view(), blk.lora_mlp_out.a, nullptr,
          ws.lora_h_bf16.data(), rows, M, R);
    });
    gpu::split_quantize_rows_w4a8(stream, out_fmt, ws.lora_h_bf16.data(),
                                  ws.lora_h_fp8.data(),
                                  ws.lora_h_fp8_scales.data(), rows, 1, 0, 1,
                                  R);
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_add(
          stream, out_mode, h_fp8_view(), blk.lora_mlp_out.b, ws.out_buf.data(),
          rows, R, H);
    });
  }
}

void Flux3DiT::forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                                const float *latent_in_f32,
                                const float *d_step_params,
                                const Flux3Conditioning &cond,
                                Flux3DiTWorkspace &ws,
                                float *velocity_out_f32,
                                int batch_size) const {
  const int H = cfg_.hidden_size;
  const int img_tokens = cond.lat_h * cond.lat_w;
  const int ref_tokens = cond.ref_tokens;
  const int txt_len = cond.txt_len;
  const int total_tokens = img_tokens + ref_tokens + txt_len;

  if (batch_size <= 0 || batch_size > ws.max_batch_size ||
      total_tokens > ws.max_total_tokens || img_tokens > ws.max_img_tokens) {
    throw std::invalid_argument("Flux3DiTWorkspace too small for sequence");
  }
  const std::size_t latent_elems =
      static_cast<std::size_t>(cfg_.in_channels) * cond.lat_h * cond.lat_w;
  if (ref_tokens > 0 && img_cond_early_blocks_.empty()) {
    throw std::runtime_error(
        "Flux3DiT missing image_cond weights for I2I forward pass");
  }

  // 1. Timestep & flow-map embeddings (d_step_params: [sigma*1000, target*1000, 0.0]).
  auto run_time_mlp = [&](const float *d_t, const __nv_bfloat16 *w0,
                          const __nv_bfloat16 *w1, __nv_bfloat16 *out) {
    gpu::sinusoidal_timestep_embed_ptr(stream, d_t, ws.t_emb.data(), 256);
    gpu::bf16_linear(blas, stream, ws.t_emb.data(), w0, nullptr,
                     ws.t_hidden.data(), 1, 256, H);
    gpu::silu_inplace(stream, ws.t_hidden.data(), H);
    gpu::bf16_linear(blas, stream, ws.t_hidden.data(), w1, nullptr, out, 1, H,
                     H);
  };

  run_time_mlp(d_step_params + 0, time_in_w0_.data(), time_in_w1_.data(),
               ws.vec_img.data());
  run_time_mlp(d_step_params + 2, time_in_w0_.data(), time_in_w1_.data(),
               ws.vec_zero.data());
  if (cfg_.flow_map) {
    run_time_mlp(d_step_params + 1, ref_time_in_w0_.data(),
                 ref_time_in_w1_.data(), ws.vec_target.data());
    gpu::vec_add(stream, ws.vec_img.data(), ws.vec_target.data(),
                      ws.vec_img.data(), H);
    gpu::vec_add(stream, ws.vec_zero.data(), ws.vec_target.data(),
                      ws.vec_zero.data(), H);
  }

  // Modulations: Modulation(v) = lin(silu(v)) -> [shift, scale, gate]
  gpu::check_cuda(cudaMemcpyAsync(ws.vec_silu.data(), ws.vec_img.data(),
                                  static_cast<std::size_t>(H) *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy vec_img for silu");
  gpu::silu_inplace(stream, ws.vec_silu.data(), H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), early_mod_img_lin_.data(),
                   nullptr, ws.early_mod_img.data(), 1, H, 3 * H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), single_mod_img_lin_.data(),
                   nullptr, ws.single_mod_img.data(), 1, H, 3 * H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), final_mod_lin_.data(),
                   nullptr, ws.final_mod_img.data(), 1, H, 2 * H);

  gpu::check_cuda(cudaMemcpyAsync(ws.vec_silu.data(), ws.vec_zero.data(),
                                  static_cast<std::size_t>(H) *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy vec_zero for silu");
  gpu::silu_inplace(stream, ws.vec_silu.data(), H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), early_mod_txt_lin_.data(),
                   nullptr, ws.early_mod_txt.data(), 1, H, 3 * H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), single_mod_txt_lin_.data(),
                   nullptr, ws.single_mod_txt.data(), 1, H, 3 * H);
  if (ref_tokens > 0) {
    gpu::bf16_linear(blas, stream, ws.vec_silu.data(),
                     early_mod_cond_lin_.data(), nullptr,
                     ws.early_mod_cond.data(), 1, H, 3 * H);
    gpu::bf16_linear(blas, stream, ws.vec_silu.data(),
                     single_mod_cond_lin_.data(), nullptr,
                     ws.single_mod_cond.data(), 1, H, 3 * H);
  }

  const __nv_bfloat16 *e_img_shift = ws.early_mod_img.data();
  const __nv_bfloat16 *e_img_scale = ws.early_mod_img.data() + H;
  const __nv_bfloat16 *e_img_gate = ws.early_mod_img.data() + 2 * H;

  const __nv_bfloat16 *e_cond_shift = ws.early_mod_cond.data();
  const __nv_bfloat16 *e_cond_scale = ws.early_mod_cond.data() + H;
  const __nv_bfloat16 *e_cond_gate = ws.early_mod_cond.data() + 2 * H;

  const __nv_bfloat16 *e_txt_shift = ws.early_mod_txt.data();
  const __nv_bfloat16 *e_txt_scale = ws.early_mod_txt.data() + H;
  const __nv_bfloat16 *e_txt_gate = ws.early_mod_txt.data() + 2 * H;

  const __nv_bfloat16 *s_img_shift = ws.single_mod_img.data();
  const __nv_bfloat16 *s_img_scale = ws.single_mod_img.data() + H;
  const __nv_bfloat16 *s_img_gate = ws.single_mod_img.data() + 2 * H;

  const __nv_bfloat16 *s_cond_shift = ws.single_mod_cond.data();
  const __nv_bfloat16 *s_cond_scale = ws.single_mod_cond.data() + H;
  const __nv_bfloat16 *s_cond_gate = ws.single_mod_cond.data() + 2 * H;

  const __nv_bfloat16 *s_txt_shift = ws.single_mod_txt.data();
  const __nv_bfloat16 *s_txt_scale = ws.single_mod_txt.data() + H;
  const __nv_bfloat16 *s_txt_gate = ws.single_mod_txt.data() + 2 * H;

  // Joint sequence layout per batch item: [image (0..img_tokens), image_cond (..+ref_tokens), txt (..total)]
  // Place shared early text/ref streams in the last batch item's slots so the
  // contiguous [0 .. batch_size * img_tokens) prefix never overlaps them:
  //   (B - 1) * total_tokens + img_tokens >= B * img_tokens.
  const std::size_t last_base =
      static_cast<std::size_t>(batch_size - 1) * total_tokens;
  __nv_bfloat16 *last_ref_ptr =
      ws.joint.data() + (last_base + img_tokens) * H;
  __nv_bfloat16 *last_txt_ptr =
      ws.joint.data() + (last_base + img_tokens + ref_tokens) * H;
  const float *img_rope_cos = cond.rope_cos.data();
  const float *img_rope_sin = cond.rope_sin.data();
  const float *ref_rope_cos =
      cond.rope_cos.data() + static_cast<std::size_t>(img_tokens) * 64U;
  const float *ref_rope_sin =
      cond.rope_sin.data() + static_cast<std::size_t>(img_tokens) * 64U;
  const float *txt_rope_cos =
      cond.rope_cos.data() +
      static_cast<std::size_t>(img_tokens + ref_tokens) * 64U;
  const float *txt_rope_sin =
      cond.rope_sin.data() +
      static_cast<std::size_t>(img_tokens + ref_tokens) * 64U;

  // 2. Text early stream (5 BF16 blocks, shared across batch) into last_txt_ptr.
  gpu::check_cuda(
      cudaMemcpyAsync(last_txt_ptr, cond.txt_emb.data(),
                      static_cast<std::size_t>(txt_len) * H *
                          sizeof(__nv_bfloat16),
                      cudaMemcpyDeviceToDevice, stream),
      "Seed txt early stream");
  for (int i = 0; i < cfg_.depth; ++i) {
    run_block(blas, stream, txt_early_blocks_[static_cast<std::size_t>(i)],
              last_txt_ptr, (i > 0) ? ws.out_buf.data() : nullptr,
              (i > 0) ? e_txt_gate : nullptr, nullptr, e_txt_scale, e_txt_shift,
              txt_len, nullptr, nullptr, txt_rope_cos, txt_rope_sin, txt_len,
              ws);
  }
  gpu::gated_residual_add(stream, last_txt_ptr, ws.out_buf.data(), e_txt_gate,
                               txt_len, H);

  // 2b. Reference image_cond early stream (5 NVFP4 blocks, shared across batch) into last_ref_ptr.
  if (ref_tokens > 0) {
    gpu::check_cuda(
        cudaMemcpyAsync(last_ref_ptr, cond.ref_emb.data(),
                        static_cast<std::size_t>(ref_tokens) * H *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream),
        "Seed image_cond early stream");
    for (int i = 0; i < cfg_.depth; ++i) {
      run_block(blas, stream,
                img_cond_early_blocks_[static_cast<std::size_t>(i)],
                last_ref_ptr, (i > 0) ? ws.out_buf.data() : nullptr,
                (i > 0) ? e_cond_gate : nullptr, nullptr, e_cond_scale,
                e_cond_shift, ref_tokens, nullptr, nullptr, ref_rope_cos,
                ref_rope_sin, ref_tokens, ws);
    }
    gpu::gated_residual_add(stream, last_ref_ptr, ws.out_buf.data(),
                                 e_cond_gate, ref_tokens, H);
  }

  // 3. Image input projection + batched early stream (5 blocks) into joint[0 .. B * img_tokens).
  for (int b = 0; b < batch_size; ++b) {
    gpu::nchw_to_nhwc(
        stream, latent_in_f32 + static_cast<std::size_t>(b) * latent_elems,
        ws.lat_io.data(), cfg_.in_channels, cond.lat_h, cond.lat_w);
    gpu::bf16_linear(
        blas, stream, ws.lat_io.data(), emb_in_image_.data(), nullptr,
        ws.joint.data() + static_cast<std::size_t>(b) * img_tokens * H,
        img_tokens, cfg_.in_channels, H);
  }
  for (int i = 0; i < cfg_.depth; ++i) {
    run_block(blas, stream, img_early_blocks_[static_cast<std::size_t>(i)],
              ws.joint.data(), (i > 0) ? ws.out_buf.data() : nullptr,
              (i > 0) ? e_img_gate : nullptr, nullptr, e_img_scale, e_img_shift,
              img_tokens, nullptr, nullptr, img_rope_cos, img_rope_sin,
              img_tokens, ws, -1, nullptr, nullptr, nullptr, batch_size);
  }
  gpu::gated_residual_add(stream, ws.joint.data(), ws.out_buf.data(),
                               e_img_gate, batch_size * img_tokens, H);

  // Scatter [img_b, ref, txt] into joint[b * total_tokens ..] when batch_size > 1.
  if (batch_size > 1) {
    const std::size_t img_bytes =
        static_cast<std::size_t>(img_tokens) * H * sizeof(__nv_bfloat16);
    const std::size_t ref_bytes =
        static_cast<std::size_t>(ref_tokens) * H * sizeof(__nv_bfloat16);
    const std::size_t txt_bytes =
        static_cast<std::size_t>(txt_len) * H * sizeof(__nv_bfloat16);
    gpu::check_cuda(
        cudaMemcpyAsync(ws.x_mod_bf16.data(), ws.joint.data(),
                        static_cast<std::size_t>(batch_size) * img_bytes,
                        cudaMemcpyDeviceToDevice, stream),
        "Stage batched FLUX.3 image early stream");
    for (int b = 0; b < batch_size; ++b) {
      __nv_bfloat16 *dst_b =
          ws.joint.data() + static_cast<std::size_t>(b) * total_tokens * H;
      if (b > 0) {
        gpu::check_cuda(
            cudaMemcpyAsync(
                dst_b,
                ws.x_mod_bf16.data() +
                    static_cast<std::size_t>(b) * img_tokens * H,
                img_bytes, cudaMemcpyDeviceToDevice, stream),
            "Scatter batched FLUX.3 image tokens");
      }
      if (b + 1 < batch_size) {
        if (ref_tokens > 0) {
          gpu::check_cuda(
              cudaMemcpyAsync(dst_b + static_cast<std::size_t>(img_tokens) * H,
                              last_ref_ptr, ref_bytes, cudaMemcpyDeviceToDevice,
                              stream),
              "Broadcast FLUX.3 ref early stream");
        }
        gpu::check_cuda(
            cudaMemcpyAsync(
                dst_b + static_cast<std::size_t>(img_tokens + ref_tokens) * H,
                last_txt_ptr, txt_bytes, cudaMemcpyDeviceToDevice, stream),
            "Broadcast FLUX.3 txt early stream");
      }
    }
  }

  // 4. Joint single-stream blocks (28 blocks over [B, image, (image_cond), text]).
  if (ref_tokens > 0) {
    const int split2 = img_tokens + ref_tokens;
    for (int i = 0; i < cfg_.depth_single_blocks; ++i) {
      run_block(blas, stream, single_blocks_[static_cast<std::size_t>(i)],
                ws.joint.data(), (i > 0) ? ws.out_buf.data() : nullptr,
                (i > 0) ? s_img_gate : nullptr, (i > 0) ? s_cond_gate : nullptr,
                s_img_scale, s_img_shift, img_tokens, s_cond_scale,
                s_cond_shift, cond.rope_cos.data(), cond.rope_sin.data(),
                total_tokens, ws, split2, (i > 0) ? s_txt_gate : nullptr,
                s_txt_scale, s_txt_shift, batch_size);
    }
  } else {
    for (int i = 0; i < cfg_.depth_single_blocks; ++i) {
      run_block(blas, stream, single_blocks_[static_cast<std::size_t>(i)],
                ws.joint.data(), (i > 0) ? ws.out_buf.data() : nullptr,
                (i > 0) ? s_img_gate : nullptr, (i > 0) ? s_txt_gate : nullptr,
                s_img_scale, s_img_shift, img_tokens, s_txt_scale, s_txt_shift,
                cond.rope_cos.data(), cond.rope_sin.data(), total_tokens, ws,
                -1, nullptr, nullptr, nullptr, batch_size);
    }
  }

  // 5. Final Layer (image tokens only, per batch item).
  const __nv_bfloat16 *final_shift = ws.final_mod_img.data();
  const __nv_bfloat16 *final_scale = ws.final_mod_img.data() + H;
  for (int b = 0; b < batch_size; ++b) {
    __nv_bfloat16 *img_b =
        ws.joint.data() + static_cast<std::size_t>(b) * total_tokens * H;
    const __nv_bfloat16 *out_b =
        ws.out_buf.data() + static_cast<std::size_t>(b) * total_tokens * H;
    gpu::gated_residual_add(stream, img_b, out_b, s_img_gate, img_tokens, H);
    gpu::layernorm_adaln_spans(stream, img_b, nullptr, nullptr, nullptr,
                               final_scale, final_shift, img_tokens, nullptr,
                               nullptr, ws.x_mod_bf16.data(), img_tokens, H,
                               cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), final_linear_.data(),
                     nullptr, ws.lat_io.data(), img_tokens, H,
                     cfg_.in_channels);
    gpu::nhwc_to_nchw(
        stream, ws.lat_io.data(),
        velocity_out_f32 + static_cast<std::size_t>(b) * latent_elems,
        cfg_.in_channels, cond.lat_h, cond.lat_w);
  }
}

} // namespace mdit::models
