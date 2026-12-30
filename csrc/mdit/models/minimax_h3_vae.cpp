#include "models/minimax_h3_vae.hpp"
#include "cuda/dit/common.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "cuda/vae/minimax_h3.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mdit::models {
namespace {

constexpr float IMAGENET_MEAN[3] = {0.485F, 0.456F, 0.406F};
constexpr float IMAGENET_STD[3] = {0.229F, 0.224F, 0.225F};
constexpr double TWO_PI = 6.283185307179586476925286766559;

int pad_rows_256(int rows) { return (rows + 255) & ~255; }

gpu::DeviceBuffer<float> load_vec_f32(DeviceId dev, cudaStream_t stream,
                                      const SafeTensorsFile &st,
                                      const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  const auto span = st.data(key);
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  std::vector<float> host(count);
  if (tm.dtype == TensorDType::F32) {
    std::memcpy(host.data(), span.data(), count * sizeof(float));
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const __half *>(span.data());
    for (std::size_t i = 0; i < count; ++i) {
      host[i] = __half2float(src[i]);
    }
  } else if (tm.dtype == TensorDType::BF16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(span.data());
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
      std::memcpy(&host[i], &bits, sizeof(float));
    }
  } else {
    throw std::runtime_error("Unsupported dtype for H3 Video VAE vector: " +
                             key);
  }
  gpu::DeviceBuffer<float> buf(dev, count);
  gpu::check_cuda(cudaMemcpyAsync(buf.data(), host.data(),
                                  count * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 Video VAE F32 vector");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync H3 Video VAE F32 vector upload");
  return buf;
}

struct TileSplit {
  std::vector<int> starts;
  std::vector<int> lens;
  std::vector<int> overlaps;
};

TileSplit split_tiles_1d(int input_len, int tile_size, int tile_overlap_min,
                         int vae_ratio) {
  TileSplit out;
  if (tile_size >= input_len) {
    out.starts = {0};
    out.lens = {input_len};
    return out;
  }
  int n = (input_len + tile_size - 1) / tile_size;
  int remaining = 0;
  for (;;) {
    remaining = tile_size * n - tile_overlap_min * (n - 1) - input_len;
    if (remaining < 0) {
      ++n;
    } else {
      break;
    }
  }
  out.overlaps.assign(static_cast<std::size_t>(n - 1), tile_overlap_min);
  const int remaining_units = remaining / vae_ratio;
  for (int i = 0; i < remaining_units; ++i) {
    out.overlaps[static_cast<std::size_t>(i % (n - 1))] += vae_ratio;
  }
  out.starts.reserve(static_cast<std::size_t>(n));
  out.starts.push_back(0);
  for (int i = 0; i < n - 1; ++i) {
    out.starts.push_back(out.starts.back() + tile_size -
                         out.overlaps[static_cast<std::size_t>(i)]);
  }
  out.lens.assign(static_cast<std::size_t>(n), tile_size);
  return out;
}

void compute_temporal_chunks(int z_len, int token_drop, int tokens_chunk_size,
                             int &pad_tokens, int &num_chunks) {
  int pseudo_total = z_len + token_drop;
  pad_tokens = (tokens_chunk_size - (pseudo_total % tokens_chunk_size)) %
               tokens_chunk_size;
  pseudo_total += pad_tokens;
  num_chunks = pseudo_total / tokens_chunk_size - (token_drop > 0 ? 1 : 0);
  if (num_chunks < 1) {
    pad_tokens += tokens_chunk_size;
    num_chunks += 1;
  }
}

int compute_temporal_pad_frames(int z_len_padded, int pad_tokens,
                                int clip_length, int vae_ratio_t,
                                int tokens_chunk_size) {
  if (pad_tokens <= 0) {
    return 0;
  }
  const int intra_tail = clip_length % vae_ratio_t;
  if (intra_tail == 0) {
    return pad_tokens * vae_ratio_t;
  }
  const int z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k) {
    total += ((z_before + k) % tokens_chunk_size == 0) ? intra_tail
                                                       : vae_ratio_t;
  }
  return total;
}

void finalize_frames_to_rgb8(const float *cthw, int frames, int h, int w,
                             int dst_frame_offset, int max_out_frames,
                             std::vector<std::uint8_t> &rgb8) {
  const int copy_frames =
      std::min(frames, std::max(0, max_out_frames - dst_frame_offset));
  if (copy_frames <= 0) {
    return;
  }
  const std::size_t hw =
      static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::size_t fhw = static_cast<std::size_t>(frames) * hw;
  for (int f = 0; f < copy_frames; ++f) {
    std::uint8_t *dst =
        rgb8.data() + static_cast<std::size_t>(dst_frame_offset + f) * hw * 3U;
    const float *c0 = cthw + 0 * fhw + static_cast<std::size_t>(f) * hw;
    const float *c1 = cthw + 1 * fhw + static_cast<std::size_t>(f) * hw;
    const float *c2 = cthw + 2 * fhw + static_cast<std::size_t>(f) * hw;
    for (std::size_t p = 0; p < hw; ++p) {
      float r = c0[p] * IMAGENET_STD[0] + IMAGENET_MEAN[0];
      float g = c1[p] * IMAGENET_STD[1] + IMAGENET_MEAN[1];
      float b = c2[p] * IMAGENET_STD[2] + IMAGENET_MEAN[2];
      r = std::clamp(r, 0.0F, 1.0F);
      g = std::clamp(g, 0.0F, 1.0F);
      b = std::clamp(b, 0.0F, 1.0F);
      dst[p * 3 + 0] = static_cast<std::uint8_t>(std::lround(r * 255.0F));
      dst[p * 3 + 1] = static_cast<std::uint8_t>(std::lround(g * 255.0F));
      dst[p * 3 + 2] = static_cast<std::uint8_t>(std::lround(b * 255.0F));
    }
  }
}

std::vector<std::pair<int, int>> compute_spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = (n + shift + size - 1) / size;
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0);
    const int hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) {
      out.emplace_back(lo, hi);
    }
  }
  return out;
}

} // namespace

MiniMaxH3VideoVAE::VaeLinear
MiniMaxH3VideoVAE::load_linear(cudaStream_t stream, const SafeTensorsFile &st,
                               const std::string &prefix) {
  VaeLinear lin;
  const std::string wk = prefix + ".weight";
  const std::string bk = prefix + ".bias";
  const TensorMeta &wm = st.meta(wk);
  if (wm.shape.size() != 2) {
    throw std::runtime_error("MiniMaxH3VideoVAE expects 2D weight for " + wk);
  }
  lin.n = static_cast<int>(wm.shape[0]);
  lin.k = static_cast<int>(wm.shape[1]);

  if (wm.dtype == TensorDType::I8) {
    const std::string sk = prefix + ".weight_scale";
    if (!st.has(sk)) {
      throw std::runtime_error(
          "MiniMaxH3VideoVAE INT8 weight missing weight_scale: " + sk);
    }
    if ((lin.k & 255) != 0 || (lin.n & 15) != 0) {
      throw std::runtime_error(
          "MiniMaxH3VideoVAE INT8 ConvRot linear requires K%256==0 and N%16==0: " +
          prefix);
    }
    lin.is_int8 = true;
    const std::size_t w_elems =
        static_cast<std::size_t>(lin.n) * static_cast<std::size_t>(lin.k);
    lin.w_i8 = gpu::DeviceBuffer<std::int8_t>(dev_, w_elems);
    gpu::check_cuda(cudaMemcpyAsync(lin.w_i8.data(), st.data(wk).data(),
                                    w_elems * sizeof(std::int8_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 Video VAE INT8 weight");
    lin.w_scale = load_vec_f32(dev_, stream, st, sk);
  } else {
    lin.is_int8 = false;
    lin.w_bf16 = load_bf16_tensor(dev_, stream, st, wk);
  }

  if (st.has(bk)) {
    lin.bias = load_bf16_tensor(dev_, stream, st, bk);
  }
  weight_bytes_ += lin.bytes();
  return lin;
}

void MiniMaxH3VideoVAE::run_rmsnorm_linear(
    cublasHandle_t blas, cudaStream_t stream, const VaeLinear &lin,
    const __nv_bfloat16 *x, const __nv_bfloat16 *norm_w,
    __nv_bfloat16 *norm_tmp, std::int8_t *act_i8, float *act_scales,
    __nv_bfloat16 *out, int rows) const {
  if (lin.is_int8) {
    const int padded = pad_rows_256(rows);
    gpu::fused_rmsnorm_convrot256_quant(stream, x, norm_w, act_i8, act_scales,
                                        rows, lin.k, cfg_.norm_eps, padded);
    gpu::int8_gemm(stream, act_i8, act_scales, lin.w_i8.data(),
                   lin.w_scale.data(), lin.bias.empty() ? nullptr : lin.bias.data(),
                   nullptr, nullptr, out, rows, lin.n, lin.k);
  } else {
    gpu::rms_norm(stream, x, norm_w, norm_tmp, rows, lin.k, cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, norm_tmp, lin.w_bf16.data(),
                     lin.bias.empty() ? nullptr : lin.bias.data(), out, rows,
                     lin.k, lin.n);
  }
}

void MiniMaxH3VideoVAE::run_linear(cublasHandle_t blas, cudaStream_t stream,
                                   const VaeLinear &lin, const __nv_bfloat16 *x,
                                   std::int8_t *act_i8, float *act_scales,
                                   __nv_bfloat16 *out, int rows) const {
  if (lin.is_int8) {
    const int padded = pad_rows_256(rows);
    gpu::convrot256_quant_rows(stream, x, act_i8, act_scales, rows, lin.k,
                               padded);
    gpu::int8_gemm(stream, act_i8, act_scales, lin.w_i8.data(),
                   lin.w_scale.data(), lin.bias.empty() ? nullptr : lin.bias.data(),
                   nullptr, nullptr, out, rows, lin.n, lin.k);
  } else {
    gpu::bf16_linear(blas, stream, x, lin.w_bf16.data(),
                     lin.bias.empty() ? nullptr : lin.bias.data(), out, rows,
                     lin.k, lin.n);
  }
}

void MiniMaxH3VideoVAE::run_linear_gated_residual(
    cublasHandle_t blas, cudaStream_t stream, const VaeLinear &lin,
    const __nv_bfloat16 *x, const __nv_bfloat16 *gate, __nv_bfloat16 *proj_tmp,
    std::int8_t *act_i8, float *act_scales, __nv_bfloat16 *residual_io,
    int rows) const {
  if (lin.is_int8) {
    const int padded = pad_rows_256(rows);
    gpu::convrot256_quant_rows(stream, x, act_i8, act_scales, rows, lin.k,
                               padded);
    gpu::int8_gemm(stream, act_i8, act_scales, lin.w_i8.data(),
                   lin.w_scale.data(), lin.bias.empty() ? nullptr : lin.bias.data(),
                   residual_io, gate, residual_io, rows, lin.n, lin.k);
  } else {
    gpu::bf16_linear(blas, stream, x, lin.w_bf16.data(),
                     lin.bias.empty() ? nullptr : lin.bias.data(), proj_tmp,
                     rows, lin.k, lin.n);
    gpu::gated_residual_add(stream, residual_io, proj_tmp, gate, rows, lin.n);
  }
}

void MiniMaxH3VideoVAE::run_swiglu_linear_gated_residual(
    cublasHandle_t blas, cudaStream_t stream, const VaeLinear &lin,
    const __nv_bfloat16 *gate_up, const __nv_bfloat16 *gate,
    __nv_bfloat16 *act_tmp, __nv_bfloat16 *proj_tmp, std::int8_t *act_i8,
    float *act_scales, __nv_bfloat16 *residual_io, int rows) const {
  if (lin.is_int8) {
    const int padded = pad_rows_256(rows);
    gpu::fused_swiglu_concat_convrot256_quant(stream, gate_up, act_i8,
                                              act_scales, rows, lin.k, padded);
    gpu::int8_gemm(stream, act_i8, act_scales, lin.w_i8.data(),
                   lin.w_scale.data(), lin.bias.empty() ? nullptr : lin.bias.data(),
                   residual_io, gate, residual_io, rows, lin.n, lin.k);
  } else {
    gpu::swiglu_concat(stream, gate_up, act_tmp, rows, lin.k);
    gpu::bf16_linear(blas, stream, act_tmp, lin.w_bf16.data(),
                     lin.bias.empty() ? nullptr : lin.bias.data(), proj_tmp,
                     rows, lin.k, lin.n);
    gpu::gated_residual_add(stream, residual_io, proj_tmp, gate, rows, lin.n);
  }
}

MiniMaxH3VideoVAE::MiniMaxH3VideoVAE(DeviceId dev, cudaStream_t stream,
                                     const std::string &safetensors_path,
                                     MiniMaxH3VideoVAEConfig cfg)
    : dev_(dev), cfg_(cfg) {
  gpu::DeviceGuard guard(dev_);

  frame_pre_padding_ =
      (cfg_.vae_ratio_t - (cfg_.clip_length % cfg_.vae_ratio_t)) %
      cfg_.vae_ratio_t;
  tokens_chunk_size_ =
      (cfg_.clip_length + cfg_.vae_ratio_t - 1) / cfg_.vae_ratio_t;
  token_overlap_ =
      (tokens_chunk_size_ - (cfg_.token_drop % tokens_chunk_size_)) %
      tokens_chunk_size_;
  frame_overlap_ =
      std::max(token_overlap_ * cfg_.vae_ratio_t - frame_pre_padding_, 0);

  SafeTensorsFile st(safetensors_path);

  // Auto-detect Sol-H3-VAE (24L NonCausalViT3DDecoder, `decoder.blocks.*`)
  // vs stock 36L ViT3DDecoder (`decoder.transformer_blocks.*`).
  noncausal_ = st.has("decoder.blocks.0.norm1.weight");
  const std::string blk_root =
      noncausal_ ? "decoder.blocks." : "decoder.transformer_blocks.";
  int detected_layers = 0;
  while (st.has(blk_root + std::to_string(detected_layers) + ".norm1.weight")) {
    ++detected_layers;
  }
  if (detected_layers <= 0) {
    throw std::runtime_error(
        "MiniMaxH3VideoVAE: no decoder transformer blocks found in " +
        safetensors_path);
  }
  cfg_.num_layers = detected_layers;

  auto load_bf16 = [&](const std::string &key) {
    auto buf = load_bf16_tensor(dev_, stream, st, key);
    weight_bytes_ += buf.bytes();
    return buf;
  };

  latents_mean_ = load_vec_f32(dev_, stream, st, "latents_mean");
  latents_std_ = load_vec_f32(dev_, stream, st, "latents_std");
  weight_bytes_ += latents_mean_.bytes() + latents_std_.bytes();

  post_quant_w_ = load_bf16("post_quant_conv.weight");
  post_quant_b_ = load_bf16("post_quant_conv.bias");
  x_embed_w_ = load_bf16("decoder.x_embedder.weight");
  x_embed_b_ = load_bf16("decoder.x_embedder.bias");
  register_tokens_ = load_bf16("decoder.register_tokens");
  norm_out_w_ = load_bf16("decoder.norm_out.weight");
  norm_out_b_ = load_bf16("decoder.norm_out.bias");
  proj_out_ = load_linear(stream, st, "decoder.proj_out");

  blocks_.reserve(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p = blk_root + std::to_string(i) + ".";
    TransformerBlock blk;
    blk.norm1_w = load_bf16(p + "norm1.weight");
    blk.scale1 = load_bf16(p + "scale1");
    blk.to_qkv = load_linear(stream, st, p + "attn.to_qkv");
    blk.to_out = load_linear(stream, st, p + "attn.to_out");
    blk.norm2_w = load_bf16(p + "norm2.weight");
    blk.scale2 = load_bf16(p + "scale2");
    blk.ff_w1 = load_linear(stream, st, p + "ff.w1");
    blk.ff_w2 = load_linear(stream, st, p + "ff.w2");
    blocks_.push_back(std::move(blk));
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MiniMaxH3VideoVAE weight load");
}

int MiniMaxH3VideoVAE::output_frame_count(int lat_t) const {
  if (noncausal_) {
    const int nb = (lat_t + cfg_.sol_block - 1) / cfg_.sol_block;
    return lat_t * cfg_.vae_ratio_t - cfg_.sol_frames_to_trim * nb;
  }
  if (lat_t <= 1) {
    return 1;
  }
  int pad_tokens = 0;
  int num_chunks = 0;
  compute_temporal_chunks(lat_t, cfg_.token_drop, tokens_chunk_size_,
                          pad_tokens, num_chunks);
  const int z_len = lat_t + pad_tokens;
  const int chunk_dec = tokens_chunk_size_ * cfg_.vae_ratio_t;
  const int split_count = (cfg_.token_drop > 0 ? 1 : 0) + 1;
  int total_frames = 0;
  int final_overlap_frames = 0;
  for (int i = 0; i < num_chunks; ++i) {
    const int t_start = i * tokens_chunk_size_;
    const int t_end = t_start + tokens_chunk_size_ + token_overlap_;
    const int clip_tok_len =
        std::max(0, std::min(t_end, z_len) - std::min(t_start, z_len));
    const int clip_frame_len = clip_tok_len * cfg_.vae_ratio_t;
    for (int j = 0; j < split_count; ++j) {
      const int f_start = j * chunk_dec;
      const int f_end = std::min(f_start + chunk_dec, clip_frame_len);
      const int cf = std::max(0, f_end - f_start - frame_pre_padding_);
      if (j == 0) {
        total_frames += cf;
      } else {
        final_overlap_frames = cf;
      }
    }
  }
  total_frames += final_overlap_frames;
  return total_frames -
         compute_temporal_pad_frames(z_len, pad_tokens, cfg_.clip_length,
                                     cfg_.vae_ratio_t, tokens_chunk_size_);
}

void MiniMaxH3VideoVAE::ensure_tile_scratch(int tile_t, int tile_h,
                                            int tile_w) {
  const int num_patches = tile_t * tile_h * tile_w;
  const int num_suffix = cfg_.num_register_tokens + 1;
  const int seq_len = num_patches + num_suffix;
  const std::size_t out_elems =
      static_cast<std::size_t>(cfg_.out_channels) *
      static_cast<std::size_t>(tile_t * cfg_.vae_ratio_t) *
      static_cast<std::size_t>(tile_h * cfg_.vae_ratio) *
      static_cast<std::size_t>(tile_w * cfg_.vae_ratio);

  if (seq_len > scratch_.max_seq || num_patches > scratch_.max_patches ||
      out_elems > scratch_.max_out_elems) {
    const int S = std::max(seq_len, scratch_.max_seq);
    const int S_pad = pad_rows_256(S);
    const int P = std::max(num_patches, scratch_.max_patches);
    const std::size_t O = std::max(out_elems, scratch_.max_out_elems);
    const std::size_t D = static_cast<std::size_t>(cfg_.hidden_dim);
    const std::size_t patch_dim = static_cast<std::size_t>(cfg_.out_channels) *
                                  cfg_.vae_ratio_t * cfg_.vae_ratio *
                                  cfg_.vae_ratio;

    scratch_.z_tile = gpu::DeviceBuffer<float>(
        dev_, static_cast<std::size_t>(cfg_.in_channels) * P);
    scratch_.tokens_in = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(P) * cfg_.in_channels);
    scratch_.post_q = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(P) * cfg_.in_channels);
    scratch_.h = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.norm_buf = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.qkv = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * 3U * D);
    scratch_.q = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.k = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.v = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.attn_out = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.proj_out = gpu::DeviceBuffer<__nv_bfloat16>(dev_, S * D);
    scratch_.ffn_up = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(S) * cfg_.ffn_dim * 2U);
    scratch_.ffn_act = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(S) * cfg_.ffn_dim);
    scratch_.act_i8 = gpu::DeviceBuffer<std::int8_t>(
        dev_, static_cast<std::size_t>(S_pad) * cfg_.ffn_dim);
    scratch_.act_scales =
        gpu::DeviceBuffer<float>(dev_, static_cast<std::size_t>(S_pad));
    scratch_.patches = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(P) * patch_dim);
    scratch_.out_f32 = gpu::DeviceBuffer<float>(dev_, O);
    scratch_.rope_cos = gpu::DeviceBuffer<float>(
        dev_, static_cast<std::size_t>(S) * (cfg_.rot_dim / 2));
    scratch_.rope_sin = gpu::DeviceBuffer<float>(
        dev_, static_cast<std::size_t>(S) * (cfg_.rot_dim / 2));
    scratch_.max_seq = S;
    scratch_.max_patches = P;
    scratch_.max_out_elems = O;
    scratch_.cached_t = 0;
    scratch_.cached_h = 0;
    scratch_.cached_w = 0;
  }
}

void MiniMaxH3VideoVAE::ensure_rope(cudaStream_t stream, int tile_t, int tile_h,
                                    int tile_w) {
  if (scratch_.cached_t == tile_t && scratch_.cached_h == tile_h &&
      scratch_.cached_w == tile_w) {
    return;
  }
  const int num_patches = tile_t * tile_h * tile_w;
  const int num_suffix = cfg_.num_register_tokens + 1;
  const int seq_len = num_patches + num_suffix;
  const int half_rot = cfg_.rot_dim / 2; // 24
  const int per_axis = half_rot / 3;     // 8

  double inv_freq[8];
  for (int k = 0; k < per_axis; ++k) {
    inv_freq[k] = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                                 static_cast<double>(k) /
                                     static_cast<double>(per_axis));
  }

  std::vector<float> h_cos(static_cast<std::size_t>(seq_len) * half_rot, 1.0F);
  std::vector<float> h_sin(static_cast<std::size_t>(seq_len) * half_rot, 0.0F);

  int tok = 0;
  for (int t = 0; t < tile_t; ++t) {
    const double ct = 2.0 * (static_cast<double>(t) + 0.5) / tile_t - 1.0;
    for (int y = 0; y < tile_h; ++y) {
      const double cy = 2.0 * (static_cast<double>(y) + 0.5) / tile_h - 1.0;
      for (int x = 0; x < tile_w; ++x) {
        const double cx = 2.0 * (static_cast<double>(x) + 0.5) / tile_w - 1.0;
        float *c_row = h_cos.data() + static_cast<std::size_t>(tok) * half_rot;
        float *s_row = h_sin.data() + static_cast<std::size_t>(tok) * half_rot;
        const double coords[3] = {ct, cy, cx};
        for (int ax = 0; ax < 3; ++ax) {
          for (int k = 0; k < per_axis; ++k) {
            const double ang = TWO_PI * coords[ax] * inv_freq[k];
            c_row[ax * per_axis + k] = static_cast<float>(std::cos(ang));
            s_row[ax * per_axis + k] = static_cast<float>(std::sin(ang));
          }
        }
        ++tok;
      }
    }
  }

  gpu::check_cuda(
      cudaMemcpyAsync(scratch_.rope_cos.data(), h_cos.data(),
                      h_cos.size() * sizeof(float), cudaMemcpyHostToDevice,
                      stream),
      "Upload H3 Video VAE RoPE cos");
  gpu::check_cuda(
      cudaMemcpyAsync(scratch_.rope_sin.data(), h_sin.data(),
                      h_sin.size() * sizeof(float), cudaMemcpyHostToDevice,
                      stream),
      "Upload H3 Video VAE RoPE sin");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync H3 Video VAE RoPE upload");
  scratch_.cached_t = tile_t;
  scratch_.cached_h = tile_h;
  scratch_.cached_w = tile_w;
}

void MiniMaxH3VideoVAE::decode_tile_host(cublasHandle_t blas,
                                         cudaStream_t stream,
                                         const std::vector<float> &z_tile_host,
                                         int tile_t, int tile_h, int tile_w,
                                         std::vector<float> &tile_out_host) {
  ensure_tile_scratch(tile_t, tile_h, tile_w);
  ensure_rope(stream, tile_t, tile_h, tile_w);

  const int num_patches = tile_t * tile_h * tile_w;
  const int seq_len = num_patches + cfg_.num_register_tokens + 1;
  const int D = cfg_.hidden_dim;

  gpu::check_cuda(cudaMemcpyAsync(scratch_.z_tile.data(), z_tile_host.data(),
                                  z_tile_host.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 Video VAE tile latent");

  gpu::minimax_h3_vae_cthw_to_tokens(stream, scratch_.z_tile.data(),
                                     scratch_.tokens_in.data(),
                                     cfg_.in_channels, tile_t, tile_h, tile_w);

  gpu::bf16_linear(blas, stream, scratch_.tokens_in.data(),
                   post_quant_w_.data(), post_quant_b_.data(),
                   scratch_.post_q.data(), num_patches, cfg_.in_channels,
                   cfg_.in_channels);

  gpu::bf16_linear(blas, stream, scratch_.post_q.data(), x_embed_w_.data(),
                   x_embed_b_.data(), scratch_.h.data(), num_patches,
                   cfg_.in_channels, D);

  gpu::check_cuda(
      cudaMemcpyAsync(
          scratch_.h.data() + static_cast<std::size_t>(num_patches) * D,
          register_tokens_.data(),
          static_cast<std::size_t>(cfg_.num_register_tokens) * D *
              sizeof(__nv_bfloat16),
          cudaMemcpyDeviceToDevice, stream),
      "Append H3 Video VAE register tokens");
  gpu::check_cuda(
      cudaMemsetAsync(scratch_.h.data() +
                          static_cast<std::size_t>(
                              num_patches + cfg_.num_register_tokens) *
                              D,
                      0, static_cast<std::size_t>(D) * sizeof(__nv_bfloat16),
                      stream),
      "Zero H3 Video VAE trailing suffix token");

  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto &blk = blocks_[static_cast<std::size_t>(i)];

    run_rmsnorm_linear(blas, stream, blk.to_qkv, scratch_.h.data(),
                       blk.norm1_w.data(), scratch_.norm_buf.data(),
                       scratch_.act_i8.data(), scratch_.act_scales.data(),
                       scratch_.qkv.data(), seq_len);
    gpu::minimax_h3_vit_qkv_rmsnorm_rope(
        stream, scratch_.qkv.data(), scratch_.rope_cos.data(),
        scratch_.rope_sin.data(), scratch_.q.data(), scratch_.k.data(),
        scratch_.v.data(), 1, seq_len, cfg_.num_heads, cfg_.head_dim,
        cfg_.rot_dim, cfg_.norm_eps);
    gpu::minimax_h3_flash_attention_d64(stream, scratch_.q.data(),
                                        scratch_.k.data(), scratch_.v.data(),
                                        scratch_.attn_out.data(), 1, seq_len,
                                        cfg_.num_heads);
    run_linear_gated_residual(
        blas, stream, blk.to_out, scratch_.attn_out.data(), blk.scale1.data(),
        scratch_.proj_out.data(), scratch_.act_i8.data(),
        scratch_.act_scales.data(), scratch_.h.data(), seq_len);

    run_rmsnorm_linear(blas, stream, blk.ff_w1, scratch_.h.data(),
                       blk.norm2_w.data(), scratch_.norm_buf.data(),
                       scratch_.act_i8.data(), scratch_.act_scales.data(),
                       scratch_.ffn_up.data(), seq_len);
    run_swiglu_linear_gated_residual(
        blas, stream, blk.ff_w2, scratch_.ffn_up.data(), blk.scale2.data(),
        scratch_.ffn_act.data(), scratch_.proj_out.data(),
        scratch_.act_i8.data(), scratch_.act_scales.data(), scratch_.h.data(),
        seq_len);
  }

  gpu::minimax_h3_layer_norm(stream, scratch_.h.data(), norm_out_w_.data(),
                             norm_out_b_.data(), scratch_.norm_buf.data(),
                             num_patches, D, cfg_.norm_eps);
  run_linear(blas, stream, proj_out_, scratch_.norm_buf.data(),
             scratch_.act_i8.data(), scratch_.act_scales.data(),
             scratch_.patches.data(), num_patches);
  gpu::minimax_h3_vit_unpatchify(stream, scratch_.patches.data(),
                                 scratch_.out_f32.data(), 1, tile_t, tile_h,
                                 tile_w, cfg_.vae_ratio_t, cfg_.vae_ratio,
                                 num_patches);

  const std::size_t out_elems =
      static_cast<std::size_t>(cfg_.out_channels) *
      static_cast<std::size_t>(tile_t * cfg_.vae_ratio_t) *
      static_cast<std::size_t>(tile_h * cfg_.vae_ratio) *
      static_cast<std::size_t>(tile_w * cfg_.vae_ratio);
  tile_out_host.resize(out_elems);
  gpu::check_cuda(cudaMemcpyAsync(tile_out_host.data(), scratch_.out_f32.data(),
                                  out_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Download H3 Video VAE decoded tile");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync H3 Video VAE decoded tile");
}

void MiniMaxH3VideoVAE::decode_clip_tiled(
    cublasHandle_t blas, cudaStream_t stream,
    const std::vector<float> &clip_z_host, int clip_t, int lat_h, int lat_w,
    std::vector<float> &clip_out_host,
    const std::function<bool()> &is_cancelled) {
  const int H = lat_h * cfg_.vae_ratio;
  const int W = lat_w * cfg_.vae_ratio;
  const int T_out = clip_t * cfg_.vae_ratio_t;
  const int C_out = cfg_.out_channels;

  const TileSplit ys =
      split_tiles_1d(H, cfg_.tile_size, cfg_.tile_overlap_min, cfg_.vae_ratio);
  const TileSplit xs =
      split_tiles_1d(W, cfg_.tile_size, cfg_.tile_overlap_min, cfg_.vae_ratio);

  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());

  clip_out_host.assign(static_cast<std::size_t>(C_out) * T_out * H * W, 0.0F);
  std::vector<float> strip;
  int strip_h = 0;
  std::vector<float> z_tile;
  std::vector<float> tile;
  std::vector<float> left_tail;
  int left_tail_w = 0;

  int out_y = 0;
  for (int i = 0; i < ny; ++i) {
    const int zi = ys.starts[static_cast<std::size_t>(i)] / cfg_.vae_ratio;
    const int zl = ys.lens[static_cast<std::size_t>(i)] / cfg_.vae_ratio;
    const int th = ys.lens[static_cast<std::size_t>(i)];

    const int next_ov_y =
        (i < ny - 1) ? ys.overlaps[static_cast<std::size_t>(i)] : 0;
    std::vector<float> new_strip;
    if (next_ov_y > 0) {
      new_strip.assign(static_cast<std::size_t>(C_out) * T_out * next_ov_y * W,
                       0.0F);
    }

    int out_x = 0;
    int row_cur_h = 0;
    for (int j = 0; j < nx; ++j) {
      if (is_cancelled && is_cancelled()) {
        throw std::runtime_error("MiniMax H3 video VAE decoding cancelled");
      }
      const int zj = xs.starts[static_cast<std::size_t>(j)] / cfg_.vae_ratio;
      const int zw = xs.lens[static_cast<std::size_t>(j)] / cfg_.vae_ratio;
      const int tw = xs.lens[static_cast<std::size_t>(j)];

      z_tile.resize(static_cast<std::size_t>(cfg_.in_channels) * clip_t * zl *
                    zw);
      for (int c = 0; c < cfg_.in_channels; ++c) {
        for (int t = 0; t < clip_t; ++t) {
          for (int y = 0; y < zl; ++y) {
            const float *src =
                clip_z_host.data() +
                (((static_cast<std::size_t>(c) * clip_t + t) * lat_h +
                  (zi + y)) *
                     lat_w +
                 zj);
            float *dst =
                z_tile.data() +
                ((static_cast<std::size_t>(c) * clip_t + t) * zl + y) * zw;
            std::memcpy(dst, src, static_cast<std::size_t>(zw) * sizeof(float));
          }
        }
      }

      decode_tile_host(blas, stream, z_tile, clip_t, zl, zw, tile);

      if (i > 0) {
        const int ov_y =
            std::min({strip_h, th, ys.overlaps[static_cast<std::size_t>(i - 1)]});
        const int x0 = xs.starts[static_cast<std::size_t>(j)];
        for (int ct = 0; ct < C_out * T_out; ++ct) {
          const float *s_base =
              strip.data() + static_cast<std::size_t>(ct) * strip_h * W;
          float *t_base = tile.data() + static_cast<std::size_t>(ct) * th * tw;
          for (int y = 0; y < ov_y; ++y) {
            const float wb = static_cast<float>(y) / static_cast<float>(ov_y);
            const float wa = 1.0F - wb;
            const float *s_row =
                s_base + static_cast<std::size_t>(strip_h - ov_y + y) * W + x0;
            float *t_row = t_base + static_cast<std::size_t>(y) * tw;
            for (int x = 0; x < tw; ++x) {
              t_row[x] = s_row[x] * wa + t_row[x] * wb;
            }
          }
        }
      }

      if (j > 0) {
        const int ov_x = std::min(
            {left_tail_w, tw, xs.overlaps[static_cast<std::size_t>(j - 1)]});
        for (int ct = 0; ct < C_out * T_out; ++ct) {
          const float *l_base =
              left_tail.data() + static_cast<std::size_t>(ct) * th * left_tail_w;
          float *t_base = tile.data() + static_cast<std::size_t>(ct) * th * tw;
          for (int y = 0; y < th; ++y) {
            const float *l_row = l_base + static_cast<std::size_t>(y) * left_tail_w +
                                 (left_tail_w - ov_x);
            float *t_row = t_base + static_cast<std::size_t>(y) * tw;
            for (int x = 0; x < ov_x; ++x) {
              const float wb = static_cast<float>(x) / static_cast<float>(ov_x);
              const float wa = 1.0F - wb;
              t_row[x] = l_row[x] * wa + t_row[x] * wb;
            }
          }
        }
      }

      const int next_ov_x =
          (j < nx - 1) ? xs.overlaps[static_cast<std::size_t>(j)] : 0;
      if (next_ov_x > 0) {
        left_tail_w = next_ov_x;
        left_tail.resize(static_cast<std::size_t>(C_out) * T_out * th *
                         next_ov_x);
        for (int ct = 0; ct < C_out * T_out; ++ct) {
          const float *t_base =
              tile.data() + static_cast<std::size_t>(ct) * th * tw;
          float *l_base =
              left_tail.data() + static_cast<std::size_t>(ct) * th * next_ov_x;
          for (int y = 0; y < th; ++y) {
            std::memcpy(l_base + static_cast<std::size_t>(y) * next_ov_x,
                        t_base + static_cast<std::size_t>(y) * tw +
                            (tw - next_ov_x),
                        static_cast<std::size_t>(next_ov_x) * sizeof(float));
          }
        }
      } else {
        left_tail_w = 0;
      }

      const int cur_w = tw - next_ov_x;
      const int cur_h = th - next_ov_y;
      row_cur_h = cur_h;

      if (next_ov_y > 0) {
        for (int ct = 0; ct < C_out * T_out; ++ct) {
          const float *t_base =
              tile.data() + static_cast<std::size_t>(ct) * th * tw;
          float *ns_base =
              new_strip.data() + static_cast<std::size_t>(ct) * next_ov_y * W;
          for (int y = 0; y < next_ov_y; ++y) {
            std::memcpy(ns_base + static_cast<std::size_t>(y) * W + out_x,
                        t_base + static_cast<std::size_t>(cur_h + y) * tw,
                        static_cast<std::size_t>(cur_w) * sizeof(float));
          }
        }
      }

      for (int ct = 0; ct < C_out * T_out; ++ct) {
        const float *t_base =
            tile.data() + static_cast<std::size_t>(ct) * th * tw;
        float *c_base =
            clip_out_host.data() + static_cast<std::size_t>(ct) * H * W;
        for (int y = 0; y < cur_h; ++y) {
          std::memcpy(c_base + static_cast<std::size_t>(out_y + y) * W + out_x,
                      t_base + static_cast<std::size_t>(y) * tw,
                      static_cast<std::size_t>(cur_w) * sizeof(float));
        }
      }

      out_x += cur_w;
    }
    strip = std::move(new_strip);
    strip_h = next_ov_y;
    out_y += row_cur_h;
  }
}

// ============================================================================
// Sol-H3-VAE (NonCausalViT3DDecoder, 24 layers) Full-Clip Windowed Decode
// Matches ComfyUI comfy/ldm/minimax/vae.py::NonCausalViT3DDecoder exactly.
// ============================================================================
DecodedVideoFrames MiniMaxH3VideoVAE::decode_noncausal(
    cublasHandle_t blas, cudaStream_t stream, const float *z_cthw_f32,
    int lat_t, int lat_h, int lat_w, const std::function<bool()> &is_cancelled,
    const std::function<void(int, int)> &on_chunk_progress) {
  constexpr int R = 2;
  constexpr int MAX_WINDOWS = 16;
  constexpr int LINEAR_CHUNK = 4096;

  const int C = cfg_.in_channels;
  const int D = cfg_.hidden_dim;
  const int FFN = cfg_.ffn_dim;
  const int ws = cfg_.sol_window;
  const int tb = cfg_.sol_block;
  const int S_glob = cfg_.num_register_tokens + 1; // 5
  const int HW = lat_h * lat_w;
  const int out_frames = output_frame_count(lat_t);
  // Replicate-pad any trailing partial (<5) latent block up to a full 5-latent
  // block (matching stock 36L VAE's `z_pad`) so its 5 global tokens and shifted
  // temporal windows see a complete block instead of a truncated tail (which
  // otherwise causes a ~3x darker flash on the final 17k boundary, e.g. f119).
  const int pad_t = (tb - (lat_t % tb)) % tb;
  const int lat_t_pad = lat_t + pad_t;
  const int nb = lat_t_pad / tb;
  const int H = lat_h * cfg_.vae_ratio;
  const int W = lat_w * cfg_.vae_ratio;
  const int half_rot = cfg_.rot_dim / 2; // 24
  const int per_axis = half_rot / 3;     // 8

  // 1. Build block-major clip geometry and 2 shift schedules (even/odd layers).
  std::vector<int> starts(static_cast<std::size_t>(nb + 1), 0);
  for (int b = 0; b <= nb; ++b) {
    starts[static_cast<std::size_t>(b)] =
        std::min(b * tb, lat_t_pad) * HW + b * S_glob;
  }
  const int total_rows = starts[static_cast<std::size_t>(nb)];
  const int slot_rows = tb * HW + S_glob;

  auto tok_row = [&](int t, int y, int x) -> int {
    const int blk = t / tb;
    return starts[static_cast<std::size_t>(blk)] + (t - blk * tb) * HW +
           y * lat_w + x;
  };
  auto tok_slot = [&](int t, int y, int x) -> int {
    const int blk = t / tb;
    return (blk % R) * slot_rows + (t - blk * tb) * HW + y * lat_w + x;
  };
  auto glob_slot = [&](int b, int g) -> int {
    const int b_rows =
        starts[static_cast<std::size_t>(b + 1)] - starts[static_cast<std::size_t>(b)];
    return (b % R) * slot_rows + (b_rows - S_glob) + g;
  };

  struct WindowBatch {
    int num_windows = 0;
    int q_len = 0;
    int kv_len = 0;
    gpu::DeviceBuffer<std::int32_t> d_qi; // [num_windows * q_len]
    gpu::DeviceBuffer<std::int32_t> d_ki; // [num_windows * kv_len]
  };
  struct ShiftPlan {
    gpu::DeviceBuffer<float> rope_cos; // [total_rows, 24]
    gpu::DeviceBuffer<float> rope_sin; // [total_rows, 24]
    std::vector<std::vector<WindowBatch>> windows_at;
    std::vector<std::vector<int>> blocks_at;
  };

  double inv_freq[8];
  for (int k = 0; k < per_axis; ++k) {
    inv_freq[k] = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                                 static_cast<double>(k) /
                                     static_cast<double>(per_axis));
  }

  ShiftPlan shifts[2];
  const int s_shifts[2] = {0, ws / 2};
  const int t_shifts[2] = {0, cfg_.sol_time_shift};
  int max_win_q_elems = 1;
  int max_win_kv_elems = 1;

  for (int sh = 0; sh < 2; ++sh) {
    const int s_off = s_shifts[sh];
    const int t_off = t_shifts[sh];
    auto &plan = shifts[sh];
    plan.windows_at.resize(static_cast<std::size_t>(nb));
    plan.blocks_at.resize(static_cast<std::size_t>(nb));

    // Window-local RoPE cos/sin for all clip rows (global rows stay cos=1, sin=0).
    std::vector<float> h_cos(static_cast<std::size_t>(total_rows) * half_rot,
                             1.0F);
    std::vector<float> h_sin(static_cast<std::size_t>(total_rows) * half_rot,
                             0.0F);
    for (int t = 0; t < lat_t_pad; ++t) {
      const double ct =
          (static_cast<double>((t + t_off) % tb) + 0.5) / tb * 2.0 - 1.0;
      for (int y = 0; y < lat_h; ++y) {
        const double cy =
            (static_cast<double>((y + s_off) % ws) + 0.5) / ws * 2.0 - 1.0;
        for (int x = 0; x < lat_w; ++x) {
          const double cx =
              (static_cast<double>((x + s_off) % ws) + 0.5) / ws * 2.0 - 1.0;
          const int r = tok_row(t, y, x);
          float *c_row = h_cos.data() + static_cast<std::size_t>(r) * half_rot;
          float *s_row = h_sin.data() + static_cast<std::size_t>(r) * half_rot;
          const double coords[3] = {ct, cy, cx};
          for (int ax = 0; ax < 3; ++ax) {
            for (int k = 0; k < per_axis; ++k) {
              const double ang = TWO_PI * coords[ax] * inv_freq[k];
              c_row[ax * per_axis + k] = static_cast<float>(std::cos(ang));
              s_row[ax * per_axis + k] = static_cast<float>(std::sin(ang));
            }
          }
        }
      }
    }
    plan.rope_cos = gpu::DeviceBuffer<float>(dev_, h_cos.size());
    plan.rope_sin = gpu::DeviceBuffer<float>(dev_, h_sin.size());
    gpu::check_cuda(cudaMemcpyAsync(plan.rope_cos.data(), h_cos.data(),
                                    h_cos.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Sol-H3-VAE RoPE cos");
    gpu::check_cuda(cudaMemcpyAsync(plan.rope_sin.data(), h_sin.data(),
                                    h_sin.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Sol-H3-VAE RoPE sin");

    const auto t_spans = compute_spans(lat_t_pad, t_off, tb);
    const auto y_spans = compute_spans(lat_h, s_off, ws);
    const auto x_spans = compute_spans(lat_w, s_off, ws);
    std::vector<int> done_at(static_cast<std::size_t>(nb), 0);

    for (const auto &[t_lo, t_hi] : t_spans) {
      std::vector<int> span_blocks;
      span_blocks.push_back(t_lo / tb);
      const int b_hi = (t_hi - 1) / tb;
      if (b_hi != span_blocks.back()) {
        span_blocks.push_back(b_hi);
      }
      const int trigger_b = span_blocks.back();

      std::vector<std::int32_t> gk;
      gk.reserve(span_blocks.size() * static_cast<std::size_t>(S_glob));
      for (int sb : span_blocks) {
        for (int g = 0; g < S_glob; ++g) {
          gk.push_back(static_cast<std::int32_t>(glob_slot(sb, g)));
        }
      }

      struct RawWin {
        std::vector<std::int32_t> qi;
        std::vector<std::int32_t> ki;
      };
      std::map<std::pair<int, int>, std::vector<RawWin>> groups;
      for (const auto &[y_lo, y_hi] : y_spans) {
        for (const auto &[x_lo, x_hi] : x_spans) {
          RawWin w;
          const int qlen = (t_hi - t_lo) * (y_hi - y_lo) * (x_hi - x_lo);
          w.qi.reserve(static_cast<std::size_t>(qlen));
          for (int t = t_lo; t < t_hi; ++t) {
            for (int y = y_lo; y < y_hi; ++y) {
              for (int x = x_lo; x < x_hi; ++x) {
                w.qi.push_back(static_cast<std::int32_t>(tok_slot(t, y, x)));
              }
            }
          }
          w.ki.reserve(w.qi.size() + gk.size());
          w.ki.insert(w.ki.end(), w.qi.begin(), w.qi.end());
          w.ki.insert(w.ki.end(), gk.begin(), gk.end());
          groups[{static_cast<int>(w.qi.size()), static_cast<int>(w.ki.size())}]
              .push_back(std::move(w));
        }
      }

      for (auto &[shape, wins] : groups) {
        const int qlen = shape.first;
        const int kvlen = shape.second;
        for (std::size_t c0 = 0; c0 < wins.size(); c0 += MAX_WINDOWS) {
          const int bw = static_cast<int>(
              std::min<std::size_t>(MAX_WINDOWS, wins.size() - c0));
          std::vector<std::int32_t> flat_qi;
          std::vector<std::int32_t> flat_ki;
          flat_qi.reserve(static_cast<std::size_t>(bw) * qlen);
          flat_ki.reserve(static_cast<std::size_t>(bw) * kvlen);
          for (int k = 0; k < bw; ++k) {
            const auto &rw = wins[c0 + static_cast<std::size_t>(k)];
            flat_qi.insert(flat_qi.end(), rw.qi.begin(), rw.qi.end());
            flat_ki.insert(flat_ki.end(), rw.ki.begin(), rw.ki.end());
          }
          WindowBatch batch;
          batch.num_windows = bw;
          batch.q_len = qlen;
          batch.kv_len = kvlen;
          batch.d_qi = gpu::DeviceBuffer<std::int32_t>(dev_, flat_qi.size());
          batch.d_ki = gpu::DeviceBuffer<std::int32_t>(dev_, flat_ki.size());
          gpu::check_cuda(
              cudaMemcpyAsync(batch.d_qi.data(), flat_qi.data(),
                              flat_qi.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream),
              "Upload Sol-H3-VAE window qi");
          gpu::check_cuda(
              cudaMemcpyAsync(batch.d_ki.data(), flat_ki.data(),
                              flat_ki.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream),
              "Upload Sol-H3-VAE window ki");
          max_win_q_elems = std::max(max_win_q_elems, bw * qlen);
          max_win_kv_elems = std::max(max_win_kv_elems, bw * kvlen);
          plan.windows_at[static_cast<std::size_t>(trigger_b)].push_back(
              std::move(batch));
        }
      }
      for (int sb : span_blocks) {
        done_at[static_cast<std::size_t>(sb)] =
            std::max(done_at[static_cast<std::size_t>(sb)], trigger_b);
      }
    }
    for (int c = 0; c < nb; ++c) {
      plan.blocks_at[static_cast<std::size_t>(done_at[static_cast<std::size_t>(c)])]
          .push_back(c);
    }
  }

  // 2. Denormalize z on GPU (replicate-padding any partial tail block to full
  //    5-latent width), embed tokens, and populate block-major residual stream `x`.
  const std::size_t total_patches = static_cast<std::size_t>(lat_t_pad) * HW;
  gpu::DeviceBuffer<__nv_bfloat16> x(
      dev_, static_cast<std::size_t>(total_rows) * D);
  {
    const std::size_t z_elems = static_cast<std::size_t>(C) * total_patches;
    gpu::DeviceBuffer<float> z_denorm(dev_, z_elems);
    if (pad_t == 0) {
      gpu::check_cuda(cudaMemcpyAsync(z_denorm.data(), z_cthw_f32,
                                      z_elems * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream),
                      "Copy latent for Sol-H3-VAE denorm");
    } else {
      const std::size_t src_ch_stride = static_cast<std::size_t>(lat_t) * HW;
      const std::size_t dst_ch_stride =
          static_cast<std::size_t>(lat_t_pad) * HW;
      for (int c = 0; c < C; ++c) {
        const float *src_c =
            z_cthw_f32 + static_cast<std::size_t>(c) * src_ch_stride;
        float *dst_c =
            z_denorm.data() + static_cast<std::size_t>(c) * dst_ch_stride;
        gpu::check_cuda(cudaMemcpyAsync(dst_c, src_c,
                                        src_ch_stride * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream),
                        "Copy latent channel for Sol-H3-VAE tail-padded denorm");
        const float *last_frame =
            src_c + static_cast<std::size_t>(lat_t - 1) * HW;
        for (int p = 0; p < pad_t; ++p) {
          gpu::check_cuda(
              cudaMemcpyAsync(dst_c + static_cast<std::size_t>(lat_t + p) * HW,
                              last_frame, static_cast<std::size_t>(HW) * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream),
              "Replicate-pad tail latent frame for Sol-H3-VAE");
        }
      }
    }
    gpu::minimax_h3_vae_denorm_latent(stream, z_denorm.data(),
                                      latents_mean_.data(), latents_std_.data(),
                                      C, lat_t_pad, lat_h, lat_w);
    gpu::DeviceBuffer<__nv_bfloat16> tok_in(dev_, total_patches * C);
    gpu::DeviceBuffer<__nv_bfloat16> post_q(dev_, total_patches * C);
    gpu::minimax_h3_vae_cthw_to_tokens(stream, z_denorm.data(), tok_in.data(),
                                       C, lat_t_pad, lat_h, lat_w);
    z_denorm.reset();
    gpu::bf16_linear(blas, stream, tok_in.data(), post_quant_w_.data(),
                     post_quant_b_.data(), post_q.data(),
                     static_cast<int>(total_patches), C, C);
    tok_in.reset();

    // Embed each block's tokens directly into x[starts[b] .. starts[b] + tb_b*HW)
    // and fill x[starts[b+1] - S_glob .. starts[b+1]) with [register_tokens, 0].
    int t_cursor = 0;
    for (int b = 0; b < nb; ++b) {
      const int tb_b = std::min(tb, lat_t_pad - t_cursor);
      const int n_tok_b = tb_b * HW;
      const int r0 = starts[static_cast<std::size_t>(b)];
      const __nv_bfloat16 *pq_src =
          post_q.data() + static_cast<std::size_t>(t_cursor) * HW * C;
      __nv_bfloat16 *x_dst = x.data() + static_cast<std::size_t>(r0) * D;
      gpu::bf16_linear(blas, stream, pq_src, x_embed_w_.data(),
                       x_embed_b_.data(), x_dst, n_tok_b, C, D);
      gpu::check_cuda(
          cudaMemcpyAsync(x_dst + static_cast<std::size_t>(n_tok_b) * D,
                          register_tokens_.data(),
                          static_cast<std::size_t>(cfg_.num_register_tokens) *
                              D * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, stream),
          "Fill Sol-H3-VAE register tokens");
      gpu::check_cuda(
          cudaMemsetAsync(
              x_dst +
                  static_cast<std::size_t>(n_tok_b + cfg_.num_register_tokens) *
                      D,
              0, static_cast<std::size_t>(D) * sizeof(__nv_bfloat16), stream),
          "Zero Sol-H3-VAE global suffix token");
      t_cursor += tb_b;
    }
  }

  // 3. Allocate ring buffers & chunked linear/window scratch (freed before unpatchify).
  {
    const std::size_t ring_rows = static_cast<std::size_t>(R) * slot_rows;
    gpu::DeviceBuffer<__nv_bfloat16> q_ring(dev_, ring_rows * D);
    gpu::DeviceBuffer<__nv_bfloat16> k_ring(dev_, ring_rows * D);
    gpu::DeviceBuffer<__nv_bfloat16> v_ring(dev_, ring_rows * D);
    gpu::DeviceBuffer<__nv_bfloat16> out_ring(dev_, ring_rows * D);

    const int chunk_rows = std::min(slot_rows, LINEAR_CHUNK);
    const int chunk_pad = pad_rows_256(chunk_rows);
    gpu::DeviceBuffer<__nv_bfloat16> norm_buf(
        dev_, static_cast<std::size_t>(chunk_rows) * D);
    gpu::DeviceBuffer<__nv_bfloat16> qkv_buf(
        dev_, static_cast<std::size_t>(chunk_rows) * 3U * D);
    gpu::DeviceBuffer<__nv_bfloat16> ffn_up(
        dev_, static_cast<std::size_t>(chunk_rows) * 2U * FFN);
    gpu::DeviceBuffer<__nv_bfloat16> ffn_act(
        dev_, static_cast<std::size_t>(chunk_rows) * FFN);
    gpu::DeviceBuffer<__nv_bfloat16> proj_tmp(
        dev_, static_cast<std::size_t>(chunk_rows) * D);
    gpu::DeviceBuffer<std::int8_t> act_i8(
        dev_, static_cast<std::size_t>(chunk_pad) * FFN);
    gpu::DeviceBuffer<float> act_scales(dev_,
                                        static_cast<std::size_t>(chunk_pad));

    gpu::DeviceBuffer<__nv_bfloat16> q_win(
        dev_, static_cast<std::size_t>(max_win_q_elems) * D);
    gpu::DeviceBuffer<__nv_bfloat16> k_win(
        dev_, static_cast<std::size_t>(max_win_kv_elems) * D);
    gpu::DeviceBuffer<__nv_bfloat16> v_win(
        dev_, static_cast<std::size_t>(max_win_kv_elems) * D);
    gpu::DeviceBuffer<__nv_bfloat16> o_win(
        dev_, static_cast<std::size_t>(max_win_q_elems) * D);

    // 4. Execute all 24 NonCausalViT3DDecoder transformer blocks.
    for (int li = 0; li < cfg_.num_layers; ++li) {
      if (is_cancelled && is_cancelled()) {
        throw std::runtime_error("MiniMax H3 video VAE decoding cancelled");
      }
      const auto &blk = blocks_[static_cast<std::size_t>(li)];
      const auto &plan = shifts[li & 1];

      for (int b = 0; b < nb; ++b) {
        const int r0 = starts[static_cast<std::size_t>(b)];
        const int r1 = starts[static_cast<std::size_t>(b + 1)];
        const int b_rows = r1 - r0;
        const int s0 = (b % R) * slot_rows;

        // 4a. RMSNorm + to_qkv + per-head QK RMSNorm + window-local RoPE into ring slot.
        for (int off = 0; off < b_rows; off += chunk_rows) {
          const int nr = std::min(chunk_rows, b_rows - off);
          run_rmsnorm_linear(
              blas, stream, blk.to_qkv,
              x.data() + static_cast<std::size_t>(r0 + off) * D,
              blk.norm1_w.data(), norm_buf.data(), act_i8.data(),
              act_scales.data(), qkv_buf.data(), nr);
          gpu::minimax_h3_vit_qkv_rmsnorm_rope(
              stream, qkv_buf.data(),
              plan.rope_cos.data() +
                  static_cast<std::size_t>(r0 + off) * half_rot,
              plan.rope_sin.data() +
                  static_cast<std::size_t>(r0 + off) * half_rot,
              q_ring.data() + static_cast<std::size_t>(s0 + off) * D,
              k_ring.data() + static_cast<std::size_t>(s0 + off) * D,
              v_ring.data() + static_cast<std::size_t>(s0 + off) * D, 1, nr,
              cfg_.num_heads, cfg_.head_dim, cfg_.rot_dim, cfg_.norm_eps);
        }

        // 4b. Windowed local attention for all spatial windows triggered at block `b`.
        for (const auto &wb : plan.windows_at[static_cast<std::size_t>(b)]) {
          const int nq = wb.num_windows * wb.q_len;
          const int nk = wb.num_windows * wb.kv_len;
          gpu::minimax_h3_gather_rows_bf16(stream, q_ring.data(), wb.d_qi.data(),
                                           q_win.data(), nq, D);
          gpu::minimax_h3_gather_rows_bf16(stream, k_ring.data(), wb.d_ki.data(),
                                           k_win.data(), nk, D);
          gpu::minimax_h3_gather_rows_bf16(stream, v_ring.data(), wb.d_ki.data(),
                                           v_win.data(), nk, D);
          gpu::minimax_h3_flash_attention_d64_qk(
              stream, q_win.data(), k_win.data(), v_win.data(), o_win.data(),
              wb.num_windows, wb.q_len, wb.kv_len, cfg_.num_heads);
          gpu::minimax_h3_scatter_rows_bf16(stream, o_win.data(), wb.d_qi.data(),
                                            out_ring.data(), nq, D);
        }

        // 4c. Global rows of block `b` (contiguous at tail of slot `b`) attend to whole block.
        const int gs0 = s0 + (b_rows - S_glob);
        gpu::minimax_h3_flash_attention_d64_qk(
            stream, q_ring.data() + static_cast<std::size_t>(gs0) * D,
            k_ring.data() + static_cast<std::size_t>(s0) * D,
            v_ring.data() + static_cast<std::size_t>(s0) * D,
            out_ring.data() + static_cast<std::size_t>(gs0) * D, 1, S_glob,
            b_rows, cfg_.num_heads);

        // 4d. Run post_attention (to_out + SwiGLU FFN) for every block whose windows finished.
        for (int c : plan.blocks_at[static_cast<std::size_t>(b)]) {
          const int c0 = starts[static_cast<std::size_t>(c)];
          const int c1 = starts[static_cast<std::size_t>(c + 1)];
          const int c_rows = c1 - c0;
          const int cs0 = (c % R) * slot_rows;
          for (int off = 0; off < c_rows; off += chunk_rows) {
            const int nr = std::min(chunk_rows, c_rows - off);
            __nv_bfloat16 *x_slice =
                x.data() + static_cast<std::size_t>(c0 + off) * D;
            const __nv_bfloat16 *a_slice =
                out_ring.data() + static_cast<std::size_t>(cs0 + off) * D;
            run_linear_gated_residual(blas, stream, blk.to_out, a_slice,
                                      blk.scale1.data(), proj_tmp.data(),
                                      act_i8.data(), act_scales.data(), x_slice,
                                      nr);
            run_rmsnorm_linear(blas, stream, blk.ff_w1, x_slice,
                               blk.norm2_w.data(), norm_buf.data(),
                               act_i8.data(), act_scales.data(), ffn_up.data(),
                               nr);
            run_swiglu_linear_gated_residual(
                blas, stream, blk.ff_w2, ffn_up.data(), blk.scale2.data(),
                ffn_act.data(), proj_tmp.data(), act_i8.data(),
                act_scales.data(), x_slice, nr);
          }
        }
      }

#ifdef _WIN32
      // Yield periodically to Windows WDDM so long 1080p clips cannot trigger TDR.
      if (((li + 1) % 6) == 0 && li + 1 < cfg_.num_layers) {
        gpu::check_cuda(cudaStreamSynchronize(stream),
                        "WDDM yield sync during Sol-H3-VAE decode");
      }
#endif
      if (on_chunk_progress) {
        // Report layer progress (0..24) before final block unpatchify.
        on_chunk_progress(li + 1, cfg_.num_layers + nb);
      }
    }
  }

  // 5. Stream norm_out -> proj_out -> unpatchify per native 5-latent block,
  //    trimming the first `frames_to_trim` (3) frames of every block.
  DecodedVideoFrames result;
  result.frames = out_frames;
  result.height = H;
  result.width = W;
  result.rgb8.resize(static_cast<std::size_t>(out_frames) * H * W * 3U);

  const int patch_dim =
      cfg_.out_channels * cfg_.vae_ratio_t * cfg_.vae_ratio * cfg_.vae_ratio;
  const int max_blk_toks = tb * HW;
  const int max_blk_pad = pad_rows_256(max_blk_toks);
  gpu::DeviceBuffer<__nv_bfloat16> norm_out_buf(
      dev_, static_cast<std::size_t>(max_blk_toks) * D);
  gpu::DeviceBuffer<std::int8_t> out_act_i8(
      dev_, static_cast<std::size_t>(max_blk_pad) * D);
  gpu::DeviceBuffer<float> out_act_scales(
      dev_, static_cast<std::size_t>(max_blk_pad));
  gpu::DeviceBuffer<__nv_bfloat16> patches_buf(
      dev_, static_cast<std::size_t>(max_blk_toks) * patch_dim);
  gpu::DeviceBuffer<float> out_f32_buf(
      dev_, static_cast<std::size_t>(cfg_.out_channels) * (tb * cfg_.vae_ratio_t) *
                H * W);

  std::vector<float> blk_host;
  std::vector<float> trimmed_host;
  const std::size_t hw_px = static_cast<std::size_t>(H) * W;
  int write_pos = 0;

  for (int b = 0; b < nb; ++b) {
    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("MiniMax H3 video VAE decoding cancelled");
    }
    const int r0 = starts[static_cast<std::size_t>(b)];
    const int r1 = starts[static_cast<std::size_t>(b + 1)];
    const int tok_rows = (r1 - r0) - S_glob;
    const int tb_b = tok_rows / HW;
    const int raw_frames = tb_b * cfg_.vae_ratio_t;
    const int keep_frames = std::max(0, raw_frames - cfg_.sol_frames_to_trim);

    gpu::minimax_h3_layer_norm(
        stream, x.data() + static_cast<std::size_t>(r0) * D, norm_out_w_.data(),
        norm_out_b_.data(), norm_out_buf.data(), tok_rows, D, cfg_.norm_eps);
    run_linear(blas, stream, proj_out_, norm_out_buf.data(), out_act_i8.data(),
               out_act_scales.data(), patches_buf.data(), tok_rows);
    gpu::minimax_h3_vit_unpatchify(stream, patches_buf.data(),
                                   out_f32_buf.data(), 1, tb_b, lat_h, lat_w,
                                   cfg_.vae_ratio_t, cfg_.vae_ratio, tok_rows);

    const std::size_t raw_elems =
        static_cast<std::size_t>(cfg_.out_channels) * raw_frames * hw_px;
    blk_host.resize(raw_elems);
    gpu::check_cuda(cudaMemcpyAsync(blk_host.data(), out_f32_buf.data(),
                                    raw_elems * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream),
                    "Download Sol-H3-VAE decoded block");
    gpu::check_cuda(cudaStreamSynchronize(stream),
                    "Sync Sol-H3-VAE decoded block");

    if (keep_frames > 0) {
      trimmed_host.resize(static_cast<std::size_t>(cfg_.out_channels) *
                          keep_frames * hw_px);
      for (int c = 0; c < cfg_.out_channels; ++c) {
        std::memcpy(
            trimmed_host.data() +
                static_cast<std::size_t>(c) * keep_frames * hw_px,
            blk_host.data() + (static_cast<std::size_t>(c) * raw_frames +
                               cfg_.sol_frames_to_trim) *
                                  hw_px,
            static_cast<std::size_t>(keep_frames) * hw_px * sizeof(float));
      }
      finalize_frames_to_rgb8(trimmed_host.data(), keep_frames, H, W, write_pos,
                              out_frames, result.rgb8);
      write_pos +=
          std::min(keep_frames, std::max(0, out_frames - write_pos));
    }

    if (on_chunk_progress) {
      on_chunk_progress(cfg_.num_layers + b + 1, cfg_.num_layers + nb);
    }
  }

  return result;
}

DecodedVideoFrames
MiniMaxH3VideoVAE::decode(cublasHandle_t blas, cudaStream_t stream,
                          const float *z_cthw_f32, int lat_t, int lat_h,
                          int lat_w, const std::function<bool()> &is_cancelled,
                          const std::function<void(int, int)> &on_chunk_progress) {
  gpu::DeviceGuard guard(dev_);

  if (noncausal_) {
    return decode_noncausal(blas, stream, z_cthw_f32, lat_t, lat_h, lat_w,
                            is_cancelled, on_chunk_progress);
  }

  const int C = cfg_.in_channels;
  const int H = lat_h * cfg_.vae_ratio;
  const int W = lat_w * cfg_.vae_ratio;
  const int out_frames = output_frame_count(lat_t);

  // Copy & denormalize z on GPU, then pull to host for chunk/tile slicing.
  const std::size_t z_elems = static_cast<std::size_t>(C) * lat_t * lat_h * lat_w;
  gpu::DeviceBuffer<float> z_denorm(dev_, z_elems);
  gpu::check_cuda(cudaMemcpyAsync(z_denorm.data(), z_cthw_f32,
                                  z_elems * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy H3 video latent for VAE denorm");
  gpu::minimax_h3_vae_denorm_latent(stream, z_denorm.data(),
                                    latents_mean_.data(), latents_std_.data(),
                                    C, lat_t, lat_h, lat_w);
  std::vector<float> z_host(z_elems);
  gpu::check_cuda(cudaMemcpyAsync(z_host.data(), z_denorm.data(),
                                  z_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Download denormalized H3 video latent");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync denormalized H3 video latent");
  z_denorm.reset();

  DecodedVideoFrames result;
  result.frames = out_frames;
  result.height = H;
  result.width = W;
  result.rgb8.resize(static_cast<std::size_t>(out_frames) * H * W * 3U);

  const std::size_t hw = static_cast<std::size_t>(H) * W;
  const std::size_t lat_hw = static_cast<std::size_t>(lat_h) * lat_w;

  if (lat_t == 1) {
    std::vector<float> rep_z(static_cast<std::size_t>(C) * tokens_chunk_size_ *
                             lat_hw);
    for (int c = 0; c < C; ++c) {
      const float *src = z_host.data() + static_cast<std::size_t>(c) * lat_hw;
      for (int t = 0; t < tokens_chunk_size_; ++t) {
        std::memcpy(
            rep_z.data() +
                (static_cast<std::size_t>(c) * tokens_chunk_size_ + t) * lat_hw,
            src, lat_hw * sizeof(float));
      }
    }
    std::vector<float> clip_dec;
    decode_clip_tiled(blas, stream, rep_z, tokens_chunk_size_, lat_h, lat_w,
                      clip_dec, is_cancelled);
    const int T_dec = tokens_chunk_size_ * cfg_.vae_ratio_t;
    std::vector<float> single_frame(3U * hw);
    for (int c = 0; c < 3; ++c) {
      std::memcpy(
          single_frame.data() + static_cast<std::size_t>(c) * hw,
          clip_dec.data() +
              (static_cast<std::size_t>(c) * T_dec + frame_pre_padding_) * hw,
          hw * sizeof(float));
    }
    finalize_frames_to_rgb8(single_frame.data(), 1, H, W, 0, 1, result.rgb8);
    if (on_chunk_progress) {
      on_chunk_progress(1, 1);
    }
    return result;
  }

  int pad_tokens = 0;
  int num_chunks = 0;
  compute_temporal_chunks(lat_t, cfg_.token_drop, tokens_chunk_size_,
                          pad_tokens, num_chunks);
  const int z_padded_t = lat_t + pad_tokens;
  std::vector<float> z_pad(static_cast<std::size_t>(C) * z_padded_t * lat_hw);
  for (int c = 0; c < C; ++c) {
    const float *src_c =
        z_host.data() + static_cast<std::size_t>(c) * lat_t * lat_hw;
    float *dst_c =
        z_pad.data() + static_cast<std::size_t>(c) * z_padded_t * lat_hw;
    std::memcpy(dst_c, src_c,
                static_cast<std::size_t>(lat_t) * lat_hw * sizeof(float));
    const float *last_t = src_c + static_cast<std::size_t>(lat_t - 1) * lat_hw;
    for (int p = 0; p < pad_tokens; ++p) {
      std::memcpy(dst_c + static_cast<std::size_t>(lat_t + p) * lat_hw, last_t,
                  lat_hw * sizeof(float));
    }
  }

  const int chunk_dec = tokens_chunk_size_ * cfg_.vae_ratio_t;
  const int split_count = (cfg_.token_drop > 0 ? 1 : 0) + 1;

  std::vector<float> dec_overlap;
  int dec_overlap_frames = 0;
  int write_pos = 0;

  std::vector<float> clip_z;
  std::vector<float> clip_dec;

  for (int i = 0; i < num_chunks; ++i) {
    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("MiniMax H3 video VAE decoding cancelled");
    }
    const int t_start = i * tokens_chunk_size_;
    const int t_end =
        std::min(z_padded_t, t_start + tokens_chunk_size_ + token_overlap_);
    const int clip_t = t_end - t_start;

    clip_z.resize(static_cast<std::size_t>(C) * clip_t * lat_hw);
    for (int c = 0; c < C; ++c) {
      std::memcpy(
          clip_z.data() + static_cast<std::size_t>(c) * clip_t * lat_hw,
          z_pad.data() +
              (static_cast<std::size_t>(c) * z_padded_t + t_start) * lat_hw,
          static_cast<std::size_t>(clip_t) * lat_hw * sizeof(float));
    }

    decode_clip_tiled(blas, stream, clip_z, clip_t, lat_h, lat_w, clip_dec,
                      is_cancelled);
    const int clip_frames = clip_t * cfg_.vae_ratio_t;

    for (int j = 0; j < split_count; ++j) {
      const int f_start = j * chunk_dec;
      const int f_end = std::min(f_start + chunk_dec, clip_frames);
      const int trimmed_start = f_start + frame_pre_padding_;
      const int part_frames = std::max(0, f_end - trimmed_start);

      std::vector<float> part(static_cast<std::size_t>(3) * part_frames * hw);
      for (int c = 0; c < 3; ++c) {
        if (part_frames > 0) {
          std::memcpy(
              part.data() + static_cast<std::size_t>(c) * part_frames * hw,
              clip_dec.data() +
                  (static_cast<std::size_t>(c) * clip_frames + trimmed_start) *
                      hw,
              static_cast<std::size_t>(part_frames) * hw * sizeof(float));
        }
      }

      if (j == 0) {
        if (dec_overlap_frames > 0 && part_frames > 0) {
          const int ov =
              std::min({dec_overlap_frames, part_frames, frame_overlap_});
          for (int c = 0; c < 3; ++c) {
            const float *a_c =
                dec_overlap.data() +
                static_cast<std::size_t>(c) * dec_overlap_frames * hw;
            float *b_c =
                part.data() + static_cast<std::size_t>(c) * part_frames * hw;
            for (int f = 0; f < ov; ++f) {
              const float wb = static_cast<float>(f) / static_cast<float>(ov);
              const float wa = 1.0F - wb;
              const float *a_f =
                  a_c + static_cast<std::size_t>(dec_overlap_frames - ov + f) * hw;
              float *b_f = b_c + static_cast<std::size_t>(f) * hw;
              for (std::size_t p = 0; p < hw; ++p) {
                b_f[p] = a_f[p] * wa + b_f[p] * wb;
              }
            }
          }
          dec_overlap.clear();
          dec_overlap_frames = 0;
        }
        finalize_frames_to_rgb8(part.data(), part_frames, H, W, write_pos,
                                out_frames, result.rgb8);
        write_pos += std::min(part_frames, std::max(0, out_frames - write_pos));
      } else {
        dec_overlap = std::move(part);
        dec_overlap_frames = part_frames;
      }
    }

    if (i == num_chunks - 1 && dec_overlap_frames > 0) {
      finalize_frames_to_rgb8(dec_overlap.data(), dec_overlap_frames, H, W,
                              write_pos, out_frames, result.rgb8);
      write_pos +=
          std::min(dec_overlap_frames, std::max(0, out_frames - write_pos));
      dec_overlap.clear();
      dec_overlap_frames = 0;
    }

    if (on_chunk_progress) {
      on_chunk_progress(i + 1, num_chunks);
    }
  }

  return result;
}

// ============================================================================
// MiniMaxH3VideoVAEEncoder (3D Causal CNN EncoderFCN3D + quant_conv)
// ============================================================================
namespace {

gpu::DeviceBuffer<__half> load_f16_buf(DeviceId dev, cudaStream_t stream,
                                       const SafeTensorsFile &st,
                                       const std::string &key) {
  const auto u16 = read_tensor_as_half_u16(st, key, gpu::HalfDType::FP16);
  gpu::DeviceBuffer<__half> buf(dev, u16.size());
  gpu::check_cuda(cudaMemcpyAsync(buf.data(), u16.data(),
                                  u16.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 VAE encoder F16 tensor");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync H3 VAE encoder F16 tensor upload");
  return buf;
}

void blend_moments_2d_inplace(const float *a, float *b, int c, int t, int h_a,
                              int w_a, int h_b, int w_b, int overlap,
                              bool along_h) {
  const int ext =
      along_h ? std::min({h_a, h_b, overlap}) : std::min({w_a, w_b, overlap});
  if (ext <= 0) {
    return;
  }
  for (int ci = 0; ci < c; ++ci) {
    for (int ti = 0; ti < t; ++ti) {
      const float *pa =
          a + (static_cast<std::size_t>(ci) * t + ti) * h_a * w_a;
      float *pb = b + (static_cast<std::size_t>(ci) * t + ti) * h_b * w_b;
      if (along_h) {
        for (int y = 0; y < ext; ++y) {
          const float wb = static_cast<float>(y) / static_cast<float>(ext);
          const float wa = 1.0F - wb;
          const float *ra = pa + static_cast<std::size_t>(h_a - ext + y) * w_a;
          float *rb = pb + static_cast<std::size_t>(y) * w_b;
          for (int x = 0; x < w_b; ++x) {
            rb[x] = ra[x] * wa + rb[x] * wb;
          }
        }
      } else {
        for (int y = 0; y < h_b; ++y) {
          const float *ra = pa + static_cast<std::size_t>(y) * w_a;
          float *rb = pb + static_cast<std::size_t>(y) * w_b;
          for (int x = 0; x < ext; ++x) {
            const float wb = static_cast<float>(x) / static_cast<float>(ext);
            const float wa = 1.0F - wb;
            rb[x] = ra[w_a - ext + x] * wa + rb[x] * wb;
          }
        }
      }
    }
  }
}

} // namespace

MiniMaxH3VideoVAEEncoder::Conv3dF16
MiniMaxH3VideoVAEEncoder::load_conv3d(cudaStream_t stream,
                                      const SafeTensorsFile &st,
                                      const std::string &prefix) {
  Conv3dF16 c;
  const std::string wk = prefix + ".weight";
  const TensorMeta &wm = st.meta(wk);
  if (wm.shape.size() != 5) {
    throw std::runtime_error("Expected 5D Conv3d weight for " + wk);
  }
  c.c_out = static_cast<int>(wm.shape[0]);
  c.c_in = static_cast<int>(wm.shape[1]);
  c.kt = static_cast<int>(wm.shape[2]);
  c.kh = static_cast<int>(wm.shape[3]);
  c.kw = static_cast<int>(wm.shape[4]);
  c.weight = load_f16_buf(dev_, stream, st, wk);
  const std::string bk = prefix + ".bias";
  if (st.has(bk)) {
    c.bias = load_f16_buf(dev_, stream, st, bk);
  }
  weight_bytes_ += c.bytes();
  return c;
}

MiniMaxH3VideoVAEEncoder::GroupNormF16
MiniMaxH3VideoVAEEncoder::load_gn(cudaStream_t stream,
                                  const SafeTensorsFile &st,
                                  const std::string &prefix) {
  GroupNormF16 gn;
  const std::string wk = prefix + ".weight";
  const TensorMeta &wm = st.meta(wk);
  gn.channels = static_cast<int>(wm.shape[0]);
  gn.weight = load_f16_buf(dev_, stream, st, wk);
  gn.bias = load_f16_buf(dev_, stream, st, prefix + ".bias");
  weight_bytes_ += gn.bytes();
  return gn;
}

MiniMaxH3VideoVAEEncoder::MiniMaxH3VideoVAEEncoder(
    DeviceId dev, cudaStream_t stream, const std::string &safetensors_path)
    : dev_(dev) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path, /*map_file=*/false);
  if (!st.has("encoder.conv_in.weight") || !st.has("quant_conv.weight")) {
    throw std::invalid_argument(
        "MiniMaxH3VideoVAEEncoder requires a checkpoint with encoder.* and "
        "quant_conv.*: " +
        safetensors_path);
  }

  // Load latents_mean / latents_std (24 floats) on host.
  auto read_24_f32 = [&](const std::string &key, std::array<float, 24> &dst) {
    const TensorMeta &tm = st.meta(key);
    std::vector<std::byte> raw(tm.nbytes);
    st.read_into(key, raw.data(), tm.nbytes);
    if (tm.dtype == TensorDType::F32) {
      std::memcpy(dst.data(), raw.data(), 24 * sizeof(float));
    } else if (tm.dtype == TensorDType::F16) {
      const auto *src = reinterpret_cast<const __half *>(raw.data());
      for (int i = 0; i < 24; ++i) {
        dst[static_cast<std::size_t>(i)] = __half2float(src[i]);
      }
    } else if (tm.dtype == TensorDType::BF16) {
      const auto *src = reinterpret_cast<const std::uint16_t *>(raw.data());
      for (int i = 0; i < 24; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(&dst[static_cast<std::size_t>(i)], &bits, sizeof(float));
      }
    } else {
      throw std::runtime_error("Unsupported dtype for " + key);
    }
  };
  read_24_f32("latents_mean", latents_mean_host_);
  read_24_f32("latents_std", latents_std_host_);

  conv_in_ = load_conv3d(stream, st, "encoder.conv_in");

  constexpr int SPACE_DOWN[6] = {2, 2, 2, 2, 1, 1};
  constexpr int TIME_DOWN[6] = {1, 2, 2, 1, 1, 1};
  for (int lvl = 0; lvl < 6; ++lvl) {
    auto &dl = levels_[static_cast<std::size_t>(lvl)];
    const std::string lp = "encoder.down." + std::to_string(lvl);
    for (int bi = 0; bi < 2; ++bi) {
      auto &rb = dl.blocks[static_cast<std::size_t>(bi)];
      const std::string bp = lp + ".block." + std::to_string(bi);
      const std::string sc_key = bp + ".nin_shortcut.weight";
      rb.has_shortcut = st.has(sc_key);
      if (rb.has_shortcut) {
        rb.nin_shortcut = load_conv3d(stream, st, bp + ".nin_shortcut");
      }
      if (!st.has(bp + ".conv1.weight")) {
        rb.shortcut_only = true;
      } else {
        rb.norm1 = load_gn(stream, st, bp + ".norm1");
        rb.norm2 = load_gn(stream, st, bp + ".norm2");
        rb.conv1 = load_conv3d(stream, st, bp + ".conv1");
        rb.conv2 = load_conv3d(stream, st, bp + ".conv2");
      }
    }
    dl.time_stride = TIME_DOWN[lvl];
    dl.space_stride = SPACE_DOWN[lvl];
    const std::string ds_key = lp + ".downsample.conv.weight";
    if (st.has(ds_key)) {
      dl.has_downsample = true;
      dl.downsample = load_conv3d(stream, st, lp + ".downsample.conv");
    }
  }

  norm_out_ = load_gn(stream, st, "encoder.norm_out");
  conv_out_ = load_conv3d(stream, st, "encoder.conv_out");
  quant_conv_ = load_conv3d(stream, st, "quant_conv");
}

std::vector<float> MiniMaxH3VideoVAEEncoder::encode_moments_tile(
    cublasHandle_t blas, cudaStream_t stream,
    const std::vector<__half> &tile_f16, int clip_t, int tile_h, int tile_w,
    gpu::DeviceBuffer<__half> &col_scratch, int &out_lat_t) {
  constexpr float GN_EPS = 1.0e-6F;
  constexpr int GN_GROUPS = 32;

  gpu::DeviceBuffer<__half> x(dev_, tile_f16.size());
  gpu::check_cuda(cudaMemcpyAsync(x.data(), tile_f16.data(),
                                  tile_f16.size() * sizeof(__half),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 VAE encoder tile");

  int cur_c = conv_in_.c_out;
  int cur_t = clip_t;
  int cur_h = tile_h;
  int cur_w = tile_w;

  gpu::DeviceBuffer<__half> h(
      dev_, static_cast<std::size_t>(cur_c) * cur_t * cur_h * cur_w);
  gpu::minimax_h3_enc_causal_conv3d_f16(
      blas, stream, x.data(), conv_in_.weight.data(), conv_in_.bias.data(),
      nullptr, h.data(), col_scratch.data(), col_scratch.size(), conv_in_.c_in,
      conv_in_.c_out, cur_t, cur_h, cur_w, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1);
  x.reset();

  for (int lvl = 0; lvl < 6; ++lvl) {
    const auto &dl = levels_[static_cast<std::size_t>(lvl)];
    for (int bi = 0; bi < 2; ++bi) {
      const auto &rb = dl.blocks[static_cast<std::size_t>(bi)];
      if (rb.shortcut_only) {
        if (rb.has_shortcut) {
          const int next_c = rb.nin_shortcut.c_out;
          gpu::DeviceBuffer<__half> sc(
              dev_, static_cast<std::size_t>(next_c) * cur_t * cur_h * cur_w);
          gpu::minimax_h3_enc_causal_conv3d_f16(
              blas, stream, h.data(), rb.nin_shortcut.weight.data(),
              rb.nin_shortcut.bias.data(), nullptr, sc.data(),
              col_scratch.data(), col_scratch.size(), rb.nin_shortcut.c_in,
              next_c, cur_t, cur_h, cur_w, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0);
          h = std::move(sc);
          cur_c = next_c;
        }
        continue;
      }

      const int out_c = rb.conv1.c_out;
      gpu::DeviceBuffer<__half> tmp_in(
          dev_, static_cast<std::size_t>(cur_c) * cur_t * cur_h * cur_w);
      gpu::minimax_h3_enc_groupnorm_silu_f16(
          stream, h.data(), rb.norm1.weight.data(), rb.norm1.bias.data(),
          tmp_in.data(), cur_c, cur_t, cur_h, cur_w, GN_GROUPS, GN_EPS, true);

      gpu::DeviceBuffer<__half> mid(
          dev_, static_cast<std::size_t>(out_c) * cur_t * cur_h * cur_w);
      gpu::minimax_h3_enc_causal_conv3d_f16(
          blas, stream, tmp_in.data(), rb.conv1.weight.data(),
          rb.conv1.bias.data(), nullptr, mid.data(), col_scratch.data(),
          col_scratch.size(), cur_c, out_c, cur_t, cur_h, cur_w, 3, 3, 3, 1, 1,
          1, 1, 1, 1, 1);
      tmp_in.reset();

      gpu::DeviceBuffer<__half> residual;
      const __half *res_ptr = h.data();
      if (rb.has_shortcut) {
        residual = gpu::DeviceBuffer<__half>(
            dev_, static_cast<std::size_t>(out_c) * cur_t * cur_h * cur_w);
        gpu::minimax_h3_enc_causal_conv3d_f16(
            blas, stream, h.data(), rb.nin_shortcut.weight.data(),
            rb.nin_shortcut.bias.data(), nullptr, residual.data(),
            col_scratch.data(), col_scratch.size(), cur_c, out_c, cur_t, cur_h,
            cur_w, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0);
        res_ptr = residual.data();
        h.reset();
      }

      gpu::DeviceBuffer<__half> mid_norm(
          dev_, static_cast<std::size_t>(out_c) * cur_t * cur_h * cur_w);
      gpu::minimax_h3_enc_groupnorm_silu_f16(
          stream, mid.data(), rb.norm2.weight.data(), rb.norm2.bias.data(),
          mid_norm.data(), out_c, cur_t, cur_h, cur_w, GN_GROUPS, GN_EPS, true);
      mid.reset();

      gpu::DeviceBuffer<__half> out_buf(
          dev_, static_cast<std::size_t>(out_c) * cur_t * cur_h * cur_w);
      gpu::minimax_h3_enc_causal_conv3d_f16(
          blas, stream, mid_norm.data(), rb.conv2.weight.data(),
          rb.conv2.bias.data(), res_ptr, out_buf.data(), col_scratch.data(),
          col_scratch.size(), out_c, out_c, cur_t, cur_h, cur_w, 3, 3, 3, 1, 1,
          1, 1, 1, 1, 1);
      h = std::move(out_buf);
      cur_c = out_c;
    }

    if (dl.has_downsample) {
      const int st_t = dl.time_stride;
      const int st_s = dl.space_stride;
      const int pad_r = (st_s == 2) ? 1 : 0;
      const int pad_b = (st_s == 2) ? 1 : 0;
      const int next_t = (cur_t + 2 - 3) / st_t + 1;
      const int next_h = (cur_h + pad_b - 3) / st_s + 1;
      const int next_w = (cur_w + pad_r - 3) / st_s + 1;
      const int out_c = dl.downsample.c_out;
      gpu::DeviceBuffer<__half> ds(
          dev_, static_cast<std::size_t>(out_c) * next_t * next_h * next_w);
      gpu::minimax_h3_enc_causal_conv3d_f16(
          blas, stream, h.data(), dl.downsample.weight.data(),
          dl.downsample.bias.data(), nullptr, ds.data(), col_scratch.data(),
          col_scratch.size(), cur_c, out_c, cur_t, cur_h, cur_w, 3, 3, 3, st_t,
          st_s, 1, /*pad_top=*/0, pad_b, /*pad_left=*/0, pad_r);
      h = std::move(ds);
      cur_c = out_c;
      cur_t = next_t;
      cur_h = next_h;
      cur_w = next_w;
    }
  }

  // norm_out + SiLU -> conv_out (48 ch) -> quant_conv (48 ch)
  gpu::DeviceBuffer<__half> norm_out_buf(
      dev_, static_cast<std::size_t>(cur_c) * cur_t * cur_h * cur_w);
  gpu::minimax_h3_enc_groupnorm_silu_f16(
      stream, h.data(), norm_out_.weight.data(), norm_out_.bias.data(),
      norm_out_buf.data(), cur_c, cur_t, cur_h, cur_w, GN_GROUPS, GN_EPS, true);
  h.reset();

  gpu::DeviceBuffer<__half> pre_q(
      dev_, static_cast<std::size_t>(48) * cur_t * cur_h * cur_w);
  gpu::minimax_h3_enc_causal_conv3d_f16(
      blas, stream, norm_out_buf.data(), conv_out_.weight.data(),
      conv_out_.bias.data(), nullptr, pre_q.data(), col_scratch.data(),
      col_scratch.size(), cur_c, 48, cur_t, cur_h, cur_w, 3, 3, 3, 1, 1, 1, 1,
      1, 1, 1);
  norm_out_buf.reset();

  gpu::DeviceBuffer<__half> moments(
      dev_, static_cast<std::size_t>(48) * cur_t * cur_h * cur_w);
  gpu::minimax_h3_enc_causal_conv3d_f16(
      blas, stream, pre_q.data(), quant_conv_.weight.data(),
      quant_conv_.bias.data(), nullptr, moments.data(), col_scratch.data(),
      col_scratch.size(), 48, 48, cur_t, cur_h, cur_w, 1, 1, 1, 1, 1, 0, 0, 0,
      0, 0);
  pre_q.reset();

  std::vector<__half> host_f16(moments.size());
  gpu::check_cuda(cudaMemcpyAsync(host_f16.data(), moments.data(),
                                  host_f16.size() * sizeof(__half),
                                  cudaMemcpyDeviceToHost, stream),
                  "Download H3 VAE encoder moments");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync H3 VAE encoder tile");

  out_lat_t = cur_t;
  std::vector<float> out_f32(host_f16.size());
  for (std::size_t i = 0; i < host_f16.size(); ++i) {
    out_f32[i] = __half2float(host_f16[i]);
  }
  return out_f32;
}

std::vector<float> MiniMaxH3VideoVAEEncoder::encode_moments_tiled(
    cublasHandle_t blas, cudaStream_t stream,
    const std::vector<__half> &clip_f16, int clip_t, int height, int width,
    gpu::DeviceBuffer<__half> &col_scratch, int &out_lat_t) {
  constexpr int TILE_SIZE = 256;
  constexpr int TILE_OVERLAP_MIN = 64;
  constexpr int VAE_RATIO = 16;

  const TileSplit ys = split_tiles_1d(height, TILE_SIZE, TILE_OVERLAP_MIN, VAE_RATIO);
  const TileSplit xs = split_tiles_1d(width, TILE_SIZE, TILE_OVERLAP_MIN, VAE_RATIO);
  const int ny = static_cast<int>(ys.starts.size());
  const int nx = static_cast<int>(xs.starts.size());

  std::vector<std::vector<std::vector<float>>> tiles(
      static_cast<std::size_t>(ny),
      std::vector<std::vector<float>>(static_cast<std::size_t>(nx)));

  int lat_t = 0;
  for (int iy = 0; iy < ny; ++iy) {
    const int y0 = ys.starts[static_cast<std::size_t>(iy)];
    const int th = ys.lens[static_cast<std::size_t>(iy)];
    for (int ix = 0; ix < nx; ++ix) {
      const int x0 = xs.starts[static_cast<std::size_t>(ix)];
      const int tw = xs.lens[static_cast<std::size_t>(ix)];

      std::vector<__half> tile_in(static_cast<std::size_t>(3) * clip_t * th * tw);
      for (int c = 0; c < 3; ++c) {
        for (int ti = 0; ti < clip_t; ++ti) {
          for (int y = 0; y < th; ++y) {
            const __half *src =
                clip_f16.data() +
                (((static_cast<std::size_t>(c) * clip_t + ti) * height +
                  (y0 + y)) *
                 width) +
                x0;
            __half *dst =
                tile_in.data() +
                (((static_cast<std::size_t>(c) * clip_t + ti) * th + y) * tw);
            std::memcpy(dst, src, static_cast<std::size_t>(tw) * sizeof(__half));
          }
        }
      }
      int tile_lat_t = 0;
      tiles[static_cast<std::size_t>(iy)][static_cast<std::size_t>(ix)] =
          encode_moments_tile(blas, stream, tile_in, clip_t, th, tw, col_scratch,
                              tile_lat_t);
      lat_t = tile_lat_t;
    }
  }

  out_lat_t = lat_t;
  const int lat_h = height / VAE_RATIO;
  const int lat_w = width / VAE_RATIO;
  std::vector<float> out(static_cast<std::size_t>(48) * lat_t * lat_h * lat_w,
                         0.0F);

  int dst_y = 0;
  for (int iy = 0; iy < ny; ++iy) {
    const int th_lat = ys.lens[static_cast<std::size_t>(iy)] / VAE_RATIO;
    const int trim_b =
        (iy + 1 < ny) ? (ys.overlaps[static_cast<std::size_t>(iy)] / VAE_RATIO) : 0;
    const int keep_h = th_lat - trim_b;
    int dst_x = 0;
    for (int ix = 0; ix < nx; ++ix) {
      const int tw_lat = xs.lens[static_cast<std::size_t>(ix)] / VAE_RATIO;
      const int trim_r =
          (ix + 1 < nx) ? (xs.overlaps[static_cast<std::size_t>(ix)] / VAE_RATIO)
                        : 0;
      const int keep_w = tw_lat - trim_r;

      // Exact ComfyUI tiled_encode blending order: blend against original
      // unblended top/left neighbor tiles[iy-1][ix] and tiles[iy][ix-1].
      std::vector<float> cur =
          tiles[static_cast<std::size_t>(iy)][static_cast<std::size_t>(ix)];
      if (iy > 0) {
        const int ov_y =
            ys.overlaps[static_cast<std::size_t>(iy - 1)] / VAE_RATIO;
        const int top_h = ys.lens[static_cast<std::size_t>(iy - 1)] / VAE_RATIO;
        blend_moments_2d_inplace(
            tiles[static_cast<std::size_t>(iy - 1)][static_cast<std::size_t>(ix)]
                .data(),
            cur.data(), 48, lat_t, top_h, tw_lat, th_lat, tw_lat, ov_y, true);
      }
      if (ix > 0) {
        const int ov_x =
            xs.overlaps[static_cast<std::size_t>(ix - 1)] / VAE_RATIO;
        const int left_w = xs.lens[static_cast<std::size_t>(ix - 1)] / VAE_RATIO;
        blend_moments_2d_inplace(
            tiles[static_cast<std::size_t>(iy)][static_cast<std::size_t>(ix - 1)]
                .data(),
            cur.data(), 48, lat_t, th_lat, left_w, th_lat, tw_lat, ov_x, false);
      }

      for (int c = 0; c < 48; ++c) {
        for (int ti = 0; ti < lat_t; ++ti) {
          for (int y = 0; y < keep_h; ++y) {
            const float *src =
                cur.data() +
                (((static_cast<std::size_t>(c) * lat_t + ti) * th_lat + y) *
                 tw_lat);
            float *dst =
                out.data() +
                (((static_cast<std::size_t>(c) * lat_t + ti) * lat_h +
                  (dst_y + y)) *
                 lat_w) +
                dst_x;
            std::memcpy(dst, src, static_cast<std::size_t>(keep_w) * sizeof(float));
          }
        }
      }
      dst_x += keep_w;
    }
    dst_y += keep_h;
  }

  return out;
}

std::vector<float> MiniMaxH3VideoVAEEncoder::encode_rgb8(
    cublasHandle_t blas, cudaStream_t stream, const std::uint8_t *rgb8,
    int frames, int height, int width, int &out_lat_t) {
  gpu::DeviceGuard guard(dev_);
  if (frames <= 0 || height <= 0 || width <= 0 || (height % 16) != 0 ||
      (width % 16) != 0) {
    throw std::invalid_argument(
        "MiniMaxH3VideoVAEEncoder::encode_rgb8 requires positive frames and "
        "height/width divisible by 16");
  }

  constexpr int CLIP_LENGTH = 17;
  constexpr int TOKEN_DROP = 3;
  constexpr std::size_t COL_SCRATCH_ELEMS = 32ULL * 1024ULL * 1024ULL; // 64 MB FP16
  gpu::DeviceBuffer<__half> col_scratch(dev_, COL_SCRATCH_ELEMS);

  const int lat_h = height / 16;
  const int lat_w = width / 16;
  const std::size_t hw =
      static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  const std::size_t lat_hw =
      static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);

  auto pack_norm_clip = [&](int f_start, int clip_t) -> std::vector<__half> {
    std::vector<__half> clip(static_cast<std::size_t>(3) * clip_t * hw);
    for (int ti = 0; ti < clip_t; ++ti) {
      const int fi = std::min(f_start + ti, frames - 1);
      const std::uint8_t *src =
          rgb8 + static_cast<std::size_t>(fi) * hw * 3U;
      for (int c = 0; c < 3; ++c) {
        const float mean = IMAGENET_MEAN[c];
        const float inv_std = 1.0F / IMAGENET_STD[c];
        __half *dst =
            clip.data() + (static_cast<std::size_t>(c) * clip_t + ti) * hw;
        for (std::size_t p = 0; p < hw; ++p) {
          const float v =
              (static_cast<float>(src[p * 3U + c]) * (1.0F / 255.0F) - mean) *
              inv_std;
          dst[p] = __float2half(v);
        }
      }
    }
    return clip;
  };

  std::vector<float> moments_all;
  int total_lat_t = 0;

  if (frames == 1) {
    const auto clip = pack_norm_clip(0, 1);
    moments_all = encode_moments_tiled(blas, stream, clip, 1, height, width,
                                       col_scratch, total_lat_t);
  } else {
    const int num_chunks = (frames + CLIP_LENGTH - 1) / CLIP_LENGTH;
    std::vector<std::vector<float>> chunks;
    std::vector<int> chunk_ts;
    chunks.reserve(static_cast<std::size_t>(num_chunks));
    chunk_ts.reserve(static_cast<std::size_t>(num_chunks));
    int sum_t = 0;
    for (int ci = 0; ci < num_chunks; ++ci) {
      const auto clip = pack_norm_clip(ci * CLIP_LENGTH, CLIP_LENGTH);
      int ct = 0;
      chunks.push_back(encode_moments_tiled(blas, stream, clip, CLIP_LENGTH,
                                            height, width, col_scratch, ct));
      chunk_ts.push_back(ct);
      sum_t += ct;
    }
    total_lat_t = std::max(1, sum_t - TOKEN_DROP);
    moments_all.resize(static_cast<std::size_t>(48) * total_lat_t * lat_hw);
    int dst_t = 0;
    for (int ci = 0; ci < num_chunks && dst_t < total_lat_t; ++ci) {
      const int ct = chunk_ts[static_cast<std::size_t>(ci)];
      const int copy_t = std::min(ct, total_lat_t - dst_t);
      const auto &ch = chunks[static_cast<std::size_t>(ci)];
      for (int c = 0; c < 48; ++c) {
        std::memcpy(
            moments_all.data() +
                (static_cast<std::size_t>(c) * total_lat_t + dst_t) * lat_hw,
            ch.data() + static_cast<std::size_t>(c) * ct * lat_hw,
            static_cast<std::size_t>(copy_t) * lat_hw * sizeof(float));
      }
      dst_t += copy_t;
    }
  }

  out_lat_t = total_lat_t;
  std::vector<float> z_norm(static_cast<std::size_t>(24) * total_lat_t * lat_hw);
  const std::size_t thw = static_cast<std::size_t>(total_lat_t) * lat_hw;
  for (int c = 0; c < 24; ++c) {
    const float mean = latents_mean_host_[static_cast<std::size_t>(c)];
    const float inv_std = 1.0F / latents_std_host_[static_cast<std::size_t>(c)];
    const float *src = moments_all.data() + static_cast<std::size_t>(c) * thw;
    float *dst = z_norm.data() + static_cast<std::size_t>(c) * thw;
    for (std::size_t i = 0; i < thw; ++i) {
      dst[i] = (src[i] - mean) * inv_std;
    }
  }
  return z_norm;
}

} // namespace mdit::models
