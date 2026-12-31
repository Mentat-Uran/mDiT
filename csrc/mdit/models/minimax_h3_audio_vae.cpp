#include "models/minimax_h3_audio_vae.hpp"
#include "cuda/dit/minimax_h3.hpp"
#include "cuda/vae/minimax_h3.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mdit::models {
namespace {

constexpr int UPSAMPLE_RATES[7] = {5, 5, 2, 2, 2, 2, 2};
constexpr int UPSAMPLE_KERNELS[7] = {9, 9, 4, 4, 4, 4, 4};
constexpr int RESBLOCK_KERNELS[3] = {3, 7, 11};
constexpr int RESBLOCK_DILATIONS[3] = {1, 3, 5};
constexpr int HOP_LENGTH = 800; // 5 * 5 * 2 * 2 * 2 * 2 * 2

gpu::DeviceBuffer<float> load_f32_direct(DeviceId dev, cudaStream_t stream,
                                         const SafeTensorsFile &st,
                                         const std::string &key,
                                         std::size_t &bytes_accum) {
  const TensorMeta &tm = st.meta(key);
  if (tm.dtype != TensorDType::F32) {
    throw std::runtime_error("Expected F32 tensor in H3 Audio VAE: " + key);
  }
  const auto span = st.data(key);
  const std::size_t count = span.size() / sizeof(float);
  gpu::DeviceBuffer<float> buf(dev, count);
  gpu::check_cuda(cudaMemcpyAsync(buf.data(), span.data(), span.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 Audio VAE F32 tensor");
  bytes_accum += buf.bytes();
  return buf;
}

} // namespace

MiniMaxH3AudioVAE::MiniMaxH3AudioVAE(DeviceId dev, cudaStream_t stream,
                                     const std::string &safetensors_path)
    : dev_(dev) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  auto load_f32 = [&](const std::string &key) {
    return load_f32_direct(dev_, stream, st, key, weight_bytes_);
  };

  auto load_conv = [&](const std::string &prefix, int c_in, int c_out, int k,
                       int stride, int pad, int dil, bool has_bias) {
    Conv1dWeights cw;
    cw.weight = load_f32(prefix + ".weight");
    if (has_bias) {
      cw.bias = load_f32(prefix + ".bias");
    }
    cw.c_in = c_in;
    cw.c_out = c_out;
    cw.kernel = k;
    cw.stride = stride;
    cw.padding = pad;
    cw.dilation = dil;
    return cw;
  };

  auto load_act = [&](const std::string &prefix) {
    Activation1dWeights aw;
    aw.log_alpha = load_f32(prefix + ".act.alpha");
    aw.log_beta = load_f32(prefix + ".act.beta");
    aw.up_filter = load_f32(prefix + ".upsample.filter");
    aw.down_filter = load_f32(prefix + ".downsample.lowpass.filter");
    return aw;
  };

  latents_mean_ = load_f32("latents_mean");
  latents_std_ = load_f32("latents_std");

  dec_in_proj_ = load_conv("dec_in_proj", 32, 2048, 1, 1, 0, 1, true);
  conv_pre_ = load_conv("decoder.conv_pre", 2048, 1024, 7, 1, 3, 1, true);

  for (int i = 0; i < NUM_UPSAMPLES; ++i) {
    const int in_ch = 1024 >> i;
    const int out_ch = 1024 >> (i + 1);
    const int u = UPSAMPLE_RATES[i];
    const int k = UPSAMPLE_KERNELS[i];
    const int pad = (k - u) / 2;
    ups_[static_cast<std::size_t>(i)] =
        load_conv("decoder.ups." + std::to_string(i) + ".0", in_ch, out_ch, k,
                  u, pad, 1, true);

    for (int j = 0; j < NUM_KERNELS; ++j) {
      const int rb_idx = i * NUM_KERNELS + j;
      const int rk = RESBLOCK_KERNELS[j];
      const std::string rp =
          "decoder.resblocks." + std::to_string(rb_idx) + ".";
      AMPBlockWeights &rb = resblocks_[static_cast<std::size_t>(rb_idx)];
      for (int m = 0; m < 3; ++m) {
        const int d = RESBLOCK_DILATIONS[m];
        const int p1 = (rk * d - d) / 2;
        const int p2 = (rk - 1) / 2;
        rb.convs1[static_cast<std::size_t>(m)] =
            load_conv(rp + "convs1." + std::to_string(m), out_ch, out_ch, rk, 1,
                      p1, d, true);
        rb.convs2[static_cast<std::size_t>(m)] =
            load_conv(rp + "convs2." + std::to_string(m), out_ch, out_ch, rk, 1,
                      p2, 1, true);
      }
      for (int a = 0; a < 6; ++a) {
        rb.acts[static_cast<std::size_t>(a)] =
            load_act(rp + "activations." + std::to_string(a));
      }
    }
  }

  activation_post_ = load_act("decoder.activation_post");
  conv_post_ = load_conv("decoder.conv_post", 8, 1, 7, 1, 3, 1, false);

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MiniMaxH3AudioVAE weight load");
}

void MiniMaxH3AudioVAE::run_activation1d(cudaStream_t stream,
                                         const Activation1dWeights &act,
                                         const float *in_bcl, float *out_bcl,
                                         float *up_scratch, int batch,
                                         int channels, int length) {
  gpu::minimax_h3_audio_upsample1d_x2(stream, in_bcl, act.up_filter.data(),
                                      up_scratch, batch, channels, length);
  gpu::minimax_h3_snake_beta_inplace(stream, up_scratch, act.log_alpha.data(),
                                     act.log_beta.data(), batch, channels,
                                     length * 2);
  gpu::minimax_h3_audio_downsample1d_x2(stream, up_scratch,
                                        act.down_filter.data(), out_bcl, batch,
                                        channels, length);
}

DecodedAudioWaveform MiniMaxH3AudioVAE::decode(cublasHandle_t blas,
                                               cudaStream_t stream,
                                               const float *z_c2t_f32,
                                               int audio_t) {
  gpu::DeviceGuard guard(dev_);
  constexpr int B = 2; // stereo channels processed independently

  DecodedAudioWaveform out;
  out.sample_rate = 32000;
  out.channels = 2;
  out.num_samples = audio_t * HOP_LENGTH;

  if (audio_t <= 0) {
    return out;
  }

  // Compute worst-case activation and im2col scratch sizes across all stages.
  // Max ch * L happens at stages 1..6: ch * L = 256 * (25 * audio_t) = 6400 * audio_t.
  const std::size_t max_bcl =
      static_cast<std::size_t>(B) * 6400U * static_cast<std::size_t>(audio_t);
  // Upsample x2 inside Activation1d needs 2 * max_bcl.
  const std::size_t max_up2 = max_bcl * 2U;
  // im2col for single batch element: max(2048*7*audio_t, 512*11*5*audio_t, 256*11*25*audio_t)
  // = 70400 * audio_t floats (~275 KB per audio_t -> ~57 MB for 5s, ~165 MB for 15s).
  const std::size_t max_col =
      std::max<std::size_t>(2048U * 7U, 256U * 11U * 25U) *
      static_cast<std::size_t>(audio_t);

  gpu::DeviceBuffer<float> x_cur(dev_, max_bcl);
  gpu::DeviceBuffer<float> x_next(dev_, max_bcl);
  gpu::DeviceBuffer<float> xs_accum(dev_, max_bcl);
  gpu::DeviceBuffer<float> rb_x(dev_, max_bcl);
  gpu::DeviceBuffer<float> xt_a(dev_, max_bcl);
  gpu::DeviceBuffer<float> xt_b(dev_, max_bcl);
  gpu::DeviceBuffer<float> up_scratch(dev_, max_up2);
  gpu::DeviceBuffer<float> col_scratch(dev_, max_col);

  // 1. Denormalize & transpose [32, 2, T] -> [2, 32, T].
  gpu::minimax_h3_audio_denorm_and_transpose(
      stream, z_c2t_f32, latents_mean_.data(), latents_std_.data(),
      x_cur.data(), 32, audio_t);

  // 2. dec_in_proj: [2, 32, T] -> [2, 2048, T].
  gpu::minimax_h3_conv1d_f32(blas, stream, x_cur.data(),
                             dec_in_proj_.weight.data(),
                             dec_in_proj_.bias.data(), x_next.data(),
                             col_scratch.data(), B, 32, 2048, audio_t, 1, 1, 0,
                             1);

  // 3. conv_pre: [2, 2048, T] -> [2, 1024, T].
  gpu::minimax_h3_conv1d_f32(blas, stream, x_next.data(),
                             conv_pre_.weight.data(), conv_pre_.bias.data(),
                             x_cur.data(), col_scratch.data(), B, 2048, 1024,
                             audio_t, 7, 1, 3, 1);

  int cur_len = audio_t;
  for (int i = 0; i < NUM_UPSAMPLES; ++i) {
    const auto &up = ups_[static_cast<std::size_t>(i)];
    gpu::minimax_h3_conv_transpose1d_f32(
        blas, stream, x_cur.data(), up.weight.data(), up.bias.data(),
        x_next.data(), col_scratch.data(), B, up.c_in, up.c_out, cur_len,
        up.kernel, up.stride, up.padding);
    cur_len *= up.stride;
    const int ch = up.c_out;
    const std::size_t elem_cnt =
        static_cast<std::size_t>(B) * ch * static_cast<std::size_t>(cur_len);

    for (int j = 0; j < NUM_KERNELS; ++j) {
      const auto &rb =
          resblocks_[static_cast<std::size_t>(i * NUM_KERNELS + j)];
      gpu::check_cuda(cudaMemcpyAsync(rb_x.data(), x_next.data(),
                                      elem_cnt * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream),
                      "Copy BigVGAN resblock input");
      for (int m = 0; m < 3; ++m) {
        const auto &c1 = rb.convs1[static_cast<std::size_t>(m)];
        const auto &c2 = rb.convs2[static_cast<std::size_t>(m)];
        run_activation1d(stream, rb.acts[static_cast<std::size_t>(2 * m)],
                         rb_x.data(), xt_a.data(), up_scratch.data(), B, ch,
                         cur_len);
        gpu::minimax_h3_conv1d_f32(
            blas, stream, xt_a.data(), c1.weight.data(), c1.bias.data(),
            xt_b.data(), col_scratch.data(), B, ch, ch, cur_len, c1.kernel, 1,
            c1.padding, c1.dilation);
        run_activation1d(stream, rb.acts[static_cast<std::size_t>(2 * m + 1)],
                         xt_b.data(), xt_a.data(), up_scratch.data(), B, ch,
                         cur_len);
        gpu::minimax_h3_conv1d_f32(
            blas, stream, xt_a.data(), c2.weight.data(), c2.bias.data(),
            xt_b.data(), col_scratch.data(), B, ch, ch, cur_len, c2.kernel, 1,
            c2.padding, 1);
        gpu::minimax_h3_f32_add_inplace(stream, rb_x.data(), xt_b.data(),
                                        elem_cnt);
      }

      if (j == 0) {
        gpu::check_cuda(cudaMemcpyAsync(xs_accum.data(), rb_x.data(),
                                        elem_cnt * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream),
                        "Init BigVGAN resblock sum");
      } else {
        gpu::minimax_h3_f32_add_inplace(stream, xs_accum.data(), rb_x.data(),
                                        elem_cnt);
      }
    }

    gpu::minimax_h3_f32_scale_inplace(
        stream, xs_accum.data(), 1.0F / static_cast<float>(NUM_KERNELS),
        elem_cnt);
    std::swap(x_cur, xs_accum);
  }

  // activation_post + conv_post + clamp [-1, 1]
  run_activation1d(stream, activation_post_, x_cur.data(), x_next.data(),
                   up_scratch.data(), B, 8, cur_len);
  gpu::minimax_h3_conv1d_f32(blas, stream, x_next.data(),
                             conv_post_.weight.data(), nullptr, x_cur.data(),
                             col_scratch.data(), B, 8, 1, cur_len, 7, 1, 3, 1);
  const std::size_t out_total =
      static_cast<std::size_t>(B) * static_cast<std::size_t>(cur_len);
  gpu::minimax_h3_f32_clamp_inplace(stream, x_cur.data(), -1.0F, 1.0F,
                                    out_total);

  std::vector<float> planar(out_total);
  gpu::check_cuda(cudaMemcpyAsync(planar.data(), x_cur.data(),
                                  out_total * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Download H3 decoded stereo PCM");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync H3 decoded stereo PCM");

  // Interleave [L_0..L_{N-1}, R_0..R_{N-1}] -> [L0, R0, L1, R1, ...].
  out.num_samples = cur_len;
  out.pcm_interleaved.resize(out_total);
  const float *ch_l = planar.data();
  const float *ch_r = planar.data() + cur_len;
  for (int i = 0; i < cur_len; ++i) {
    out.pcm_interleaved[static_cast<std::size_t>(i) * 2 + 0] = ch_l[i];
    out.pcm_interleaved[static_cast<std::size_t>(i) * 2 + 1] = ch_r[i];
  }
  return out;
}

// ============================================================================
// MiniMaxH3AudioVAEEncoder (DAC Encoder + CausalAttention AttnProjection)
// ============================================================================
MiniMaxH3AudioVAEEncoder::MiniMaxH3AudioVAEEncoder(
    DeviceId dev, cudaStream_t stream, const std::string &safetensors_path)
    : dev_(dev) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  auto load_f32 = [&](const std::string &key) {
    return load_f32_direct(dev_, stream, st, key, weight_bytes_);
  };

  auto load_conv = [&](const std::string &prefix, int c_in, int c_out, int k,
                       int stride, int pad, int dil) {
    Conv1dW cw;
    cw.weight = load_f32(prefix + ".weight");
    cw.bias = load_f32(prefix + ".bias");
    cw.c_in = c_in;
    cw.c_out = c_out;
    cw.kernel = k;
    cw.stride = stride;
    cw.padding = pad;
    cw.dilation = dil;
    return cw;
  };

  auto load_lin = [&](const std::string &prefix, int in_f, int out_f) {
    LinearW lw;
    lw.weight = load_f32(prefix + ".weight");
    lw.bias = load_f32(prefix + ".bias");
    lw.in_f = in_f;
    lw.out_f = out_f;
    return lw;
  };

  auto load_ln = [&](const std::string &prefix, int dim) {
    LayerNormW ln;
    ln.weight = load_f32(prefix + ".weight");
    ln.bias = load_f32(prefix + ".bias");
    ln.dim = dim;
    return ln;
  };

  latents_mean_ = load_f32("latents_mean");
  latents_std_ = load_f32("latents_std");

  conv_in_ = load_conv("encoder.block.0", 1, 64, 7, 1, 3, 1);

  constexpr int ENC_STRIDES[5] = {2, 4, 4, 5, 5};
  constexpr int RES_DILS[3] = {1, 3, 9};
  int d_model = 64;
  for (int bi = 0; bi < 5; ++bi) {
    const int s = ENC_STRIDES[bi];
    const int in_ch = d_model;
    const int out_ch = d_model * 2;
    d_model = out_ch;
    const std::string bp = "encoder.block." + std::to_string(bi + 1) + ".block.";
    auto &eb = blocks_[static_cast<std::size_t>(bi)];
    for (int ri = 0; ri < 3; ++ri) {
      const int dil = RES_DILS[ri];
      const int pad = ((7 - 1) * dil) / 2;
      const std::string rp = bp + std::to_string(ri) + ".block.";
      auto &ru = eb.res[static_cast<std::size_t>(ri)];
      ru.alpha1 = load_f32(rp + "0.alpha");
      ru.conv1 = load_conv(rp + "1", in_ch, in_ch, 7, 1, pad, dil);
      ru.alpha2 = load_f32(rp + "2.alpha");
      ru.conv2 = load_conv(rp + "3", in_ch, in_ch, 1, 1, 0, 1);
    }
    eb.alpha_down = load_f32(bp + "3.alpha");
    eb.conv_down =
        load_conv(bp + "4", in_ch, out_ch, 2 * s, s, (s + 1) / 2, 1);
  }

  alpha_out_ = load_f32("encoder.block.6.alpha");
  conv_out_ = load_conv("encoder.block.7", 2048, 2048, 3, 1, 1, 1);

  // pre_block (AttnProjection: 2048 -> 32, 8 heads)
  pre_norm1_ = load_ln("pre_block.norm1", 2048);
  pre_norm3_ = load_ln("pre_block.norm3", 2048);
  pre_proj_ = load_lin("pre_block.proj", 2048, 32);

  pre_attn_qkv_.in_f = 2048;
  pre_attn_qkv_.out_f = 6144;
  pre_attn_qkv_.weight = load_f32("pre_block.attn.qkv.weight");
  // Concatenate [q_bias (2048), zero_k_bias (2048), v_bias (2048)] into [6144].
  {
    const auto qb = st.data("pre_block.attn.q_bias");
    const auto kb = st.data("pre_block.attn.zero_k_bias");
    const auto vb = st.data("pre_block.attn.v_bias");
    std::vector<float> cat_b(6144, 0.0F);
    std::memcpy(cat_b.data() + 0, qb.data(), 2048 * sizeof(float));
    std::memcpy(cat_b.data() + 2048, kb.data(), 2048 * sizeof(float));
    std::memcpy(cat_b.data() + 4096, vb.data(), 2048 * sizeof(float));
    pre_attn_qkv_.bias = gpu::DeviceBuffer<float>(dev_, 6144);
    gpu::check_cuda(cudaMemcpyAsync(pre_attn_qkv_.bias.data(), cat_b.data(),
                                    6144 * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 audio encoder qkv bias");
    weight_bytes_ += pre_attn_qkv_.bias.bytes();
  }
  pre_attn_proj_ = load_lin("pre_block.attn.proj", 32, 32);

  pre_norm2_ = load_ln("pre_block.norm2", 32);
  pre_mlp_norm_ = load_ln("pre_block.mlp.norm", 32);
  pre_mlp_w0_ = load_lin("pre_block.mlp.w0", 32, 64);
  pre_mlp_w1_ = load_lin("pre_block.mlp.w1", 32, 64);
  pre_mlp_w2_ = load_lin("pre_block.mlp.w2", 64, 32);

  mean_proj_ = load_conv("mean_proj", 32, 32, 1, 1, 0, 1);

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MiniMaxH3AudioVAEEncoder weight load");
}

std::vector<float> MiniMaxH3AudioVAEEncoder::encode_stereo_pcm(
    cublasHandle_t blas, cudaStream_t stream, const float *pcm_interleaved,
    int num_samples, int &out_audio_t) {
  gpu::DeviceGuard guard(dev_);
  if (num_samples <= 0) {
    throw std::invalid_argument(
        "MiniMaxH3AudioVAEEncoder::encode_stereo_pcm: num_samples must be > 0");
  }

  constexpr int B = 2; // stereo channels processed as batch=2 mono streams
  const int audio_t = (num_samples + HOP_LENGTH - 1) / HOP_LENGTH;
  const int pad_len = audio_t * HOP_LENGTH;
  out_audio_t = audio_t;

  // De-interleave & right-pad with zeros to [2, 1, pad_len].
  std::vector<float> planar(static_cast<std::size_t>(B) * pad_len, 0.0F);
  float *ch_l = planar.data();
  float *ch_r = planar.data() + pad_len;
  for (int i = 0; i < num_samples; ++i) {
    ch_l[i] = pcm_interleaved[static_cast<std::size_t>(i) * 2U + 0U];
    ch_r[i] = pcm_interleaved[static_cast<std::size_t>(i) * 2U + 1U];
  }

  // Size im2col scratch across all encoder stages (largest is 64*7*pad_len or 128*7*(pad_len/2)).
  const std::size_t max_col = std::max<std::size_t>(
      static_cast<std::size_t>(64) * 7U * pad_len,
      static_cast<std::size_t>(2048) * 3U * audio_t);
  gpu::DeviceBuffer<float> col_scratch(dev_, max_col);

  gpu::DeviceBuffer<float> x_in(dev_, planar.size());
  gpu::check_cuda(cudaMemcpyAsync(x_in.data(), planar.data(),
                                  planar.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 stereo PCM for audio encoder");

  // Stage 0: conv_in (1 -> 64, k=7, p=3)
  int cur_c = 64;
  int cur_len = pad_len;
  gpu::DeviceBuffer<float> x_cur(
      dev_, static_cast<std::size_t>(B) * cur_c * cur_len);
  gpu::minimax_h3_conv1d_f32(blas, stream, x_in.data(), conv_in_.weight.data(),
                             conv_in_.bias.data(), x_cur.data(),
                             col_scratch.data(), B, 1, 64, cur_len, 7, 1, 3, 1);
  x_in.reset();

  // Stages 1..5: EncoderBlocks (3 ResidualUnits + Snake1d + strided Conv1d)
  for (int bi = 0; bi < 5; ++bi) {
    const auto &eb = blocks_[static_cast<std::size_t>(bi)];
    const std::size_t cur_elems =
        static_cast<std::size_t>(B) * cur_c * cur_len;
    gpu::DeviceBuffer<float> tmp_a(dev_, cur_elems);
    gpu::DeviceBuffer<float> tmp_b(dev_, cur_elems);

    for (int ri = 0; ri < 3; ++ri) {
      const auto &ru = eb.res[static_cast<std::size_t>(ri)];
      gpu::check_cuda(cudaMemcpyAsync(tmp_a.data(), x_cur.data(),
                                      cur_elems * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream),
                      "Copy audio res unit input");
      gpu::minimax_h3_snake1d_inplace_f32(stream, tmp_a.data(),
                                          ru.alpha1.data(), B, cur_c, cur_len);
      gpu::minimax_h3_conv1d_f32(blas, stream, tmp_a.data(),
                                 ru.conv1.weight.data(), ru.conv1.bias.data(),
                                 tmp_b.data(), col_scratch.data(), B, cur_c,
                                 cur_c, cur_len, ru.conv1.kernel, 1,
                                 ru.conv1.padding, ru.conv1.dilation);
      gpu::minimax_h3_snake1d_inplace_f32(stream, tmp_b.data(),
                                          ru.alpha2.data(), B, cur_c, cur_len);
      gpu::minimax_h3_conv1d_f32(blas, stream, tmp_b.data(),
                                 ru.conv2.weight.data(), ru.conv2.bias.data(),
                                 tmp_a.data(), col_scratch.data(), B, cur_c,
                                 cur_c, cur_len, 1, 1, 0, 1);
      gpu::minimax_h3_f32_add_inplace(stream, x_cur.data(), tmp_a.data(),
                                      cur_elems);
    }
    tmp_a.reset();
    tmp_b.reset();

    gpu::minimax_h3_snake1d_inplace_f32(stream, x_cur.data(),
                                        eb.alpha_down.data(), B, cur_c, cur_len);
    const auto &cd = eb.conv_down;
    const int next_c = cd.c_out;
    const int next_len = (cur_len + 2 * cd.padding - cd.kernel) / cd.stride + 1;
    gpu::DeviceBuffer<float> x_next(
        dev_, static_cast<std::size_t>(B) * next_c * next_len);
    gpu::minimax_h3_conv1d_f32(blas, stream, x_cur.data(), cd.weight.data(),
                               cd.bias.data(), x_next.data(), col_scratch.data(),
                               B, cur_c, next_c, cur_len, cd.kernel, cd.stride,
                               cd.padding, 1);
    x_cur = std::move(x_next);
    cur_c = next_c;
    cur_len = next_len;
  }

  // Stage 6..7: Snake1d(2048) + Conv1d(2048 -> 2048, k=3, p=1)
  gpu::minimax_h3_snake1d_inplace_f32(stream, x_cur.data(), alpha_out_.data(),
                                      B, 2048, cur_len);
  gpu::DeviceBuffer<float> enc_bcl(
      dev_, static_cast<std::size_t>(B) * 2048 * cur_len);
  gpu::minimax_h3_conv1d_f32(blas, stream, x_cur.data(), conv_out_.weight.data(),
                             conv_out_.bias.data(), enc_bcl.data(),
                             col_scratch.data(), B, 2048, 2048, cur_len, 3, 1,
                             1, 1);
  x_cur.reset();
  col_scratch.reset();

  // pre_block (AttnProjection: [2, T, 2048] -> [2, T, 32])
  const int rows = B * cur_len;
  gpu::DeviceBuffer<float> x_blc(dev_, static_cast<std::size_t>(rows) * 2048);
  gpu::minimax_h3_transpose_bcl_to_blc_f32(stream, enc_bcl.data(), x_blc.data(),
                                           B, 2048, cur_len);
  enc_bcl.reset();

  gpu::DeviceBuffer<float> ln_2048(dev_, static_cast<std::size_t>(rows) * 2048);
  gpu::DeviceBuffer<float> y_32(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::DeviceBuffer<float> attn_32(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::DeviceBuffer<float> qkv_6144(dev_,
                                    static_cast<std::size_t>(rows) * 6144);

  // Branch A: proj(norm3(x))
  gpu::minimax_h3_layernorm_f32(stream, x_blc.data(), pre_norm3_.weight.data(),
                                pre_norm3_.bias.data(), ln_2048.data(), rows,
                                2048, 1.0e-5F);
  gpu::minimax_h3_f32_linear(blas, stream, ln_2048.data(),
                             pre_proj_.weight.data(), pre_proj_.bias.data(),
                             y_32.data(), rows, 2048, 32);

  // Branch B: CausalAttention(norm1(x)) -> mean(heads) -> avg_pool(256->32) -> attn.proj
  gpu::minimax_h3_layernorm_f32(stream, x_blc.data(), pre_norm1_.weight.data(),
                                pre_norm1_.bias.data(), ln_2048.data(), rows,
                                2048, 1.0e-5F);
  gpu::minimax_h3_f32_linear(blas, stream, ln_2048.data(),
                             pre_attn_qkv_.weight.data(),
                             pre_attn_qkv_.bias.data(), qkv_6144.data(), rows,
                             2048, 6144);
  gpu::minimax_h3_audio_causal_attn_pool_f32(stream, qkv_6144.data(),
                                             attn_32.data(), B, cur_len);
  gpu::DeviceBuffer<float> attn_proj_32(dev_,
                                        static_cast<std::size_t>(rows) * 32);
  gpu::minimax_h3_f32_linear(blas, stream, attn_32.data(),
                             pre_attn_proj_.weight.data(),
                             pre_attn_proj_.bias.data(), attn_proj_32.data(),
                             rows, 32, 32);
  gpu::minimax_h3_f32_add_inplace(stream, y_32.data(), attn_proj_32.data(),
                                  static_cast<std::size_t>(rows) * 32);

  // GeGluMlp(norm2(y)): norm2 -> mlp.norm -> gelu_tanh(w0) * w1 -> w2 -> residual
  gpu::DeviceBuffer<float> ln_32a(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::DeviceBuffer<float> ln_32b(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::DeviceBuffer<float> w0_64(dev_, static_cast<std::size_t>(rows) * 64);
  gpu::DeviceBuffer<float> w1_64(dev_, static_cast<std::size_t>(rows) * 64);
  gpu::DeviceBuffer<float> act_64(dev_, static_cast<std::size_t>(rows) * 64);

  gpu::minimax_h3_layernorm_f32(stream, y_32.data(), pre_norm2_.weight.data(),
                                pre_norm2_.bias.data(), ln_32a.data(), rows, 32,
                                1.0e-5F);
  gpu::minimax_h3_layernorm_f32(stream, ln_32a.data(),
                                pre_mlp_norm_.weight.data(),
                                pre_mlp_norm_.bias.data(), ln_32b.data(), rows,
                                32, 1.0e-5F);
  gpu::minimax_h3_f32_linear(blas, stream, ln_32b.data(),
                             pre_mlp_w0_.weight.data(), pre_mlp_w0_.bias.data(),
                             w0_64.data(), rows, 32, 64);
  gpu::minimax_h3_f32_linear(blas, stream, ln_32b.data(),
                             pre_mlp_w1_.weight.data(), pre_mlp_w1_.bias.data(),
                             w1_64.data(), rows, 32, 64);
  gpu::minimax_h3_geglu_tanh_f32(stream, w0_64.data(), w1_64.data(),
                                 act_64.data(),
                                 static_cast<std::size_t>(rows) * 64);
  gpu::minimax_h3_f32_linear(blas, stream, act_64.data(),
                             pre_mlp_w2_.weight.data(), pre_mlp_w2_.bias.data(),
                             attn_proj_32.data(), rows, 64, 32);
  gpu::minimax_h3_f32_add_inplace(stream, y_32.data(), attn_proj_32.data(),
                                  static_cast<std::size_t>(rows) * 32);

  // Transpose [2, T, 32] -> [2, 32, T], apply mean_proj (Conv1d k=1), normalize -> [32, 2, T].
  gpu::DeviceBuffer<float> z_2ct_in(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::DeviceBuffer<float> z_2ct_out(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::DeviceBuffer<float> z_c2t(dev_, static_cast<std::size_t>(rows) * 32);
  gpu::minimax_h3_transpose_blc_to_bcl_f32(stream, y_32.data(), z_2ct_in.data(),
                                           B, cur_len, 32);
  gpu::minimax_h3_conv1d_f32(blas, stream, z_2ct_in.data(),
                             mean_proj_.weight.data(), mean_proj_.bias.data(),
                             z_2ct_out.data(), nullptr, B, 32, 32, cur_len, 1,
                             1, 0, 1);
  gpu::minimax_h3_audio_norm_and_pack_f32(stream, z_2ct_out.data(),
                                          latents_mean_.data(),
                                          latents_std_.data(), z_c2t.data(), 32,
                                          cur_len);

  std::vector<float> z_host(static_cast<std::size_t>(32) * 2U * cur_len);
  gpu::check_cuda(cudaMemcpyAsync(z_host.data(), z_c2t.data(),
                                  z_host.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Download H3 encoded audio latent");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync H3 encoded audio latent");
  return z_host;
}

} // namespace mdit::models
