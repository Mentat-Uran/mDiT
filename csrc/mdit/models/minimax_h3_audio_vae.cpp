#include "models/minimax_h3_audio_vae.hpp"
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

} // namespace mdit::models
