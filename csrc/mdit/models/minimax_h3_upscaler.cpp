#include "models/minimax_h3_upscaler.hpp"
#include "cuda/dit/common.hpp"
#include "cuda/vae/minimax_h3_upscaler.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models {
namespace {

constexpr float H3_LATENTS_MEAN[24] = {
    0.858090341091156F,  -0.9606591463088989F, 1.0661640167236328F,
    -0.5090325474739075F, -0.2727581858634949F, -1.3675414323806763F,
    -0.2553254961967468F, -0.26907554268836975F, -0.5376840829849243F,
    -0.0464097298681736F, 0.6657370328903198F,  0.19690127670764923F,
    -0.5460608005523682F, -0.4035342037677765F, -0.23683024942874908F,
    0.25928452610969543F, -0.30133944749832153F, 0.211341992020607F,
    -1.1206848621368408F, 0.3581933379173279F,  -0.04225143790245056F,
    0.2604829967021942F,  0.22864092886447906F, 0.7056031823158264F,
};

constexpr float H3_LATENTS_STD[24] = {
    1.2223774194717407F,  1.2767263650894165F,  1.68317747116088865F,
    1.7549455165863037F,  1.5636216402053833F,  2.194143533706665F,
    0.96531379222869875F, 1.05698859691619875F, 0.841948926448822F,
    0.7729952931404114F,  1.8955937623977661F,  0.946841835975647F,
    0.7996809482574463F,  0.44988900423049925F, 0.7197399735450745F,
    0.69362932443618775F, 2.961095094680786F,   2.7694199085235595F,
    3.0496184825897215F,  2.1088054180145265F,  3.276226282119751F,
    3.1627357006073F,     2.28168129920959475F, 2.6127843856811525F,
};

std::vector<float> read_host_f32(const SafeTensorsFile &st,
                                 const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  const auto span = st.data(key);
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  std::vector<float> out(count);
  if (tm.dtype == TensorDType::F32) {
    std::memcpy(out.data(), span.data(), count * sizeof(float));
  } else if (tm.dtype == TensorDType::BF16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(span.data());
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
      std::memcpy(&out[i], &bits, sizeof(float));
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const __half *>(span.data());
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = __half2float(src[i]);
    }
  } else {
    throw std::runtime_error("Unsupported dtype for H3 upscaler tensor: " +
                             key);
  }
  return out;
}

float silu_f32(float x) { return x / (1.0F + std::exp(-x)); }

} // namespace

gpu::DeviceBuffer<__nv_bfloat16> MiniMaxH3LatentUpscaler::load_conv3d_3x3x3(
    cudaStream_t stream, const SafeTensorsFile &st, const std::string &key,
    int c_out, int c_in) {
  // On disk: [c_out, c_in, 3, 3, 3] -> transpose to [3, c_out, 9, c_in] BF16
  // (3 contiguous temporal-tap slices for L2-resident 2D im2col + TC GEMM).
  const TensorMeta &tm = st.meta(key);
  const std::size_t expected = static_cast<std::size_t>(c_out) * c_in * 27U;
  const auto src_u16 = read_tensor_as_half_u16(st, key, gpu::HalfDType::BF16);
  if (src_u16.size() != expected) {
    throw std::runtime_error(
        "Unexpected Conv3d 3x3x3 weight shape for " + key + " (rank " +
        std::to_string(tm.shape.size()) + ")");
  }
  std::vector<std::uint16_t> transposed(expected);
  for (int co = 0; co < c_out; ++co) {
    for (int ci = 0; ci < c_in; ++ci) {
      const std::size_t src_base =
          (static_cast<std::size_t>(co) * c_in + ci) * 27U;
      for (int dt_idx = 0; dt_idx < 3; ++dt_idx) {
        for (int sp = 0; sp < 9; ++sp) {
          const std::size_t dst_idx =
              ((static_cast<std::size_t>(dt_idx) * c_out + co) * 9U + sp) *
                  c_in +
              ci;
          transposed[dst_idx] = src_u16[src_base + dt_idx * 9 + sp];
        }
      }
    }
  }
  gpu::DeviceBuffer<__nv_bfloat16> buf(dev_, expected);
  gpu::check_cuda(cudaMemcpyAsync(buf.data(), transposed.data(),
                                  expected * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload transposed H3 upscaler Conv3d weight");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync transposed H3 upscaler Conv3d weight");
  weight_bytes_ += buf.bytes();
  return buf;
}

std::vector<MiniMaxH3LatentUpscaler::StageBlock>
MiniMaxH3LatentUpscaler::load_stage_blocks(cudaStream_t stream,
                                           const SafeTensorsFile &st,
                                           const std::string &prefix,
                                           int num_res_blocks) {
  auto load_b = [&](const std::string &k) {
    auto buf = load_bf16_tensor(dev_, stream, st, k);
    weight_bytes_ += buf.bytes();
    return buf;
  };

  std::vector<StageBlock> out;
  int idx = 0;
  for (int i = 0; i < num_res_blocks; ++i) {
    {
      const std::string p = prefix + "." + std::to_string(idx++) + ".";
      StageBlock sb;
      sb.is_temporal = false;
      sb.res.in_norm_w = load_b(p + "in_layers.0.weight");
      sb.res.in_norm_b = load_b(p + "in_layers.0.bias");
      sb.res.in_conv_w = load_conv3d_3x3x3(stream, st, p + "in_layers.2.weight",
                                           cfg_.channels, cfg_.channels);
      sb.res.in_conv_b = load_b(p + "in_layers.2.bias");
      sb.res.emb_w = read_host_f32(st, p + "emb_layers.1.weight");
      sb.res.emb_b = read_host_f32(st, p + "emb_layers.1.bias");
      sb.res.out_norm_w = load_b(p + "out_norm.weight");
      sb.res.out_norm_b = load_b(p + "out_norm.bias");
      sb.res.out_conv_w = load_conv3d_3x3x3(
          stream, st, p + "out_layers.2.weight", cfg_.channels, cfg_.channels);
      sb.res.out_conv_b = load_b(p + "out_layers.2.bias");
      out.push_back(std::move(sb));
    }
    if ((i % 2) == 0) {
      const std::string p = prefix + "." + std::to_string(idx++) + ".";
      StageBlock sb;
      sb.is_temporal = true;
      sb.temp.norm_w = load_b(p + "norm.weight");
      sb.temp.norm_b = load_b(p + "norm.bias");
      sb.temp.dw_w = load_b(p + "dwconv.weight"); // [C, 1, 5, 1, 1] -> [C, 5]
      sb.temp.dw_b = load_b(p + "dwconv.bias");
      sb.temp.pw_w = load_b(p + "pwconv.weight"); // [C, C, 1, 1, 1] -> [C, C]
      sb.temp.pw_b = load_b(p + "pwconv.bias");
      out.push_back(std::move(sb));
    }
  }
  return out;
}

MiniMaxH3LatentUpscaler::MiniMaxH3LatentUpscaler(
    DeviceId dev, cudaStream_t stream, const std::string &safetensors_path,
    MiniMaxH3UpscalerConfig cfg)
    : dev_(dev), cfg_(cfg) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  latents_mean_ = gpu::DeviceBuffer<float>(dev_, 24);
  latents_std_ = gpu::DeviceBuffer<float>(dev_, 24);
  gpu::check_cuda(cudaMemcpyAsync(latents_mean_.data(), H3_LATENTS_MEAN,
                                  sizeof(H3_LATENTS_MEAN),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 upscaler LATENTS_MEAN");
  gpu::check_cuda(cudaMemcpyAsync(latents_std_.data(), H3_LATENTS_STD,
                                  sizeof(H3_LATENTS_STD),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 upscaler LATENTS_STD");

  auto load_b = [&](const std::string &k) {
    auto buf = load_bf16_tensor(dev_, stream, st, k);
    weight_bytes_ += buf.bytes();
    return buf;
  };

  conv_in_w_ = load_conv3d_3x3x3(stream, st, "conv_in.weight", cfg_.channels,
                                 cfg_.in_channels);
  conv_in_b_ = load_b("conv_in.bias");

  embed_w0_ = read_host_f32(st, "embed.0.weight");
  embed_b0_ = read_host_f32(st, "embed.0.bias");
  embed_w2_ = read_host_f32(st, "embed.2.weight");
  embed_b2_ = read_host_f32(st, "embed.2.bias");

  in_blocks_ =
      load_stage_blocks(stream, st, "in_blocks", cfg_.num_in_blocks);
  out_blocks_ =
      load_stage_blocks(stream, st, "out_blocks", cfg_.num_out_blocks);

  norm_out_w_ = load_b("norm_out.weight");
  norm_out_b_ = load_b("norm_out.bias");
  conv_out_w_ = load_conv3d_3x3x3(stream, st, "conv_out.weight",
                                  cfg_.in_channels, cfg_.channels);
  conv_out_b_ = load_b("conv_out.bias");

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MiniMaxH3LatentUpscaler weight load");
}

void MiniMaxH3LatentUpscaler::run_stage(
    cublasHandle_t blas, cudaStream_t stream,
    const std::vector<StageBlock> &blocks, const __nv_bfloat16 *d_stage_film,
    __nv_bfloat16 *x_thwc, __nv_bfloat16 *h_thwc, __nv_bfloat16 *norm_thwc,
    __nv_bfloat16 *col_scratch, float *stats_buf, int t, int h, int w) const {
  const int C = cfg_.channels;
  const int voxels = t * h * w;
  int res_idx = 0;

  for (const StageBlock &blk : blocks) {
    if (!blk.is_temporal) {
      const auto &rb = blk.res;
      const __nv_bfloat16 *d_scale =
          d_stage_film + static_cast<std::size_t>(res_idx) * 2U * C;
      const __nv_bfloat16 *d_shift = d_scale + C;
      ++res_idx;

      // h = conv1(gn_silu(x))
      gpu::minimax_h3_upscaler_gn32_silu(stream, x_thwc, rb.in_norm_w.data(),
                                         rb.in_norm_b.data(), nullptr, nullptr,
                                         norm_thwc, stats_buf, voxels, C,
                                         cfg_.gn_eps);
      gpu::minimax_h3_upscaler_conv3d_3x3x3(
          blas, stream, norm_thwc, rb.in_conv_w.data(), rb.in_conv_b.data(),
          nullptr, h_thwc, col_scratch, t, h, w, C, C);

      // x += conv2(gn_film_silu(h, scale, shift))
      gpu::minimax_h3_upscaler_gn32_silu(stream, h_thwc, rb.out_norm_w.data(),
                                         rb.out_norm_b.data(), d_scale, d_shift,
                                         norm_thwc, stats_buf, voxels, C,
                                         cfg_.gn_eps);
      gpu::minimax_h3_upscaler_conv3d_3x3x3(
          blas, stream, norm_thwc, rb.out_conv_w.data(), rb.out_conv_b.data(),
          x_thwc, x_thwc, col_scratch, t, h, w, C, C);
    } else {
      const auto &tb = blk.temp;
      // h = gn_silu(x) -> dwconv5(h) -> pwconv -> x += out
      gpu::minimax_h3_upscaler_gn32_silu(stream, x_thwc, tb.norm_w.data(),
                                         tb.norm_b.data(), nullptr, nullptr,
                                         norm_thwc, stats_buf, voxels, C,
                                         cfg_.gn_eps);
      gpu::minimax_h3_upscaler_temporal_dwconv5(stream, norm_thwc,
                                                tb.dw_w.data(), tb.dw_b.data(),
                                                h_thwc, t, h, w, C);
      gpu::bf16_linear(blas, stream, h_thwc, tb.pw_w.data(), tb.pw_b.data(),
                       norm_thwc, voxels, C, C);
      gpu::residual_add(stream, x_thwc, norm_thwc,
                        static_cast<std::size_t>(voxels) * C);
    }
  }
}

gpu::DeviceBuffer<float> MiniMaxH3LatentUpscaler::upscale(
    cublasHandle_t blas, cudaStream_t stream, const float *z_in_cthw_f32, int t,
    int in_h, int in_w, int out_h, int out_w) const {
  gpu::DeviceGuard guard(dev_);
  const int C_in = cfg_.in_channels;
  const int C = cfg_.channels;
  const int E = cfg_.emb_channels;

  // 1. Evaluate scale embedding & all 24 ResBlock FiLM (scale, shift) vectors on
  //    CPU in one shot and upload in a single H2D copy (zero mid-stage syncs!).
  const float scale =
      0.5F * (static_cast<float>(out_w) / static_cast<float>(in_w) +
              static_cast<float>(out_h) / static_cast<float>(in_h));
  const float s_in = scale - 1.0F;
  std::vector<float> e0(static_cast<std::size_t>(E));
  for (int i = 0; i < E; ++i) {
    e0[static_cast<std::size_t>(i)] =
        silu_f32(embed_w0_[static_cast<std::size_t>(i)] * s_in +
                 embed_b0_[static_cast<std::size_t>(i)]);
  }
  std::vector<float> emb64_silu(static_cast<std::size_t>(E));
  for (int i = 0; i < E; ++i) {
    float acc = embed_b2_[static_cast<std::size_t>(i)];
    const float *row = embed_w2_.data() + static_cast<std::size_t>(i) * E;
    for (int j = 0; j < E; ++j) {
      acc += row[j] * e0[static_cast<std::size_t>(j)];
    }
    emb64_silu[static_cast<std::size_t>(i)] = silu_f32(acc);
  }

  const int total_res = cfg_.num_in_blocks + cfg_.num_out_blocks;
  std::vector<__nv_bfloat16> h_all_film(static_cast<std::size_t>(total_res) *
                                        2U * C);
  int film_slot = 0;
  auto fill_film = [&](const std::vector<StageBlock> &blocks) {
    for (const StageBlock &blk : blocks) {
      if (blk.is_temporal) {
        continue;
      }
      const auto &rb = blk.res;
      __nv_bfloat16 *dst_s =
          h_all_film.data() + static_cast<std::size_t>(film_slot) * 2U * C;
      __nv_bfloat16 *dst_sh = dst_s + C;
      for (int c = 0; c < C; ++c) {
        float sv = rb.emb_b[static_cast<std::size_t>(c)];
        float sh = rb.emb_b[static_cast<std::size_t>(C + c)];
        const float *ws = rb.emb_w.data() + static_cast<std::size_t>(c) * E;
        const float *wsh =
            rb.emb_w.data() + static_cast<std::size_t>(C + c) * E;
        for (int e = 0; e < E; ++e) {
          sv += ws[e] * emb64_silu[static_cast<std::size_t>(e)];
          sh += wsh[e] * emb64_silu[static_cast<std::size_t>(e)];
        }
        dst_s[c] = __float2bfloat16(sv);
        dst_sh[c] = __float2bfloat16(sh);
      }
      ++film_slot;
    }
  };
  fill_film(in_blocks_);
  fill_film(out_blocks_);

  gpu::DeviceBuffer<__nv_bfloat16> d_all_film(dev_, h_all_film.size());
  gpu::check_cuda(
      cudaMemcpyAsync(d_all_film.data(), h_all_film.data(),
                      h_all_film.size() * sizeof(__nv_bfloat16),
                      cudaMemcpyHostToDevice, stream),
      "Upload precomputed H3 upscaler FiLM table");

  // 2. Allocate working buffers sized to max(input, output) spatial resolution.
  const std::size_t in_voxels =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(in_h) * in_w;
  const std::size_t out_voxels =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(out_h) * out_w;
  const std::size_t max_voxels = std::max(in_voxels, out_voxels);
  const std::size_t max_hw =
      std::max(static_cast<std::size_t>(in_h) * in_w,
               static_cast<std::size_t>(out_h) * out_w);

  gpu::DeviceBuffer<__nv_bfloat16> z_in_thwc(dev_, in_voxels * C_in);
  gpu::DeviceBuffer<__nv_bfloat16> x_thwc(dev_, max_voxels * C);
  gpu::DeviceBuffer<__nv_bfloat16> h_thwc(dev_, max_voxels * C);
  gpu::DeviceBuffer<__nv_bfloat16> norm_thwc(dev_, max_voxels * C);
  gpu::DeviceBuffer<__nv_bfloat16> col_scratch(dev_, max_hw * 9U * C);
  gpu::DeviceBuffer<float> stats_buf(dev_, 64);

  // 3. Double-normalize input latent & run conv_in: [24, T, H, W] -> [T, H, W, 512] BF16.
  gpu::minimax_h3_upscaler_in_norm(stream, z_in_cthw_f32, latents_mean_.data(),
                                   latents_std_.data(), z_in_thwc.data(), C_in,
                                   t, in_h, in_w);
  gpu::minimax_h3_upscaler_conv3d_3x3x3(
      blas, stream, z_in_thwc.data(), conv_in_w_.data(), conv_in_b_.data(),
      nullptr, x_thwc.data(), col_scratch.data(), t, in_h, in_w, C_in, C);
  z_in_thwc.reset();

  // 4. Input-resolution stage (12 ResBlockEmb3D + 6 TemporalConv).
  run_stage(blas, stream, in_blocks_, d_all_film.data(), x_thwc.data(),
            h_thwc.data(), norm_thwc.data(), col_scratch.data(),
            stats_buf.data(), t, in_h, in_w);

  // 5. Spatial bilinear resize (align_corners=False) into h_thwc, then swap into x_thwc.
  gpu::minimax_h3_upscaler_bilinear_thwc(stream, x_thwc.data(), h_thwc.data(),
                                         t, in_h, in_w, out_h, out_w, C);
  std::swap(x_thwc, h_thwc);

  // 6. Output-resolution stage (12 ResBlockEmb3D + 6 TemporalConv).
  const __nv_bfloat16 *d_out_film =
      d_all_film.data() + static_cast<std::size_t>(cfg_.num_in_blocks) * 2U * C;
  run_stage(blas, stream, out_blocks_, d_out_film, x_thwc.data(), h_thwc.data(),
            norm_thwc.data(), col_scratch.data(), stats_buf.data(), t, out_h,
            out_w);

  // 7. Final norm_out + SiLU + conv_out + denormalize -> [24, T, out_h, out_w] FP32.
  gpu::minimax_h3_upscaler_gn32_silu(stream, x_thwc.data(), norm_out_w_.data(),
                                     norm_out_b_.data(), nullptr, nullptr,
                                     norm_thwc.data(), stats_buf.data(),
                                     static_cast<int>(out_voxels), C,
                                     cfg_.gn_eps);
  gpu::DeviceBuffer<__nv_bfloat16> out_thwc(dev_, out_voxels * C_in);
  gpu::minimax_h3_upscaler_conv3d_3x3x3(
      blas, stream, norm_thwc.data(), conv_out_w_.data(), conv_out_b_.data(),
      nullptr, out_thwc.data(), col_scratch.data(), t, out_h, out_w, C, C_in);

  gpu::DeviceBuffer<float> z_out_cthw(dev_, out_voxels * C_in);
  gpu::minimax_h3_upscaler_out_denorm(stream, out_thwc.data(),
                                      latents_mean_.data(), latents_std_.data(),
                                      z_out_cthw.data(), C_in, t, out_h, out_w);
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MiniMaxH3LatentUpscaler::upscale");
  return z_out_cthw;
}

} // namespace mdit::models
