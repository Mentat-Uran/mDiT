#include "models/qwen35.hpp"

#include "cuda/dit/common.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "cuda/runtime.hpp"
#include "cuda/text/common.hpp"
#include "cuda/text/qwen35.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <stdexcept>

namespace mdit::models {
namespace {

gpu::DeviceBuffer<float> load_f32_tensor(DeviceId dev, cudaStream_t stream,
                                         const SafeTensorsFile &st,
                                         const std::string &key) {
  const auto &m = st.meta(key);
  const auto raw = st.data(key);
  std::size_t count = 1;
  for (std::int64_t d : m.shape) {
    count *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<float> dst(dev, count);
  if (m.dtype == TensorDType::F32) {
    gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(),
                                    count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "H2D F32 tensor " + key);
    return dst;
  }
  if (m.dtype == TensorDType::BF16) {
    std::vector<float> tmp(count);
    const auto *src = reinterpret_cast<const std::uint16_t *>(raw.data());
    for (std::size_t i = 0; i < count; ++i) {
      tmp[i] = bf16_bits_to_float(src[i]);
    }
    gpu::check_cuda(cudaMemcpyAsync(dst.data(), tmp.data(),
                                    count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "H2D BF16->F32 tensor " + key);
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync tmp F32 upload");
    return dst;
  }
  throw std::runtime_error("Unsupported dtype for F32 tensor: " + key);
}

gpu::DeviceBuffer<std::int8_t> load_i8_tensor(DeviceId dev, cudaStream_t stream,
                                              const SafeTensorsFile &st,
                                              const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::I8) {
    throw std::runtime_error("Expected I8 tensor for: " + key);
  }
  const auto raw = st.data(key);
  gpu::DeviceBuffer<std::int8_t> dst(dev, raw.size());
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D I8 tensor " + key);
  return dst;
}

gpu::DeviceBuffer<std::uint8_t>
load_u8_or_fp8_tensor(DeviceId dev, cudaStream_t stream,
                      const SafeTensorsFile &st, const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::F8_E4M3 && m.dtype != TensorDType::U8) {
    throw std::runtime_error("Expected F8_E4M3/U8 tensor for: " + key);
  }
  const auto raw = st.data(key);
  gpu::DeviceBuffer<std::uint8_t> dst(dev, raw.size());
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D FP8/U8 tensor " + key);
  return dst;
}

} // namespace

Qwen35Encoder::QuantLinear
Qwen35Encoder::load_quant_linear(cudaStream_t stream,
                                 const std::string &prefix) {
  QuantLinear w;
  const std::string w_key = prefix + ".weight";
  const auto &wm = st_.meta(w_key);
  if (wm.shape.size() != 2 || wm.dtype != TensorDType::I8) {
    throw std::runtime_error(
        "Qwen35Encoder expects 2D I8 quantized weight for: " + w_key);
  }
  w.qdata = load_i8_tensor(dev_, stream, st_, w_key);

  if (st_.has(prefix + ".weight_s_rel")) {
    w.is_w4a8 = true;
    w.n = static_cast<int>(wm.shape[0]);
    w.k = static_cast<int>(wm.shape[1]) * 2;
    w.s_rel = load_u8_or_fp8_tensor(dev_, stream, st_, prefix + ".weight_s_rel");
    w.s_channel = load_f32_tensor(dev_, stream, st_, prefix + ".weight_s_channel");
    w.codebook = load_f32_tensor(dev_, stream, st_, prefix + ".weight_codebook");
  } else if (st_.has(prefix + ".weight_scale")) {
    w.is_w4a8 = false;
    w.n = static_cast<int>(wm.shape[0]);
    w.k = static_cast<int>(wm.shape[1]);
    w.s_channel = load_f32_tensor(dev_, stream, st_, prefix + ".weight_scale");
  } else {
    throw std::runtime_error(
        "Qwen35Encoder missing weight_s_rel / weight_scale for: " + prefix);
  }
  total_weight_bytes_ += w.allocated_bytes();
  return w;
}

Qwen35Encoder::Qwen35Encoder(DeviceId dev, cudaStream_t stream,
                             const std::string &safetensors_path,
                             Qwen35Config cfg)
    : dev_(dev), cfg_(cfg), st_(safetensors_path) {
  gpu::DeviceGuard guard(dev_);

  if (!st_.has("model.language_model.embed_tokens.weight")) {
    throw std::runtime_error(
        "Qwen35Encoder checkpoint missing model.language_model.embed_tokens.weight");
  }

  auto load_b = [&](const std::string &key) {
    auto buf = load_bf16_tensor(dev_, stream, st_, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };
  auto load_f = [&](const std::string &key) {
    auto buf = load_f32_tensor(dev_, stream, st_, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };

  layers_.reserve(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p =
        "model.language_model.layers." + std::to_string(i);
    LayerWeights l;
    l.is_full_attn = ((i + 1) % 4 == 0);
    l.input_ln = load_b(p + ".input_layernorm.weight");
    l.post_attn_ln = load_b(p + ".post_attention_layernorm.weight");

    if (!l.is_full_attn) {
      const std::string lp = p + ".linear_attn";
      l.in_proj_qkv = load_quant_linear(stream, lp + ".in_proj_qkv");
      l.in_proj_z = load_quant_linear(stream, lp + ".in_proj_z");
      l.out_proj = load_quant_linear(stream, lp + ".out_proj");
      l.in_proj_a = load_b(lp + ".in_proj_a.weight");
      l.in_proj_b = load_b(lp + ".in_proj_b.weight");
      l.conv1d_w = load_b(lp + ".conv1d.weight");
      l.a_log = load_f(lp + ".A_log");
      l.dt_bias = load_b(lp + ".dt_bias");
      l.delta_norm = load_f(lp + ".norm.weight");
    } else {
      const std::string ap = p + ".self_attn";
      l.q_proj = load_quant_linear(stream, ap + ".q_proj");
      l.k_proj = load_quant_linear(stream, ap + ".k_proj");
      l.v_proj = load_quant_linear(stream, ap + ".v_proj");
      l.o_proj = load_quant_linear(stream, ap + ".o_proj");
      l.q_norm = load_b(ap + ".q_norm.weight");
      l.k_norm = load_b(ap + ".k_norm.weight");
    }

    const std::string mp = p + ".mlp";
    l.gate_proj = load_quant_linear(stream, mp + ".gate_proj");
    l.up_proj = load_quant_linear(stream, mp + ".up_proj");
    l.down_proj = load_quant_linear(stream, mp + ".down_proj");

    layers_.push_back(std::move(l));
  }

  final_norm_ = load_b("model.language_model.norm.weight");
  if (cfg_.load_lm_head) {
    lm_head_ = load_quant_linear(stream, "lm_head");
  }
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen35Encoder load");
}

gpu::DeviceBuffer<__nv_bfloat16>
Qwen35Encoder::encode(cublasHandle_t blas, cudaStream_t stream,
                      std::span<const std::int32_t> token_ids) {
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Qwen35Encoder::encode requires seq_len > 0");
  }

  const int H = cfg_.hidden_size;       // 4096
  const int M = cfg_.intermediate_size; // 12288
  const int conv_dim =
      2 * cfg_.linear_num_k_heads * cfg_.linear_head_dim +
      cfg_.linear_num_v_heads * cfg_.linear_head_dim; // 8192
  const int qg_dim = cfg_.num_heads * 2 * cfg_.head_dim; // 8192
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;  // 1024
  const int padded_m = (seq_len + 127) & ~127;

  // 1. CPU-mmap embedding lookup + ConvRot256 un-rotation -> BF16 upload.
  const std::string emb_key = "model.language_model.embed_tokens.weight";
  const auto &emb_meta = st_.meta(emb_key);
  const auto emb_raw = st_.data(emb_key);
  std::vector<std::uint16_t> h_emb_bf16(static_cast<std::size_t>(seq_len) * H);

  if (emb_meta.dtype == TensorDType::I8) {
    const auto sc_raw =
        st_.data("model.language_model.embed_tokens.weight_scale");
    const auto *i8_table = reinterpret_cast<const std::int8_t *>(emb_raw.data());
    const auto *sc_table = reinterpret_cast<const float *>(sc_raw.data());
    std::vector<float> h_f32(static_cast<std::size_t>(seq_len) * H);
    for (int t = 0; t < seq_len; ++t) {
      const std::int32_t tid = token_ids[static_cast<std::size_t>(t)];
      if (tid < 0 || tid >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen3.5 token ID out of vocab range");
      }
      const std::int8_t *row_i8 =
          i8_table + static_cast<std::size_t>(tid) * H;
      const float sc = sc_table[tid];
      float *dst = h_f32.data() + static_cast<std::size_t>(t) * H;
      for (int c = 0; c < H; ++c) {
        dst[c] = static_cast<float>(row_i8[c]) * sc;
      }
    }
    // Un-rotate ConvRot256 (H_256 is symmetric and self-inverse).
    gpu::convrot256_host_inplace(h_f32.data(), seq_len, H);
    for (std::size_t i = 0; i < h_f32.size(); ++i) {
      h_emb_bf16[i] = float_to_bf16_bits(h_f32[i]);
    }
  } else if (emb_meta.dtype == TensorDType::BF16) {
    const auto *bf_table =
        reinterpret_cast<const std::uint16_t *>(emb_raw.data());
    for (int t = 0; t < seq_len; ++t) {
      const std::int32_t tid = token_ids[static_cast<std::size_t>(t)];
      if (tid < 0 || tid >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen3.5 token ID out of vocab range");
      }
      std::memcpy(h_emb_bf16.data() + static_cast<std::size_t>(t) * H,
                  bf_table + static_cast<std::size_t>(tid) * H,
                  static_cast<std::size_t>(H) * sizeof(std::uint16_t));
    }
  } else {
    throw std::runtime_error("Unsupported embed_tokens dtype in Qwen35Encoder");
  }

  // 2. Allocate compact per-encode scratch buffers (released when encode returns).
  gpu::DeviceBuffer<__nv_bfloat16> x(dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::check_cuda(cudaMemcpyAsync(x.data(), h_emb_bf16.data(),
                                  h_emb_bf16.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3.5 embeddings");

  gpu::DeviceBuffer<__nv_bfloat16> h_norm(dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::DeviceBuffer<__nv_bfloat16> attn_out(dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::DeviceBuffer<__nv_bfloat16> buf_8k_a(
      dev_, static_cast<std::size_t>(seq_len) * std::max(conv_dim, qg_dim));
  gpu::DeviceBuffer<__nv_bfloat16> buf_8k_b(
      dev_, static_cast<std::size_t>(seq_len) * conv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> z_buf(
      dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::DeviceBuffer<__nv_bfloat16> a_buf(
      dev_, static_cast<std::size_t>(seq_len) * cfg_.linear_num_v_heads);
  gpu::DeviceBuffer<__nv_bfloat16> b_buf(
      dev_, static_cast<std::size_t>(seq_len) * cfg_.linear_num_v_heads);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_gate(
      dev_, static_cast<std::size_t>(seq_len) * M);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_up(
      dev_, static_cast<std::size_t>(seq_len) * M);
  gpu::DeviceBuffer<float> delta_ws_f32(
      dev_, static_cast<std::size_t>(seq_len) * H);

  // Reusable ConvRot256 quantized activation buffer [padded_m, 12288] (shared for H=4096 & M=12288)
  gpu::DeviceBuffer<std::int8_t> act_i8(
      dev_, static_cast<std::size_t>(padded_m) * M);
  gpu::DeviceBuffer<float> act_sc(dev_, static_cast<std::size_t>(padded_m));

  // Reusable unpacked W4A8->INT8 weight buffer (max layer = 12288 * 4096 = 48 MiB)
  gpu::DeviceBuffer<std::int8_t> unpack_i8(
      dev_, static_cast<std::size_t>(M) * H);

  // 1D partial RoPE tables for full attention layers (rotary_dim = 64 -> 32 pairs)
  gpu::DeviceBuffer<float> rope_cos(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.rotary_dim / 2));
  gpu::DeviceBuffer<float> rope_sin(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.rotary_dim / 2));
  gpu::build_1d_rope_tables(stream, rope_cos.data(), rope_sin.data(), seq_len,
                            cfg_.rotary_dim, cfg_.rope_theta);

  auto run_qlinear = [&](const std::int8_t *a_ptr, const float *a_scale_ptr,
                         const QuantLinear &w, const __nv_bfloat16 *residual,
                         __nv_bfloat16 *out_ptr) {
    const std::int8_t *w_ptr = w.qdata.data();
    if (w.is_w4a8) {
      gpu::unpack_w4a8_asym_to_i8(stream, w.qdata.data(), w.s_rel.data(),
                                  w.codebook.data(), unpack_i8.data(), w.n,
                                  w.k);
      w_ptr = unpack_i8.data();
    }
    gpu::int8_gemm(stream, a_ptr, a_scale_ptr, w_ptr, w.s_channel.data(),
                        nullptr, residual, nullptr, out_ptr, seq_len, w.n, w.k);
  };

  // 3. Run all 32 hybrid layers (24 GatedDeltaNet + 8 GatedAttention).
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto &l = layers_[static_cast<std::size_t>(i)];
    if (!l.is_full_attn) {
      // GatedDeltaNet: need BF16 h_norm for BF16 in_proj_a/b AND ConvRot INT8 for qkv/z.
      gpu::qwen35_rmsnorm_add1(stream, x.data(), l.input_ln.data(),
                                    h_norm.data(), seq_len, H,
                                    cfg_.rms_norm_eps);
      gpu::convrot256_quant_rows(stream, h_norm.data(), act_i8.data(),
                                    act_sc.data(), seq_len, H, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.in_proj_qkv, nullptr,
                  buf_8k_a.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.in_proj_z, nullptr,
                  z_buf.data());
      gpu::bf16_linear(blas, stream, h_norm.data(), l.in_proj_a.data(), nullptr,
                       a_buf.data(), seq_len, H, cfg_.linear_num_v_heads);
      gpu::bf16_linear(blas, stream, h_norm.data(), l.in_proj_b.data(), nullptr,
                       b_buf.data(), seq_len, H, cfg_.linear_num_v_heads);

      gpu::qwen35_causal_conv1d_silu(stream, buf_8k_a.data(),
                                          l.conv1d_w.data(), buf_8k_b.data(),
                                          seq_len, conv_dim);
      gpu::qwen35_gated_delta_rule(
          stream, buf_8k_b.data(), a_buf.data(), b_buf.data(), l.a_log.data(),
          l.dt_bias.data(), z_buf.data(), l.delta_norm.data(), attn_out.data(),
          seq_len, cfg_.linear_num_k_heads, cfg_.linear_num_v_heads,
          cfg_.linear_head_dim, cfg_.rms_norm_eps, delta_ws_f32.data());

      gpu::convrot256_quant_rows(stream, attn_out.data(), act_i8.data(),
                                    act_sc.data(), seq_len, H, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.out_proj, x.data(), x.data());
    } else {
      // GatedAttention (head_dim=256, rotary_dim=64, 16:4 GQA, output*sigmoid(gate))
      gpu::fused_rmsnorm_add1_convrot256_quant(
          stream, x.data(), l.input_ln.data(), act_i8.data(), act_sc.data(),
          seq_len, H, cfg_.rms_norm_eps, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.q_proj, nullptr,
                  buf_8k_a.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.k_proj, nullptr, k_buf.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.v_proj, nullptr, v_buf.data());

      gpu::qwen35_gated_attention_d256(
          stream, buf_8k_a.data(), k_buf.data(), v_buf.data(), l.q_norm.data(),
          l.k_norm.data(), rope_cos.data(), rope_sin.data(), attn_out.data(),
          seq_len, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
          cfg_.rotary_dim, cfg_.rms_norm_eps);

      gpu::convrot256_quant_rows(stream, attn_out.data(), act_i8.data(),
                                    act_sc.data(), seq_len, H, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.o_proj, x.data(), x.data());
    }

    // SwiGLU MLP
    gpu::fused_rmsnorm_add1_convrot256_quant(
        stream, x.data(), l.post_attn_ln.data(), act_i8.data(), act_sc.data(),
        seq_len, H, cfg_.rms_norm_eps, padded_m);
    run_qlinear(act_i8.data(), act_sc.data(), l.gate_proj, nullptr,
                mlp_gate.data());
    run_qlinear(act_i8.data(), act_sc.data(), l.up_proj, nullptr,
                mlp_up.data());
    gpu::fused_swiglu_split_convrot256_quant(
        stream, mlp_gate.data(), mlp_up.data(), act_i8.data(), act_sc.data(),
        seq_len, M, padded_m);
    run_qlinear(act_i8.data(), act_sc.data(), l.down_proj, x.data(), x.data());
  }

  // 4. Final zero-centered RMSNorm -> output [seq_len, 4096] BF16.
  gpu::DeviceBuffer<__nv_bfloat16> out(dev_,
                                       static_cast<std::size_t>(seq_len) * H);
  gpu::qwen35_rmsnorm_add1(stream, x.data(), final_norm_.data(),
                                out.data(), seq_len, H, cfg_.rms_norm_eps);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen35Encoder encode");
  return out;
}

void Qwen35Encoder::release_lm_head() {
  if (!cfg_.load_lm_head) {
    lm_head_ = QuantLinear{};
  }
}

LlmGenerateResult
Qwen35Encoder::generate(cublasHandle_t blas, cudaStream_t stream,
                        std::span<const std::int32_t> prompt_ids,
                        const LlmGenerateParams &params,
                        const LlmTokenCallback &on_token,
                        const LlmCancelCheck &is_cancelled) {
  gpu::DeviceGuard guard(dev_);
  LlmGenerateResult res;
  const int prompt_len = static_cast<int>(prompt_ids.size());
  if (prompt_len <= 0) {
    throw std::invalid_argument("Qwen35Encoder::generate requires prompt_len > 0");
  }
  const int max_new = std::max(0, params.max_new_tokens);
  if (max_new == 0) {
    return res;
  }
  if (is_cancelled && is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  const int H = cfg_.hidden_size;       // 4096
  const int M = cfg_.intermediate_size; // 12288
  const int V = cfg_.vocab_size;        // 248320
  const int conv_dim =
      2 * cfg_.linear_num_k_heads * cfg_.linear_head_dim +
      cfg_.linear_num_v_heads * cfg_.linear_head_dim; // 8192
  const int qg_dim = cfg_.num_heads * 2 * cfg_.head_dim; // 8192
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;  // 1024
  const int max_seq = prompt_len + max_new;
  const int padded_m = (prompt_len + 127) & ~127;

  // 1. Lazily load & cache lm_head on GPU so consecutive generate() calls reuse
  //    it with 0 ms reload until release_lm_head() is called before diffusion.
  if (lm_head_.n == 0) {
    const std::size_t saved_bytes = total_weight_bytes_;
    lm_head_ = load_quant_linear(stream, "lm_head");
    total_weight_bytes_ = saved_bytes; // don't inflate resident byte count
  }
  const QuantLinear *lm_head_ptr = &lm_head_;
  if (lm_head_ptr->is_w4a8 || lm_head_ptr->n != V || lm_head_ptr->k != H) {
    throw std::runtime_error(
        "Qwen35Encoder::generate expects INT8 [vocab, hidden] lm_head");
  }

  auto is_stop_token = [&](std::int32_t tid) -> bool {
    return std::find(params.stop_token_ids.begin(), params.stop_token_ids.end(),
                     tid) != params.stop_token_ids.end();
  };

  // Embedding lookup helper (CPU-mmap INT8+ConvRot256 or BF16 -> BF16 uint16).
  const std::string emb_key = "model.language_model.embed_tokens.weight";
  const auto &emb_meta = st_.meta(emb_key);
  const auto emb_raw = st_.data(emb_key);
  const std::int8_t *emb_i8_table =
      (emb_meta.dtype == TensorDType::I8)
          ? reinterpret_cast<const std::int8_t *>(emb_raw.data())
          : nullptr;
  const float *emb_sc_table =
      (emb_meta.dtype == TensorDType::I8)
          ? reinterpret_cast<const float *>(
                st_.data("model.language_model.embed_tokens.weight_scale")
                    .data())
          : nullptr;
  const std::uint16_t *emb_bf16_table =
      (emb_meta.dtype == TensorDType::BF16)
          ? reinterpret_cast<const std::uint16_t *>(emb_raw.data())
          : nullptr;
  if (emb_i8_table == nullptr && emb_bf16_table == nullptr) {
    throw std::runtime_error("Unsupported embed_tokens dtype in Qwen35Encoder");
  }

  std::vector<float> tmp_emb_f32;
  auto lookup_embeddings = [&](std::span<const std::int32_t> ids,
                               std::uint16_t *dst_bf16) {
    const int n_tok = static_cast<int>(ids.size());
    if (emb_i8_table != nullptr) {
      tmp_emb_f32.resize(static_cast<std::size_t>(n_tok) * H);
      for (int t = 0; t < n_tok; ++t) {
        const std::int32_t tid = ids[static_cast<std::size_t>(t)];
        if (tid < 0 || tid >= V) {
          throw std::out_of_range("Qwen3.5 token ID out of vocab range");
        }
        const std::int8_t *row_i8 =
            emb_i8_table + static_cast<std::size_t>(tid) * H;
        const float sc = emb_sc_table[tid];
        float *dst = tmp_emb_f32.data() + static_cast<std::size_t>(t) * H;
        for (int c = 0; c < H; ++c) {
          dst[c] = static_cast<float>(row_i8[c]) * sc;
        }
      }
      gpu::convrot256_host_inplace(tmp_emb_f32.data(), n_tok, H);
      for (std::size_t i = 0; i < tmp_emb_f32.size(); ++i) {
        dst_bf16[i] = float_to_bf16_bits(tmp_emb_f32[i]);
      }
    } else {
      for (int t = 0; t < n_tok; ++t) {
        const std::int32_t tid = ids[static_cast<std::size_t>(t)];
        if (tid < 0 || tid >= V) {
          throw std::out_of_range("Qwen3.5 token ID out of vocab range");
        }
        std::memcpy(dst_bf16 + static_cast<std::size_t>(t) * H,
                    emb_bf16_table + static_cast<std::size_t>(tid) * H,
                    static_cast<std::size_t>(H) * sizeof(std::uint16_t));
      }
    }
  };

  // 2. Allocate persistent hybrid states (24 GatedDeltaNet + 8 GatedAttention).
  int num_lin_layers = 0;
  int num_attn_layers = 0;
  for (const auto &l : layers_) {
    if (l.is_full_attn) {
      ++num_attn_layers;
    } else {
      ++num_lin_layers;
    }
  }
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> conv_states;
  std::vector<gpu::DeviceBuffer<float>> delta_states;
  conv_states.reserve(static_cast<std::size_t>(num_lin_layers));
  delta_states.reserve(static_cast<std::size_t>(num_lin_layers));
  const std::size_t delta_state_elems =
      static_cast<std::size_t>(cfg_.linear_num_v_heads) *
      static_cast<std::size_t>(cfg_.linear_head_dim) *
      static_cast<std::size_t>(cfg_.linear_head_dim);
  for (int i = 0; i < num_lin_layers; ++i) {
    conv_states.emplace_back(dev_, static_cast<std::size_t>(3) * conv_dim);
    delta_states.emplace_back(dev_, delta_state_elems);
  }
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> k_caches;
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> v_caches;
  k_caches.reserve(static_cast<std::size_t>(num_attn_layers));
  v_caches.reserve(static_cast<std::size_t>(num_attn_layers));
  const std::size_t kv_cache_elems =
      static_cast<std::size_t>(max_seq) * static_cast<std::size_t>(kv_dim);
  for (int i = 0; i < num_attn_layers; ++i) {
    k_caches.emplace_back(dev_, kv_cache_elems);
    v_caches.emplace_back(dev_, kv_cache_elems);
  }

  gpu::DeviceBuffer<float> d_logits(dev_, static_cast<std::size_t>(V));
  gpu::PinnedBuffer<float> h_logits(static_cast<std::size_t>(V));

  // 3. Prefill phase (populate hybrid states + compute first token logits).
  const auto t_prefill0 = std::chrono::steady_clock::now();
  {
    std::vector<std::uint16_t> h_emb_bf16(
        static_cast<std::size_t>(prompt_len) * H);
    lookup_embeddings(prompt_ids, h_emb_bf16.data());

    gpu::DeviceBuffer<__nv_bfloat16> x(
        dev_, static_cast<std::size_t>(prompt_len) * H);
    gpu::check_cuda(cudaMemcpyAsync(x.data(), h_emb_bf16.data(),
                                    h_emb_bf16.size() * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Qwen3.5 prefill embeddings");

    gpu::DeviceBuffer<__nv_bfloat16> h_norm(
        dev_, static_cast<std::size_t>(prompt_len) * H);
    gpu::DeviceBuffer<__nv_bfloat16> attn_out(
        dev_, static_cast<std::size_t>(prompt_len) * H);
    gpu::DeviceBuffer<__nv_bfloat16> buf_8k_a(
        dev_, static_cast<std::size_t>(prompt_len) * std::max(conv_dim, qg_dim));
    gpu::DeviceBuffer<__nv_bfloat16> buf_8k_b(
        dev_, static_cast<std::size_t>(prompt_len) * conv_dim);
    gpu::DeviceBuffer<__nv_bfloat16> z_buf(
        dev_, static_cast<std::size_t>(prompt_len) * H);
    gpu::DeviceBuffer<__nv_bfloat16> a_buf(
        dev_, static_cast<std::size_t>(prompt_len) * cfg_.linear_num_v_heads);
    gpu::DeviceBuffer<__nv_bfloat16> b_buf(
        dev_, static_cast<std::size_t>(prompt_len) * cfg_.linear_num_v_heads);
    gpu::DeviceBuffer<__nv_bfloat16> mlp_gate(
        dev_, static_cast<std::size_t>(prompt_len) * M);
    gpu::DeviceBuffer<__nv_bfloat16> mlp_up(
        dev_, static_cast<std::size_t>(prompt_len) * M);
    gpu::DeviceBuffer<float> delta_ws_f32(
        dev_, static_cast<std::size_t>(prompt_len) * H);

    gpu::DeviceBuffer<std::int8_t> act_i8(
        dev_, static_cast<std::size_t>(padded_m) * M);
    gpu::DeviceBuffer<float> act_sc(dev_, static_cast<std::size_t>(padded_m));
    gpu::DeviceBuffer<std::int8_t> unpack_i8(
        dev_, static_cast<std::size_t>(M) * H);

    gpu::DeviceBuffer<float> rope_cos(
        dev_, static_cast<std::size_t>(prompt_len) * (cfg_.rotary_dim / 2));
    gpu::DeviceBuffer<float> rope_sin(
        dev_, static_cast<std::size_t>(prompt_len) * (cfg_.rotary_dim / 2));
    gpu::build_1d_rope_tables(stream, rope_cos.data(), rope_sin.data(),
                              prompt_len, cfg_.rotary_dim, cfg_.rope_theta);

    auto run_qlinear = [&](const std::int8_t *a_ptr, const float *a_scale_ptr,
                           const QuantLinear &w, const __nv_bfloat16 *residual,
                           __nv_bfloat16 *out_ptr) {
      const std::int8_t *w_ptr = w.qdata.data();
      if (w.is_w4a8) {
        gpu::unpack_w4a8_asym_to_i8(stream, w.qdata.data(), w.s_rel.data(),
                                    w.codebook.data(), unpack_i8.data(), w.n,
                                    w.k);
        w_ptr = unpack_i8.data();
      }
      gpu::int8_gemm(stream, a_ptr, a_scale_ptr, w_ptr, w.s_channel.data(),
                     nullptr, residual, nullptr, out_ptr, prompt_len, w.n, w.k);
    };

    int lin_idx = 0;
    int attn_idx = 0;
    for (int i = 0; i < cfg_.num_layers; ++i) {
      const auto &l = layers_[static_cast<std::size_t>(i)];
      if (!l.is_full_attn) {
        gpu::qwen35_rmsnorm_add1(stream, x.data(), l.input_ln.data(),
                                 h_norm.data(), prompt_len, H,
                                 cfg_.rms_norm_eps);
        gpu::convrot256_quant_rows(stream, h_norm.data(), act_i8.data(),
                                   act_sc.data(), prompt_len, H, padded_m);
        run_qlinear(act_i8.data(), act_sc.data(), l.in_proj_qkv, nullptr,
                    buf_8k_a.data());
        run_qlinear(act_i8.data(), act_sc.data(), l.in_proj_z, nullptr,
                    z_buf.data());
        gpu::bf16_linear(blas, stream, h_norm.data(), l.in_proj_a.data(),
                         nullptr, a_buf.data(), prompt_len, H,
                         cfg_.linear_num_v_heads);
        gpu::bf16_linear(blas, stream, h_norm.data(), l.in_proj_b.data(),
                         nullptr, b_buf.data(), prompt_len, H,
                         cfg_.linear_num_v_heads);

        gpu::qwen35_conv1d_save_state(
            stream, buf_8k_a.data(),
            conv_states[static_cast<std::size_t>(lin_idx)].data(), prompt_len,
            conv_dim);
        gpu::qwen35_causal_conv1d_silu(stream, buf_8k_a.data(),
                                       l.conv1d_w.data(), buf_8k_b.data(),
                                       prompt_len, conv_dim);
        gpu::qwen35_gated_delta_rule(
            stream, buf_8k_b.data(), a_buf.data(), b_buf.data(),
            l.a_log.data(), l.dt_bias.data(), z_buf.data(), l.delta_norm.data(),
            attn_out.data(), prompt_len, cfg_.linear_num_k_heads,
            cfg_.linear_num_v_heads, cfg_.linear_head_dim, cfg_.rms_norm_eps,
            delta_ws_f32.data(),
            delta_states[static_cast<std::size_t>(lin_idx)].data(),
            /*init_state_from_io=*/false);
        ++lin_idx;

        gpu::convrot256_quant_rows(stream, attn_out.data(), act_i8.data(),
                                   act_sc.data(), prompt_len, H, padded_m);
        run_qlinear(act_i8.data(), act_sc.data(), l.out_proj, x.data(),
                    x.data());
      } else {
        gpu::fused_rmsnorm_add1_convrot256_quant(
            stream, x.data(), l.input_ln.data(), act_i8.data(), act_sc.data(),
            prompt_len, H, cfg_.rms_norm_eps, padded_m);
        run_qlinear(act_i8.data(), act_sc.data(), l.q_proj, nullptr,
                    buf_8k_a.data());
        __nv_bfloat16 *kc =
            k_caches[static_cast<std::size_t>(attn_idx)].data();
        __nv_bfloat16 *vc =
            v_caches[static_cast<std::size_t>(attn_idx)].data();
        run_qlinear(act_i8.data(), act_sc.data(), l.k_proj, nullptr, kc);
        run_qlinear(act_i8.data(), act_sc.data(), l.v_proj, nullptr, vc);

        gpu::qwen35_gated_attention_d256(
            stream, buf_8k_a.data(), kc, vc, l.q_norm.data(), l.k_norm.data(),
            rope_cos.data(), rope_sin.data(), attn_out.data(), prompt_len,
            cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rotary_dim,
            cfg_.rms_norm_eps);
        ++attn_idx;

        gpu::convrot256_quant_rows(stream, attn_out.data(), act_i8.data(),
                                   act_sc.data(), prompt_len, H, padded_m);
        run_qlinear(act_i8.data(), act_sc.data(), l.o_proj, x.data(), x.data());
      }

      gpu::fused_rmsnorm_add1_convrot256_quant(
          stream, x.data(), l.post_attn_ln.data(), act_i8.data(), act_sc.data(),
          prompt_len, H, cfg_.rms_norm_eps, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.gate_proj, nullptr,
                  mlp_gate.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.up_proj, nullptr,
                  mlp_up.data());
      gpu::fused_swiglu_split_convrot256_quant(
          stream, mlp_gate.data(), mlp_up.data(), act_i8.data(), act_sc.data(),
          prompt_len, M, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.down_proj, x.data(),
                  x.data());
    }

    const __nv_bfloat16 *last_x =
        x.data() + static_cast<std::size_t>(prompt_len - 1) * H;
    gpu::fused_rmsnorm_add1_convrot256_quant(
        stream, last_x, final_norm_.data(), act_i8.data(), act_sc.data(), 1, H,
        cfg_.rms_norm_eps, 1);
    gpu::int8_gemv(stream, act_i8.data(), act_sc.data(),
                   lm_head_ptr->qdata.data(), lm_head_ptr->s_channel.data(),
                   d_logits.data(), V, H);
    gpu::check_cuda(
        cudaMemcpyAsync(h_logits.data(), d_logits.data(),
                        static_cast<std::size_t>(V) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "D2H Qwen3.5 prefill logits");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3.5 prefill");
  }
  const auto t_prefill1 = std::chrono::steady_clock::now();
  res.prefill_ms =
      std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

  std::mt19937_64 rng(params.seed);
  res.generated_ids.reserve(static_cast<std::size_t>(max_new));

  std::int32_t next_tok = sample_next_token(
      std::span<float>(h_logits.data(), static_cast<std::size_t>(V)), params,
      res.generated_ids, rng);

  // 4. Autoregressive M=1 decode loop (zero weight unpacking via fused W4A8 GEMV).
  const auto t_dec0 = std::chrono::steady_clock::now();
  gpu::PinnedBuffer<std::uint16_t> h_emb_1(static_cast<std::size_t>(H));
  gpu::DeviceBuffer<__nv_bfloat16> x_1(dev_, static_cast<std::size_t>(H));
  gpu::DeviceBuffer<__nv_bfloat16> h_norm_1(dev_, static_cast<std::size_t>(H));
  gpu::DeviceBuffer<__nv_bfloat16> attn_1(dev_, static_cast<std::size_t>(H));
  gpu::DeviceBuffer<__nv_bfloat16> buf_8k_a1(
      dev_, static_cast<std::size_t>(std::max(conv_dim, qg_dim)));
  gpu::DeviceBuffer<__nv_bfloat16> buf_8k_b1(dev_,
                                             static_cast<std::size_t>(conv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> z_1(dev_, static_cast<std::size_t>(H));
  gpu::DeviceBuffer<__nv_bfloat16> a_1(
      dev_, static_cast<std::size_t>(cfg_.linear_num_v_heads));
  gpu::DeviceBuffer<__nv_bfloat16> b_1(
      dev_, static_cast<std::size_t>(cfg_.linear_num_v_heads));
  gpu::DeviceBuffer<__nv_bfloat16> k_1(dev_, static_cast<std::size_t>(kv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> v_1(dev_, static_cast<std::size_t>(kv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> gate_1(dev_, static_cast<std::size_t>(M));
  gpu::DeviceBuffer<__nv_bfloat16> up_1(dev_, static_cast<std::size_t>(M));
  gpu::DeviceBuffer<float> delta_ws_1(dev_, static_cast<std::size_t>(H));
  gpu::DeviceBuffer<std::int8_t> act_i8_1(dev_, static_cast<std::size_t>(M));
  gpu::DeviceBuffer<float> act_sc_1(dev_, 1U);

  auto run_qlinear_gemv = [&](const std::int8_t *a_ptr, const float *a_sc_ptr,
                              const QuantLinear &w,
                              const __nv_bfloat16 *residual,
                              __nv_bfloat16 *out_ptr) {
    if (w.is_w4a8) {
      gpu::w4a8_asym_gemv(stream, a_ptr, a_sc_ptr, w.qdata.data(),
                          w.s_rel.data(), w.codebook.data(),
                          w.s_channel.data(), residual, out_ptr, w.n, w.k);
    } else {
      gpu::int8_gemv(stream, a_ptr, a_sc_ptr, w.qdata.data(),
                     w.s_channel.data(), residual, out_ptr, w.n, w.k);
    }
  };

  for (int step = 0; step < max_new; ++step) {
    if (is_cancelled && is_cancelled()) {
      res.cancelled = true;
      break;
    }
    if (is_stop_token(next_tok)) {
      res.stopped_by_eos = true;
      break;
    }
    res.generated_ids.push_back(next_tok);
    if (on_token) {
      on_token(next_tok);
    }
    if (step + 1 >= max_new) {
      break;
    }
    if (is_cancelled && is_cancelled()) {
      res.cancelled = true;
      break;
    }

    const int pos = prompt_len + step;
    const std::int32_t single_id[1] = {next_tok};
    lookup_embeddings(single_id, h_emb_1.data());
    gpu::check_cuda(
        cudaMemcpyAsync(x_1.data(), h_emb_1.data(),
                        static_cast<std::size_t>(H) * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice, stream),
        "Upload Qwen3.5 decode embedding");

    int lin_idx = 0;
    int attn_idx = 0;
    for (int i = 0; i < cfg_.num_layers; ++i) {
      const auto &l = layers_[static_cast<std::size_t>(i)];
      if (!l.is_full_attn) {
        gpu::qwen35_rmsnorm_add1(stream, x_1.data(), l.input_ln.data(),
                                 h_norm_1.data(), 1, H, cfg_.rms_norm_eps);
        gpu::convrot256_quant_rows(stream, h_norm_1.data(), act_i8_1.data(),
                                   act_sc_1.data(), 1, H, 1);
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.in_proj_qkv,
                         nullptr, buf_8k_a1.data());
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.in_proj_z, nullptr,
                         z_1.data());
        gpu::bf16_gemv(stream, h_norm_1.data(), l.in_proj_a.data(), a_1.data(),
                       cfg_.linear_num_v_heads, H);
        gpu::bf16_gemv(stream, h_norm_1.data(), l.in_proj_b.data(), b_1.data(),
                       cfg_.linear_num_v_heads, H);

        gpu::qwen35_conv1d_silu_step(
            stream, buf_8k_a1.data(), l.conv1d_w.data(),
            conv_states[static_cast<std::size_t>(lin_idx)].data(),
            buf_8k_b1.data(), conv_dim);
        gpu::qwen35_gated_delta_rule(
            stream, buf_8k_b1.data(), a_1.data(), b_1.data(), l.a_log.data(),
            l.dt_bias.data(), z_1.data(), l.delta_norm.data(), attn_1.data(),
            /*seq_len=*/1, cfg_.linear_num_k_heads, cfg_.linear_num_v_heads,
            cfg_.linear_head_dim, cfg_.rms_norm_eps, delta_ws_1.data(),
            delta_states[static_cast<std::size_t>(lin_idx)].data(),
            /*init_state_from_io=*/true);
        ++lin_idx;

        gpu::convrot256_quant_rows(stream, attn_1.data(), act_i8_1.data(),
                                   act_sc_1.data(), 1, H, 1);
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.out_proj,
                         x_1.data(), x_1.data());
      } else {
        gpu::fused_rmsnorm_add1_convrot256_quant(
            stream, x_1.data(), l.input_ln.data(), act_i8_1.data(),
            act_sc_1.data(), 1, H, cfg_.rms_norm_eps, 1);
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.q_proj, nullptr,
                         buf_8k_a1.data());
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.k_proj, nullptr,
                         k_1.data());
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.v_proj, nullptr,
                         v_1.data());

        gpu::qwen35_gated_attn_decode_step_d256(
            stream, buf_8k_a1.data(), k_1.data(), v_1.data(), l.q_norm.data(),
            l.k_norm.data(),
            k_caches[static_cast<std::size_t>(attn_idx)].data(),
            v_caches[static_cast<std::size_t>(attn_idx)].data(), attn_1.data(),
            pos, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
            cfg_.rotary_dim, cfg_.rms_norm_eps, cfg_.rope_theta);
        ++attn_idx;

        gpu::convrot256_quant_rows(stream, attn_1.data(), act_i8_1.data(),
                                   act_sc_1.data(), 1, H, 1);
        run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.o_proj, x_1.data(),
                         x_1.data());
      }

      gpu::fused_rmsnorm_add1_convrot256_quant(
          stream, x_1.data(), l.post_attn_ln.data(), act_i8_1.data(),
          act_sc_1.data(), 1, H, cfg_.rms_norm_eps, 1);
      run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.gate_proj, nullptr,
                       gate_1.data());
      run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.up_proj, nullptr,
                       up_1.data());
      gpu::fused_swiglu_split_convrot256_quant(
          stream, gate_1.data(), up_1.data(), act_i8_1.data(), act_sc_1.data(),
          1, M, 1);
      run_qlinear_gemv(act_i8_1.data(), act_sc_1.data(), l.down_proj,
                       x_1.data(), x_1.data());
    }

    gpu::fused_rmsnorm_add1_convrot256_quant(
        stream, x_1.data(), final_norm_.data(), act_i8_1.data(),
        act_sc_1.data(), 1, H, cfg_.rms_norm_eps, 1);
    gpu::int8_gemv(stream, act_i8_1.data(), act_sc_1.data(),
                   lm_head_ptr->qdata.data(), lm_head_ptr->s_channel.data(),
                   d_logits.data(), V, H);
    gpu::check_cuda(
        cudaMemcpyAsync(h_logits.data(), d_logits.data(),
                        static_cast<std::size_t>(V) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "D2H Qwen3.5 decode logits");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3.5 decode step");

    next_tok = sample_next_token(
        std::span<float>(h_logits.data(), static_cast<std::size_t>(V)), params,
        res.generated_ids, rng);
  }
  const auto t_dec1 = std::chrono::steady_clock::now();
  res.decode_ms =
      std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
  return res;
}

} // namespace mdit::models
