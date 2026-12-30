#include "models/qwen3vl.hpp"
#include "cuda/arch_dispatch.hpp"
#include "cuda/attention.hpp"
#include "cuda/dit/common.hpp"
#include "cuda/quant/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"
#include "cuda/text/common.hpp"
#include "cuda/text/qwen3vl.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models {

Qwen3VLEncoder::LayerWeights
Qwen3VLEncoder::load_layer(cudaStream_t stream, int layer_idx,
                           WeightLoadScratch &scratch) {
  const std::string p = "model.layers." + std::to_string(layer_idx);
  LayerWeights lw;
  lw.input_ln = load_bf16_tensor(dev_, stream, st_, p + ".input_layernorm.weight");
  lw.post_attn_ln =
      load_bf16_tensor(dev_, stream, st_, p + ".post_attention_layernorm.weight");
  lw.q_norm = load_bf16_tensor(dev_, stream, st_, p + ".self_attn.q_norm.weight");
  lw.k_norm = load_bf16_tensor(dev_, stream, st_, p + ".self_attn.k_norm.weight");

  lw.fp8_q = load_fp8_linear(dev_, stream, st_, p + ".self_attn.q_proj", scratch);
  lw.fp8_k = load_fp8_linear(dev_, stream, st_, p + ".self_attn.k_proj", scratch);
  lw.fp8_v = load_fp8_linear(dev_, stream, st_, p + ".self_attn.v_proj", scratch);
  lw.fp8_o = load_fp8_linear(dev_, stream, st_, p + ".self_attn.o_proj", scratch);
  lw.fp8_gate = load_fp8_linear(dev_, stream, st_, p + ".mlp.gate_proj", scratch);
  lw.fp8_up = load_fp8_linear(dev_, stream, st_, p + ".mlp.up_proj", scratch);
  lw.fp8_down = load_fp8_linear(dev_, stream, st_, p + ".mlp.down_proj", scratch);
  return lw;
}

Qwen3VLEncoder::Qwen3VLEncoder(DeviceId dev, cudaStream_t stream,
                               const std::string &safetensors_path,
                               Qwen3VLConfig cfg)
    : dev_(dev), cfg_(cfg),
      st_(safetensors_path, /*map_file=*/(cfg.hidden_size < 5120)) {
  gpu::DeviceGuard guard(dev_);
  const auto &probe = st_.meta("model.layers.0.self_attn.q_proj.weight");
  if (probe.dtype == TensorDType::U8) {
    // NVFP4-AWQ checkpoint (e.g. qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors):
    // streamed layer-by-layer during encode() so 32B runs in ~1.2 GB VRAM.
    is_nvfp4_streaming_ = true;
    const int n_layers = cfg_.num_layers_to_run;
    for (int i = 0; i < n_layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i);
      for (const char *proj : {".self_attn.q_proj", ".self_attn.k_proj",
                               ".self_attn.v_proj", ".self_attn.o_proj",
                               ".mlp.gate_proj", ".mlp.up_proj",
                               ".mlp.down_proj"}) {
        const std::string base = p + proj;
        total_weight_bytes_ += st_.meta(base + ".weight").nbytes;
        total_weight_bytes_ += st_.meta(base + ".weight_scale").nbytes;
      }
    }
    return;
  }
  if (probe.dtype != TensorDType::F8_E4M3) {
    throw std::invalid_argument(
        "Qwen3VLEncoder requires an official FP8 E4M3 or NVFP4-AWQ checkpoint: " +
        safetensors_path);
  }
  WeightLoadScratch scratch;
  const int preload_layers = cfg_.load_lm_head
                                 ? std::max(cfg_.num_layers_to_run, cfg_.total_layers)
                                 : cfg_.num_layers_to_run;
  layers_.reserve(static_cast<std::size_t>(preload_layers));

  for (int i = 0; i < preload_layers; ++i) {
    LayerWeights lw = load_layer(stream, i, scratch);
    total_weight_bytes_ += lw.allocated_bytes();
    layers_.push_back(std::move(lw));
  }
  if (cfg_.load_lm_head) {
    final_norm_ = load_bf16_tensor(dev_, stream, st_, "model.norm.weight");
    const std::string head_key =
        st_.has("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight";
    lm_head_ = load_bf16_tensor(dev_, stream, st_, head_key);
    total_weight_bytes_ += final_norm_.bytes() + lm_head_.bytes();
  }
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL weight load");
}

gpu::DeviceBuffer<__nv_bfloat16>
Qwen3VLEncoder::encode_nvfp4_streaming(cudaStream_t stream,
                                       std::span<const std::int32_t> token_ids,
                                       int strip_prefix, int valid_len) {
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Qwen3VLEncoder::encode: empty token_ids");
  }
  if (strip_prefix < 0 || strip_prefix >= seq_len) {
    throw std::invalid_argument("Qwen3VLEncoder::encode: invalid strip_prefix");
  }
  const int kv_len =
      (valid_len > 0 && valid_len < seq_len) ? valid_len : seq_len;
  const int out_len = seq_len - strip_prefix;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);

  // 1. Streaming embed_tokens row lookup (INT8 rowwise or BF16) -> BF16 [seq_len, hidden].
  const TensorMeta &emb_meta = st_.meta("model.embed_tokens.weight");
  std::vector<__nv_bfloat16> host_x(static_cast<std::size_t>(seq_len) * hidden);
  if (emb_meta.dtype == TensorDType::I8) {
    std::vector<std::int8_t> row_i8(static_cast<std::size_t>(hidden));
    for (int t = 0; t < seq_len; ++t) {
      const int id = token_ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen3VLEncoder token_id out of vocab range");
      }
      float s = 1.0F;
      st_.read_slice_into("model.embed_tokens.weight_scale",
                          static_cast<std::size_t>(id) * sizeof(float), &s,
                          sizeof(float));
      st_.read_slice_into("model.embed_tokens.weight",
                          static_cast<std::size_t>(id) * hidden, row_i8.data(),
                          static_cast<std::size_t>(hidden));
      __nv_bfloat16 *dst_row =
          host_x.data() + static_cast<std::size_t>(t) * hidden;
      for (int c = 0; c < hidden; ++c) {
        dst_row[c] = __float2bfloat16(static_cast<float>(row_i8[c]) * s);
      }
    }
  } else if (emb_meta.dtype == TensorDType::BF16) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    for (int t = 0; t < seq_len; ++t) {
      const int id = token_ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen3VLEncoder token_id out of vocab range");
      }
      st_.read_slice_into("model.embed_tokens.weight",
                          static_cast<std::size_t>(id) * row_bytes,
                          host_x.data() + static_cast<std::size_t>(t) * hidden,
                          row_bytes);
    }
  } else {
    throw std::runtime_error("Unsupported embed_tokens dtype in Qwen3-VL");
  }

  gpu::DeviceBuffer<__nv_bfloat16> x(
      dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::check_cuda(cudaMemcpyAsync(x.data(), host_x.data(),
                                  host_x.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL-32B embeddings");

  // 2. Build 1D RoPE tables [seq_len, head_dim / 2].
  gpu::DeviceBuffer<float> rope_cos(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
  gpu::DeviceBuffer<float> rope_sin(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
  if (kv_len < seq_len) {
    gpu::build_1d_rope_tables_padded(stream, rope_cos.data(), rope_sin.data(),
                                     seq_len, kv_len, cfg_.head_dim,
                                     cfg_.rope_theta);
  } else {
    gpu::build_1d_rope_tables(stream, rope_cos.data(), rope_sin.data(), seq_len,
                              cfg_.head_dim, cfg_.rope_theta);
  }

  // 3. Activation scratch + single reusable BF16 weight dequant buffer (~250 MB)
  //    + cuBLAS handle for full-precision BF16 GEMMs (matches full_precision_matrix_mult).
  gpu::CublasHandle blas(dev_);
  gpu::check_cublas(cublasSetStream(blas.get(), stream),
                    "Bind cuBLAS stream for Qwen3-VL-32B");

  gpu::DeviceBuffer<__nv_bfloat16> norm_buf(
      dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> q_buf(
      dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> attn_out_buf(
      dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> o_buf(
      dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_gate_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_up_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_act_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter);

  const std::size_t max_w_elems =
      std::max<std::size_t>(static_cast<std::size_t>(inter) * hidden,
                            static_cast<std::size_t>(q_dim) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> deq_w(dev_, max_w_elems);

  gpu::DeviceBuffer<std::uint8_t> k_fp8(
      dev_, gpu::AttentionWorkspace::k_fp8_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> k_sc(
      dev_, gpu::AttentionWorkspace::k_sc_bytes(1, kv_len, cfg_.num_kv_heads) /
                sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> v_fp8_t(
      dev_, gpu::AttentionWorkspace::v_fp8_t_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> v_sc(
      dev_, gpu::AttentionWorkspace::v_sc_bytes(1, kv_len, cfg_.num_kv_heads,
                                                arch) /
                sizeof(float));
  gpu::AttentionWorkspace attn_ws{k_fp8.data(), k_sc.data(), v_fp8_t.data(),
                                  v_sc.data()};

  // 4. Two ping-pong GPU layer slots + async copy stream + pinned staging (~275 MB/slot).
  struct ProjLayout {
    const char *suffix;
    int out_f;
    int in_f;
    bool has_pre_scale;
  };
  const std::array<ProjLayout, 7> proj_defs = {{
      {".self_attn.q_proj", q_dim, hidden, false},
      {".self_attn.k_proj", kv_dim, hidden, false},
      {".self_attn.v_proj", kv_dim, hidden, false},
      {".self_attn.o_proj", hidden, q_dim, true},
      {".mlp.gate_proj", inter, hidden, false},
      {".mlp.up_proj", inter, hidden, false},
      {".mlp.down_proj", hidden, inter, true},
  }};

  auto align16 = [](std::size_t x) -> std::size_t { return (x + 15U) & ~15U; };
  struct SlotOffsets {
    std::size_t input_ln = 0;
    std::size_t post_attn_ln = 0;
    std::size_t q_norm = 0;
    std::size_t k_norm = 0;
    std::array<std::size_t, 7> w_off{};
    std::array<std::size_t, 7> s_off{};
    std::array<std::size_t, 7> pre_off{};
    std::size_t total_bytes = 0;
  } off;

  {
    std::size_t cur = 0;
    off.input_ln = cur;
    cur = align16(cur + static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    off.post_attn_ln = cur;
    cur = align16(cur + static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    off.q_norm = cur;
    cur = align16(cur + static_cast<std::size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16));
    off.k_norm = cur;
    cur = align16(cur + static_cast<std::size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16));
    for (std::size_t p = 0; p < 7; ++p) {
      const std::string base = "model.layers.0" + std::string(proj_defs[p].suffix);
      off.w_off[p] = cur;
      cur = align16(cur + st_.meta(base + ".weight").nbytes);
      off.s_off[p] = cur;
      cur = align16(cur + st_.meta(base + ".weight_scale").nbytes);
      if (proj_defs[p].has_pre_scale) {
        off.pre_off[p] = cur;
        cur = align16(cur + static_cast<std::size_t>(proj_defs[p].in_f) *
                                sizeof(__nv_bfloat16));
      }
    }
    off.total_bytes = cur;
  }

  gpu::Stream copy_stream(dev_);
  std::array<gpu::DeviceBuffer<std::uint8_t>, 2> gpu_slots{
      gpu::DeviceBuffer<std::uint8_t>(dev_, off.total_bytes),
      gpu::DeviceBuffer<std::uint8_t>(dev_, off.total_bytes)};
  std::array<gpu::PinnedBuffer<std::byte>, 2> pinned_slots{
      gpu::PinnedBuffer<std::byte>(off.total_bytes),
      gpu::PinnedBuffer<std::byte>(off.total_bytes)};
  std::array<gpu::Event, 2> h2d_done{gpu::Event(dev_), gpu::Event(dev_)};
  std::array<gpu::Event, 2> compute_done{gpu::Event(dev_), gpu::Event(dev_)};
  std::array<std::array<float, 7>, 2> slot_scale2{};
  std::array<std::array<bool, 7>, 2> slot_has_pre{};
  std::array<bool, 2> slot_used{false, false};

  auto stage_layer = [&](int layer_idx, int s) {
    if (slot_used[s]) {
      // Wait for previous compute on slot `s` before overwriting pinned/GPU buffer.
      compute_done[s].synchronize();
    }
    const std::string p = "model.layers." + std::to_string(layer_idx);
    std::byte *dst = pinned_slots[s].data();
    auto copy_tensor = [&](const std::string &key, std::size_t byte_off) {
      const std::size_t nb = st_.meta(key).nbytes;
      st_.read_into(key, dst + byte_off, nb);
    };
    copy_tensor(p + ".input_layernorm.weight", off.input_ln);
    copy_tensor(p + ".post_attention_layernorm.weight", off.post_attn_ln);
    copy_tensor(p + ".self_attn.q_norm.weight", off.q_norm);
    copy_tensor(p + ".self_attn.k_norm.weight", off.k_norm);
    for (std::size_t j = 0; j < 7; ++j) {
      const std::string base = p + proj_defs[j].suffix;
      copy_tensor(base + ".weight", off.w_off[j]);
      copy_tensor(base + ".weight_scale", off.s_off[j]);
      slot_scale2[s][j] = st_.read_scalar_f32(base + ".weight_scale_2");
      const std::string pre_key = base + ".pre_quant_scale";
      if (proj_defs[j].has_pre_scale && st_.has(pre_key)) {
        copy_tensor(pre_key, off.pre_off[j]);
        slot_has_pre[s][j] = true;
      } else {
        slot_has_pre[s][j] = false;
      }
    }
    gpu::check_cuda(
        cudaMemcpyAsync(gpu_slots[s].data(), pinned_slots[s].data(),
                        off.total_bytes, cudaMemcpyHostToDevice,
                        copy_stream.get()),
        "Async H2D Qwen3-VL-32B layer");
    h2d_done[s].record(copy_stream.get());
    slot_used[s] = true;
  };

  auto linear_nvfp4_bf16 = [&](int s, std::size_t proj_idx,
                               const __nv_bfloat16 *in_bf16,
                               __nv_bfloat16 *out_bf16) {
    const int out_f = proj_defs[proj_idx].out_f;
    const int in_f = proj_defs[proj_idx].in_f;
    const std::uint8_t *base = gpu_slots[s].data();
    const __nv_bfloat16 *mat_in = in_bf16;
    if (slot_has_pre[s][proj_idx]) {
      const auto *pre =
          reinterpret_cast<const __nv_bfloat16 *>(base + off.pre_off[proj_idx]);
      // Input buffers passed to o_proj (attn_out_buf) and down_proj (mlp_act_buf)
      // are consumed exclusively here, so scaling in-place is safe and zero-alloc.
      gpu::mul_rowwise_bf16(stream, in_bf16, pre,
                            const_cast<__nv_bfloat16 *>(in_bf16), seq_len, in_f);
    }
    gpu::dequantize_comfy_nvfp4_to_bf16(
        stream, base + off.w_off[proj_idx], base + off.s_off[proj_idx],
        slot_scale2[s][proj_idx], deq_w.data(), out_f, in_f);
    // Row-major out[seq_len, out_f] = in[seq_len, in_f] @ W[out_f, in_f]^T
    // => col-major out^T[out_f, seq_len] = W^T^T[out_f, in_f] @ in^T[in_f, seq_len]
    const float alpha = 1.0F;
    const float beta = 0.0F;
    gpu::check_cublas(
        cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, out_f, seq_len, in_f,
                     &alpha, deq_w.data(), CUDA_R_16BF, in_f, mat_in,
                     CUDA_R_16BF, in_f, &beta, out_bf16, CUDA_R_16BF, out_f,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "Qwen3-VL-32B BF16 GEMM");
  };

  const int num_taps = static_cast<int>(cfg_.tap_layers.size());
  gpu::DeviceBuffer<__nv_bfloat16> taps_out(
      dev_, static_cast<std::size_t>(out_len) * num_taps * hidden);

  auto record_tap = [&](int tap_idx) {
    const __nv_bfloat16 *src_ptr =
        x.data() + static_cast<std::size_t>(strip_prefix) * hidden;
    __nv_bfloat16 *dst_ptr =
        taps_out.data() + static_cast<std::size_t>(tap_idx) * hidden;
    gpu::check_cuda(
        cudaMemcpy2DAsync(dst_ptr,
                          static_cast<std::size_t>(num_taps) * hidden *
                              sizeof(__nv_bfloat16),
                          src_ptr,
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(out_len),
                          cudaMemcpyDeviceToDevice, stream),
        "Copy Qwen3-VL-32B layer tap");
  };

  if (cfg_.num_layers_to_run > 0) {
    stage_layer(0, 0);
  }

  int next_tap = 0;
  for (int i = 0; i < cfg_.num_layers_to_run; ++i) {
    if (next_tap < num_taps && cfg_.tap_layers[next_tap] == i) {
      record_tap(next_tap++);
    }
    const int cur_s = i & 1;
    const int nxt_s = (i + 1) & 1;

    gpu::check_cuda(cudaStreamWaitEvent(stream, h2d_done[cur_s].get(), 0),
                    "Wait Qwen3-VL-32B layer H2D");
    if (i + 1 < cfg_.num_layers_to_run) {
      stage_layer(i + 1, nxt_s);
    }

    const std::uint8_t *base = gpu_slots[cur_s].data();
    const auto *input_ln =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.input_ln);
    const auto *post_attn_ln =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.post_attn_ln);
    const auto *q_norm =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.q_norm);
    const auto *k_norm =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.k_norm);

    // Pre-attention RMSNorm + Q, K, V
    gpu::rms_norm(stream, x.data(), input_ln, norm_buf.data(), seq_len, hidden,
                  cfg_.rms_norm_eps);
    linear_nvfp4_bf16(cur_s, 0, norm_buf.data(), q_buf.data());
    linear_nvfp4_bf16(cur_s, 1, norm_buf.data(), k_buf.data());
    linear_nvfp4_bf16(cur_s, 2, norm_buf.data(), v_buf.data());

    // Per-head QK-norm + Split-Half 1D RoPE + Causal 8:1 GQA Attention
    gpu::flash_attention_d128_qk_rope(
        q_buf.data(), k_buf.data(), v_buf.data(), q_norm, k_norm,
        rope_cos.data(), rope_sin.data(), cfg_.rms_norm_eps,
        gpu::RopeLayout::SPLIT_HALF, nullptr, attn_out_buf.data(), attn_ws, 1,
        seq_len, kv_len, cfg_.num_heads, cfg_.num_kv_heads,
        gpu::GateMode::NONE, /*causal=*/true, stream);

    // Output projection + residual
    linear_nvfp4_bf16(cur_s, 3, attn_out_buf.data(), o_buf.data());
    gpu::residual_add(stream, x.data(), o_buf.data(),
                      static_cast<std::size_t>(seq_len) * hidden);

    // Post-attention RMSNorm + SwiGLU MLP + residual
    gpu::rms_norm(stream, x.data(), post_attn_ln, norm_buf.data(), seq_len,
                  hidden, cfg_.rms_norm_eps);
    linear_nvfp4_bf16(cur_s, 4, norm_buf.data(), mlp_gate_buf.data());
    linear_nvfp4_bf16(cur_s, 5, norm_buf.data(), mlp_up_buf.data());
    gpu::swiglu_split(stream, mlp_gate_buf.data(), mlp_up_buf.data(),
                      mlp_act_buf.data(), seq_len, inter);
    linear_nvfp4_bf16(cur_s, 6, mlp_act_buf.data(), o_buf.data());
    gpu::residual_add(stream, x.data(), o_buf.data(),
                      static_cast<std::size_t>(seq_len) * hidden);

    compute_done[cur_s].record(stream);
  }

  if (next_tap < num_taps && cfg_.tap_layers[next_tap] == cfg_.num_layers_to_run) {
    record_tap(next_tap++);
  }
  if (next_tap != num_taps) {
    throw std::runtime_error(
        "Qwen3VLEncoder did not collect all configured layer taps");
  }

  copy_stream.synchronize();
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL-32B encode");
  return taps_out;
}

gpu::DeviceBuffer<__nv_bfloat16>
Qwen3VLEncoder::encode(cudaStream_t stream,
                       std::span<const std::int32_t> token_ids,
                       int strip_prefix, int valid_len) {
  if (is_nvfp4_streaming_) {
    return encode_nvfp4_streaming(stream, token_ids, strip_prefix, valid_len);
  }
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Qwen3VLEncoder::encode: empty token_ids");
  }
  if (strip_prefix < 0 || strip_prefix >= seq_len) {
    throw std::invalid_argument("Qwen3VLEncoder::encode: invalid strip_prefix");
  }
  const int kv_len =
      (valid_len > 0 && valid_len < seq_len) ? valid_len : seq_len;
  const int out_len = seq_len - strip_prefix;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;     // 4096
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim; // 1024
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const gpu::ArchPrecisionPolicy policy = gpu::arch_precision_policy(arch);
  const bool use_fp8_w8a16 =
      (policy.fp8_linear_mode == gpu::Fp8LinearMode::W8A16);
  const gpu::ActFormat act_fmt = policy.w4a8_act_fmt;

  // 1. CPU-mmap embed_tokens lookup -> upload [seq_len, hidden] BF16.
  const auto embed_bytes = st_.data("model.embed_tokens.weight");
  const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
  std::vector<std::byte> host_x(static_cast<std::size_t>(seq_len) * row_bytes);
  for (int t = 0; t < seq_len; ++t) {
    const int id = token_ids[static_cast<std::size_t>(t)];
    if (id < 0 || id >= cfg_.vocab_size) {
      throw std::out_of_range("Qwen3VLEncoder token_id out of vocab range");
    }
    std::memcpy(host_x.data() + static_cast<std::size_t>(t) * row_bytes,
                embed_bytes.data() + static_cast<std::size_t>(id) * row_bytes,
                row_bytes);
  }

  gpu::DeviceBuffer<__nv_bfloat16> x(dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::check_cuda(cudaMemcpyAsync(x.data(), host_x.data(), host_x.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL embeddings");

  // 2. Build 1D RoPE tables [seq_len, head_dim / 2].
  gpu::DeviceBuffer<float> rope_cos(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
  gpu::DeviceBuffer<float> rope_sin(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
  if (kv_len < seq_len) {
    gpu::build_1d_rope_tables_padded(stream, rope_cos.data(), rope_sin.data(),
                                     seq_len, kv_len, cfg_.head_dim,
                                     cfg_.rope_theta);
  } else {
    gpu::build_1d_rope_tables(stream, rope_cos.data(), rope_sin.data(), seq_len,
                              cfg_.head_dim, cfg_.rope_theta);
  }

  // 3. Allocate temporary activation buffers (~20 MB total).
  gpu::DeviceBuffer<__nv_bfloat16> q_buf(dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> attn_out_buf(dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> o_buf(dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> gate_up_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter * 2);

  gpu::QuantizedActScratch act_hidden;
  gpu::QuantizedActScratch act_q;
  gpu::QuantizedActScratch act_inter;
  gpu::DeviceBuffer<__nv_bfloat16> norm_buf;
  gpu::DeviceBuffer<__nv_bfloat16> mlp_act_buf;
  if (use_fp8_w8a16) {
    norm_buf = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(seq_len) * hidden);
    mlp_act_buf = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(seq_len) * inter);
  } else {
    act_hidden = gpu::allocate_act_scratch(dev_, act_fmt, seq_len, hidden);
    act_q = gpu::allocate_act_scratch(dev_, act_fmt, seq_len, q_dim);
    act_inter = gpu::allocate_act_scratch(dev_, act_fmt, seq_len, inter);
  }

  gpu::DeviceBuffer<std::uint8_t> k_fp8(
      dev_, gpu::AttentionWorkspace::k_fp8_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> k_sc(
      dev_, gpu::AttentionWorkspace::k_sc_bytes(1, kv_len, cfg_.num_kv_heads) /
                sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> v_fp8_t(
      dev_, gpu::AttentionWorkspace::v_fp8_t_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> v_sc(
      dev_, gpu::AttentionWorkspace::v_sc_bytes(1, kv_len, cfg_.num_kv_heads,
                                                arch) /
                sizeof(float));
  gpu::AttentionWorkspace attn_ws{k_fp8.data(), k_sc.data(), v_fp8_t.data(),
                                  v_sc.data()};

  const int num_taps = static_cast<int>(cfg_.tap_layers.size());
  gpu::DeviceBuffer<__nv_bfloat16> taps_out(
      dev_, static_cast<std::size_t>(out_len) * num_taps * hidden);

  auto record_tap = [&](int tap_idx) {
    const __nv_bfloat16 *src_ptr =
        x.data() + static_cast<std::size_t>(strip_prefix) * hidden;
    __nv_bfloat16 *dst_ptr =
        taps_out.data() + static_cast<std::size_t>(tap_idx) * hidden;
    gpu::check_cuda(
        cudaMemcpy2DAsync(dst_ptr,
                          static_cast<std::size_t>(num_taps) * hidden *
                              sizeof(__nv_bfloat16),
                          src_ptr,
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(out_len),
                          cudaMemcpyDeviceToDevice, stream),
        "Copy Qwen3-VL layer tap");
  };

  auto linear_w8a8 = [&](const gpu::QuantizedActView &act,
                         const Fp8LinearWeight &w, __nv_bfloat16 *out, int in_f,
                         int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a8(
          stream, static_cast<const std::uint8_t *>(act.data), act.row_scales,
          w.weight.data(), w.scale, out, seq_len, in_f, out_f);
    });
  };

  auto linear_w8a16 = [&](const __nv_bfloat16 *in_bf16,
                          const Fp8LinearWeight &w, __nv_bfloat16 *out,
                          int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a16(
          stream, in_bf16, w.weight.data(), w.scale, out, seq_len, in_f, out_f);
    });
  };

  __nv_bfloat16 *mlp_gate_buf = gate_up_buf.data();
  __nv_bfloat16 *mlp_up_buf =
      gate_up_buf.data() + static_cast<std::size_t>(seq_len) * inter;

  int next_tap = 0;
  for (int i = 0; i < cfg_.num_layers_to_run; ++i) {
    if (next_tap < num_taps && cfg_.tap_layers[next_tap] == i) {
      record_tap(next_tap++);
    }
    const LayerWeights &lw = layers_[static_cast<std::size_t>(i)];

    // Pre-attention RMSNorm + Q, K, V projections
    if (use_fp8_w8a16) {
      gpu::rms_norm(stream, x.data(), lw.input_ln.data(), norm_buf.data(),
                         seq_len, hidden, cfg_.rms_norm_eps);
      linear_w8a16(norm_buf.data(), lw.fp8_q, q_buf.data(), hidden, q_dim);
      linear_w8a16(norm_buf.data(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
      linear_w8a16(norm_buf.data(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
    } else {
      gpu::fused_rmsnorm_quant(stream, act_fmt, x.data(), lw.input_ln.data(),
                               act_hidden.view(), seq_len, hidden,
                               cfg_.rms_norm_eps);
      linear_w8a8(act_hidden.view(), lw.fp8_q, q_buf.data(), hidden, q_dim);
      linear_w8a8(act_hidden.view(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
      linear_w8a8(act_hidden.view(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
    }

    // Per-head QK-norm + Split-Half 1D RoPE + Causal 4:1 GQA Attention
    gpu::flash_attention_d128_qk_rope(
        q_buf.data(), k_buf.data(), v_buf.data(), lw.q_norm.data(),
        lw.k_norm.data(), rope_cos.data(), rope_sin.data(), cfg_.rms_norm_eps,
        gpu::RopeLayout::SPLIT_HALF, nullptr, attn_out_buf.data(), attn_ws, 1,
        seq_len, kv_len, cfg_.num_heads, cfg_.num_kv_heads,
        gpu::GateMode::NONE, /*causal=*/true, stream);

    // Output projection + residual + post-attention RMSNorm + SwiGLU MLP
    if (use_fp8_w8a16) {
      linear_w8a16(attn_out_buf.data(), lw.fp8_o, o_buf.data(), q_dim, hidden);
      gpu::residual_add(stream, x.data(), o_buf.data(),
                             static_cast<std::size_t>(seq_len) * hidden);
      gpu::rms_norm(stream, x.data(), lw.post_attn_ln.data(),
                         norm_buf.data(), seq_len, hidden, cfg_.rms_norm_eps);
      linear_w8a16(norm_buf.data(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
      linear_w8a16(norm_buf.data(), lw.fp8_up, mlp_up_buf, hidden, inter);
      gpu::swiglu_split(stream, mlp_gate_buf, mlp_up_buf,
                             mlp_act_buf.data(), seq_len, inter);
      linear_w8a16(mlp_act_buf.data(), lw.fp8_down, o_buf.data(), inter,
                   hidden);
    } else {
      gpu::quantize_rows(stream, act_fmt, attn_out_buf.data(),
                              act_q.view(), seq_len, q_dim);
      linear_w8a8(act_q.view(), lw.fp8_o, o_buf.data(), q_dim, hidden);
      gpu::fused_residual_rmsnorm_adaln_quant(
          stream, act_fmt, x.data(), o_buf.data(), nullptr,
          lw.post_attn_ln.data(), nullptr, nullptr, act_hidden.view(), seq_len,
          hidden, cfg_.rms_norm_eps);
      linear_w8a8(act_hidden.view(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
      linear_w8a8(act_hidden.view(), lw.fp8_up, mlp_up_buf, hidden, inter);
      gpu::fused_swiglu_quant_split(stream, act_fmt, mlp_gate_buf, mlp_up_buf,
                                    act_inter.view(), seq_len, inter);
      linear_w8a8(act_inter.view(), lw.fp8_down, o_buf.data(), inter, hidden);
    }
    gpu::residual_add(stream, x.data(), o_buf.data(),
                           static_cast<std::size_t>(seq_len) * hidden);
  }

  if (next_tap < num_taps && cfg_.tap_layers[next_tap] == cfg_.num_layers_to_run) {
    record_tap(next_tap++);
  }
  if (next_tap != num_taps) {
    throw std::runtime_error(
        "Qwen3VLEncoder did not collect all configured layer taps");
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL encode");
  return taps_out;
}

void Qwen3VLEncoder::release_lm_head() {
  extra_layers_.clear();
  extra_layers_.shrink_to_fit();
  if (!cfg_.load_lm_head) {
    final_norm_ = gpu::DeviceBuffer<__nv_bfloat16>{};
    lm_head_ = gpu::DeviceBuffer<__nv_bfloat16>{};
  }
}

LlmGenerateResult
Qwen3VLEncoder::generate(cudaStream_t stream,
                         std::span<const std::int32_t> prompt_ids,
                         const LlmGenerateParams &params,
                         const LlmTokenCallback &on_token,
                         const LlmCancelCheck &is_cancelled) {
  gpu::DeviceGuard guard(dev_);
  LlmGenerateResult res;
  const int prompt_len = static_cast<int>(prompt_ids.size());
  if (prompt_len <= 0) {
    throw std::invalid_argument("Qwen3VLEncoder::generate: empty prompt_ids");
  }
  const int max_new = std::max(0, params.max_new_tokens);
  if (max_new == 0) {
    return res;
  }
  if (is_cancelled && is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  const int total_layers = cfg_.total_layers;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int vocab = cfg_.vocab_size;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;     // 4096
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim; // 1024
  const int max_seq = prompt_len + max_new;

  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const gpu::ArchPrecisionPolicy policy = gpu::arch_precision_policy(arch);
  const bool use_fp8_w8a16 =
      (policy.fp8_linear_mode == gpu::Fp8LinearMode::W8A16);
  const gpu::ActFormat act_fmt = policy.w4a8_act_fmt;

  // 1. Lazily load & cache any tail layers / final_norm / tied lm_head on GPU
  //    so consecutive generate() calls reuse them with 0 ms reload until
  //    release_lm_head() is called before image generation.
  const int resident_layers = static_cast<int>(layers_.size());
  const int needed_extra = std::max(0, total_layers - resident_layers);
  if (static_cast<int>(extra_layers_.size()) < needed_extra) {
    WeightLoadScratch scratch;
    extra_layers_.reserve(static_cast<std::size_t>(needed_extra));
    for (int i = resident_layers + static_cast<int>(extra_layers_.size());
         i < total_layers; ++i) {
      extra_layers_.push_back(load_layer(stream, i, scratch));
    }
    // Synchronize before destroying `scratch` so pinned H2D staging buffers
    // remain valid until all tail-layer async DMAs finish.
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL tail layers");
  }
  if (final_norm_.data() == nullptr) {
    final_norm_ = load_bf16_tensor(dev_, stream, st_, "model.norm.weight");
  }
  if (lm_head_.data() == nullptr) {
    const std::string head_key =
        st_.has("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight";
    lm_head_ = load_bf16_tensor(dev_, stream, st_, head_key);
  }
  const __nv_bfloat16 *final_norm_ptr = final_norm_.data();
  const __nv_bfloat16 *lm_head_ptr = lm_head_.data();

  auto layer_at = [&](int i) -> const LayerWeights & {
    return (i < resident_layers)
               ? layers_[static_cast<std::size_t>(i)]
               : extra_layers_[static_cast<std::size_t>(i - resident_layers)];
  };

  auto is_stop_token = [&](std::int32_t tid) -> bool {
    return std::find(params.stop_token_ids.begin(), params.stop_token_ids.end(),
                     tid) != params.stop_token_ids.end();
  };

  // 2. Allocate KV caches [total_layers][max_seq, kv_dim] and logits buffers.
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> k_caches;
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> v_caches;
  k_caches.reserve(static_cast<std::size_t>(total_layers));
  v_caches.reserve(static_cast<std::size_t>(total_layers));
  const std::size_t kv_cache_elems =
      static_cast<std::size_t>(max_seq) * static_cast<std::size_t>(kv_dim);
  for (int i = 0; i < total_layers; ++i) {
    k_caches.emplace_back(dev_, kv_cache_elems);
    v_caches.emplace_back(dev_, kv_cache_elems);
  }

  gpu::DeviceBuffer<float> d_logits(dev_, static_cast<std::size_t>(vocab));
  gpu::PinnedBuffer<float> h_logits(static_cast<std::size_t>(vocab));

  const auto embed_bytes = st_.data("model.embed_tokens.weight");
  const std::size_t row_bytes =
      static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);

  // 3. Prefill phase (prompt_len tokens -> populates KV caches + first logits).
  const auto t_prefill0 = std::chrono::steady_clock::now();
  {
    std::vector<std::byte> host_x(static_cast<std::size_t>(prompt_len) * row_bytes);
    for (int t = 0; t < prompt_len; ++t) {
      const int id = prompt_ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= vocab) {
        throw std::out_of_range("Qwen3VLEncoder::generate token_id out of range");
      }
      std::memcpy(host_x.data() + static_cast<std::size_t>(t) * row_bytes,
                  embed_bytes.data() + static_cast<std::size_t>(id) * row_bytes,
                  row_bytes);
    }

    gpu::DeviceBuffer<__nv_bfloat16> x(
        dev_, static_cast<std::size_t>(prompt_len) * hidden);
    gpu::check_cuda(cudaMemcpyAsync(x.data(), host_x.data(), host_x.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Qwen3-VL prefill embeddings");

    gpu::DeviceBuffer<__nv_bfloat16> q_buf(
        dev_, static_cast<std::size_t>(prompt_len) * q_dim);
    gpu::DeviceBuffer<__nv_bfloat16> k_buf(
        dev_, static_cast<std::size_t>(prompt_len) * kv_dim);
    gpu::DeviceBuffer<__nv_bfloat16> v_buf(
        dev_, static_cast<std::size_t>(prompt_len) * kv_dim);
    gpu::DeviceBuffer<__nv_bfloat16> attn_out_buf(
        dev_, static_cast<std::size_t>(prompt_len) * q_dim);
    gpu::DeviceBuffer<__nv_bfloat16> o_buf(
        dev_, static_cast<std::size_t>(prompt_len) * hidden);
    gpu::DeviceBuffer<__nv_bfloat16> gate_up_buf(
        dev_, static_cast<std::size_t>(prompt_len) * inter * 2);

    gpu::QuantizedActScratch act_hidden;
    gpu::QuantizedActScratch act_q;
    gpu::QuantizedActScratch act_inter;
    gpu::DeviceBuffer<__nv_bfloat16> norm_buf;
    gpu::DeviceBuffer<__nv_bfloat16> mlp_act_buf;
    if (use_fp8_w8a16) {
      norm_buf = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(prompt_len) * hidden);
      mlp_act_buf = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(prompt_len) * inter);
    } else {
      act_hidden = gpu::allocate_act_scratch(dev_, act_fmt, prompt_len, hidden);
      act_q = gpu::allocate_act_scratch(dev_, act_fmt, prompt_len, q_dim);
      act_inter = gpu::allocate_act_scratch(dev_, act_fmt, prompt_len, inter);
    }

    auto linear_w8a8 = [&](const gpu::QuantizedActView &act,
                           const Fp8LinearWeight &w, __nv_bfloat16 *out,
                           int in_f, int out_f) {
      gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
        gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a8(
            stream, static_cast<const std::uint8_t *>(act.data), act.row_scales,
            w.weight.data(), w.scale, out, prompt_len, in_f, out_f);
      });
    };

    auto linear_w8a16 = [&](const __nv_bfloat16 *in_bf16,
                            const Fp8LinearWeight &w, __nv_bfloat16 *out,
                            int in_f, int out_f) {
      gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
        gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a16(
            stream, in_bf16, w.weight.data(), w.scale, out, prompt_len, in_f,
            out_f);
      });
    };

    __nv_bfloat16 *mlp_gate_buf = gate_up_buf.data();
    __nv_bfloat16 *mlp_up_buf =
        gate_up_buf.data() + static_cast<std::size_t>(prompt_len) * inter;

    for (int i = 0; i < total_layers; ++i) {
      const LayerWeights &lw = layer_at(i);
      if (use_fp8_w8a16) {
        gpu::rms_norm(stream, x.data(), lw.input_ln.data(), norm_buf.data(),
                      prompt_len, hidden, cfg_.rms_norm_eps);
        linear_w8a16(norm_buf.data(), lw.fp8_q, q_buf.data(), hidden, q_dim);
        linear_w8a16(norm_buf.data(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
        linear_w8a16(norm_buf.data(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
      } else {
        gpu::fused_rmsnorm_quant(stream, act_fmt, x.data(), lw.input_ln.data(),
                                 act_hidden.view(), prompt_len, hidden,
                                 cfg_.rms_norm_eps);
        linear_w8a8(act_hidden.view(), lw.fp8_q, q_buf.data(), hidden, q_dim);
        linear_w8a8(act_hidden.view(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
        linear_w8a8(act_hidden.view(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
      }

      gpu::qwen3vl_qk_rope_write_kv(
          stream, q_buf.data(), k_buf.data(), v_buf.data(), lw.q_norm.data(),
          lw.k_norm.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), prompt_len,
          /*pos_offset=*/0, cfg_.num_heads, cfg_.num_kv_heads,
          cfg_.rms_norm_eps, cfg_.rope_theta);

      gpu::qwen3vl_prefill_attn_d128(
          stream, q_buf.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), attn_out_buf.data(),
          prompt_len, cfg_.num_heads, cfg_.num_kv_heads);

      if (use_fp8_w8a16) {
        linear_w8a16(attn_out_buf.data(), lw.fp8_o, o_buf.data(), q_dim, hidden);
        gpu::residual_add(stream, x.data(), o_buf.data(),
                          static_cast<std::size_t>(prompt_len) * hidden);
        gpu::rms_norm(stream, x.data(), lw.post_attn_ln.data(), norm_buf.data(),
                      prompt_len, hidden, cfg_.rms_norm_eps);
        linear_w8a16(norm_buf.data(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
        linear_w8a16(norm_buf.data(), lw.fp8_up, mlp_up_buf, hidden, inter);
        gpu::swiglu_split(stream, mlp_gate_buf, mlp_up_buf, mlp_act_buf.data(),
                          prompt_len, inter);
        linear_w8a16(mlp_act_buf.data(), lw.fp8_down, o_buf.data(), inter,
                     hidden);
      } else {
        gpu::quantize_rows(stream, act_fmt, attn_out_buf.data(), act_q.view(),
                           prompt_len, q_dim);
        linear_w8a8(act_q.view(), lw.fp8_o, o_buf.data(), q_dim, hidden);
        gpu::fused_residual_rmsnorm_adaln_quant(
            stream, act_fmt, x.data(), o_buf.data(), nullptr,
            lw.post_attn_ln.data(), nullptr, nullptr, act_hidden.view(),
            prompt_len, hidden, cfg_.rms_norm_eps);
        linear_w8a8(act_hidden.view(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
        linear_w8a8(act_hidden.view(), lw.fp8_up, mlp_up_buf, hidden, inter);
        gpu::fused_swiglu_quant_split(stream, act_fmt, mlp_gate_buf, mlp_up_buf,
                                      act_inter.view(), prompt_len, inter);
        linear_w8a8(act_inter.view(), lw.fp8_down, o_buf.data(), inter, hidden);
      }
      gpu::residual_add(stream, x.data(), o_buf.data(),
                        static_cast<std::size_t>(prompt_len) * hidden);
    }

    gpu::DeviceBuffer<__nv_bfloat16> last_norm(dev_,
                                               static_cast<std::size_t>(hidden));
    const __nv_bfloat16 *last_x =
        x.data() + static_cast<std::size_t>(prompt_len - 1) * hidden;
    gpu::rms_norm(stream, last_x, final_norm_ptr, last_norm.data(), 1, hidden,
                  cfg_.rms_norm_eps);
    gpu::bf16_gemv(stream, last_norm.data(), lm_head_ptr, d_logits.data(),
                   vocab, hidden);
    gpu::check_cuda(
        cudaMemcpyAsync(h_logits.data(), d_logits.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "D2H Qwen3-VL prefill logits");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL prefill");
  }
  const auto t_prefill1 = std::chrono::steady_clock::now();
  res.prefill_ms =
      std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

  std::mt19937_64 rng(params.seed);
  res.generated_ids.reserve(static_cast<std::size_t>(max_new));

  std::int32_t next_tok = sample_next_token(
      std::span<float>(h_logits.data(), static_cast<std::size_t>(vocab)),
      params, res.generated_ids, rng);

  // 4. Autoregressive M=1 decode loop.
  const auto t_dec0 = std::chrono::steady_clock::now();
  gpu::PinnedBuffer<std::byte> h_emb_1(row_bytes);
  gpu::DeviceBuffer<__nv_bfloat16> x_1(dev_, static_cast<std::size_t>(hidden));
  gpu::DeviceBuffer<__nv_bfloat16> norm_1(dev_,
                                          static_cast<std::size_t>(hidden));
  gpu::DeviceBuffer<__nv_bfloat16> q_1(dev_, static_cast<std::size_t>(q_dim));
  gpu::DeviceBuffer<__nv_bfloat16> k_1(dev_, static_cast<std::size_t>(kv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> v_1(dev_, static_cast<std::size_t>(kv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> attn_1(dev_,
                                          static_cast<std::size_t>(q_dim));
  gpu::DeviceBuffer<__nv_bfloat16> gate_1(dev_,
                                          static_cast<std::size_t>(inter));
  gpu::DeviceBuffer<__nv_bfloat16> up_1(dev_, static_cast<std::size_t>(inter));
  gpu::DeviceBuffer<__nv_bfloat16> mlp_1(dev_, static_cast<std::size_t>(inter));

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
    std::memcpy(h_emb_1.data(),
                embed_bytes.data() + static_cast<std::size_t>(next_tok) * row_bytes,
                row_bytes);
    gpu::check_cuda(cudaMemcpyAsync(x_1.data(), h_emb_1.data(), row_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Qwen3-VL decode embedding");

    for (int i = 0; i < total_layers; ++i) {
      const LayerWeights &lw = layer_at(i);
      gpu::rms_norm(stream, x_1.data(), lw.input_ln.data(), norm_1.data(), 1,
                    hidden, cfg_.rms_norm_eps);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_q.weight.data(),
                    lw.fp8_q.scale, nullptr, q_1.data(), q_dim, hidden);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_k.weight.data(),
                    lw.fp8_k.scale, nullptr, k_1.data(), kv_dim, hidden);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_v.weight.data(),
                    lw.fp8_v.scale, nullptr, v_1.data(), kv_dim, hidden);

      gpu::qwen3vl_qk_rope_write_kv(
          stream, q_1.data(), k_1.data(), v_1.data(), lw.q_norm.data(),
          lw.k_norm.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), /*seq_len=*/1,
          /*pos_offset=*/pos, cfg_.num_heads, cfg_.num_kv_heads,
          cfg_.rms_norm_eps, cfg_.rope_theta);

      gpu::qwen3vl_decode_attn_d128(
          stream, q_1.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), attn_1.data(),
          /*kv_len=*/pos + 1, cfg_.num_heads, cfg_.num_kv_heads);

      gpu::fp8_gemv(stream, attn_1.data(), lw.fp8_o.weight.data(),
                    lw.fp8_o.scale, x_1.data(), x_1.data(), hidden, q_dim);

      gpu::rms_norm(stream, x_1.data(), lw.post_attn_ln.data(), norm_1.data(),
                    1, hidden, cfg_.rms_norm_eps);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_gate.weight.data(),
                    lw.fp8_gate.scale, nullptr, gate_1.data(), inter, hidden);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_up.weight.data(),
                    lw.fp8_up.scale, nullptr, up_1.data(), inter, hidden);
      gpu::swiglu_split(stream, gate_1.data(), up_1.data(), mlp_1.data(), 1,
                        inter);
      gpu::fp8_gemv(stream, mlp_1.data(), lw.fp8_down.weight.data(),
                    lw.fp8_down.scale, x_1.data(), x_1.data(), hidden, inter);
    }

    gpu::rms_norm(stream, x_1.data(), final_norm_ptr, norm_1.data(), 1, hidden,
                  cfg_.rms_norm_eps);
    gpu::bf16_gemv(stream, norm_1.data(), lm_head_ptr, d_logits.data(), vocab,
                   hidden);
    gpu::check_cuda(
        cudaMemcpyAsync(h_logits.data(), d_logits.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "D2H Qwen3-VL decode logits");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL decode step");

    next_tok = sample_next_token(
        std::span<float>(h_logits.data(), static_cast<std::size_t>(vocab)),
        params, res.generated_ids, rng);
  }
  const auto t_dec1 = std::chrono::steady_clock::now();
  res.decode_ms =
      std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
  return res;
}

} // namespace mdit::models
