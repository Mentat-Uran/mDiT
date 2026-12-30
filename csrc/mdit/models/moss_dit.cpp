#include "models/moss_dit.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit/moss.hpp"
#include "cuda/dit/common.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace mdit::models {
namespace {

gpu::DeviceBuffer<std::int8_t> load_i8_buf(DeviceId dev, cudaStream_t stream,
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

gpu::DeviceBuffer<float> load_f32_buf(DeviceId dev, cudaStream_t stream,
                                      const SafeTensorsFile &st,
                                      const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::F32) {
    throw std::runtime_error("Expected F32 tensor for: " + key);
  }
  const auto raw = st.data(key);
  const std::size_t count = raw.size() / sizeof(float);
  gpu::DeviceBuffer<float> dst(dev, count);
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D F32 tensor " + key);
  return dst;
}

bool ends_with(const std::string &s, const char *suffix) {
  const std::size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool starts_with(const std::string &s, const char *prefix) {
  const std::size_t n = std::strlen(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

// Extract per-module `"alpha"` floats from `moss-edit-lora` JSON `adapter_config`.
// Handles `"modules": { "<name>": { ..., "alpha": 64.0, ... }, ... }` without
// pulling in an external JSON library.
std::unordered_map<std::string, float>
parse_moss_adapter_alphas(const std::string &json) {
  std::unordered_map<std::string, float> out;
  const std::size_t mod_pos = json.find("\"modules\"");
  if (mod_pos == std::string::npos) {
    return out;
  }
  std::size_t p = json.find('{', mod_pos + 9);
  if (p == std::string::npos) {
    return out;
  }
  ++p;
  const std::size_t n = json.size();
  auto skip_ws = [&]() {
    while (p < n && std::isspace(static_cast<unsigned char>(json[p]))) {
      ++p;
    }
  };
  auto read_str = [&]() -> std::string {
    skip_ws();
    if (p >= n || json[p] != '"') {
      return {};
    }
    ++p;
    std::string s;
    while (p < n && json[p] != '"') {
      if (json[p] == '\\' && p + 1 < n) {
        ++p;
      }
      s.push_back(json[p++]);
    }
    if (p < n && json[p] == '"') {
      ++p;
    }
    return s;
  };

  while (p < n) {
    skip_ws();
    if (p >= n || json[p] == '}') {
      break;
    }
    if (json[p] == ',') {
      ++p;
      continue;
    }
    const std::string mod_name = read_str();
    if (mod_name.empty()) {
      break;
    }
    skip_ws();
    if (p >= n || json[p] != ':') {
      break;
    }
    ++p;
    skip_ws();
    if (p >= n || json[p] != '{') {
      break;
    }
    // Find matching '}' for this module object (flat key/value map).
    const std::size_t obj_start = p;
    int depth = 0;
    bool in_str = false;
    while (p < n) {
      const char c = json[p++];
      if (in_str) {
        if (c == '\\' && p < n) {
          ++p;
        } else if (c == '"') {
          in_str = false;
        }
      } else {
        if (c == '"') {
          in_str = true;
        } else if (c == '{') {
          ++depth;
        } else if (c == '}') {
          --depth;
          if (depth == 0) {
            break;
          }
        }
      }
    }
    const std::string obj = json.substr(obj_start, p - obj_start);
    const std::size_t ap = obj.find("\"alpha\"");
    if (ap != std::string::npos) {
      const std::size_t colon = obj.find(':', ap + 7);
      if (colon != std::string::npos) {
        const char *num_start = obj.c_str() + colon + 1;
        char *end_ptr = nullptr;
        const float val = std::strtof(num_start, &end_ptr);
        if (end_ptr != num_start && std::isfinite(val)) {
          out.emplace(mod_name, val);
        }
      }
    }
  }
  return out;
}

struct MossLoraPatch {
  const SafeTensorsFile *file = nullptr;
  std::string a_key;
  std::string b_key;
  int rank = 0;
  int in_features = 0;
  int out_slice = 0;
  int row_offset = 0;
  float scale = 1.0F;
};

struct MossLoraMap {
  std::vector<std::unique_ptr<SafeTensorsFile>> files;
  std::unordered_map<std::string, std::vector<MossLoraPatch>> by_target;
};

// Map a MOSS-Image DiT LoRA module key to (canonical_weight_prefix, row_offset).
// Splits `layers.<i>.proj.{q,k,v}` into the fused `layers.<i>.proj.qkv` rows
// [0..dim), [dim..2*dim), [2*dim..3*dim).
bool resolve_moss_lora_target(const std::string &raw_base, int dim,
                              std::string &out_prefix, int &out_row_offset) {
  std::string k = raw_base;
  if (starts_with(k, "diffusion_model.")) {
    k.erase(0, std::strlen("diffusion_model."));
  } else if (starts_with(k, "transformer.")) {
    k.erase(0, std::strlen("transformer."));
  } else if (starts_with(k, "model.")) {
    k.erase(0, std::strlen("model."));
  }
  if (!starts_with(k, "layers.")) {
    return false;
  }
  if (ends_with(k, ".proj.q")) {
    out_prefix = k.substr(0, k.size() - 1) + "qkv";
    out_row_offset = 0;
    return true;
  }
  if (ends_with(k, ".proj.k")) {
    out_prefix = k.substr(0, k.size() - 1) + "qkv";
    out_row_offset = dim;
    return true;
  }
  if (ends_with(k, ".proj.v")) {
    out_prefix = k.substr(0, k.size() - 1) + "qkv";
    out_row_offset = 2 * dim;
    return true;
  }
  if (ends_with(k, ".proj.qkv") || ends_with(k, ".proj.o") ||
      ends_with(k, ".proj.ffn_up_gate") || ends_with(k, ".proj.ffn_down")) {
    out_prefix = k;
    out_row_offset = 0;
    return true;
  }
  return false;
}

MossLoraMap build_moss_lora_map(const std::vector<LoraSpec> &loras, int dim) {
  MossLoraMap map;
  for (const LoraSpec &spec : loras) {
    if (spec.strength == 0.0F || spec.path.empty()) {
      continue;
    }
    auto st = std::make_unique<SafeTensorsFile>(spec.path);
    const SafeTensorsFile *st_ptr = st.get();

    std::unordered_map<std::string, float> cfg_alphas;
    const auto meta_it = st->metadata().find("adapter_config");
    if (meta_it != st->metadata().end()) {
      cfg_alphas = parse_moss_adapter_alphas(meta_it->second);
    }

    std::size_t matched = 0;
    for (const std::string &k : st->keys()) {
      std::string raw_base;
      std::string b_key;
      if (ends_with(k, ".lora_A")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_A"));
        b_key = raw_base + ".lora_B";
      } else if (ends_with(k, ".lora_A.weight")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_A.weight"));
        b_key = raw_base + ".lora_B.weight";
      } else if (ends_with(k, ".lora_down.weight")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_down.weight"));
        b_key = raw_base + ".lora_up.weight";
      } else {
        continue;
      }
      if (!st->has(b_key)) {
        continue;
      }
      std::string target_prefix;
      int row_offset = 0;
      if (!resolve_moss_lora_target(raw_base, dim, target_prefix, row_offset)) {
        continue;
      }
      const TensorMeta &am = st->meta(k);
      const TensorMeta &bm = st->meta(b_key);
      if (am.shape.size() != 2 || bm.shape.size() != 2 ||
          am.shape[0] != bm.shape[1]) {
        throw std::runtime_error("Mismatched MOSS-Image LoRA shapes for " + k +
                                 " in " + spec.path);
      }
      const int rank = static_cast<int>(am.shape[0]);
      const int in_f = static_cast<int>(am.shape[1]);
      const int out_slice = static_cast<int>(bm.shape[0]);
      const float alpha_default = static_cast<float>(rank);
      float alpha = alpha_default;
      const std::string alpha_key = raw_base + ".alpha";
      if (st->has(alpha_key)) {
        alpha = st->read_scalar_f32(alpha_key);
      } else {
        auto ait = cfg_alphas.find(raw_base);
        if (ait == cfg_alphas.end()) {
          std::string stripped = raw_base;
          if (starts_with(stripped, "diffusion_model.")) {
            stripped.erase(0, std::strlen("diffusion_model."));
          } else if (starts_with(stripped, "transformer.")) {
            stripped.erase(0, std::strlen("transformer."));
          } else if (starts_with(stripped, "model.")) {
            stripped.erase(0, std::strlen("model."));
          }
          ait = cfg_alphas.find(stripped);
        }
        if (ait != cfg_alphas.end()) {
          alpha = ait->second;
        }
      }
      const float scale = spec.strength * (alpha / static_cast<float>(rank));
      map.by_target[target_prefix].push_back(MossLoraPatch{
          st_ptr, k, b_key, rank, in_f, out_slice, row_offset, scale});
      ++matched;
    }
    if (matched == 0) {
      throw std::runtime_error(
          "LoRA file contains no recognized MOSS-Image DiT weights: " +
          spec.path);
    }
    map.files.push_back(std::move(st));
  }
  return map;
}

} // namespace

MossImageDiT::MossImageDiT(DeviceId dev, cudaStream_t stream,
                           const std::string &safetensors_path,
                           MossDiTConfig cfg, cublasHandle_t blas,
                           const std::vector<LoraSpec> &loras)
    : dev_(dev), cfg_(cfg), arch_(gpu::query_device_arch(dev)) {
  (void)blas;
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  const MossLoraMap lora_map = build_moss_lora_map(loras, cfg_.dim);

  auto load_b = [&](const std::string &key) {
    auto buf = load_bf16_tensor(dev_, stream, st, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };

  auto load_i8 = [&](const std::string &prefix) -> Int8ConvRotLinear {
    Int8ConvRotLinear w;
    const std::string wk = prefix + ".weight";
    const auto &wm = st.meta(wk);
    if (wm.shape.size() != 2 || wm.dtype != TensorDType::I8) {
      throw std::runtime_error(
          "MossImageDiT requires INT8 ConvRot checkpoint (expected 2D I8 for " +
          wk + ")");
    }
    w.n = static_cast<int>(wm.shape[0]);
    w.k = static_cast<int>(wm.shape[1]);
    w.weight = load_i8_buf(dev_, stream, st, wk);
    w.scale = load_f32_buf(dev_, stream, st, prefix + ".weight_scale");
    total_weight_bytes_ += w.allocated_bytes();
    return w;
  };

  auto load_loras = [&](const std::string &prefix, int in_f, int out_f,
                        bool is_residual_proj,
                        bool is_ffn_down) -> std::vector<Bf16LoraPatch> {
    std::vector<Bf16LoraPatch> out;
    const auto it = lora_map.by_target.find(prefix);
    if (it == lora_map.by_target.end() || it->second.empty()) {
      return out;
    }
    out.reserve(it->second.size());
    for (const MossLoraPatch &patch : it->second) {
      if (patch.in_features != in_f || patch.row_offset < 0 ||
          patch.row_offset + patch.out_slice > out_f) {
        throw std::runtime_error(
            "MOSS-Image LoRA dimensions incompatible with " + prefix);
      }
      Bf16LoraPatch lp;
      lp.rank = patch.rank;
      lp.cap_rank = patch.rank;
      lp.row_offset = patch.row_offset;
      lp.out_slice = patch.out_slice;
      lp.scale = patch.scale;
      lp.a = load_bf16_tensor(dev_, stream, *patch.file, patch.a_key);
      lp.b = load_bf16_tensor(dev_, stream, *patch.file, patch.b_key);
      total_weight_bytes_ += lp.allocated_bytes();
      max_lora_rank_ = std::max(max_lora_rank_, lp.rank);
      if (is_residual_proj) {
        has_residual_lora_ = true;
      }
      if (is_ffn_down) {
        has_ffn_down_lora_ = true;
      }
      ++lora_patch_count_;
      out.push_back(std::move(lp));
    }
    return out;
  };

  video_embedder_w_ = load_b("video_embedder.weight");
  video_embedder_b_ = load_b("video_embedder.bias");
  text_proj_w_ = load_b("text_embedder.proj.weight");
  text_proj_b_ = load_b("text_embedder.proj.bias");

  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b);
    auto &tb = text_blocks_[b];
    tb.norm1 = load_b(p + ".norm1.weight");
    tb.norm2 = load_b(p + ".norm2.weight");
    tb.q_norm = load_b(p + ".q_norm.weight");
    tb.k_norm = load_b(p + ".k_norm.weight");
    tb.qkv_w = load_b(p + ".qkv.weight");
    tb.qkv_b = load_b(p + ".qkv.bias");
    tb.proj_w = load_b(p + ".proj.weight");
    tb.proj_b = load_b(p + ".proj.bias");
    tb.ffn_up_w = load_b(p + ".ffn_up.weight");
    tb.ffn_up_b = load_b(p + ".ffn_up.bias");
    tb.ffn_gate_w = load_b(p + ".ffn_gate.weight");
    tb.ffn_gate_b = load_b(p + ".ffn_gate.bias");
    tb.ffn_down_w = load_b(p + ".ffn_down.weight");
    tb.ffn_down_b = load_b(p + ".ffn_down.bias");
  }

  time_emb_w0_ = load_b("time_embedding.0.weight");
  time_emb_b0_ = load_b("time_embedding.0.bias");
  time_emb_w2_ = load_b("time_embedding.2.weight");
  time_emb_b2_ = load_b("time_embedding.2.bias");
  shared_mod_w_ = load_b("shared_block_modulation.weight");
  shared_mod_b_ = load_b("shared_block_modulation.bias");
  head_mod_w_ = load_b("video_head_modulation.weight");
  head_mod_b_ = load_b("video_head_modulation.bias");
  final_norm_w_ = load_b("final_norm_video.weight");
  final_linear_w_ = load_b("final_linear_video.weight");

  layers_.reserve(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p = "layers." + std::to_string(i);
    DiTBlockWeights blk;
    blk.norm1 = load_b(p + ".norm1.weight");
    blk.norm2 = load_b(p + ".norm2.weight");
    blk.q_norm = load_b(p + ".q_norm.weight");
    blk.k_norm = load_b(p + ".k_norm.weight");
    blk.qkv = load_i8(p + ".proj.qkv");
    blk.o = load_i8(p + ".proj.o");
    blk.ffn_up_gate = load_i8(p + ".proj.ffn_up_gate");
    blk.ffn_down = load_i8(p + ".proj.ffn_down");
    blk.qkv_loras =
        load_loras(p + ".proj.qkv", cfg_.dim, 3 * cfg_.dim, false, false);
    blk.o_loras = load_loras(p + ".proj.o", cfg_.dim, cfg_.dim, true, false);
    blk.ffn_up_gate_loras = load_loras(p + ".proj.ffn_up_gate", cfg_.dim,
                                       2 * cfg_.ffn_dim, false, false);
    blk.ffn_down_loras =
        load_loras(p + ".proj.ffn_down", cfg_.ffn_dim, cfg_.dim, true, true);
    layers_.push_back(std::move(blk));
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync MossImageDiT load");
}

MossDiTWorkspace MossImageDiT::allocate_workspace_tokens(
    int max_total_tokens, int max_img_tokens, int max_ref_tokens,
    int max_batch_size) const {
  gpu::DeviceGuard guard(dev_);
  if (max_batch_size <= 0) {
    throw std::invalid_argument("MossImageDiT requires max_batch_size >= 1");
  }
  MossDiTWorkspace ws;
  const int total_tokens = max_total_tokens;
  const int total_rows = total_tokens * max_batch_size;
  const int padded_rows = (total_rows + 127) & ~127;
  const int kv_tokens = total_tokens + std::max(0, max_ref_tokens);
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;

  ws.max_img_tokens = max_img_tokens;
  ws.max_total_tokens = total_tokens;
  ws.max_batch_size = max_batch_size;
  ws.padded_total_tokens = padded_rows;
  ws.max_ref_tokens = std::max(0, max_ref_tokens);
  ws.max_kv_tokens = kv_tokens;

  ws.joint = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_rows) * D);
  ws.attn_out = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_rows) * D);
  ws.lat_io = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(max_img_tokens) * cfg_.latent_channels);

  ws.act_i8 = gpu::DeviceBuffer<std::int8_t>(
      dev_, static_cast<std::size_t>(padded_rows) * F);
  ws.act_scales =
      gpu::DeviceBuffer<float>(dev_, static_cast<std::size_t>(padded_rows));

  // Shared phase scratch:
  //   Attention phase: qkv_buf [total_rows, 3*D] + 1x per-item arch attention scratch
  //   MLP phase:       up_gate_buf [total_rows, 2*F] BF16 (aliases attention)
  const std::size_t qkv_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_rows) * (3U * D) *
      sizeof(__nv_bfloat16));
  const std::size_t attn_scratch_bytes = gpu::align_up_256(
      gpu::flash_attention_d128_qkv_scratch_bytes(
          total_tokens, ws.max_ref_tokens, cfg_.num_heads, arch_));
  const std::size_t attn_total_bytes = qkv_bytes + attn_scratch_bytes;
  const std::size_t mlp_total_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_rows) * (2U * F) *
      sizeof(__nv_bfloat16));

  ws.shared_scratch = gpu::DeviceBuffer<std::byte>(
      dev_, std::max(attn_total_bytes, mlp_total_bytes));
  std::byte *base = ws.shared_scratch.data();

  ws.qkv_buf = reinterpret_cast<__nv_bfloat16 *>(base);
  ws.attn_scratch = base + qkv_bytes;
  ws.up_gate_buf = reinterpret_cast<__nv_bfloat16 *>(base);

  ws.t_emb = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 256);
  ws.t_hidden = gpu::DeviceBuffer<__nv_bfloat16>(dev_, D);
  ws.vec = gpu::DeviceBuffer<__nv_bfloat16>(dev_, D);
  ws.mod6 = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6U * D);
  ws.head_mod = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 2U * D);

  if (max_lora_rank_ > 0) {
    const int lora_x_cols = has_ffn_down_lora_ ? F : D;
    ws.lora_x = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(total_rows) * lora_x_cols);
    ws.lora_mid = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(total_rows) * max_lora_rank_);
    if (has_residual_lora_) {
      ws.lora_out = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(total_rows) * D);
    }
  }

  ws.total_bytes = ws.joint.bytes() + ws.attn_out.bytes() + ws.lat_io.bytes() +
                   ws.act_i8.bytes() + ws.act_scales.bytes() +
                   ws.shared_scratch.bytes() + ws.t_emb.bytes() +
                   ws.t_hidden.bytes() + ws.vec.bytes() + ws.mod6.bytes() +
                   ws.head_mod.bytes() + ws.lora_x.bytes() +
                   ws.lora_mid.bytes() + ws.lora_out.bytes();
  return ws;
}

void MossImageDiT::run_dit_block_o_and_ffn(
    cublasHandle_t blas, cudaStream_t stream, const DiTBlockWeights &blk,
    MossDiTWorkspace &ws, const __nv_bfloat16 *gate1,
    const __nv_bfloat16 *shift2, const __nv_bfloat16 *scale2,
    const __nv_bfloat16 *gate2, int rows, int padded_rows) const {
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;

  gpu::convrot256_quant_rows(stream, ws.attn_out.data(), ws.act_i8.data(),
                             ws.act_scales.data(), rows, D, padded_rows);
  gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                 blk.o.weight.data(), blk.o.scale.data(), nullptr,
                 ws.joint.data(), gate1, ws.joint.data(), rows, D, D);
  if (has_active_bf16_loras(blk.o_loras)) {
    gpu::check_cuda(
        cudaMemsetAsync(ws.lora_out.data(), 0,
                        static_cast<std::size_t>(rows) * D *
                            sizeof(__nv_bfloat16),
                        stream),
        "Zero MOSS o_lora scratch");
    apply_bf16_loras(blas, stream, blk.o_loras, ws.attn_out.data(),
                     ws.lora_out.data(), ws.lora_mid.data(), rows, D, D);
    gpu::gated_residual_add(stream, ws.joint.data(), ws.lora_out.data(), gate1,
                            rows, D);
  }

  // SiTU FFN sub-block
  if (has_active_bf16_loras(blk.ffn_up_gate_loras)) {
    gpu::rmsnorm_modulate(stream, ws.joint.data(), blk.norm2.data(), scale2,
                          shift2, ws.lora_x.data(), rows, D, cfg_.norm_eps);
    gpu::convrot256_quant_rows(stream, ws.lora_x.data(), ws.act_i8.data(),
                               ws.act_scales.data(), rows, D, padded_rows);
    gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                   blk.ffn_up_gate.weight.data(), blk.ffn_up_gate.scale.data(),
                   nullptr, nullptr, nullptr, ws.up_gate_buf, rows, 2 * F, D);
    apply_bf16_loras(blas, stream, blk.ffn_up_gate_loras, ws.lora_x.data(),
                     ws.up_gate_buf, ws.lora_mid.data(), rows, D, 2 * F);
  } else {
    gpu::fused_rmsnorm_adaln_convrot256_quant(
        stream, ws.joint.data(), blk.norm2.data(), scale2, shift2,
        ws.act_i8.data(), ws.act_scales.data(), rows, D, cfg_.norm_eps,
        padded_rows);
    gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                   blk.ffn_up_gate.weight.data(), blk.ffn_up_gate.scale.data(),
                   nullptr, nullptr, nullptr, ws.up_gate_buf, rows, 2 * F, D);
  }

  gpu::fused_situ_convrot256_quant(stream, ws.up_gate_buf, ws.act_i8.data(),
                                   ws.act_scales.data(), rows, F, padded_rows);
  gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                 blk.ffn_down.weight.data(), blk.ffn_down.scale.data(), nullptr,
                 ws.joint.data(), gate2, ws.joint.data(), rows, D, F);
  if (has_active_bf16_loras(blk.ffn_down_loras)) {
    gpu::situ_concat(stream, ws.up_gate_buf, ws.lora_x.data(), rows, F);
    gpu::check_cuda(
        cudaMemsetAsync(ws.lora_out.data(), 0,
                        static_cast<std::size_t>(rows) * D *
                            sizeof(__nv_bfloat16),
                        stream),
        "Zero MOSS ffn_down_lora scratch");
    apply_bf16_loras(blas, stream, blk.ffn_down_loras, ws.lora_x.data(),
                     ws.lora_out.data(), ws.lora_mid.data(), rows, F, D);
    gpu::gated_residual_add(stream, ws.joint.data(), ws.lora_out.data(), gate2,
                            rows, D);
  }
}

MossDiTWorkspace MossImageDiT::allocate_workspace(int max_txt_len, int lat_h,
                                                  int lat_w,
                                                  int max_ref_tokens,
                                                  int max_batch_size) const {
  const int img_tokens = lat_h * lat_w;
  return allocate_workspace_tokens(img_tokens + max_txt_len, img_tokens,
                                   max_ref_tokens, max_batch_size);
}

MossConditioning MossImageDiT::prepare_conditioning(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *qwen_hidden,
    int txt_len, int lat_h, int lat_w) const {
  gpu::DeviceGuard guard(dev_);
  if (txt_len <= 0 || lat_h <= 0 || lat_w <= 0) {
    throw std::invalid_argument(
        "MossImageDiT::prepare_conditioning requires positive dimensions");
  }
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + txt_len;
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;

  MossConditioning cond;
  cond.txt_len = txt_len;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;
  cond.txt_emb = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(txt_len) * D);
  cond.rope_cos = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);
  cond.rope_sin = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);

  // 1. Build 4D centered split-half RoPE tables for [image (0..H*W), text (H*W..total)].
  gpu::build_moss_rope_tables(stream, cond.rope_cos.data(),
                              cond.rope_sin.data(), lat_h, lat_w, txt_len,
                              cfg_.rope_theta);

  // 2. text_embedder.proj: [txt_len, 4096] -> [txt_len, 3072]
  gpu::bf16_linear(blas, stream, qwen_hidden, text_proj_w_.data(),
                   text_proj_b_.data(), cond.txt_emb.data(), txt_len,
                   cfg_.text_dim, D);

  // 3. Two BF16 TextBlocks using text slice of RoPE.
  const float *txt_cos =
      cond.rope_cos.data() + static_cast<std::size_t>(img_tokens) * 64U;
  const float *txt_sin =
      cond.rope_sin.data() + static_cast<std::size_t>(img_tokens) * 64U;

  gpu::DeviceBuffer<__nv_bfloat16> h(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> qkv(dev_,
                                       static_cast<std::size_t>(txt_len) * 3U * D);
  gpu::DeviceBuffer<__nv_bfloat16> a_out(dev_,
                                         static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> ffn_up(dev_,
                                          static_cast<std::size_t>(txt_len) * F);
  gpu::DeviceBuffer<__nv_bfloat16> ffn_gate(
      dev_, static_cast<std::size_t>(txt_len) * F);
  gpu::DeviceBuffer<std::byte> attn_scratch(
      dev_, gpu::flash_attention_d128_qkv_scratch_bytes(txt_len, 0,
                                                        cfg_.num_heads, arch_));

  for (int b = 0; b < 2; ++b) {
    const auto &tb = text_blocks_[b];
    gpu::rms_norm(stream, cond.txt_emb.data(), tb.norm1.data(), h.data(),
                       txt_len, D, cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, h.data(), tb.qkv_w.data(), tb.qkv_b.data(),
                     qkv.data(), txt_len, D, 3 * D);
    gpu::flash_attention_d128_qkv(
        qkv.data(), tb.q_norm.data(), tb.k_norm.data(), txt_cos, txt_sin,
        cfg_.norm_eps, gpu::RopeLayout::SPLIT_HALF, a_out.data(),
        attn_scratch.data(), nullptr, 0, txt_len, cfg_.num_heads, stream);
    gpu::bf16_linear(blas, stream, a_out.data(), tb.proj_w.data(),
                     tb.proj_b.data(), h.data(), txt_len, D, D);
    gpu::residual_add(stream, cond.txt_emb.data(), h.data(),
                           static_cast<std::size_t>(txt_len) * D);

    gpu::rms_norm(stream, cond.txt_emb.data(), tb.norm2.data(), h.data(),
                       txt_len, D, cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, h.data(), tb.ffn_up_w.data(),
                     tb.ffn_up_b.data(), ffn_up.data(), txt_len, D, F);
    gpu::bf16_linear(blas, stream, h.data(), tb.ffn_gate_w.data(),
                     tb.ffn_gate_b.data(), ffn_gate.data(), txt_len, D, F);
    gpu::situ_split(stream, ffn_up.data(), ffn_gate.data(), ffn_up.data(),
                         txt_len, F);
    gpu::bf16_linear(blas, stream, ffn_up.data(), tb.ffn_down_w.data(),
                     tb.ffn_down_b.data(), h.data(), txt_len, F, D);
    gpu::residual_add(stream, cond.txt_emb.data(), h.data(),
                           static_cast<std::size_t>(txt_len) * D);
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MossImageDiT prepare_conditioning");
  return cond;
}

MossRefKV MossImageDiT::preprocess_refs(
    cublasHandle_t blas, cudaStream_t stream,
    const std::vector<MossRefLatentView> &refs) const {
  gpu::DeviceGuard guard(dev_);
  if (refs.empty()) {
    return MossRefKV{};
  }
  int ref_tokens = 0;
  int max_single_ref = 0;
  for (const auto &r : refs) {
    if (r.data_nchw_f32 == nullptr || r.lat_h <= 0 || r.lat_w <= 0) {
      throw std::invalid_argument(
          "MossImageDiT::preprocess_refs requires valid non-empty reference latents");
    }
    const int n = r.lat_h * r.lat_w;
    ref_tokens += n;
    max_single_ref = std::max(max_single_ref, n);
  }

  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;
  const int padded_tokens = (ref_tokens + 127) & ~127;

  MossRefKV out;
  out.ref_tokens = ref_tokens;
  out.num_layers = cfg_.num_layers;
  out.dim = D;
  out.cache = gpu::allocate_attention_kv_cache(dev_, cfg_.num_layers,
                                               ref_tokens, cfg_.num_heads);

  // Local self-contained workspace sized strictly to ref_tokens (freed on return).
  auto ws = allocate_workspace_tokens(ref_tokens, max_single_ref, 0);

  gpu::DeviceBuffer<float> rope_cos(dev_,
                                    static_cast<std::size_t>(ref_tokens) * 64U);
  gpu::DeviceBuffer<float> rope_sin(dev_,
                                    static_cast<std::size_t>(ref_tokens) * 64U);

  // 1. Embed each reference latent via video_embedder and build 4D ref RoPE (r = idx + 1, f = 0).
  int tok_offset = 0;
  for (std::size_t r_idx = 0; r_idx < refs.size(); ++r_idx) {
    const auto &r = refs[r_idx];
    const int n = r.lat_h * r.lat_w;
    gpu::nchw_to_nhwc(stream, r.data_nchw_f32, ws.lat_io.data(),
                               cfg_.latent_channels, r.lat_h, r.lat_w);
    gpu::bf16_linear(blas, stream, ws.lat_io.data(), video_embedder_w_.data(),
                     video_embedder_b_.data(),
                     ws.joint.data() + static_cast<std::size_t>(tok_offset) * D,
                     n, cfg_.latent_channels, D);
    gpu::build_moss_rope_ref_segment(
        stream, rope_cos.data() + static_cast<std::size_t>(tok_offset) * 64U,
        rope_sin.data() + static_cast<std::size_t>(tok_offset) * 64U, r.lat_h,
        r.lat_w, static_cast<int>(r_idx) + 1, cfg_.rope_theta);
    tok_offset += n;
  }

  // 2. Evaluate t = 0.0F shared block modulation.
  gpu::DeviceBuffer<float> d_zero(dev_, 1);
  gpu::check_cuda(cudaMemsetAsync(d_zero.data(), 0, sizeof(float), stream),
                  "Zero timestep for MOSS preprocess_refs");
  gpu::sinusoidal_timestep_embed_ptr(stream, d_zero.data(), ws.t_emb.data(),
                                    256);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), time_emb_w0_.data(),
                   time_emb_b0_.data(), ws.t_hidden.data(), 1, 256, D);
  gpu::silu_inplace(stream, ws.t_hidden.data(), D);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), time_emb_w2_.data(),
                   time_emb_b2_.data(), ws.vec.data(), 1, D, D);
  gpu::bf16_linear(blas, stream, ws.vec.data(), shared_mod_w_.data(),
                   shared_mod_b_.data(), ws.mod6.data(), 1, D, 6 * D);

  const __nv_bfloat16 *shift1 = ws.mod6.data() + 0 * D;
  const __nv_bfloat16 *scale1 = ws.mod6.data() + 1 * D;
  const __nv_bfloat16 *gate1 = ws.mod6.data() + 2 * D;
  const __nv_bfloat16 *shift2 = ws.mod6.data() + 3 * D;
  const __nv_bfloat16 *scale2 = ws.mod6.data() + 4 * D;
  const __nv_bfloat16 *gate2 = ws.mod6.data() + 5 * D;

  // 3. Run all 42 layers on reference tokens, caching post-norm+RoPE K and V per layer.
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto &blk = layers_[static_cast<std::size_t>(i)];

    if (has_active_bf16_loras(blk.qkv_loras)) {
      gpu::rmsnorm_modulate(stream, ws.joint.data(), blk.norm1.data(), scale1,
                            shift1, ws.lora_x.data(), ref_tokens, D,
                            cfg_.norm_eps);
      gpu::convrot256_quant_rows(stream, ws.lora_x.data(), ws.act_i8.data(),
                                 ws.act_scales.data(), ref_tokens, D,
                                 padded_tokens);
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     blk.qkv.weight.data(), blk.qkv.scale.data(), nullptr,
                     nullptr, nullptr, ws.qkv_buf, ref_tokens, 3 * D, D);
      apply_bf16_loras(blas, stream, blk.qkv_loras, ws.lora_x.data(),
                       ws.qkv_buf, ws.lora_mid.data(), ref_tokens, D, 3 * D);
    } else {
      gpu::fused_rmsnorm_adaln_convrot256_quant(
          stream, ws.joint.data(), blk.norm1.data(), scale1, shift1,
          ws.act_i8.data(), ws.act_scales.data(), ref_tokens, D, cfg_.norm_eps,
          padded_tokens);
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     blk.qkv.weight.data(), blk.qkv.scale.data(), nullptr,
                     nullptr, nullptr, ws.qkv_buf, ref_tokens, 3 * D, D);
    }
    gpu::cache_qkv_attention_layer_d128(
        ws.qkv_buf, blk.q_norm.data(), blk.k_norm.data(), rope_cos.data(),
        rope_sin.data(), cfg_.norm_eps, gpu::RopeLayout::SPLIT_HALF, out.cache,
        i, (i + 1 < cfg_.num_layers) ? ws.attn_out.data() : nullptr,
        ws.attn_scratch, ref_tokens, cfg_.num_heads, stream);

    if (i + 1 < cfg_.num_layers) {
      run_dit_block_o_and_ffn(blas, stream, blk, ws, gate1, shift2, scale2,
                              gate2, ref_tokens, padded_tokens);
    }
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MossImageDiT preprocess_refs");
  return out;
}

void MossImageDiT::forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                                    const float *latent_in_f32,
                                    const float *d_timestep_x1000,
                                    const MossConditioning &cond,
                                    MossDiTWorkspace &ws,
                                    float *velocity_out_f32, int skip_layer,
                                    const MossRefKV *ref_kv,
                                    int batch_size) const {
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;
  const int img_tokens = cond.lat_h * cond.lat_w;
  const int txt_len = cond.txt_len;
  const int total_tokens = img_tokens + txt_len;
  const int total_rows = total_tokens * batch_size;
  const int padded_rows = (total_rows + 127) & ~127;
  const int ref_tokens = (ref_kv != nullptr) ? ref_kv->ref_tokens : 0;
  const int kv_tokens = total_tokens + ref_tokens;

  if (batch_size <= 0 || batch_size > ws.max_batch_size ||
      total_tokens > ws.max_total_tokens || img_tokens > ws.max_img_tokens ||
      padded_rows > ws.padded_total_tokens || kv_tokens > ws.max_kv_tokens) {
    throw std::invalid_argument("MossDiTWorkspace too small for sequence");
  }
  const std::size_t latent_elems =
      static_cast<std::size_t>(cfg_.latent_channels) * cond.lat_h * cond.lat_w;
  if (ref_tokens > 0 &&
      (ref_kv->num_layers != cfg_.num_layers || ref_kv->dim != D ||
       ref_kv->cache.empty())) {
    throw std::invalid_argument("MossRefKV shape mismatch with MossImageDiT");
  }

  // 1. Timestep embedding & shared block/head modulations (NO SiLU after time_embedding).
  gpu::sinusoidal_timestep_embed_ptr(stream, d_timestep_x1000, ws.t_emb.data(),
                                    256);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), time_emb_w0_.data(),
                   time_emb_b0_.data(), ws.t_hidden.data(), 1, 256, D);
  gpu::silu_inplace(stream, ws.t_hidden.data(), D);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), time_emb_w2_.data(),
                   time_emb_b2_.data(), ws.vec.data(), 1, D, D);

  gpu::bf16_linear(blas, stream, ws.vec.data(), shared_mod_w_.data(),
                   shared_mod_b_.data(), ws.mod6.data(), 1, D, 6 * D);
  gpu::bf16_linear(blas, stream, ws.vec.data(), head_mod_w_.data(),
                   head_mod_b_.data(), ws.head_mod.data(), 1, D, 2 * D);

  const __nv_bfloat16 *shift1 = ws.mod6.data() + 0 * D;
  const __nv_bfloat16 *scale1 = ws.mod6.data() + 1 * D;
  const __nv_bfloat16 *gate1 = ws.mod6.data() + 2 * D;
  const __nv_bfloat16 *shift2 = ws.mod6.data() + 3 * D;
  const __nv_bfloat16 *scale2 = ws.mod6.data() + 4 * D;
  const __nv_bfloat16 *gate2 = ws.mod6.data() + 5 * D;
  const __nv_bfloat16 *head_shift = ws.head_mod.data() + 0 * D;
  const __nv_bfloat16 *head_scale = ws.head_mod.data() + 1 * D;

  // 2. Embed noisy latents [B, 128, H, W] -> [B, H*W, 3072] and concat precomputed text tokens.
  for (int b = 0; b < batch_size; ++b) {
    __nv_bfloat16 *dst_b =
        ws.joint.data() + static_cast<std::size_t>(b) * total_tokens * D;
    gpu::nchw_to_nhwc(
        stream, latent_in_f32 + static_cast<std::size_t>(b) * latent_elems,
        ws.lat_io.data(), cfg_.latent_channels, cond.lat_h, cond.lat_w);
    gpu::bf16_linear(blas, stream, ws.lat_io.data(), video_embedder_w_.data(),
                     video_embedder_b_.data(), dst_b, img_tokens,
                     cfg_.latent_channels, D);
    gpu::check_cuda(
        cudaMemcpyAsync(dst_b + static_cast<std::size_t>(img_tokens) * D,
                        cond.txt_emb.data(),
                        static_cast<std::size_t>(txt_len) * D *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream),
        "Concat text embeddings into MOSS joint sequence");
  }

  // 3. 42 single-stream DiT blocks (INT8 ConvRot256 + FlashAttention/SageAttention D=128).
  const gpu::AttentionKVCache *ref_cache =
      (ref_tokens > 0) ? &ref_kv->cache : nullptr;
  for (int i = 0; i < cfg_.num_layers; ++i) {
    if (i == skip_layer) {
      continue;
    }
    const auto &blk = layers_[static_cast<std::size_t>(i)];

    // Attention sub-block
    if (has_active_bf16_loras(blk.qkv_loras)) {
      gpu::rmsnorm_modulate(stream, ws.joint.data(), blk.norm1.data(), scale1,
                            shift1, ws.lora_x.data(), total_rows, D,
                            cfg_.norm_eps);
      gpu::convrot256_quant_rows(stream, ws.lora_x.data(), ws.act_i8.data(),
                                 ws.act_scales.data(), total_rows, D,
                                 padded_rows);
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     blk.qkv.weight.data(), blk.qkv.scale.data(), nullptr,
                     nullptr, nullptr, ws.qkv_buf, total_rows, 3 * D, D);
      apply_bf16_loras(blas, stream, blk.qkv_loras, ws.lora_x.data(),
                       ws.qkv_buf, ws.lora_mid.data(), total_rows, D, 3 * D);
    } else {
      gpu::fused_rmsnorm_adaln_convrot256_quant(
          stream, ws.joint.data(), blk.norm1.data(), scale1, shift1,
          ws.act_i8.data(), ws.act_scales.data(), total_rows, D, cfg_.norm_eps,
          padded_rows);
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     blk.qkv.weight.data(), blk.qkv.scale.data(), nullptr,
                     nullptr, nullptr, ws.qkv_buf, total_rows, 3 * D, D);
    }
    gpu::flash_attention_d128_qkv(
        ws.qkv_buf, blk.q_norm.data(), blk.k_norm.data(), cond.rope_cos.data(),
        cond.rope_sin.data(), cfg_.norm_eps, gpu::RopeLayout::SPLIT_HALF,
        ws.attn_out.data(), ws.attn_scratch, ref_cache, i, total_tokens,
        cfg_.num_heads, stream, batch_size);
    run_dit_block_o_and_ffn(blas, stream, blk, ws, gate1, shift2, scale2, gate2,
                            total_rows, padded_rows);
  }

  // 4. Final video head (image tokens 0..img_tokens-1 only, per batch item).
  for (int b = 0; b < batch_size; ++b) {
    const __nv_bfloat16 *img_b =
        ws.joint.data() + static_cast<std::size_t>(b) * total_tokens * D;
    gpu::rmsnorm_modulate(stream, img_b, final_norm_w_.data(), head_scale,
                          head_shift, ws.attn_out.data(), img_tokens, D,
                          cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, ws.attn_out.data(), final_linear_w_.data(),
                     nullptr, ws.lat_io.data(), img_tokens, D,
                     cfg_.latent_channels);
    gpu::nhwc_to_nchw(
        stream, ws.lat_io.data(),
        velocity_out_f32 + static_cast<std::size_t>(b) * latent_elems,
        cfg_.latent_channels, cond.lat_h, cond.lat_w);
  }
}

} // namespace mdit::models
