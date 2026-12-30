#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace mdit::gpu {

// ============================================================================
// Qwen3-VL (head_dim=128, GQA 32:8, Split-Half 1D RoPE) KV-cache decode ops
// ============================================================================

// Apply per-head Q/K RMSNorm + Split-Half 1D RoPE at positions
// [pos_offset .. pos_offset + seq_len) in-place on `q` [seq_len, num_heads, 128]
// and `k` [seq_len, num_kv_heads, 128], and copy normed+RoPE `k` and raw `v`
// into `k_cache` / `v_cache` [max_seq, num_kv_heads, 128] at rows [pos_offset..].
void qwen3vl_qk_rope_write_kv(
    cudaStream_t stream, __nv_bfloat16 *q, __nv_bfloat16 *k,
    const __nv_bfloat16 *v, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, __nv_bfloat16 *k_cache, __nv_bfloat16 *v_cache,
    int seq_len, int pos_offset, int num_heads, int num_kv_heads, float eps,
    float rope_theta);

// Prefill Causal GQA Attention (head_dim=128, exact FP32 online softmax):
//   q: [seq_len, num_heads, 128] BF16 (already normed + RoPE'd)
//   k_cache, v_cache: [>= seq_len, num_kv_heads, 128] BF16
//   out: [seq_len, num_heads, 128] BF16
void qwen3vl_prefill_attn_d128(cudaStream_t stream, const __nv_bfloat16 *q,
                               const __nv_bfloat16 *k_cache,
                               const __nv_bfloat16 *v_cache, __nv_bfloat16 *out,
                               int seq_len, int num_heads, int num_kv_heads);

// Single-token GQA Decode Attention (head_dim=128, exact FP32 online softmax):
//   q: [num_heads, 128] BF16 (already normed + RoPE'd at position kv_len - 1)
//   k_cache, v_cache: [>= kv_len, num_kv_heads, 128] BF16
//   out: [num_heads, 128] BF16
void qwen3vl_decode_attn_d128(cudaStream_t stream, const __nv_bfloat16 *q,
                              const __nv_bfloat16 *k_cache,
                              const __nv_bfloat16 *v_cache, __nv_bfloat16 *out,
                              int kv_len, int num_heads, int num_kv_heads);

// ============================================================================
// Qwen3-VL Vision Encoder (Qwen3VLVisionModel: hidden=1152, 16 heads x 72)
// ============================================================================

// LayerNorm (weight + bias, FP32 accumulation) on [rows, cols] BF16.
void qwen3vl_layer_norm(cudaStream_t stream, const __nv_bfloat16 *x,
                        const __nv_bfloat16 *weight, const __nv_bfloat16 *bias,
                        __nv_bfloat16 *out, int rows, int cols, float eps);

// Split [seq_len, 3, num_heads, 72] BF16 into contiguous Q, K, V
// [seq_len, num_heads, 72] BF16, applying split-half 2D RoPE to Q and K
// using cos/sin [seq_len, 36] FP32.
void qwen3vl_vision_qkv_rope(cudaStream_t stream, const __nv_bfloat16 *qkv_bf16,
                             const float *rope_cos, const float *rope_sin,
                             __nv_bfloat16 *q_out, __nv_bfloat16 *k_out,
                             __nv_bfloat16 *v_out, int seq_len, int num_heads);

// Non-causal exact FP32 online-softmax self-attention for head_dim = 72:
//   q, k, v, out: [seq_len, num_heads, 72] BF16.
void qwen3vl_vision_attn_d72(cudaStream_t stream, const __nv_bfloat16 *q,
                             const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                             __nv_bfloat16 *out, int seq_len, int num_heads);

// Exact GELU in-place on BF16: x = 0.5 * x * (1 + erf(x / sqrt(2))).
void qwen3vl_gelu_exact_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                                std::size_t count);

// DeepStack injection: dst[indices[i], c] += src[i, c] for i in [0, num_rows).
void qwen3vl_add_indexed_rows_bf16(cudaStream_t stream, __nv_bfloat16 *dst,
                                   const __nv_bfloat16 *src,
                                   const int *indices, int num_rows,
                                   int hidden);

} // namespace mdit::gpu
