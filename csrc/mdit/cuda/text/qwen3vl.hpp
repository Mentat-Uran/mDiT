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

} // namespace mdit::gpu
