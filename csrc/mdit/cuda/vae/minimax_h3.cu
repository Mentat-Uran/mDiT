#include "cuda/vae/minimax_h3.hpp"
#include "cuda/mma_sm80.cuh"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;

__global__ void vae_denorm_latent_kernel(float *__restrict__ z,
                                         const float *__restrict__ mean_c,
                                         const float *__restrict__ std_c, int c,
                                         std::size_t spatial_t) {
  const std::size_t total = static_cast<std::size_t>(c) * spatial_t;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    const int ci = static_cast<int>(idx / spatial_t);
    z[idx] = z[idx] * std_c[ci] + mean_c[ci];
  }
}

__global__ void vae_cthw_to_tokens_kernel(const float *__restrict__ z_cthw,
                                          __nv_bfloat16 *__restrict__ out,
                                          int c, std::size_t n_tok) {
  const std::size_t total = static_cast<std::size_t>(c) * n_tok;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    const std::size_t tok = idx / static_cast<std::size_t>(c);
    const int ci = static_cast<int>(idx % static_cast<std::size_t>(c));
    out[idx] = __float2bfloat16(z_cthw[static_cast<std::size_t>(ci) * n_tok + tok]);
  }
}

// One warp (32 threads) handles one (batch, token, head) of size head_dim = 64 (2 elems/lane).
// Input qkv is per-head interleaved: [B * S, num_heads, 3, 64] (matches ViT3DDecoder).
__global__ void vit_qkv_rmsnorm_rope_kernel(
    const __nv_bfloat16 *__restrict__ qkv, const float *__restrict__ rope_cos,
    const float *__restrict__ rope_sin, __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ k_out, __nv_bfloat16 *__restrict__ v_out,
    int batch, int seq_len, int num_heads, int rot_dim, float eps) {
  constexpr int HD = 64;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = THREADS >> 5;
  const int bth =
      static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int total = batch * seq_len * num_heads;
  if (bth >= total) {
    return;
  }

  const int bs = bth / num_heads;
  const int head = bth - bs * num_heads;
  const int tok = bs % seq_len;
  const int inner = num_heads * HD;

  // Per-head interleaved QKV: [B*S, num_heads, 3 * HD]
  const std::size_t src_base =
      (static_cast<std::size_t>(bs) * num_heads + head) * (3 * HD);
  const __nv_bfloat16 *q_src = qkv + src_base;
  const __nv_bfloat16 *k_src = qkv + src_base + HD;
  const __nv_bfloat16 *v_src = qkv + src_base + 2 * HD;

  const std::size_t out_base =
      static_cast<std::size_t>(bs) * inner + static_cast<std::size_t>(head) * HD;

  // Copy V directly (2 elements per lane).
  __nv_bfloat16 *v_dst = v_out + out_base;
  v_dst[lane] = v_src[lane];
  v_dst[lane + 32] = v_src[lane + 32];

  // Non-affine RMSNorm on Q and K across HD=64.
  const float q0 = __bfloat162float(q_src[lane]);
  const float q1 = __bfloat162float(q_src[lane + 32]);
  const float k0 = __bfloat162float(k_src[lane]);
  const float k1 = __bfloat162float(k_src[lane + 32]);

  float q_sq = q0 * q0 + q1 * q1;
  float k_sq = k0 * k0 + k1 * k1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, off);
    k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, off);
  }
  const float q_inv = rsqrtf(q_sq * (1.0F / 64.0F) + eps);
  const float k_inv = rsqrtf(k_sq * (1.0F / 64.0F) + eps);

  __shared__ float smem_q[THREADS / 32][HD];
  __shared__ float smem_k[THREADS / 32][HD];
  float *sq = smem_q[warp_in_block];
  float *sk = smem_k[warp_in_block];
  sq[lane] = q0 * q_inv;
  sq[lane + 32] = q1 * q_inv;
  sk[lane] = k0 * k_inv;
  sk[lane + 32] = k1 * k_inv;
  __syncwarp();

  __nv_bfloat16 *q_dst = q_out + out_base;
  __nv_bfloat16 *k_dst = k_out + out_base;
  const int half_rot = rot_dim >> 1; // 24
  const float *c_row = rope_cos + static_cast<std::size_t>(tok) * half_rot;
  const float *s_row = rope_sin + static_cast<std::size_t>(tok) * half_rot;

  if (lane < half_rot) {
    const float c = c_row[lane];
    const float s = s_row[lane];
    const float qa = sq[lane];
    const float qb = sq[lane + half_rot];
    q_dst[lane] = __float2bfloat16(qa * c - qb * s);
    q_dst[lane + half_rot] = __float2bfloat16(qa * s + qb * c);

    const float ka = sk[lane];
    const float kb = sk[lane + half_rot];
    k_dst[lane] = __float2bfloat16(ka * c - kb * s);
    k_dst[lane + half_rot] = __float2bfloat16(ka * s + kb * c);
  }
  const int tail_d = rot_dim + lane;
  if (tail_d < HD) {
    q_dst[tail_d] = __float2bfloat16(sq[tail_d]);
    k_dst[tail_d] = __float2bfloat16(sk[tail_d]);
  }
}

// Spill-free BF16 Tensor Core FlashAttention-2 for head_dim = 64 (SM80+).
// Tile: BM = 64 (4 warps x 16 Q rows), BN = 64 (KV tile), D = 64.
// Double-buffered 128-bit cp.async K/V pipeline in 32 KiB XOR-swizzled SMEM
// (zero bank conflicts, fits 3 CTAs/SM across sm86/sm89/sm120).
// Q stays permanently in registers (16 regs/lane), O accumulates in FP32 (32 regs/lane),
// and P passes from Q@K^T directly to P@V in registers with zero SMEM round-trips.
constexpr int FA64_WARPS = 4;
constexpr int FA64_BM = 64;
constexpr int FA64_BN = 64;

__global__ void __launch_bounds__(FA64_WARPS * 32, 2)
flash_attention_d64_kernel(
    const __nv_bfloat16 *__restrict__ q_all,
    const __nv_bfloat16 *__restrict__ k_all,
    const __nv_bfloat16 *__restrict__ v_all,
    __nv_bfloat16 *__restrict__ o_all, int q_len, int kv_len, int num_heads) {
  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int warp_id = tid >> 5;                  // 0..3
  const int lane = tid & 31;                     // 0..31
  const int q_block = static_cast<int>(blockIdx.x) * FA64_BM;
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / num_heads;
  const int h = bh - b * num_heads;

  const std::size_t stride_s = static_cast<std::size_t>(num_heads) * 64U;
  const std::size_t q_bh_base =
      static_cast<std::size_t>(b) * q_len * stride_s +
      static_cast<std::size_t>(h) * 64U;
  const std::size_t kv_bh_base =
      static_cast<std::size_t>(b) * kv_len * stride_s +
      static_cast<std::size_t>(h) * 64U;

  // Double-buffered K and V in SMEM: [2][64 rows][8 chunks x 16B] = 32 KiB total.
  // s_k[0] is also used during the prologue to stage Q before loading K/V.
  __shared__ uint4 s_k[2][FA64_BN][8];
  __shared__ uint4 s_v[2][FA64_BN][8];

  // 1. Prologue: load Q tile [64, 64] into s_k[0] via 128-bit cp.async (4 chunks/thread).
  {
    const int chunk = tid & 7;
    const int r_base = tid >> 3; // 0..15
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r_base + i * 16;
      const int gq = q_block + r;
      const __nv_bfloat16 *src =
          q_all + q_bh_base + static_cast<std::size_t>(gq) * stride_s +
          (chunk << 3);
      cp_async_ca_16(&s_k[0][r][swizzle_chunk_16b(r, chunk)], src, gq < q_len);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
  }

  // Load warp's 16x64 Q slice permanently into registers (4 K-slices x 4 u32).
  std::uint32_t q_frag[4][4];
  {
    const int r = warp_id * 16 + (lane & 15);
    const int c_sub = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int ch = (ks << 1) + c_sub;
      ldmatrix_x4(q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                  &s_k[0][r][swizzle_chunk_16b(r, ch)]);
    }
  }
  __syncthreads();

  auto issue_kv_tile = [&](int stage, int kv_start) {
    const int chunk = tid & 7;
    const int r_base = tid >> 3; // 0..15
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r_base + i * 16;
      const int gk = kv_start + r;
      const bool ok = (gk < kv_len);
      const std::size_t off =
          kv_bh_base + static_cast<std::size_t>(gk) * stride_s + (chunk << 3);
      const int sw = swizzle_chunk_16b(r, chunk);
      cp_async_ca_16(&s_k[stage][r][sw], k_all + off, ok);
      cp_async_ca_16(&s_v[stage][r][sw], v_all + off, ok);
    }
    cp_async_commit();
  };

  const int num_kv_tiles = (kv_len + FA64_BN - 1) / FA64_BN;
  if (num_kv_tiles <= 0) {
    return;
  }

  // Prefetch KV tile 0 into stage 0.
  issue_kv_tile(0, 0);

  // Per-warp online softmax state & FP32 output accumulators O[8][4] ([16, 64]).
  float m0 = -1.0e30F;
  float m1 = -1.0e30F;
  float l0 = 0.0F;
  float l1 = 0.0F;
  float o_acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o_acc[i][0] = 0.0F;
    o_acc[i][1] = 0.0F;
    o_acc[i][2] = 0.0F;
    o_acc[i][3] = 0.0F;
  }

  constexpr float SCALE_LOG2 = 0.125F * 1.4426950408889634F; // log2(e) / sqrt(64)
  const int grp = lane >> 2;
  const int t = lane & 3;
  const int k_ld_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_ch_off = (lane >> 3) & 1;
  const int v_ld_row_off = lane & 15;
  const int v_ld_ch_off = lane >> 4;
  const bool warp_active = (q_block + warp_id * 16 < q_len);

  for (int tile = 0; tile < num_kv_tiles; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    const int kv_start = tile * FA64_BN;
    const bool has_next = (tile + 1 < num_kv_tiles);

    if (has_next) {
      issue_kv_tile(nxt, kv_start + FA64_BN);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (warp_active) {
      // 2. S[16, 64] = Q[16, 64] @ K[cur][64, 64]^T via BF16 m16n8k16 TC.
      float s_acc[8][4];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        s_acc[ni][0] = 0.0F;
        s_acc[ni][1] = 0.0F;
        s_acc[ni][2] = 0.0F;
        s_acc[ni][3] = 0.0F;
      }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int ch = (ks << 1) + k_ld_ch_off;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int r = (np << 4) + k_ld_row_off;
          std::uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi,
                      &s_k[cur][r][swizzle_chunk_16b(r, ch)]);
          mma_m16n8k16_bf16_f32(s_acc[2 * np + 0][0], s_acc[2 * np + 0][1],
                                s_acc[2 * np + 0][2], s_acc[2 * np + 0][3],
                                q_frag[ks][0], q_frag[ks][1], q_frag[ks][2],
                                q_frag[ks][3], b0_lo, b1_lo);
          mma_m16n8k16_bf16_f32(s_acc[2 * np + 1][0], s_acc[2 * np + 1][1],
                                s_acc[2 * np + 1][2], s_acc[2 * np + 1][3],
                                q_frag[ks][0], q_frag[ks][1], q_frag[ks][2],
                                q_frag[ks][3], b0_hi, b1_hi);
        }
      }

      // Mask out-of-bounds KV columns on the trailing tile.
      if (kv_start + FA64_BN > kv_len) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c0 = kv_start + (ni << 3) + (t << 1);
          const int c1 = c0 + 1;
          if (c0 >= kv_len) {
            s_acc[ni][0] = -1.0e30F;
            s_acc[ni][2] = -1.0e30F;
          }
          if (c1 >= kv_len) {
            s_acc[ni][1] = -1.0e30F;
            s_acc[ni][3] = -1.0e30F;
          }
        }
      }

      // 3. Online softmax (in log2 domain using hardware MUFU.EX2).
      float t_m0 = -1.0e30F;
      float t_m1 = -1.0e30F;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        t_m0 = fmaxf(t_m0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
        t_m1 = fmaxf(t_m1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
      }
      t_m0 = fmaxf(t_m0, __shfl_xor_sync(0xFFFFFFFFU, t_m0, 1));
      t_m0 = fmaxf(t_m0, __shfl_xor_sync(0xFFFFFFFFU, t_m0, 2));
      t_m1 = fmaxf(t_m1, __shfl_xor_sync(0xFFFFFFFFU, t_m1, 1));
      t_m1 = fmaxf(t_m1, __shfl_xor_sync(0xFFFFFFFFU, t_m1, 2));

      const float m0_new = fmaxf(m0, t_m0 * SCALE_LOG2);
      const float m1_new = fmaxf(m1, t_m1 * SCALE_LOG2);
      const float r0 = fast_exp2f(m0 - m0_new);
      const float r1 = fast_exp2f(m1 - m1_new);
      m0 = m0_new;
      m1 = m1_new;

#pragma unroll
      for (int di = 0; di < 8; ++di) {
        o_acc[di][0] *= r0;
        o_acc[di][1] *= r0;
        o_acc[di][2] *= r1;
        o_acc[di][3] *= r1;
      }

      float l_t0 = 0.0F;
      float l_t1 = 0.0F;
      std::uint32_t p_frag[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int n0 = ks << 1;
        const int n1 = n0 + 1;
        const float p00 = fast_exp2f(__fmaf_rn(s_acc[n0][0], SCALE_LOG2, -m0));
        const float p01 = fast_exp2f(__fmaf_rn(s_acc[n0][1], SCALE_LOG2, -m0));
        const float p02 = fast_exp2f(__fmaf_rn(s_acc[n0][2], SCALE_LOG2, -m1));
        const float p03 = fast_exp2f(__fmaf_rn(s_acc[n0][3], SCALE_LOG2, -m1));
        const float p10 = fast_exp2f(__fmaf_rn(s_acc[n1][0], SCALE_LOG2, -m0));
        const float p11 = fast_exp2f(__fmaf_rn(s_acc[n1][1], SCALE_LOG2, -m0));
        const float p12 = fast_exp2f(__fmaf_rn(s_acc[n1][2], SCALE_LOG2, -m1));
        const float p13 = fast_exp2f(__fmaf_rn(s_acc[n1][3], SCALE_LOG2, -m1));

        l_t0 += (p00 + p01) + (p10 + p11);
        l_t1 += (p02 + p03) + (p12 + p13);

        const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
        p_frag[ks][0] = *reinterpret_cast<const std::uint32_t *>(&b0);
        p_frag[ks][1] = *reinterpret_cast<const std::uint32_t *>(&b1);
        p_frag[ks][2] = *reinterpret_cast<const std::uint32_t *>(&b2);
        p_frag[ks][3] = *reinterpret_cast<const std::uint32_t *>(&b3);
      }

      l_t0 += __shfl_xor_sync(0xFFFFFFFFU, l_t0, 1);
      l_t0 += __shfl_xor_sync(0xFFFFFFFFU, l_t0, 2);
      l_t1 += __shfl_xor_sync(0xFFFFFFFFU, l_t1, 1);
      l_t1 += __shfl_xor_sync(0xFFFFFFFFU, l_t1, 2);
      l0 = l0 * r0 + l_t0;
      l1 = l1 * r1 + l_t1;

      // 4. O[16, 64] += P[16, 64] @ V[cur][64, 64] via BF16 m16n8k16 TC.
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int r = (ks << 4) + v_ld_row_off;
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          const int ch = (dp << 1) + v_ld_ch_off;
          std::uint32_t v0_lo, v1_lo, v0_hi, v1_hi;
          ldmatrix_x4_trans(v0_lo, v1_lo, v0_hi, v1_hi,
                            &s_v[cur][r][swizzle_chunk_16b(r, ch)]);
          mma_m16n8k16_bf16_f32(o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1],
                                o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3],
                                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2],
                                p_frag[ks][3], v0_lo, v1_lo);
          mma_m16n8k16_bf16_f32(o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1],
                                o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3],
                                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2],
                                p_frag[ks][3], v0_hi, v1_hi);
        }
      }
    }

    if (has_next) {
      __syncthreads();
    }
  }

  // 5. Epilogue: divide by softmax denominator and write BF16 output.
  if (warp_active) {
    const float inv_l0 = (l0 > 0.0F) ? (1.0F / l0) : 0.0F;
    const float inv_l1 = (l1 > 0.0F) ? (1.0F / l1) : 0.0F;
    const int row0 = q_block + warp_id * 16 + grp;
    const int row1 = row0 + 8;

    if (row0 < q_len) {
      __nv_bfloat16 *dst0 =
          o_all + q_bh_base + static_cast<std::size_t>(row0) * stride_s;
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const int col = (di << 3) + (t << 1);
        *reinterpret_cast<__nv_bfloat162 *>(dst0 + col) =
            __floats2bfloat162_rn(o_acc[di][0] * inv_l0, o_acc[di][1] * inv_l0);
      }
    }
    if (row1 < q_len) {
      __nv_bfloat16 *dst1 =
          o_all + q_bh_base + static_cast<std::size_t>(row1) * stride_s;
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const int col = (di << 3) + (t << 1);
        *reinterpret_cast<__nv_bfloat162 *>(dst1 + col) =
            __floats2bfloat162_rn(o_acc[di][2] * inv_l1, o_acc[di][3] * inv_l1);
      }
    }
  }
}

__global__ void gather_rows_bf16_kernel(const __nv_bfloat16 *__restrict__ src,
                                        const std::int32_t *__restrict__ idx,
                                        __nv_bfloat16 *__restrict__ dst,
                                        int num_indices, int row_dim_v8) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= num_indices) {
    return;
  }
  const std::size_t src_row = static_cast<std::size_t>(idx[r]);
  const auto *s =
      reinterpret_cast<const uint4 *>(src) + src_row * row_dim_v8;
  auto *d =
      reinterpret_cast<uint4 *>(dst) + static_cast<std::size_t>(r) * row_dim_v8;
  for (int i = static_cast<int>(threadIdx.x); i < row_dim_v8; i += THREADS) {
    d[i] = s[i];
  }
}

__global__ void scatter_rows_bf16_kernel(const __nv_bfloat16 *__restrict__ src,
                                         const std::int32_t *__restrict__ idx,
                                         __nv_bfloat16 *__restrict__ dst,
                                         int num_indices, int row_dim_v8) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= num_indices) {
    return;
  }
  const std::size_t dst_row = static_cast<std::size_t>(idx[r]);
  const auto *s =
      reinterpret_cast<const uint4 *>(src) +
      static_cast<std::size_t>(r) * row_dim_v8;
  auto *d = reinterpret_cast<uint4 *>(dst) + dst_row * row_dim_v8;
  for (int i = static_cast<int>(threadIdx.x); i < row_dim_v8; i += THREADS) {
    d[i] = s[i];
  }
}

__global__ void layer_norm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                       const __nv_bfloat16 *__restrict__ w,
                                       const __nv_bfloat16 *__restrict__ b,
                                       __nv_bfloat16 *__restrict__ out,
                                       int rows, int cols, float eps) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) {
    return;
  }
  const __nv_bfloat16 *xr = x + static_cast<std::size_t>(r) * cols;
  __nv_bfloat16 *orow = out + static_cast<std::size_t>(r) * cols;

  float sum = 0.0F;
  float sum_sq = 0.0F;
  for (int c = threadIdx.x; c < cols; c += THREADS) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sum_sq += v * v;
  }
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage temp;
  const float total_sum = BlockReduce(temp).Sum(sum);
  __syncthreads();
  const float total_sq = BlockReduce(temp).Sum(sum_sq);
  __shared__ float mean_s;
  __shared__ float inv_std_s;
  if (threadIdx.x == 0) {
    const float inv_n = 1.0F / static_cast<float>(cols);
    const float m = total_sum * inv_n;
    const float var = fmaxf(0.0F, total_sq * inv_n - m * m);
    mean_s = m;
    inv_std_s = rsqrtf(var + eps);
  }
  __syncthreads();
  const float m = mean_s;
  const float istd = inv_std_s;

  for (int c = threadIdx.x; c < cols; c += THREADS) {
    const float n = (__bfloat162float(xr[c]) - m) * istd;
    const float y = n * __bfloat162float(w[c]) + __bfloat162float(b[c]);
    orow[c] = __float2bfloat16(y);
  }
}

__global__ void vit_unpatchify_kernel(const __nv_bfloat16 *__restrict__ tokens,
                                      float *__restrict__ out_bcthw, int batch,
                                      int lat_t, int lat_h, int lat_w,
                                      int patch_t, int patch_s,
                                      int token_stride) {
  // tokens: [batch, token_stride, 3 * patch_t * patch_s * patch_s]
  //   only first lat_t * lat_h * lat_w tokens per batch are patch tokens.
  // out: [batch, 3, lat_t * patch_t, lat_h * patch_s, lat_w * patch_s]
  const int out_t = lat_t * patch_t;
  const int out_h = lat_h * patch_s;
  const int out_w = lat_w * patch_s;
  const int patch_dim = 3 * patch_t * patch_s * patch_s;
  const std::size_t per_b = static_cast<std::size_t>(3) * out_t * out_h * out_w;
  const std::size_t total = static_cast<std::size_t>(batch) * per_b;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }

  std::size_t rem = idx;
  const int x = static_cast<int>(rem % out_w);
  rem /= out_w;
  const int y = static_cast<int>(rem % out_h);
  rem /= out_h;
  const int t = static_cast<int>(rem % out_t);
  rem /= out_t;
  const int c = static_cast<int>(rem % 3);
  const int b = static_cast<int>(rem / 3);

  const int lt = t / patch_t;
  const int pt = t - lt * patch_t;
  const int lh = y / patch_s;
  const int ph = y - lh * patch_s;
  const int lw = x / patch_s;
  const int pw = x - lw * patch_s;

  const int tok = (lt * lat_h + lh) * lat_w + lw;
  const int col = ((c * patch_t + pt) * patch_s + ph) * patch_s + pw;
  const std::size_t src_idx =
      (static_cast<std::size_t>(b) * token_stride + tok) * patch_dim + col;
  out_bcthw[idx] = __bfloat162float(tokens[src_idx]);
}

// ============================================================================
// Audio VAE (BigVGAN) CUDA Kernels
// ============================================================================

__global__ void audio_denorm_transpose_kernel(const float *__restrict__ z_c2t,
                                              const float *__restrict__ mean_c,
                                              const float *__restrict__ std_c,
                                              float *__restrict__ out_2ct,
                                              int c, int audio_t) {
  const std::size_t total =
      static_cast<std::size_t>(2) * c * static_cast<std::size_t>(audio_t);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int t = static_cast<int>(idx % audio_t);
  const int tmp = static_cast<int>(idx / audio_t);
  const int ci = tmp % c;
  const int ch = tmp / c;
  const std::size_t src_idx =
      (static_cast<std::size_t>(ci) * 2U + ch) * audio_t + t;
  out_2ct[idx] = z_c2t[src_idx] * std_c[ci] + mean_c[ci];
}

__global__ void im2col_1d_kernel(const float *__restrict__ in_cl,
                                 float *__restrict__ col_kl, int c_in,
                                 int len_in, int len_out, int k, int stride,
                                 int pad, int dil) {
  const std::size_t rows = static_cast<std::size_t>(c_in) * k;
  const std::size_t total = rows * static_cast<std::size_t>(len_out);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int o = static_cast<int>(idx % len_out);
  const int row = static_cast<int>(idx / len_out);
  const int ci = row / k;
  const int ki = row - ci * k;
  const int pos = o * stride - pad + ki * dil;
  col_kl[idx] = (pos >= 0 && pos < len_in)
                    ? in_cl[static_cast<std::size_t>(ci) * len_in + pos]
                    : 0.0F;
}

__global__ void add_bias_bcl_kernel(float *__restrict__ out_bcl,
                                    const float *__restrict__ bias_c, int batch,
                                    int c_out, int len_out) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * c_out * static_cast<std::size_t>(len_out);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int ci = static_cast<int>((idx / len_out) % c_out);
  out_bcl[idx] += bias_c[ci];
}

__global__ void col2im_1d_kernel(const float *__restrict__ col_okl,
                                 const float *__restrict__ bias_o,
                                 float *__restrict__ out_ol, int c_out,
                                 int len_in, int len_out, int k, int stride,
                                 int pad) {
  // col_okl: [c_out * k, len_in] -> gather into out_ol: [c_out, len_out]
  // Output position p receives contribution from (i, ki) where i * stride + ki - pad == p.
  const std::size_t total =
      static_cast<std::size_t>(c_out) * static_cast<std::size_t>(len_out);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int p = static_cast<int>(idx % len_out);
  const int co = static_cast<int>(idx / len_out);
  float acc = (bias_o != nullptr) ? bias_o[co] : 0.0F;
  const int p_pad = p + pad;
  for (int ki = 0; ki < k; ++ki) {
    const int num = p_pad - ki;
    if (num >= 0 && (num % stride) == 0) {
      const int i = num / stride;
      if (i < len_in) {
        const std::size_t row = static_cast<std::size_t>(co) * k + ki;
        acc += col_okl[row * len_in + i];
      }
    }
  }
  out_ol[idx] = acc;
}

__global__ void audio_upsample1d_x2_kernel(const float *__restrict__ in_bcl,
                                           const float *__restrict__ filt_12,
                                           float *__restrict__ out_bcl2,
                                           int batch, int channels,
                                           int len_in) {
  // Exact match to UpSample1d(ratio=2, kernel_size=12):
  //   pad = 5 (replicate), conv_transpose1d(stride=2) * 2, slice [15 .. -15].
  // For output index o in [0 .. 2*len_in - 1], raw conv_transpose index is p = o + 15.
  // Sum over ki in 0..11 where (p - ki) % 2 == 0:
  //   padded_idx = (p - ki) / 2, raw_in_idx = clamp(padded_idx - 5, 0, len_in - 1).
  const int len_out = len_in * 2;
  const std::size_t total = static_cast<std::size_t>(batch) * channels * len_out;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int o = static_cast<int>(idx % len_out);
  const int bc = static_cast<int>(idx / len_out);
  const float *src = in_bcl + static_cast<std::size_t>(bc) * len_in;

  const int p = o + 15;
  const int ki_start = p & 1; // ensures (p - ki) is even
  float acc = 0.0F;
#pragma unroll
  for (int ki = ki_start; ki < 12; ki += 2) {
    const int padded_i = (p - ki) >> 1;
    const int in_i = max(0, min(len_in - 1, padded_i - 5));
    acc += src[in_i] * filt_12[ki];
  }
  out_bcl2[idx] = acc * 2.0F;
}

__global__ void audio_downsample1d_x2_kernel(const float *__restrict__ in_bcl2,
                                             const float *__restrict__ filt_12,
                                             float *__restrict__ out_bcl,
                                             int batch, int channels,
                                             int len_out) {
  // Exact match to DownSample1d(ratio=2, kernel_size=12):
  //   replicate-pad (pad_left=5, pad_right=6) on in[2*len_out], conv1d(stride=2).
  // For output index o in [0..len_out-1]:
  //   raw_in_idx = clamp(2*o + ki - 5, 0, 2*len_out - 1).
  const int len_in = len_out * 2;
  const std::size_t total = static_cast<std::size_t>(batch) * channels * len_out;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int o = static_cast<int>(idx % len_out);
  const int bc = static_cast<int>(idx / len_out);
  const float *src = in_bcl2 + static_cast<std::size_t>(bc) * len_in;

  float acc = 0.0F;
#pragma unroll
  for (int ki = 0; ki < 12; ++ki) {
    const int in_i = max(0, min(len_in - 1, 2 * o + ki - 5));
    acc += src[in_i] * filt_12[ki];
  }
  out_bcl[idx] = acc;
}

__global__ void snake_beta_inplace_kernel(float *__restrict__ x_bcl,
                                          const float *__restrict__ log_alpha,
                                          const float *__restrict__ log_beta,
                                          int batch, int channels, int length) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * channels * static_cast<std::size_t>(length);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>((idx / length) % channels);
  const float a = expf(log_alpha[c]);
  const float b = expf(log_beta[c]);
  const float x = x_bcl[idx];
  const float s = sinf(a * x);
  x_bcl[idx] = x + (s * s) / (b + 1.0e-9F);
}

__global__ void f32_add_inplace_kernel(float *__restrict__ dst,
                                       const float *__restrict__ src,
                                       std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    dst[idx] += src[idx];
  }
}

__global__ void f32_scale_inplace_kernel(float *__restrict__ dst, float scale,
                                         std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    dst[idx] *= scale;
  }
}

__global__ void f32_clamp_inplace_kernel(float *__restrict__ dst, float lo,
                                         float hi, std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    dst[idx] = fminf(hi, fmaxf(lo, dst[idx]));
  }
}

} // namespace

void minimax_h3_vae_denorm_latent(cudaStream_t stream, float *z_cthw,
                                  const float *mean_c, const float *std_c,
                                  int c, int t, int h, int w) {
  const std::size_t spatial_t =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(h) *
      static_cast<std::size_t>(w);
  const std::size_t total = static_cast<std::size_t>(c) * spatial_t;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  vae_denorm_latent_kernel<<<grid, THREADS, 0, stream>>>(z_cthw, mean_c, std_c,
                                                         c, spatial_t);
  check_cuda(cudaGetLastError(), "Launch vae_denorm_latent_kernel");
}

void minimax_h3_vae_cthw_to_tokens(cudaStream_t stream, const float *z_cthw,
                                   __nv_bfloat16 *tokens_bf16, int c, int t,
                                   int h, int w) {
  const std::size_t n_tok =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(h) *
      static_cast<std::size_t>(w);
  const std::size_t total = static_cast<std::size_t>(c) * n_tok;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  vae_cthw_to_tokens_kernel<<<grid, THREADS, 0, stream>>>(z_cthw, tokens_bf16,
                                                          c, n_tok);
  check_cuda(cudaGetLastError(), "Launch vae_cthw_to_tokens_kernel");
}

void minimax_h3_vit_qkv_rmsnorm_rope(
    cudaStream_t stream, const __nv_bfloat16 *qkv_bf16, const float *rope_cos,
    const float *rope_sin, __nv_bfloat16 *q_out, __nv_bfloat16 *k_out,
    __nv_bfloat16 *v_out, int batch, int seq_len, int num_heads, int head_dim,
    int rot_dim, float eps) {
  if (head_dim != 64) {
    throw std::invalid_argument(
        "minimax_h3_vit_qkv_rmsnorm_rope requires head_dim == 64");
  }
  const int warps_per_block = THREADS >> 5;
  const int total = batch * seq_len * num_heads;
  const int grid = (total + warps_per_block - 1) / warps_per_block;
  vit_qkv_rmsnorm_rope_kernel<<<grid, THREADS, 0, stream>>>(
      qkv_bf16, rope_cos, rope_sin, q_out, k_out, v_out, batch, seq_len,
      num_heads, rot_dim, eps);
  check_cuda(cudaGetLastError(), "Launch vit_qkv_rmsnorm_rope_kernel");
}

void minimax_h3_flash_attention_d64_qk(cudaStream_t stream,
                                       const __nv_bfloat16 *q_bf16,
                                       const __nv_bfloat16 *k_bf16,
                                       const __nv_bfloat16 *v_bf16,
                                       __nv_bfloat16 *out_bf16, int batch,
                                       int q_len, int kv_len, int num_heads) {
  if (batch <= 0 || q_len <= 0 || kv_len <= 0) {
    return;
  }
  const dim3 grid((q_len + FA64_BM - 1) / FA64_BM, batch * num_heads);
  flash_attention_d64_kernel<<<grid, FA64_WARPS * 32, 0, stream>>>(
      q_bf16, k_bf16, v_bf16, out_bf16, q_len, kv_len, num_heads);
  check_cuda(cudaGetLastError(), "Launch flash_attention_d64_kernel");
}

void minimax_h3_flash_attention_d64(cudaStream_t stream,
                                    const __nv_bfloat16 *q_bf16,
                                    const __nv_bfloat16 *k_bf16,
                                    const __nv_bfloat16 *v_bf16,
                                    __nv_bfloat16 *out_bf16, int batch,
                                    int seq_len, int num_heads) {
  minimax_h3_flash_attention_d64_qk(stream, q_bf16, k_bf16, v_bf16, out_bf16,
                                    batch, seq_len, seq_len, num_heads);
}

void minimax_h3_gather_rows_bf16(cudaStream_t stream,
                                 const __nv_bfloat16 *src,
                                 const std::int32_t *indices,
                                 __nv_bfloat16 *dst, int num_indices,
                                 int row_dim) {
  if (num_indices <= 0) {
    return;
  }
  if ((row_dim & 7) != 0) {
    throw std::invalid_argument(
        "minimax_h3_gather_rows_bf16 requires row_dim % 8 == 0");
  }
  gather_rows_bf16_kernel<<<num_indices, THREADS, 0, stream>>>(
      src, indices, dst, num_indices, row_dim >> 3);
  check_cuda(cudaGetLastError(), "Launch gather_rows_bf16_kernel");
}

void minimax_h3_scatter_rows_bf16(cudaStream_t stream,
                                  const __nv_bfloat16 *src,
                                  const std::int32_t *indices,
                                  __nv_bfloat16 *dst, int num_indices,
                                  int row_dim) {
  if (num_indices <= 0) {
    return;
  }
  if ((row_dim & 7) != 0) {
    throw std::invalid_argument(
        "minimax_h3_scatter_rows_bf16 requires row_dim % 8 == 0");
  }
  scatter_rows_bf16_kernel<<<num_indices, THREADS, 0, stream>>>(
      src, indices, dst, num_indices, row_dim >> 3);
  check_cuda(cudaGetLastError(), "Launch scatter_rows_bf16_kernel");
}

void minimax_h3_layer_norm(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *weight,
                           const __nv_bfloat16 *bias, __nv_bfloat16 *out,
                           int rows, int cols, float eps) {
  if (rows <= 0) {
    return;
  }
  layer_norm_bf16_kernel<<<rows, THREADS, 0, stream>>>(x, weight, bias, out,
                                                       rows, cols, eps);
  check_cuda(cudaGetLastError(), "Launch layer_norm_bf16_kernel");
}

void minimax_h3_vit_unpatchify(cudaStream_t stream,
                               const __nv_bfloat16 *tokens_bf16,
                               float *out_bcthw, int batch, int lat_t,
                               int lat_h, int lat_w, int patch_t, int patch_s,
                               int token_stride) {
  const std::size_t total = static_cast<std::size_t>(batch) * 3U *
                            (lat_t * patch_t) * (lat_h * patch_s) *
                            (lat_w * patch_s);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  vit_unpatchify_kernel<<<grid, THREADS, 0, stream>>>(
      tokens_bf16, out_bcthw, batch, lat_t, lat_h, lat_w, patch_t, patch_s,
      token_stride);
  check_cuda(cudaGetLastError(), "Launch vit_unpatchify_kernel");
}

void minimax_h3_audio_denorm_and_transpose(cudaStream_t stream,
                                           const float *z_c2t,
                                           const float *mean_c,
                                           const float *std_c, float *out_2ct,
                                           int c, int audio_t) {
  const std::size_t total =
      static_cast<std::size_t>(2) * c * static_cast<std::size_t>(audio_t);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  audio_denorm_transpose_kernel<<<grid, THREADS, 0, stream>>>(
      z_c2t, mean_c, std_c, out_2ct, c, audio_t);
  check_cuda(cudaGetLastError(), "Launch audio_denorm_transpose_kernel");
}

void minimax_h3_conv1d_f32(cublasHandle_t blas, cudaStream_t stream,
                           const float *in_bcl, const float *w_oik,
                           const float *bias_o, float *out_bol,
                           float *col_scratch, int batch, int c_in, int c_out,
                           int len_in, int kernel_size, int stride, int padding,
                           int dilation) {
  const int len_out =
      (len_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
  const int k_dim = c_in * kernel_size;
  check_cublas(cublasSetStream(blas, stream),
               "Bind cuBLAS stream for H3 audio conv1d");
  const float alpha = 1.0F;
  const float beta = 0.0F;

  for (int b = 0; b < batch; ++b) {
    const float *in_b = in_bcl + static_cast<std::size_t>(b) * c_in * len_in;
    float *out_b = out_bol + static_cast<std::size_t>(b) * c_out * len_out;
    const float *col_ptr = in_b;
    if (!(kernel_size == 1 && stride == 1 && padding == 0 && dilation == 1)) {
      const std::size_t total =
          static_cast<std::size_t>(k_dim) * static_cast<std::size_t>(len_out);
      const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
      im2col_1d_kernel<<<grid, THREADS, 0, stream>>>(
          in_b, col_scratch, c_in, len_in, len_out, kernel_size, stride,
          padding, dilation);
      check_cuda(cudaGetLastError(), "Launch im2col_1d_kernel");
      col_ptr = col_scratch;
    }
    // Row-major out_b[c_out, len_out] = W[c_out, k_dim] @ col[k_dim, len_out]
    // => col-major out_b^T[len_out, c_out] = col^T[len_out, k_dim] @ W^T[k_dim, c_out]
    check_cublas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, len_out, c_out,
                              k_dim, &alpha, col_ptr, CUDA_R_32F, len_out,
                              w_oik, CUDA_R_32F, k_dim, &beta, out_b,
                              CUDA_R_32F, len_out, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT),
                 "H3 audio conv1d GEMM");
  }
  if (bias_o != nullptr) {
    const std::size_t total = static_cast<std::size_t>(batch) * c_out * len_out;
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    add_bias_bcl_kernel<<<grid, THREADS, 0, stream>>>(out_bol, bias_o, batch,
                                                      c_out, len_out);
    check_cuda(cudaGetLastError(), "Launch add_bias_bcl_kernel");
  }
}

void minimax_h3_conv_transpose1d_f32(cublasHandle_t blas, cudaStream_t stream,
                                     const float *in_bcl, const float *w_iok,
                                     const float *bias_o, float *out_bol,
                                     float *col_scratch, int batch, int c_in,
                                     int c_out, int len_in, int kernel_size,
                                     int stride, int padding) {
  const int len_out = (len_in - 1) * stride - 2 * padding + kernel_size;
  const int ok_dim = c_out * kernel_size;
  check_cublas(cublasSetStream(blas, stream),
               "Bind cuBLAS stream for H3 audio conv_transpose1d");
  const float alpha = 1.0F;
  const float beta = 0.0F;

  for (int b = 0; b < batch; ++b) {
    const float *in_b = in_bcl + static_cast<std::size_t>(b) * c_in * len_in;
    float *out_b = out_bol + static_cast<std::size_t>(b) * c_out * len_out;
    // w_iok: row-major [c_in, c_out * kernel_size]
    // col_scratch: row-major [c_out * kernel_size, len_in] = w_iok^T @ in_b
    // => col-major col^T[len_in, ok_dim] = in_b^T[len_in, c_in] @ w_iok[c_in, ok_dim]
    // Wait: col-major view of row-major w_iok[c_in, ok_dim] is [ok_dim, c_in],
    // so op(B) = CUBLAS_OP_T gives [c_in, ok_dim]!
    check_cublas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_T, len_in, ok_dim,
                              c_in, &alpha, in_b, CUDA_R_32F, len_in, w_iok,
                              CUDA_R_32F, ok_dim, &beta, col_scratch,
                              CUDA_R_32F, len_in, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT),
                 "H3 audio conv_transpose1d GEMM");
    const std::size_t total = static_cast<std::size_t>(c_out) * len_out;
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    col2im_1d_kernel<<<grid, THREADS, 0, stream>>>(
        col_scratch, bias_o, out_b, c_out, len_in, len_out, kernel_size, stride,
        padding);
    check_cuda(cudaGetLastError(), "Launch col2im_1d_kernel");
  }
}

void minimax_h3_audio_upsample1d_x2(cudaStream_t stream, const float *in_bcl,
                                    const float *filter_12, float *out_bcl2,
                                    int batch, int channels, int len_in) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * channels * (len_in * 2);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  audio_upsample1d_x2_kernel<<<grid, THREADS, 0, stream>>>(
      in_bcl, filter_12, out_bcl2, batch, channels, len_in);
  check_cuda(cudaGetLastError(), "Launch audio_upsample1d_x2_kernel");
}

void minimax_h3_audio_downsample1d_x2(cudaStream_t stream, const float *in_bcl2,
                                      const float *filter_12, float *out_bcl,
                                      int batch, int channels, int len_out) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * channels * len_out;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  audio_downsample1d_x2_kernel<<<grid, THREADS, 0, stream>>>(
      in_bcl2, filter_12, out_bcl, batch, channels, len_out);
  check_cuda(cudaGetLastError(), "Launch audio_downsample1d_x2_kernel");
}

void minimax_h3_snake_beta_inplace(cudaStream_t stream, float *x_bcl,
                                   const float *log_alpha_c,
                                   const float *log_beta_c, int batch,
                                   int channels, int length) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * channels * static_cast<std::size_t>(length);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  snake_beta_inplace_kernel<<<grid, THREADS, 0, stream>>>(
      x_bcl, log_alpha_c, log_beta_c, batch, channels, length);
  check_cuda(cudaGetLastError(), "Launch snake_beta_inplace_kernel");
}

void minimax_h3_f32_add_inplace(cudaStream_t stream, float *dst,
                                const float *src, std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  f32_add_inplace_kernel<<<grid, THREADS, 0, stream>>>(dst, src, count);
  check_cuda(cudaGetLastError(), "Launch f32_add_inplace_kernel");
}

void minimax_h3_f32_scale_inplace(cudaStream_t stream, float *dst, float scale,
                                  std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  f32_scale_inplace_kernel<<<grid, THREADS, 0, stream>>>(dst, scale, count);
  check_cuda(cudaGetLastError(), "Launch f32_scale_inplace_kernel");
}

void minimax_h3_f32_clamp_inplace(cudaStream_t stream, float *dst, float lo,
                                  float hi, std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  f32_clamp_inplace_kernel<<<grid, THREADS, 0, stream>>>(dst, lo, hi, count);
  check_cuda(cudaGetLastError(), "Launch f32_clamp_inplace_kernel");
}

// ============================================================================
// MiniMax H3 Video VAE Encoder kernels (TemporalIsolatedGroupNorm + CausalConv3d)
// ============================================================================
namespace {

__global__ void enc_groupnorm_silu_f16_kernel(
    const __half *__restrict__ x, const __half *__restrict__ weight,
    const __half *__restrict__ bias, __half *__restrict__ out, int c, int t,
    int hw, int num_groups, float eps, bool apply_silu) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename BlockReduce::TempStorage red_storage;
  __shared__ float s_mean;
  __shared__ float s_inv;

  const int g = static_cast<int>(blockIdx.x);
  const int ti = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int c_per_g = c / num_groups;
  const int c0 = g * c_per_g;
  const std::size_t thw = static_cast<std::size_t>(t) * hw;
  const int group_elems = c_per_g * hw;

  float sum = 0.0F;
  float sq = 0.0F;
  for (int idx = tid; idx < group_elems; idx += THREADS) {
    const int lc = idx / hw;
    const int p = idx - lc * hw;
    const std::size_t off =
        static_cast<std::size_t>(c0 + lc) * thw +
        static_cast<std::size_t>(ti) * hw + p;
    const float v = __half2float(x[off]);
    sum += v;
    sq += v * v;
  }
  const float total_sum = BlockReduce(red_storage).Sum(sum);
  __syncthreads();
  const float total_sq = BlockReduce(red_storage).Sum(sq);
  if (tid == 0) {
    const float mean = total_sum / static_cast<float>(group_elems);
    const float var =
        fmaxf(total_sq / static_cast<float>(group_elems) - mean * mean, 0.0F);
    s_mean = mean;
    s_inv = rsqrtf(var + eps);
  }
  __syncthreads();

  const float mean = s_mean;
  const float inv = s_inv;
  for (int idx = tid; idx < group_elems; idx += THREADS) {
    const int lc = idx / hw;
    const int p = idx - lc * hw;
    const int ci = c0 + lc;
    const std::size_t off =
        static_cast<std::size_t>(ci) * thw +
        static_cast<std::size_t>(ti) * hw + p;
    float y = (__half2float(x[off]) - mean) * inv * __half2float(weight[ci]) +
              __half2float(bias[ci]);
    if (apply_silu) {
      y = y / (1.0F + expf(-y));
    }
    out[off] = __float2half(y);
  }
}

__device__ __forceinline__ int reflect_coord(int x, int n) {
  if (n <= 1) {
    return 0;
  }
  if (x < 0) {
    x = -x;
  }
  if (x >= n) {
    x = 2 * (n - 1) - x;
  }
  if (x < 0) {
    x = 0;
  } else if (x >= n) {
    x = n - 1;
  }
  return x;
}

__global__ void im2col_causal_3d_f16_kernel(
    const __half *__restrict__ in_cthw, __half *__restrict__ col_kn, int c_in,
    int t_in, int h_in, int w_in, int kt, int kh, int kw, int stride_t,
    int stride_s, int front_pad_t, int pad_top, int pad_left, int h_out,
    int w_out, int n_start, int n_cnt) {
  const int k_dim = c_in * kt * kh * kw;
  const std::size_t total = static_cast<std::size_t>(k_dim) * n_cnt;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int k = static_cast<int>(idx / static_cast<std::size_t>(n_cnt));
  const int r = static_cast<int>(idx - static_cast<std::size_t>(k) * n_cnt);
  const int n_idx = n_start + r;

  const int hw_out = h_out * w_out;
  const int to = n_idx / hw_out;
  const int rem_hw = n_idx - to * hw_out;
  const int ho = rem_hw / w_out;
  const int wo = rem_hw - ho * w_out;

  const int kw_i = k % kw;
  int tmp = k / kw;
  const int kh_i = tmp % kh;
  tmp /= kh;
  const int kt_i = tmp % kt;
  const int ci = tmp / kt;

  const int ti = to * stride_t + kt_i - front_pad_t;
  if (ti < 0 || ti >= t_in) {
    col_kn[idx] = __float2half(0.0F);
    return;
  }
  const int hi = reflect_coord(ho * stride_s + kh_i - pad_top, h_in);
  const int wi = reflect_coord(wo * stride_s + kw_i - pad_left, w_in);
  const std::size_t src_off =
      (((static_cast<std::size_t>(ci) * t_in + ti) * h_in + hi) * w_in) + wi;
  col_kn[idx] = in_cthw[src_off];
}

__global__ void add_bias_residual_f16_kernel(__half *__restrict__ out_cn,
                                             const __half *__restrict__ bias_c,
                                             const __half *__restrict__ res_cn,
                                             int c_out, int n_out) {
  const std::size_t total = static_cast<std::size_t>(c_out) * n_out;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int co = static_cast<int>(idx / static_cast<std::size_t>(n_out));
  float v = __half2float(out_cn[idx]);
  if (bias_c != nullptr) {
    v += __half2float(bias_c[co]);
  }
  if (res_cn != nullptr) {
    v += __half2float(res_cn[idx]);
  }
  out_cn[idx] = __float2half(v);
}

__global__ void enc_norm_mean_f16_to_f32_kernel(
    const __half *__restrict__ moments, const float *__restrict__ mean_c,
    const float *__restrict__ std_c, float *__restrict__ out_z, int z_ch,
    std::size_t thw) {
  const std::size_t total = static_cast<std::size_t>(z_ch) * thw;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx / thw);
  out_z[idx] = (__half2float(moments[idx]) - mean_c[c]) / std_c[c];
}

} // namespace

void minimax_h3_enc_groupnorm_silu_f16(cudaStream_t stream,
                                       const __half *x_cthw,
                                       const __half *weight_c,
                                       const __half *bias_c, __half *out_cthw,
                                       int c, int t, int h, int w,
                                       int num_groups, float eps,
                                       bool apply_silu) {
  const dim3 grid(static_cast<unsigned>(num_groups), static_cast<unsigned>(t));
  enc_groupnorm_silu_f16_kernel<<<grid, THREADS, 0, stream>>>(
      x_cthw, weight_c, bias_c, out_cthw, c, t, h * w, num_groups, eps,
      apply_silu);
  check_cuda(cudaPeekAtLastError(), "Launch enc_groupnorm_silu_f16_kernel");
}

void minimax_h3_enc_causal_conv3d_f16(
    cublasHandle_t blas, cudaStream_t stream, const __half *in_cthw,
    const __half *weight_oik, const __half *bias_o,
    const __half *residual_cthw, __half *out_cthw, __half *col_scratch,
    std::size_t col_scratch_elems, int c_in, int c_out, int t_in, int h_in,
    int w_in, int kt, int kh, int kw, int stride_t, int stride_s, int pad_t,
    int pad_top, int pad_bottom, int pad_left, int pad_right) {
  check_cublas(cublasSetStream(blas, stream),
               "Bind cuBLAS stream for MiniMaxH3 encoder Conv3d");
  const int front_pad_t = (pad_t > 0) ? (pad_t * 2) : 0;
  const int t_out = (t_in + front_pad_t - kt) / stride_t + 1;
  const int h_out = (h_in + pad_top + pad_bottom - kh) / stride_s + 1;
  const int w_out = (w_in + pad_left + pad_right - kw) / stride_s + 1;
  const int n_out = t_out * h_out * w_out;
  const int k_dim = c_in * kt * kh * kw;

  const float alpha = 1.0F;
  const float beta = 0.0F;

  if (kt == 1 && kh == 1 && kw == 1 && stride_t == 1 && stride_s == 1 &&
      pad_t == 0 && pad_top == 0 && pad_bottom == 0 && pad_left == 0 &&
      pad_right == 0) {
    // 1x1x1 pointwise conv: direct GEMM without im2col.
    check_cublas(
        cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n_out, c_out, c_in, &alpha,
                     in_cthw, CUDA_R_16F, n_out, weight_oik, CUDA_R_16F, c_in,
                     &beta, out_cthw, CUDA_R_16F, n_out, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "MiniMaxH3 encoder 1x1x1 conv GEMM");
  } else {
    const int max_chunk = static_cast<int>(
        std::max<std::size_t>(1, col_scratch_elems / static_cast<std::size_t>(k_dim)));
    for (int n0 = 0; n0 < n_out; n0 += max_chunk) {
      const int n_cnt = std::min(max_chunk, n_out - n0);
      const std::size_t col_elems = static_cast<std::size_t>(k_dim) * n_cnt;
      const int grid = static_cast<int>((col_elems + THREADS - 1) / THREADS);
      im2col_causal_3d_f16_kernel<<<grid, THREADS, 0, stream>>>(
          in_cthw, col_scratch, c_in, t_in, h_in, w_in, kt, kh, kw, stride_t,
          stride_s, front_pad_t, pad_top, pad_left, h_out, w_out, n0, n_cnt);
      check_cuda(cudaPeekAtLastError(), "Launch im2col_causal_3d_f16_kernel");

      check_cublas(
          cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n_cnt, c_out, k_dim,
                       &alpha, col_scratch, CUDA_R_16F, n_cnt, weight_oik,
                       CUDA_R_16F, k_dim, &beta, out_cthw + n0, CUDA_R_16F,
                       n_out, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "MiniMaxH3 encoder CausalConv3d GEMM");
    }
  }

  if (bias_o != nullptr || residual_cthw != nullptr) {
    const std::size_t out_elems = static_cast<std::size_t>(c_out) * n_out;
    const int grid = static_cast<int>((out_elems + THREADS - 1) / THREADS);
    add_bias_residual_f16_kernel<<<grid, THREADS, 0, stream>>>(
        out_cthw, bias_o, residual_cthw, c_out, n_out);
    check_cuda(cudaPeekAtLastError(), "Launch add_bias_residual_f16_kernel");
  }
}

void minimax_h3_enc_norm_mean_f16_to_f32(cudaStream_t stream,
                                         const __half *moments_f16,
                                         const float *mean_c,
                                         const float *std_c, float *out_z_f32,
                                         int z_ch, int t, int h, int w) {
  const std::size_t thw =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * w;
  const std::size_t total = static_cast<std::size_t>(z_ch) * thw;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  enc_norm_mean_f16_to_f32_kernel<<<grid, THREADS, 0, stream>>>(
      moments_f16, mean_c, std_c, out_z_f32, z_ch, thw);
  check_cuda(cudaPeekAtLastError(), "Launch enc_norm_mean_f16_to_f32_kernel");
}

// ============================================================================
// MiniMax H3 Audio VAE Encoder kernels (DAC Snake1d + AttnProjection)
// ============================================================================
namespace {

__global__ void snake1d_inplace_f32_kernel(float *__restrict__ x,
                                           const float *__restrict__ alpha_c,
                                           int batch, int channels,
                                           int length) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * channels * static_cast<std::size_t>(length);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>((idx / static_cast<std::size_t>(length)) %
                                 static_cast<std::size_t>(channels));
  const float a = alpha_c[c];
  const float v = x[idx];
  const float s = __sinf(a * v);
  x[idx] = v + (s * s) / (a + 1.0e-9F);
}

__global__ void layernorm_f32_kernel(const float *__restrict__ x,
                                     const float *__restrict__ w,
                                     const float *__restrict__ b,
                                     float *__restrict__ out, int cols,
                                     float eps) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename BlockReduce::TempStorage red_storage;
  __shared__ float s_mean;
  __shared__ float s_inv;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float *xr = x + static_cast<std::size_t>(row) * cols;
  float *orow = out + static_cast<std::size_t>(row) * cols;

  float sum = 0.0F;
  float sq = 0.0F;
  for (int c = tid; c < cols; c += THREADS) {
    const float v = xr[c];
    sum += v;
    sq += v * v;
  }
  const float t_sum = BlockReduce(red_storage).Sum(sum);
  __syncthreads();
  const float t_sq = BlockReduce(red_storage).Sum(sq);
  if (tid == 0) {
    const float mean = t_sum / static_cast<float>(cols);
    const float var = fmaxf(t_sq / static_cast<float>(cols) - mean * mean, 0.0F);
    s_mean = mean;
    s_inv = rsqrtf(var + eps);
  }
  __syncthreads();
  const float mean = s_mean;
  const float inv = s_inv;
  for (int c = tid; c < cols; c += THREADS) {
    orow[c] = (xr[c] - mean) * inv * w[c] + b[c];
  }
}

// Grid: (seq_len, batch), Block: 256 threads (1 thread per head_dim d in 0..255).
// Loops over all 8 heads, computes exact causal online-softmax SDPA for each
// head, averages across the 8 heads, then avg-pools 256 -> 32 (8 dims per bin).
__global__ void audio_causal_attn_pool_f32_kernel(
    const float *__restrict__ qkv, float *__restrict__ out_bt32, int seq_len) {
  constexpr int H = 8;
  constexpr int D = 256;
  constexpr float SCALE = 0.0625F; // 1 / sqrt(256)

  using BlockReduce = cub::BlockReduce<float, D>;
  __shared__ typename BlockReduce::TempStorage red_storage;
  __shared__ float s_score;
  __shared__ float s_head_avg[D];

  const int qi = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x); // 0..255

  const std::size_t bt_stride = static_cast<std::size_t>(seq_len) * (3 * H * D);
  const float *b_base = qkv + static_cast<std::size_t>(b) * bt_stride;

  float avg_acc = 0.0F;
  for (int h = 0; h < H; ++h) {
    const float *q_row =
        b_base + static_cast<std::size_t>(qi) * (3 * H * D) +
        static_cast<std::size_t>(h) * D;
    const float qv = q_row[d] * SCALE;

    float m = -1.0e30F;
    float l = 0.0F;
    float o = 0.0F;
    for (int ki = 0; ki <= qi; ++ki) {
      const float *k_row =
          b_base + static_cast<std::size_t>(ki) * (3 * H * D) + (H * D) +
          static_cast<std::size_t>(h) * D;
      const float *v_row = k_row + (H * D);
      const float dot = BlockReduce(red_storage).Sum(qv * k_row[d]);
      if (d == 0) {
        s_score = dot;
      }
      __syncthreads();
      const float sc = s_score;
      const float new_m = fmaxf(m, sc);
      const float sp = (ki == 0) ? 0.0F : expf(m - new_m);
      const float w = expf(sc - new_m);
      l = l * sp + w;
      o = o * sp + w * v_row[d];
      m = new_m;
      __syncthreads();
    }
    avg_acc += (l > 0.0F) ? (o / l) : 0.0F;
  }

  s_head_avg[d] = avg_acc * (1.0F / static_cast<float>(H));
  __syncthreads();

  if (d < 32) {
    float bin = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bin += s_head_avg[d * 8 + j];
    }
    out_bt32[(static_cast<std::size_t>(b) * seq_len + qi) * 32U + d] =
        bin * 0.125F;
  }
}

__global__ void geglu_tanh_f32_kernel(const float *__restrict__ a,
                                      const float *__restrict__ b,
                                      float *__restrict__ out,
                                      std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float x = a[i];
  const float g =
      0.5F * x * (1.0F + tanhf(0.7978845608028654F * (x + 0.044715F * x * x * x)));
  out[i] = g * b[i];
}

__global__ void transpose_bcl_to_blc_f32_kernel(const float *__restrict__ in,
                                                float *__restrict__ out,
                                                int batch, int c, int l) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * c * static_cast<std::size_t>(l);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int li = static_cast<int>(idx % static_cast<std::size_t>(l));
  const std::size_t bc = idx / static_cast<std::size_t>(l);
  const int ci = static_cast<int>(bc % static_cast<std::size_t>(c));
  const int bi = static_cast<int>(bc / static_cast<std::size_t>(c));
  out[(static_cast<std::size_t>(bi) * l + li) * c + ci] = in[idx];
}

__global__ void transpose_blc_to_bcl_f32_kernel(const float *__restrict__ in,
                                                float *__restrict__ out,
                                                int batch, int l, int c) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * l * static_cast<std::size_t>(c);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int ci = static_cast<int>(idx % static_cast<std::size_t>(c));
  const std::size_t bl = idx / static_cast<std::size_t>(c);
  const int li = static_cast<int>(bl % static_cast<std::size_t>(l));
  const int bi = static_cast<int>(bl / static_cast<std::size_t>(l));
  out[(static_cast<std::size_t>(bi) * c + ci) * l + li] = in[idx];
}

__global__ void audio_norm_and_pack_f32_kernel(const float *__restrict__ z_2ct,
                                               const float *__restrict__ mean_c,
                                               const float *__restrict__ std_c,
                                               float *__restrict__ out_c2t,
                                               int c, int audio_t) {
  const std::size_t total =
      static_cast<std::size_t>(2) * c * static_cast<std::size_t>(audio_t);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int ti = static_cast<int>(idx % static_cast<std::size_t>(audio_t));
  const std::size_t sc = idx / static_cast<std::size_t>(audio_t);
  const int ci = static_cast<int>(sc % static_cast<std::size_t>(c));
  const int s = static_cast<int>(sc / static_cast<std::size_t>(c));
  const float norm = (z_2ct[idx] - mean_c[ci]) / std_c[ci];
  out_c2t[(static_cast<std::size_t>(ci) * 2U + s) * audio_t + ti] = norm;
}

} // namespace

void minimax_h3_snake1d_inplace_f32(cudaStream_t stream, float *x_bcl,
                                    const float *alpha_c, int batch,
                                    int channels, int length) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * channels * static_cast<std::size_t>(length);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  snake1d_inplace_f32_kernel<<<grid, THREADS, 0, stream>>>(x_bcl, alpha_c,
                                                           batch, channels,
                                                           length);
  check_cuda(cudaPeekAtLastError(), "Launch snake1d_inplace_f32_kernel");
}

void minimax_h3_layernorm_f32(cudaStream_t stream, const float *x,
                              const float *weight, const float *bias,
                              float *out, int rows, int cols, float eps) {
  if (rows <= 0) {
    return;
  }
  layernorm_f32_kernel<<<rows, THREADS, 0, stream>>>(x, weight, bias, out, cols,
                                                     eps);
  check_cuda(cudaPeekAtLastError(), "Launch layernorm_f32_kernel");
}

void minimax_h3_audio_causal_attn_pool_f32(cudaStream_t stream,
                                           const float *qkv_bt3hd,
                                           float *out_bt32, int batch,
                                           int seq_len) {
  if (batch <= 0 || seq_len <= 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>(seq_len),
                  static_cast<unsigned>(batch));
  audio_causal_attn_pool_f32_kernel<<<grid, 256, 0, stream>>>(qkv_bt3hd,
                                                              out_bt32, seq_len);
  check_cuda(cudaPeekAtLastError(), "Launch audio_causal_attn_pool_f32_kernel");
}

void minimax_h3_geglu_tanh_f32(cudaStream_t stream, const float *a,
                               const float *b, float *out, std::size_t count) {
  if (count == 0) {
    return;
  }
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  geglu_tanh_f32_kernel<<<grid, THREADS, 0, stream>>>(a, b, out, count);
  check_cuda(cudaPeekAtLastError(), "Launch geglu_tanh_f32_kernel");
}

void minimax_h3_transpose_bcl_to_blc_f32(cudaStream_t stream, const float *in,
                                         float *out, int batch, int c, int l) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * c * static_cast<std::size_t>(l);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  transpose_bcl_to_blc_f32_kernel<<<grid, THREADS, 0, stream>>>(in, out, batch,
                                                                c, l);
  check_cuda(cudaPeekAtLastError(), "Launch transpose_bcl_to_blc_f32_kernel");
}

void minimax_h3_transpose_blc_to_bcl_f32(cudaStream_t stream, const float *in,
                                         float *out, int batch, int l, int c) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * l * static_cast<std::size_t>(c);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  transpose_blc_to_bcl_f32_kernel<<<grid, THREADS, 0, stream>>>(in, out, batch,
                                                                l, c);
  check_cuda(cudaPeekAtLastError(), "Launch transpose_blc_to_bcl_f32_kernel");
}

void minimax_h3_audio_norm_and_pack_f32(cudaStream_t stream, const float *z_2ct,
                                        const float *mean_c, const float *std_c,
                                        float *out_c2t, int c, int audio_t) {
  const std::size_t total =
      static_cast<std::size_t>(2) * c * static_cast<std::size_t>(audio_t);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  audio_norm_and_pack_f32_kernel<<<grid, THREADS, 0, stream>>>(
      z_2ct, mean_c, std_c, out_c2t, c, audio_t);
  check_cuda(cudaPeekAtLastError(), "Launch audio_norm_and_pack_f32_kernel");
}

} // namespace mdit::gpu
