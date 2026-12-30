#ifdef DUPLEXRT_WITH_CUDA

#include "cuda/cuda_ops.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

namespace duplexrt::cuda {

namespace {

__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f32(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
  }
  return val;
}

__device__ __forceinline__ int32_t rope_pair_axis(
    int32_t pair,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    int32_t rope_interleaved) {
  const int32_t sp_pairs = h_pairs + w_pairs;
  const int32_t sp_end = t_pairs + sp_pairs;
  if (rope_interleaved == 2) {
    if (pair < sp_pairs) return (pair % 2 == 0) ? 1 : 2;
    if (pair < sp_end) return 0;
    return -1;
  }
  if (rope_interleaved != 0) {
    if ((pair % 3 == 1) && (pair < h_pairs * 3)) return 1;
    if ((pair % 3 == 2) && (pair < w_pairs * 3)) return 2;
    if (pair < sp_end) return 0;
    return -1;
  }
  if (pair < t_pairs) return 0;
  if (pair < t_pairs + h_pairs) return 1;
  if (pair < sp_end) return 2;
  return -1;
}

template <typename scalar_t>
__global__ void write_paged_kv_kernel(
    const scalar_t* __restrict__ k_in,
    const scalar_t* __restrict__ v_in,
    const int32_t* __restrict__ write_slots,
    const int64_t* __restrict__ token_t_obs_ns,
    const int32_t* __restrict__ spatial_coords,
    bool has_spatial,
    const int32_t* __restrict__ causal_ranks,
    bool has_ranks,
    scalar_t* __restrict__ k_pool,
    scalar_t* __restrict__ v_pool,
    int64_t* __restrict__ pool_t_obs_ns,
    int32_t* __restrict__ pool_causal_rank,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    bool rope_half_split,
    int32_t rope_interleaved) {
  const int32_t tok_idx = blockIdx.x;
  if (tok_idx >= num_tokens) return;

  const int32_t phys_slot = write_slots[tok_idx];
  if (phys_slot < 0) return;

  if (threadIdx.x == 0 && threadIdx.y == 0) {
    pool_t_obs_ns[phys_slot] = token_t_obs_ns[tok_idx];
    if (pool_causal_rank != nullptr) {
      pool_causal_rank[phys_slot] = has_ranks ? causal_ranks[tok_idx] : 0;
    }
  }

  const int32_t h_coord = has_spatial ? spatial_coords[tok_idx * 2 + 0] : 0;
  const int32_t w_coord = has_spatial ? spatial_coords[tok_idx * 2 + 1] : 0;
  const int32_t num_pairs = head_dim / 2;

  for (int32_t h = threadIdx.y; h < num_kv_heads; h += blockDim.y) {
    const int64_t src_base = (static_cast<int64_t>(tok_idx) * num_kv_heads + h) * head_dim;
    const int64_t dst_base = (static_cast<int64_t>(phys_slot) * num_kv_heads + h) * head_dim;

    for (int32_t pair = threadIdx.x; pair < num_pairs; pair += blockDim.x) {
      const int32_t d0 = rope_half_split ? pair : (pair * 2);
      const int32_t d1 = rope_half_split ? (pair + num_pairs) : (pair * 2 + 1);

      float k0 = to_f32(k_in[src_base + d0]);
      float k1 = to_f32(k_in[src_base + d1]);
      const float v0 = to_f32(v_in[src_base + d0]);
      const float v1 = to_f32(v_in[src_base + d1]);

      const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
      if (has_spatial && (axis == 1 || axis == 2)) {
        const float coord = static_cast<float>((axis == 1) ? h_coord : w_coord);
        const float inv_freq =
            powf(rope_base, -static_cast<float>(pair) / static_cast<float>(num_pairs));
        const float angle = coord * inv_freq;
        float s, c;
        __sincosf(angle, &s, &c);
        const float rk0 = k0 * c - k1 * s;
        const float rk1 = k0 * s + k1 * c;
        k0 = rk0;
        k1 = rk1;
      }

      k_pool[dst_base + d0] = from_f32<scalar_t>(k0);
      k_pool[dst_base + d1] = from_f32<scalar_t>(k1);
      v_pool[dst_base + d0] = from_f32<scalar_t>(v0);
      v_pool[dst_base + d1] = from_f32<scalar_t>(v1);
    }
  }
}

template <typename scalar_t>
__global__ void paged_temporal_attention_kernel(
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k_pool,
    const scalar_t* __restrict__ v_pool,
    const int64_t* __restrict__ pool_t_obs_ns,
    const int32_t* __restrict__ pool_causal_rank,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ q_valid_lens,
    const int64_t* __restrict__ t_now_ns,
    const int32_t* __restrict__ q_spatial,
    bool has_q_spatial,
    const int32_t* __restrict__ q_causal_ranks,
    bool has_q_rank,
    int32_t t_per_b,
    scalar_t* __restrict__ out,
    int32_t batch_size,
    int32_t q_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages_per_session,
    int32_t page_size,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    float time_scale_hz,
    bool rope_half_split,
    bool causal_tail,
    int32_t rope_interleaved,
    bool rope_temporal_all_axes,
    int32_t warps_per_tg,
    int32_t g_tiles) {
  // GQA-fused CTA: fuses up to 8 query heads sharing one KV head (1 warp for MHA G=1).
  const int32_t b = blockIdx.z;
  const int32_t q_pos = blockIdx.y;
  const int32_t tg_x = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t tg_threads = warps_per_tg * 32;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_size = num_q_heads / num_kv_heads;
  const int32_t kvh = tg_x / g_tiles;
  const int32_t g_local = (tg_x % g_tiles) * warps_per_tg + warp_id;
  const int32_t qh = kvh * group_size + g_local;
  const bool qh_active = (kvh < num_kv_heads) && (g_local < group_size) && (qh < num_q_heads);

  if (b >= batch_size || q_pos >= q_len || kvh >= num_kv_heads) return;

  const int32_t total_kv = seq_lens[b];
  const int32_t q_valid = q_valid_lens[b];
  const int64_t out_base =
      ((static_cast<int64_t>(b) * q_len + q_pos) * num_q_heads + qh) * head_dim;
  const int32_t max_k_idx = causal_tail ? (total_kv - q_valid + q_pos) : (total_kv - 1);
  const int32_t limit_kv = min(total_kv, max_k_idx + 1);

  if (total_kv <= 0 || q_pos >= q_valid || limit_kv <= 0) {
    if (qh_active) {
      for (int32_t d = lane; d < head_dim; d += 32) {
        out[out_base + d] = from_f32<scalar_t>(0.0f);
      }
    }
    return;
  }

  constexpr int32_t VEC_N = 16 / static_cast<int32_t>(sizeof(scalar_t));
  struct alignas(16) Vec128 {
    scalar_t elems[VEC_N];
  };

  __shared__ float s_k[256];
  __shared__ float s_v[256];
  __shared__ float s_c[128];
  __shared__ float s_s[128];
  __shared__ float s_inv_freq[128];
  __shared__ uint8_t s_is_t[128];
  __shared__ int16_t s_d0[128];
  __shared__ int16_t s_d1[128];

  const int32_t num_pairs = head_dim / 2;
  const int32_t sp_pairs = h_pairs + w_pairs;
  for (int32_t pair = tid; pair < num_pairs; pair += tg_threads) {
    s_d0[pair] = static_cast<int16_t>(rope_half_split ? pair : (pair * 2));
    s_d1[pair] = static_cast<int16_t>(rope_half_split ? (pair + num_pairs) : (pair * 2 + 1));
    s_inv_freq[pair] = powf(rope_base, -static_cast<float>(pair) / static_cast<float>(num_pairs));
    const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
    s_is_t[pair] = static_cast<uint8_t>((rope_temporal_all_axes ? (axis >= 0) : (axis == 0)) ? 1 : 0);
    s_c[pair] = 1.0f;
    s_s[pair] = 0.0f;
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int64_t query_t_ns = (t_per_b == q_len) ? t_now_ns[b * q_len + q_pos] : t_now_ns[b];
  const int32_t q_h_coord = has_q_spatial ? q_spatial[(b * q_len + q_pos) * 2] : 0;
  const int32_t q_w_coord = has_q_spatial ? q_spatial[(b * q_len + q_pos) * 2 + 1] : 0;
  const int32_t q_rank = has_q_rank ? q_causal_ranks[b * q_len + q_pos] : 0;

  float q_reg0[4] = {0.f, 0.f, 0.f, 0.f};
  float q_reg1[4] = {0.f, 0.f, 0.f, 0.f};
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  int32_t d0_reg[4] = {0, 0, 0, 0};
  int32_t d1_reg[4] = {0, 0, 0, 0};

  if (qh_active) {
    for (int32_t idx = 0; idx < 4; ++idx) {
      const int32_t pair = lane + idx * 32;
      if (pair < num_pairs) {
        const int32_t d0 = static_cast<int32_t>(s_d0[pair]);
        const int32_t d1 = static_cast<int32_t>(s_d1[pair]);
        d0_reg[idx] = d0;
        d1_reg[idx] = d1;
        const float q0 = to_f32(q[out_base + d0]) * scale;
        const float q1 = to_f32(q[out_base + d1]) * scale;
        const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
        if (has_q_spatial && (axis == 1 || axis == 2)) {
          const float qc = static_cast<float>((axis == 1) ? q_h_coord : q_w_coord);
          float sq, cq;
          __sincosf(qc * s_inv_freq[pair], &sq, &cq);
          q_reg0[idx] = q0 * cq - q1 * sq;
          q_reg1[idx] = q0 * sq + q1 * cq;
        } else {
          q_reg0[idx] = q0;
          q_reg1[idx] = q1;
        }
      }
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;
  const int32_t* sess_pt = page_table + static_cast<int64_t>(b) * max_pages_per_session;
  bool has_cached_trig = false;
  int64_t cached_tok_t_ns = 0;
  const bool has_any_t_rot = rope_temporal_all_axes ? ((t_pairs + sp_pairs) > 0) : (t_pairs > 0);
  const bool dim_vec_ok = (head_dim % VEC_N) == 0;

  for (int32_t tok = 0; tok < limit_kv; ++tok) {
    const int32_t logical_page = tok / page_size;
    const int32_t page_off = tok - logical_page * page_size;
    const int32_t phys_page = sess_pt[logical_page];
    if (phys_page < 0) continue;

    const int32_t phys_slot = phys_page * page_size + page_off;
    const int64_t tok_t_ns = pool_t_obs_ns[phys_slot];
    if (tok_t_ns == std::numeric_limits<int64_t>::min()) continue;
    if (has_q_rank && pool_causal_rank != nullptr &&
        (tok_t_ns > query_t_ns ||
         (tok_t_ns == query_t_ns && pool_causal_rank[phys_slot] > q_rank))) {
      continue;
    }

    const int64_t kv_base = (static_cast<int64_t>(phys_slot) * num_kv_heads + kvh) * head_dim;
    const scalar_t* kp_ptr = k_pool + kv_base;
    const scalar_t* vp_ptr = v_pool + kv_base;
    if (dim_vec_ok && ((reinterpret_cast<uintptr_t>(kp_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(vp_ptr) & 15u) == 0u)) {
      const Vec128* kp_v = reinterpret_cast<const Vec128*>(kp_ptr);
      const Vec128* vp_v = reinterpret_cast<const Vec128*>(vp_ptr);
      const int32_t num_vec = head_dim / VEC_N;
      for (int32_t vi = tid; vi < num_vec; vi += tg_threads) {
        const Vec128 kv_vec = kp_v[vi];
        const Vec128 vv_vec = vp_v[vi];
        const int32_t base_d = vi * VEC_N;
        #pragma unroll
        for (int32_t j = 0; j < VEC_N; ++j) {
          s_k[base_d + j] = to_f32(kv_vec.elems[j]);
          s_v[base_d + j] = to_f32(vv_vec.elems[j]);
        }
      }
    } else {
      for (int32_t d = tid; d < head_dim; d += tg_threads) {
        s_k[d] = to_f32(kp_ptr[d]);
        s_v[d] = to_f32(vp_ptr[d]);
      }
    }

    if (has_any_t_rot && (!has_cached_trig || tok_t_ns != cached_tok_t_ns)) {
      cached_tok_t_ns = tok_t_ns;
      has_cached_trig = true;
      const float dt_units =
          static_cast<float>(query_t_ns - tok_t_ns) * 1e-9f * time_scale_hz;
      for (int32_t pair = tid; pair < num_pairs; pair += tg_threads) {
        if (s_is_t[pair] != 0) {
          __sincosf(-dt_units * s_inv_freq[pair], &s_s[pair], &s_c[pair]);
        }
      }
    }
    __syncthreads();

    if (has_any_t_rot) {
      for (int32_t pair = tid; pair < num_pairs; pair += tg_threads) {
        if (s_is_t[pair] != 0) {
          const int32_t d0 = static_cast<int32_t>(s_d0[pair]);
          const int32_t d1 = static_cast<int32_t>(s_d1[pair]);
          const float k0 = s_k[d0];
          const float k1 = s_k[d1];
          const float c = s_c[pair];
          const float s = s_s[pair];
          s_k[d0] = k0 * c - k1 * s;
          s_k[d1] = k0 * s + k1 * c;
        }
      }
      __syncthreads();
    }

    if (qh_active) {
      float partial_dot = 0.0f;
      for (int32_t idx = 0; idx < 4; ++idx) {
        const int32_t pair = lane + idx * 32;
        if (pair < num_pairs) {
          partial_dot += q_reg0[idx] * s_k[d0_reg[idx]] + q_reg1[idx] * s_k[d1_reg[idx]];
        }
      }
      const float score = warp_reduce_sum(partial_dot);
      const float m_new = fmaxf(m_prev, score);
      const float exp_prev = __expf(m_prev - m_new);
      const float exp_cur = __expf(score - m_new);
      l_prev = l_prev * exp_prev + exp_cur;

      for (int32_t idx = 0; idx < 4; ++idx) {
        const int32_t pair = lane + idx * 32;
        if (pair < num_pairs) {
          acc0[idx] = acc0[idx] * exp_prev + exp_cur * s_v[d0_reg[idx]];
          acc1[idx] = acc1[idx] * exp_prev + exp_cur * s_v[d1_reg[idx]];
        }
      }
      m_prev = m_new;
    }
    __syncthreads();
  }

  if (qh_active) {
    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int32_t idx = 0; idx < 4; ++idx) {
      const int32_t pair = lane + idx * 32;
      if (pair < num_pairs) {
        out[out_base + d0_reg[idx]] = from_f32<scalar_t>(acc0[idx] * inv_l);
        out[out_base + d1_reg[idx]] = from_f32<scalar_t>(acc1[idx] * inv_l);
      }
    }
  }
}

// FlashDecoding Split-KV Stage 1 (GQA-fused): parallelizes across KV page chunks & shares KV loads across G heads.
template <typename scalar_t>
__global__ void paged_temporal_attention_splitk_part_kernel(
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k_pool,
    const scalar_t* __restrict__ v_pool,
    const int64_t* __restrict__ pool_t_obs_ns,
    const int32_t* __restrict__ pool_causal_rank,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ q_valid_lens,
    const int64_t* __restrict__ t_now_ns,
    const int32_t* __restrict__ q_spatial,
    bool has_q_spatial,
    const int32_t* __restrict__ q_causal_ranks,
    bool has_q_rank,
    int32_t t_per_b,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_acc,
    int32_t batch_size,
    int32_t q_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages_per_session,
    int32_t page_size,
    int32_t num_splits,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    float time_scale_hz,
    bool rope_half_split,
    bool causal_tail,
    int32_t rope_interleaved,
    bool rope_temporal_all_axes,
    int32_t warps_per_tg,
    int32_t g_tiles) {
  const int32_t b = blockIdx.z;
  const int32_t q_pos = blockIdx.y / num_splits;
  const int32_t split_id = blockIdx.y % num_splits;
  const int32_t tg_x = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t tg_threads = warps_per_tg * 32;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_size = num_q_heads / num_kv_heads;
  const int32_t kvh = tg_x / g_tiles;
  const int32_t g_local = (tg_x % g_tiles) * warps_per_tg + warp_id;
  const int32_t qh = kvh * group_size + g_local;
  const bool qh_active = (kvh < num_kv_heads) && (g_local < group_size) && (qh < num_q_heads);

  if (b >= batch_size || q_pos >= q_len || kvh >= num_kv_heads) return;

  const int64_t split_idx =
      ((static_cast<int64_t>(b) * q_len + q_pos) * num_q_heads + qh) * num_splits + split_id;
  const int64_t acc_base = split_idx * head_dim;

  const int32_t total_kv = seq_lens[b];
  const int32_t q_valid = q_valid_lens[b];
  const int32_t max_k_idx = causal_tail ? (total_kv - q_valid + q_pos) : (total_kv - 1);
  const int32_t limit_kv = min(total_kv, max_k_idx + 1);
  const int32_t active_pages = max(1, (limit_kv + page_size - 1) / page_size);
  const int32_t pages_per_split = max(1, (active_pages + num_splits - 1) / num_splits);
  const int32_t tok_start = split_id * pages_per_split * page_size;
  const int32_t tok_end = min(limit_kv, (split_id + 1) * pages_per_split * page_size);

  if (total_kv <= 0 || q_pos >= q_valid || limit_kv <= 0 || tok_start >= tok_end) {
    if (qh_active) {
      if (lane == 0) {
        partial_m[split_idx] = -1e30f;
        partial_l[split_idx] = 0.0f;
      }
      for (int32_t d = lane; d < head_dim; d += 32) {
        partial_acc[acc_base + d] = 0.0f;
      }
    }
    return;
  }

  constexpr int32_t VEC_N = 16 / static_cast<int32_t>(sizeof(scalar_t));
  struct alignas(16) Vec128 {
    scalar_t elems[VEC_N];
  };

  __shared__ float s_k[256];
  __shared__ float s_v[256];
  __shared__ float s_c[128];
  __shared__ float s_s[128];
  __shared__ float s_inv_freq[128];
  __shared__ uint8_t s_is_t[128];
  __shared__ int16_t s_d0[128];
  __shared__ int16_t s_d1[128];

  const int32_t num_pairs = head_dim / 2;
  const int32_t sp_pairs = h_pairs + w_pairs;
  for (int32_t pair = tid; pair < num_pairs; pair += tg_threads) {
    s_d0[pair] = static_cast<int16_t>(rope_half_split ? pair : (pair * 2));
    s_d1[pair] = static_cast<int16_t>(rope_half_split ? (pair + num_pairs) : (pair * 2 + 1));
    s_inv_freq[pair] = powf(rope_base, -static_cast<float>(pair) / static_cast<float>(num_pairs));
    const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
    s_is_t[pair] = static_cast<uint8_t>((rope_temporal_all_axes ? (axis >= 0) : (axis == 0)) ? 1 : 0);
    s_c[pair] = 1.0f;
    s_s[pair] = 0.0f;
  }
  __syncthreads();

  const int64_t q_base =
      ((static_cast<int64_t>(b) * q_len + q_pos) * num_q_heads + qh) * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int64_t query_t_ns = (t_per_b == q_len) ? t_now_ns[b * q_len + q_pos] : t_now_ns[b];
  const int32_t q_h_coord = has_q_spatial ? q_spatial[(b * q_len + q_pos) * 2] : 0;
  const int32_t q_w_coord = has_q_spatial ? q_spatial[(b * q_len + q_pos) * 2 + 1] : 0;
  const int32_t q_rank = has_q_rank ? q_causal_ranks[b * q_len + q_pos] : 0;

  float q_reg0[4] = {0.f, 0.f, 0.f, 0.f};
  float q_reg1[4] = {0.f, 0.f, 0.f, 0.f};
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  int32_t d0_reg[4] = {0, 0, 0, 0};
  int32_t d1_reg[4] = {0, 0, 0, 0};

  if (qh_active) {
    for (int32_t idx = 0; idx < 4; ++idx) {
      const int32_t pair = lane + idx * 32;
      if (pair < num_pairs) {
        const int32_t d0 = static_cast<int32_t>(s_d0[pair]);
        const int32_t d1 = static_cast<int32_t>(s_d1[pair]);
        d0_reg[idx] = d0;
        d1_reg[idx] = d1;
        const float q0 = to_f32(q[q_base + d0]) * scale;
        const float q1 = to_f32(q[q_base + d1]) * scale;
        const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
        if (has_q_spatial && (axis == 1 || axis == 2)) {
          const float qc = static_cast<float>((axis == 1) ? q_h_coord : q_w_coord);
          float sq, cq;
          __sincosf(qc * s_inv_freq[pair], &sq, &cq);
          q_reg0[idx] = q0 * cq - q1 * sq;
          q_reg1[idx] = q0 * sq + q1 * cq;
        } else {
          q_reg0[idx] = q0;
          q_reg1[idx] = q1;
        }
      }
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;
  const int32_t* sess_pt = page_table + static_cast<int64_t>(b) * max_pages_per_session;
  bool has_cached_trig = false;
  int64_t cached_tok_t_ns = 0;
  const bool has_any_t_rot = rope_temporal_all_axes ? ((t_pairs + sp_pairs) > 0) : (t_pairs > 0);
  const bool dim_vec_ok = (head_dim % VEC_N) == 0;

  for (int32_t tok = tok_start; tok < tok_end; ++tok) {
    const int32_t logical_page = tok / page_size;
    const int32_t page_off = tok - logical_page * page_size;
    const int32_t phys_page = sess_pt[logical_page];
    if (phys_page < 0) continue;

    const int32_t phys_slot = phys_page * page_size + page_off;
    const int64_t tok_t_ns = pool_t_obs_ns[phys_slot];
    if (tok_t_ns == std::numeric_limits<int64_t>::min()) continue;
    if (has_q_rank && pool_causal_rank != nullptr &&
        (tok_t_ns > query_t_ns ||
         (tok_t_ns == query_t_ns && pool_causal_rank[phys_slot] > q_rank))) {
      continue;
    }

    const int64_t kv_base = (static_cast<int64_t>(phys_slot) * num_kv_heads + kvh) * head_dim;
    const scalar_t* kp_ptr = k_pool + kv_base;
    const scalar_t* vp_ptr = v_pool + kv_base;
    if (dim_vec_ok && ((reinterpret_cast<uintptr_t>(kp_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(vp_ptr) & 15u) == 0u)) {
      const Vec128* kp_v = reinterpret_cast<const Vec128*>(kp_ptr);
      const Vec128* vp_v = reinterpret_cast<const Vec128*>(vp_ptr);
      const int32_t num_vec = head_dim / VEC_N;
      for (int32_t vi = tid; vi < num_vec; vi += tg_threads) {
        const Vec128 kv_vec = kp_v[vi];
        const Vec128 vv_vec = vp_v[vi];
        const int32_t base_d = vi * VEC_N;
        #pragma unroll
        for (int32_t j = 0; j < VEC_N; ++j) {
          s_k[base_d + j] = to_f32(kv_vec.elems[j]);
          s_v[base_d + j] = to_f32(vv_vec.elems[j]);
        }
      }
    } else {
      for (int32_t d = tid; d < head_dim; d += tg_threads) {
        s_k[d] = to_f32(kp_ptr[d]);
        s_v[d] = to_f32(vp_ptr[d]);
      }
    }

    if (has_any_t_rot && (!has_cached_trig || tok_t_ns != cached_tok_t_ns)) {
      cached_tok_t_ns = tok_t_ns;
      has_cached_trig = true;
      const float dt_units =
          static_cast<float>(query_t_ns - tok_t_ns) * 1e-9f * time_scale_hz;
      for (int32_t pair = tid; pair < num_pairs; pair += tg_threads) {
        if (s_is_t[pair] != 0) {
          __sincosf(-dt_units * s_inv_freq[pair], &s_s[pair], &s_c[pair]);
        }
      }
    }
    __syncthreads();

    if (has_any_t_rot) {
      for (int32_t pair = tid; pair < num_pairs; pair += tg_threads) {
        if (s_is_t[pair] != 0) {
          const int32_t d0 = static_cast<int32_t>(s_d0[pair]);
          const int32_t d1 = static_cast<int32_t>(s_d1[pair]);
          const float k0 = s_k[d0];
          const float k1 = s_k[d1];
          const float c = s_c[pair];
          const float s = s_s[pair];
          s_k[d0] = k0 * c - k1 * s;
          s_k[d1] = k0 * s + k1 * c;
        }
      }
      __syncthreads();
    }

    if (qh_active) {
      float partial_dot = 0.0f;
      for (int32_t idx = 0; idx < 4; ++idx) {
        const int32_t pair = lane + idx * 32;
        if (pair < num_pairs) {
          partial_dot += q_reg0[idx] * s_k[d0_reg[idx]] + q_reg1[idx] * s_k[d1_reg[idx]];
        }
      }
      const float score = warp_reduce_sum(partial_dot);
      const float m_new = fmaxf(m_prev, score);
      const float exp_prev = __expf(m_prev - m_new);
      const float exp_cur = __expf(score - m_new);
      l_prev = l_prev * exp_prev + exp_cur;
      for (int32_t idx = 0; idx < 4; ++idx) {
        const int32_t pair = lane + idx * 32;
        if (pair < num_pairs) {
          acc0[idx] = acc0[idx] * exp_prev + exp_cur * s_v[d0_reg[idx]];
          acc1[idx] = acc1[idx] * exp_prev + exp_cur * s_v[d1_reg[idx]];
        }
      }
      m_prev = m_new;
    }
    __syncthreads();
  }

  if (qh_active) {
    if (lane == 0) {
      partial_m[split_idx] = m_prev;
      partial_l[split_idx] = l_prev;
    }
    for (int32_t idx = 0; idx < 4; ++idx) {
      const int32_t pair = lane + idx * 32;
      if (pair < num_pairs) {
        partial_acc[acc_base + d0_reg[idx]] = acc0[idx];
        partial_acc[acc_base + d1_reg[idx]] = acc1[idx];
      }
    }
  }
}

template <typename scalar_t>
__global__ void paged_temporal_attention_splitk_reduce_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_acc,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ q_valid_lens,
    scalar_t* __restrict__ out,
    int32_t batch_size,
    int32_t q_len,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t num_splits,
    bool causal_tail) {
  const int32_t b = blockIdx.z;
  const int32_t q_pos = blockIdx.y;
  const int32_t qh = blockIdx.x;
  const int32_t lane = threadIdx.x;
  if (b >= batch_size || q_pos >= q_len || qh >= num_q_heads) return;

  const int32_t total_kv = seq_lens[b];
  const int32_t q_valid = q_valid_lens[b];
  const int32_t max_k_idx = causal_tail ? (total_kv - q_valid + q_pos) : (total_kv - 1);
  const int32_t limit_kv = min(total_kv, max_k_idx + 1);
  const int64_t out_base =
      ((static_cast<int64_t>(b) * q_len + q_pos) * num_q_heads + qh) * head_dim;

  if (total_kv <= 0 || q_pos >= q_valid || limit_kv <= 0) {
    for (int32_t d = lane; d < head_dim; d += 32) {
      out[out_base + d] = from_f32<scalar_t>(0.0f);
    }
    return;
  }

  const int64_t split_base =
      ((static_cast<int64_t>(b) * q_len + q_pos) * num_q_heads + qh) * num_splits;
  float m_global = -1e30f;
  for (int32_t s = 0; s < num_splits; ++s) {
    if (partial_l[split_base + s] > 0.0f) {
      m_global = fmaxf(m_global, partial_m[split_base + s]);
    }
  }

  float l_global = 0.0f;
  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t s = 0; s < num_splits; ++s) {
    const float ls = partial_l[split_base + s];
    if (ls <= 0.0f) continue;
    const float w = __expf(partial_m[split_base + s] - m_global);
    l_global += ls * w;
    const int64_t acc_off = (split_base + s) * head_dim;
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t d = lane + k * 32;
      if (d < head_dim) {
        acc_g[k] += w * partial_acc[acc_off + d];
      }
    }
  }

  const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t d = lane + k * 32;
    if (d < head_dim) {
      out[out_base + d] = from_f32<scalar_t>(acc_g[k] * inv_l);
    }
  }
}

template <typename scalar_t>
__global__ void recurrent_chunk_scan_kernel(
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const scalar_t* __restrict__ decay,
    const scalar_t* __restrict__ beta,
    float* __restrict__ state_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ valid_lens,
    scalar_t* __restrict__ out,
    int32_t batch_size,
    int32_t seq_len,
    int32_t num_v_heads,
    int32_t num_k_heads,
    int32_t head_dim,
    bool l2norm_q) {
  // 1 block of `head_dim` threads (head_dim <= 128) per (b, h_v).
  // Thread `j` owns column `j` (all `i` in 0..head_dim-1) of recurrent matrix S[i, j].
  const int32_t b = blockIdx.y;
  const int32_t h = blockIdx.x;
  const int32_t j = threadIdx.x;
  if (b >= batch_size || h >= num_v_heads || j >= head_dim) return;

  extern __shared__ float smem[];
  float* s_q = smem;
  float* s_k = smem + head_dim;

  const int32_t hk = h / (num_v_heads / num_k_heads);
  const int32_t slot = slot_ids[b];
  const int32_t valid_L = valid_lens[b];
  float* state_mat =
      state_pool + ((static_cast<int64_t>(slot) * num_v_heads + h) * head_dim) * head_dim;

  float col[128];
  for (int32_t i = 0; i < head_dim; ++i) {
    col[i] = state_mat[i * head_dim + j];
  }

  const float q_scale = rsqrtf(static_cast<float>(head_dim));
  for (int32_t t = 0; t < seq_len; ++t) {
    const int64_t v_base = ((static_cast<int64_t>(b) * seq_len + t) * num_v_heads + h) * head_dim;
    if (t >= valid_L) {
      out[v_base + j] = from_f32<scalar_t>(0.0f);
      continue;
    }
    const int64_t qk_base = ((static_cast<int64_t>(b) * seq_len + t) * num_k_heads + hk) * head_dim;

    s_q[j] = to_f32(q[qk_base + j]);
    s_k[j] = to_f32(k[qk_base + j]);
    const float vj = to_f32(v[v_base + j]);
    const int64_t gate_idx = (static_cast<int64_t>(b) * seq_len + t) * num_v_heads + h;
    const float g = to_f32(decay[gate_idx]);
    const float b_step = to_f32(beta[gate_idx]);
    __syncthreads();

    // L2-normalize key vector k_t (and optionally query vector q_t) in shared memory.
    float k_norm_sq = 0.0f;
    float q_norm_sq = 0.0f;
    for (int32_t i = 0; i < head_dim; ++i) {
      k_norm_sq += s_k[i] * s_k[i];
      if (l2norm_q) q_norm_sq += s_q[i] * s_q[i];
    }
    const float k_inv = rsqrtf(k_norm_sq + 1e-6f);
    const float q_eff_scale = l2norm_q ? (q_scale * rsqrtf(q_norm_sq + 1e-6f)) : q_scale;

    // Gated Delta update: v_hat_j = sum_i S[i, j] * k_hat_i
    float v_hat_j = 0.0f;
    for (int32_t i = 0; i < head_dim; ++i) {
      v_hat_j += col[i] * (s_k[i] * k_inv);
    }
    const float delta_j = b_step * (vj - g * v_hat_j);

    float out_j = 0.0f;
    for (int32_t i = 0; i < head_dim; ++i) {
      col[i] = g * col[i] + (s_k[i] * k_inv) * delta_j;
      out_j += col[i] * (s_q[i] * q_eff_scale);
    }
    out[v_base + j] = from_f32<scalar_t>(out_j);
    __syncthreads();
  }

  for (int32_t i = 0; i < head_dim; ++i) {
    state_mat[i * head_dim + j] = col[i];
  }
}

template <typename scalar_t>
__global__ void streaming_causal_conv1d_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ bias,
    float* __restrict__ conv_state_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ valid_lens,
    scalar_t* __restrict__ out,
    int32_t batch_size,
    int32_t seq_len,
    int32_t channels,
    int32_t kernel_size,
    bool apply_silu) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch_size || c >= channels) return;

  const int32_t state_len = kernel_size - 1;
  const int32_t slot = slot_ids[b];
  const int32_t valid_L = valid_lens[b];
  float* st = conv_state_pool + (static_cast<int64_t>(slot) * channels + c) * state_len;

  float hist[16];
  for (int32_t k = 0; k < state_len; ++k) {
    hist[k] = st[k];
  }
  float w_reg[17];
  for (int32_t k = 0; k < kernel_size; ++k) {
    w_reg[k] = to_f32(weight[c * kernel_size + k]);
  }
  const float b_val = to_f32(bias[c]);

  for (int32_t t = 0; t < seq_len; ++t) {
    const int64_t idx = (static_cast<int64_t>(b) * seq_len + t) * channels + c;
    if (t >= valid_L) {
      out[idx] = from_f32<scalar_t>(0.0f);
      continue;
    }
    const float cur = to_f32(x[idx]);
    float acc = b_val + w_reg[state_len] * cur;
    for (int32_t k = 0; k < state_len; ++k) {
      acc += w_reg[k] * hist[k];
    }
    if (apply_silu) {
      acc = acc / (1.0f + __expf(-acc));
    }
    out[idx] = from_f32<scalar_t>(acc);

    for (int32_t k = 0; k + 1 < state_len; ++k) {
      hist[k] = hist[k + 1];
    }
    if (state_len > 0) {
      hist[state_len - 1] = cur;
    }
  }

  for (int32_t k = 0; k < state_len; ++k) {
    st[k] = hist[k];
  }
}

__global__ void copy_or_zero_slots_f32_kernel(
    float* __restrict__ pool,
    const int32_t* __restrict__ src_slots,
    const int32_t* __restrict__ dst_slots,
    int64_t elems_per_slot,
    int32_t num_ops) {
  const int32_t op_idx = blockIdx.y;
  if (op_idx >= num_ops) return;
  const int32_t src = src_slots[op_idx];
  const int32_t dst = dst_slots[op_idx];
  if (dst < 0 || src == dst) return;

  float* dst_ptr = pool + static_cast<int64_t>(dst) * elems_per_slot;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  if (src < 0) {
    for (int64_t i = tid; i < elems_per_slot; i += stride) {
      dst_ptr[i] = 0.0f;
    }
  } else {
    const float* src_ptr = pool + static_cast<int64_t>(src) * elems_per_slot;
    for (int64_t i = tid; i < elems_per_slot; i += stride) {
      dst_ptr[i] = src_ptr[i];
    }
  }
}

__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __half h;
  *reinterpret_cast<__half_raw*>(&h) = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);
  return __half2float(h);
#else
  const uint32_t s = (bits >> 7) & 1u;
  const uint32_t e = (bits >> 3) & 0xFu;
  const uint32_t m = bits & 0x7u;
  if (e == 0u) {
    const float v = static_cast<float>(m) * (1.0f / 512.0f);
    return s ? -v : v;
  }
  if (e == 15u && m == 7u) {
    return 0.0f;
  }
  const uint32_t f32_bits = (s << 31) | ((e + 120u) << 23) | (m << 20);
  return __uint_as_float(f32_bits);
#endif
}

__device__ __forceinline__ float2 decode_fp8x2_e4m3fn(uint16_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __half2 h2;
  *reinterpret_cast<__half2_raw*>(&h2) = __nv_cvt_fp8x2_to_halfraw2(pair_bits, __NV_E4M3);
  return __half22float2(h2);
#else
  return make_float2(
      decode_fp8_e4m3fn(static_cast<uint8_t>(pair_bits & 0xFFu)),
      decode_fp8_e4m3fn(static_cast<uint8_t>((pair_bits >> 8) & 0xFFu)));
#endif
}

__device__ __forceinline__ uint8_t encode_fp8_e4m3fn(float val) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float load_int4_zero(const uint8_t* zr_row, int32_t grp) {
  const uint8_t b = zr_row[grp >> 1];
  return static_cast<float>((grp & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu));
}

__device__ __forceinline__ float load_int4_zero(const __nv_bfloat16* zr_row, int32_t grp) {
  return __bfloat162float(zr_row[grp]);
}

__device__ __forceinline__ float load_int4_zero(const float* zr_row, int32_t grp) {
  return zr_row[grp];
}

template <typename zero_t>
__device__ __forceinline__ int32_t int4_zero_row_stride(int32_t num_groups) {
  if constexpr (std::is_same_v<zero_t, uint8_t>) {
    return (num_groups + 1) >> 1;
  } else {
    return num_groups;
  }
}

__device__ __forceinline__ bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <typename scalar_t>
__device__ __forceinline__ void load_f32_8(const scalar_t* ptr, float out[8]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = to_f32(ptr[i]);
  }
}

template <>
__device__ __forceinline__ void load_f32_8<__nv_bfloat16>(
    const __nv_bfloat16* ptr, float out[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(ptr);
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2 = __bfloat1622float2(p[i]);
    out[i * 2] = f2.x;
    out[i * 2 + 1] = f2.y;
  }
}

template <typename scalar_t>
__device__ __forceinline__ float dot32_int4_vec128(
    uint4 qw_vec, const scalar_t* x_ptr32, float sc, float zr) {
  const uint32_t words[4] = {qw_vec.x, qw_vec.y, qw_vec.z, qw_vec.w};
  float acc = 0.0f;
  #pragma unroll
  for (int w_idx = 0; w_idx < 4; ++w_idx) {
    float x8[8];
    load_f32_8<scalar_t>(x_ptr32 + w_idx * 8, x8);
    const uint32_t word = words[w_idx];
    #pragma unroll
    for (int nib = 0; nib < 8; ++nib) {
      const float qv = static_cast<float>((word >> (nib * 4)) & 0xFu);
      acc += x8[nib] * ((qv - zr) * sc);
    }
  }
  return acc;
}

template <typename scalar_t>
__device__ __forceinline__ float dot16_fp8_vec128(
    uint4 fp8_vec, const scalar_t* x_ptr16) {
  float x0[8], x1[8];
  load_f32_8<scalar_t>(x_ptr16, x0);
  load_f32_8<scalar_t>(x_ptr16 + 8, x1);
  const float2 p0 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(fp8_vec.x & 0xFFFFu));
  const float2 p1 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((fp8_vec.x >> 16) & 0xFFFFu));
  const float2 p2 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(fp8_vec.y & 0xFFFFu));
  const float2 p3 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((fp8_vec.y >> 16) & 0xFFFFu));
  const float2 p4 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(fp8_vec.z & 0xFFFFu));
  const float2 p5 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((fp8_vec.z >> 16) & 0xFFFFu));
  const float2 p6 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(fp8_vec.w & 0xFFFFu));
  const float2 p7 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((fp8_vec.w >> 16) & 0xFFFFu));
  return (x0[0] * p0.x + x0[1] * p0.y) + (x0[2] * p1.x + x0[3] * p1.y) +
         (x0[4] * p2.x + x0[5] * p2.y) + (x0[6] * p3.x + x0[7] * p3.y) +
         (x1[0] * p4.x + x1[1] * p4.y) + (x1[2] * p5.x + x1[3] * p5.y) +
         (x1[4] * p6.x + x1[5] * p6.y) + (x1[6] * p7.x + x1[7] * p7.y);
}

__device__ __forceinline__ void unpack_int8x4_f32(uint32_t word, float out[4]) {
  out[0] = static_cast<float>(static_cast<int8_t>(word & 0xFFu));
  out[1] = static_cast<float>(static_cast<int8_t>((word >> 8) & 0xFFu));
  out[2] = static_cast<float>(static_cast<int8_t>((word >> 16) & 0xFFu));
  out[3] = static_cast<float>(static_cast<int8_t>((word >> 24) & 0xFFu));
}

template <typename scalar_t, bool HasQBias>
__device__ __forceinline__ float dot16_int8_vec128(
    uint4 qw_vec, const scalar_t* x_ptr16, float sc, float qbi) {
  float x0[8], x1[8];
  load_f32_8<scalar_t>(x_ptr16, x0);
  load_f32_8<scalar_t>(x_ptr16 + 8, x1);
  float q0[4], q1[4], q2[4], q3[4];
  unpack_int8x4_f32(qw_vec.x, q0);
  unpack_int8x4_f32(qw_vec.y, q1);
  unpack_int8x4_f32(qw_vec.z, q2);
  unpack_int8x4_f32(qw_vec.w, q3);
  const float raw_dot =
      (x0[0] * q0[0] + x0[1] * q0[1] + x0[2] * q0[2] + x0[3] * q0[3]) +
      (x0[4] * q1[0] + x0[5] * q1[1] + x0[6] * q1[2] + x0[7] * q1[3]) +
      (x1[0] * q2[0] + x1[1] * q2[1] + x1[2] * q2[2] + x1[3] * q2[3]) +
      (x1[4] * q3[0] + x1[5] * q3[1] + x1[6] * q3[2] + x1[7] * q3[3]);
  if constexpr (HasQBias) {
    const float x_sum =
        (x0[0] + x0[1] + x0[2] + x0[3]) + (x0[4] + x0[5] + x0[6] + x0[7]) +
        (x1[0] + x1[1] + x1[2] + x1[3]) + (x1[4] + x1[5] + x1[6] + x1[7]);
    return fmaf(raw_dot, sc, x_sum * qbi);
  } else {
    return raw_dot * sc;
  }
}

template <typename scalar_t, typename zero_t>
__global__ void int4_groupwise_gemm_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const scalar_t* __restrict__ scales,
    const zero_t* __restrict__ zeros,
    const scalar_t* __restrict__ bias,
    bool has_bias,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || warp_id >= N) return;

  const int32_t n = warp_id;
  const int32_t half_K = K / 2;
  const int32_t num_groups = K / group_size;
  const int32_t zr_stride = int4_zero_row_stride<zero_t>(num_groups);
  const scalar_t* x_row = x + static_cast<int64_t>(m) * K;
  const uint8_t* qw_row = qweight + static_cast<int64_t>(n) * half_K;
  const scalar_t* sc_row = scales + static_cast<int64_t>(n) * num_groups;
  const zero_t* zr_row = zeros + static_cast<int64_t>(n) * zr_stride;

  float acc = 0.0f;
  // Fast 128-bit vectorized uint4 load path (16 bytes = 32 INT4 weights per thread load).
  if ((half_K & 15) == 0 && (group_size & 31) == 0 && is_aligned16(qw_row) && is_aligned16(x_row)) {
    const int32_t num_vec = half_K / 16;
    const uint4* qw_vec_ptr = reinterpret_cast<const uint4*>(qw_row);
    for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
      const int32_t k0 = v_idx * 32;
      const int32_t g = k0 / group_size;
      acc += dot32_int4_vec128<scalar_t>(
          qw_vec_ptr[v_idx], x_row + k0, to_f32(sc_row[g]), load_int4_zero(zr_row, g));
    }
  } else {
    for (int32_t byte_idx = lane; byte_idx < half_K; byte_idx += 32) {
      const uint8_t packed = qw_row[byte_idx];
      const int32_t k0 = byte_idx * 2;
      const int32_t g = k0 / group_size;
      const float sc = to_f32(sc_row[g]);
      const float zr = load_int4_zero(zr_row, g);
      acc += to_f32(x_row[k0]) * ((static_cast<float>(packed & 0x0F) - zr) * sc) +
             to_f32(x_row[k0 + 1]) * ((static_cast<float>((packed >> 4) & 0x0F) - zr) * sc);
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (has_bias) acc += to_f32(bias[n]);
    out[static_cast<int64_t>(m) * N + n] = from_f32<scalar_t>(acc);
  }
}

template <typename scalar_t>
__global__ void fp8_gemv_direct_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_u8,
    const float* __restrict__ w_scale,
    const scalar_t* __restrict__ bias,
    bool has_bias,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || warp_id >= N) return;

  const int32_t n = warp_id;
  const scalar_t* x_row = x + static_cast<int64_t>(m) * K;
  const uint8_t* w_row = qweight_u8 + static_cast<int64_t>(n) * K;

  float acc = 0.0f;
  if ((K & 15) == 0 && is_aligned16(w_row) && is_aligned16(x_row)) {
    const int32_t num_vec = K >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
      acc += dot16_fp8_vec128<scalar_t>(w_vec[v_idx], x_row + (v_idx << 4));
    }
  } else {
    for (int32_t k = lane; k < K; k += 32) {
      acc += to_f32(x_row[k]) * decode_fp8_e4m3fn(w_row[k]);
    }
  }
  acc = warp_reduce_sum(acc) * w_scale[n];
  if (lane == 0) {
    if (has_bias) acc += to_f32(bias[n]);
    out[static_cast<int64_t>(m) * N + n] = from_f32<scalar_t>(acc);
  }
}

template <typename scalar_t, bool HasQBias>
__global__ void int8_groupwise_gemv_kernel(
    const scalar_t* __restrict__ x,
    const int8_t* __restrict__ qweight_i8,
    const float* __restrict__ scales,
    const float* __restrict__ qbiases,
    const scalar_t* __restrict__ bias,
    bool has_bias,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || warp_id >= N) return;

  const int32_t n = warp_id;
  const int32_t num_groups = K / group_size;
  const scalar_t* x_row = x + static_cast<int64_t>(m) * K;
  const int8_t* w_row = qweight_i8 + static_cast<int64_t>(n) * K;
  const float* sc_row = scales + static_cast<int64_t>(n) * num_groups;
  const float* qbi_row = HasQBias ? (qbiases + static_cast<int64_t>(n) * num_groups) : nullptr;

  float acc = 0.0f;
  if constexpr (!HasQBias) {
    if (num_groups == 1) {
      if ((K & 15) == 0 && is_aligned16(w_row) && is_aligned16(x_row)) {
        const int32_t num_vec = K >> 4;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
          acc += dot16_int8_vec128<scalar_t, false>(w_vec[v_idx], x_row + (v_idx << 4), 1.0f, 0.0f);
        }
      } else {
        for (int32_t k = lane; k < K; k += 32) {
          acc += to_f32(x_row[k]) * static_cast<float>(w_row[k]);
        }
      }
      acc = warp_reduce_sum(acc) * sc_row[0];
      if (lane == 0) {
        if (has_bias) acc += to_f32(bias[n]);
        out[static_cast<int64_t>(m) * N + n] = from_f32<scalar_t>(acc);
      }
      return;
    }
  }

  if ((K & 15) == 0 && (group_size & 15) == 0 && is_aligned16(w_row) && is_aligned16(x_row)) {
    const int32_t num_vec = K >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
      const int32_t k0 = v_idx << 4;
      const int32_t g = k0 / group_size;
      acc += dot16_int8_vec128<scalar_t, HasQBias>(
          w_vec[v_idx], x_row + k0, sc_row[g], HasQBias ? qbi_row[g] : 0.0f);
    }
  } else {
    for (int32_t k = lane; k < K; k += 32) {
      const int32_t g = k / group_size;
      const float wv = fmaf(static_cast<float>(w_row[k]), sc_row[g], HasQBias ? qbi_row[g] : 0.0f);
      acc += to_f32(x_row[k]) * wv;
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (has_bias) acc += to_f32(bias[n]);
    out[static_cast<int64_t>(m) * N + n] = from_f32<scalar_t>(acc);
  }
}

template <typename scalar_t>
__global__ void quantize_fp8_rowwise_kernel(
    const scalar_t* __restrict__ x,
    uint8_t* __restrict__ out_u8,
    float* __restrict__ out_scale,
    int32_t valid_m,
    int32_t m_pad,
    int32_t K) {
  const int32_t m = blockIdx.x;
  if (m >= m_pad) return;
  const int32_t tid = threadIdx.x;
  uint8_t* dst_row = out_u8 + static_cast<int64_t>(m) * K;

  if (m >= valid_m) {
    if (tid == 0) out_scale[m] = 1.0f;
    if ((K & 15) == 0 && is_aligned16(dst_row)) {
      uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      const int32_t n_vec = K >> 4;
      for (int32_t i = tid; i < n_vec; i += blockDim.x) {
        dst_vec[i] = zero4;
      }
    } else {
      for (int32_t k = tid; k < K; k += blockDim.x) {
        dst_row[k] = 0u;
      }
    }
    return;
  }

  __shared__ float s_warp_max[8];
  __shared__ float s_inv_scale;

  const scalar_t* src_row = x + static_cast<int64_t>(m) * K;
  float local_max = 0.0f;
  if ((K & 7) == 0 && is_aligned16(src_row)) {
    for (int32_t k0 = tid * 8; k0 < K; k0 += blockDim.x * 8) {
      float v8[8];
      load_f32_8<scalar_t>(src_row + k0, v8);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_max = fmaxf(local_max, fabsf(v8[i]));
      }
    }
  } else {
    for (int32_t k = tid; k < K; k += blockDim.x) {
      local_max = fmaxf(local_max, fabsf(to_f32(src_row[k])));
    }
  }

  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t num_warps = blockDim.x >> 5;
  local_max = warp_reduce_max(local_max);
  if (lane == 0) {
    s_warp_max[warp_id] = local_max;
  }
  __syncthreads();

  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_warp_max[lane] : 0.0f;
    v = warp_reduce_max(v);
    if (lane == 0) {
      const float sc = fmaxf(v, 1e-8f) * (1.0f / 448.0f);
      out_scale[m] = sc;
      s_inv_scale = 1.0f / sc;
    }
  }
  __syncthreads();

  const float inv_sc = s_inv_scale;
  if ((K & 7) == 0 && is_aligned16(src_row) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u)) {
    for (int32_t k0 = tid * 8; k0 < K; k0 += blockDim.x * 8) {
      float v8[8];
      load_f32_8<scalar_t>(src_row + k0, v8);
      uint32_t lo = 0u;
      uint32_t hi = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        lo |= static_cast<uint32_t>(encode_fp8_e4m3fn(v8[i] * inv_sc)) << (i * 8);
        hi |= static_cast<uint32_t>(encode_fp8_e4m3fn(v8[4 + i] * inv_sc)) << (i * 8);
      }
      *reinterpret_cast<uint2*>(dst_row + k0) = make_uint2(lo, hi);
    }
  } else {
    for (int32_t k = tid; k < K; k += blockDim.x) {
      dst_row[k] = encode_fp8_e4m3fn(to_f32(src_row[k]) * inv_sc);
    }
  }
}

__global__ void fp8_rowwise_epilogue_bf16_kernel(
    const float* __restrict__ raw_mm,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    bool has_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t valid_m,
    int32_t N) {
  const int32_t n0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (n0 >= N) return;

  for (int32_t m = blockIdx.y; m < valid_m; m += gridDim.y) {
    const float xs = x_scale[m];
    const float* raw_row = raw_mm + static_cast<int64_t>(m) * N;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(m) * N;

    if ((n0 + 7) < N && is_aligned16(raw_row + n0) && is_aligned16(out_row + n0) &&
        is_aligned16(w_scale + n0) && (!has_bias || is_aligned16(bias + n0))) {
      const float4 r0 = *reinterpret_cast<const float4*>(raw_row + n0);
      const float4 r1 = *reinterpret_cast<const float4*>(raw_row + n0 + 4);
      const float r8[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      const float4 ws0 = *reinterpret_cast<const float4*>(w_scale + n0);
      const float4 ws1 = *reinterpret_cast<const float4*>(w_scale + n0 + 4);
      const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
      float b8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (has_bias) {
        load_f32_8<__nv_bfloat16>(bias + n0, b8);
      }
      uint4 out_vec;
      __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v0 = fmaf(r8[2 * i], xs * ws[2 * i], b8[2 * i]);
        const float v1 = fmaf(r8[2 * i + 1], xs * ws[2 * i + 1], b8[2 * i + 1]);
        dst2[i] = __floats2bfloat162_rn(v0, v1);
      }
      *reinterpret_cast<uint4*>(out_row + n0) = out_vec;
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        const int32_t n = n0 + i;
        if (n < N) {
          float val = raw_row[n] * (xs * w_scale[n]);
          if (has_bias) val += __bfloat162float(bias[n]);
          out_row[n] = __float2bfloat16(val);
        }
      }
    }
  }
}

union alignas(16) SmemAsyncInt4GemmTile {
  struct {
    alignas(16) __nv_bfloat16 A[2][64][40];
    alignas(16) uint8_t Q[2][64][16];
    alignas(16) __nv_bfloat16 B[64][40];
  } pipe;
  float C[64][68];
};

union SmemAsyncFp8M32GemmTile {
  struct {
    alignas(16) __nv_bfloat16 A[2][32][72];
    alignas(16) uint8_t Q[2][64][64];
    alignas(16) __nv_bfloat16 B[64][72];
  } pipe;
  float C[32][68];
};

__device__ __forceinline__ void stage_fp8_m32_tile_async(
    SmemAsyncFp8M32GemmTile& smem,
    int32_t stage,
    int32_t k_tile,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    int32_t block_m,
    int32_t block_n,
    int32_t tid,
    int32_t M,
    int32_t N,
    int32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int32_t a_r = tid >> 3;
  const int32_t a_c0 = (tid & 7) * 8;
  const int32_t gm = block_m + a_r;
  const int32_t ga_k0 = k_tile + a_c0;
  const __nv_bfloat16* a_src = x + static_cast<int64_t>(gm) * K + ga_k0;
  if (gm < M && (ga_k0 + 7) < K && is_aligned16(a_src)) {
    __pipeline_memcpy_async(&smem.pipe.A[stage][a_r][a_c0], a_src, 16);
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem.pipe.A[stage][a_r][a_c0 + i] =
          (gm < M && (ga_k0 + i) < K) ? x[static_cast<int64_t>(gm) * K + ga_k0 + i]
                                      : __float2bfloat16(0.0f);
    }
  }

  const int32_t q_r = tid >> 2;
  const int32_t q_c0 = (tid & 3) * 16;
  const int32_t gn = block_n + q_r;
  const int32_t gq_k0 = k_tile + q_c0;
  const uint8_t* q_src = qweight + static_cast<int64_t>(gn) * K + gq_k0;
  if (gn < N && (gq_k0 + 15) < K && is_aligned16(q_src)) {
    __pipeline_memcpy_async(&smem.pipe.Q[stage][q_r][q_c0], q_src, 16);
  } else {
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
      const int32_t kc = gq_k0 + b;
      smem.pipe.Q[stage][q_r][q_c0 + b] =
          (gn < N && kc < K) ? qweight[static_cast<int64_t>(gn) * K + kc] : 0u;
    }
  }
  __pipeline_commit();
#endif
}

__global__ void fp8_tiled_wmma_m32_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    bool has_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  __shared__ SmemAsyncFp8M32GemmTile smem;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 16;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_m = blockIdx.y * 32;
  const int32_t block_n = blockIdx.x * 64;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

  const int32_t q_r = tid >> 2;
  const int32_t q_c0 = (tid & 3) * 16;
  const int32_t gn = block_n + q_r;
  const int32_t num_k_tiles = (K + 63) / 64;

  if (num_k_tiles > 0) {
    stage_fp8_m32_tile_async(smem, 0, 0, x, qweight, block_m, block_n, tid, M, N, K);
  }

  for (int32_t tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
    const int32_t cur_stage = tile_idx & 1;
    const int32_t k_tile = tile_idx * 64;
    if (tile_idx + 1 < num_k_tiles) {
      stage_fp8_m32_tile_async(
          smem, (tile_idx + 1) & 1, (tile_idx + 1) * 64, x, qweight, block_m, block_n, tid, M, N, K);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();

    if (gn < N) {
      const uint4 pk16 = *reinterpret_cast<const uint4*>(&smem.pipe.Q[cur_stage][q_r][q_c0]);
      const uint32_t words[4] = {pk16.x, pk16.y, pk16.z, pk16.w};
      const int32_t gq_k0 = k_tile + q_c0;
      if ((gq_k0 + 15) < K) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float2 p0 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(words[w] & 0xFFFFu));
          const float2 p1 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((words[w] >> 16) & 0xFFFFu));
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4]) =
              __floats2bfloat162_rn(p0.x, p0.y);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4 + 2]) =
              __floats2bfloat162_rn(p1.x, p1.y);
        }
      } else {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int32_t kc0 = gq_k0 + w * 4;
          const float2 p0 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(words[w] & 0xFFFFu));
          const float2 p1 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((words[w] >> 16) & 0xFFFFu));
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4]) =
              __floats2bfloat162_rn((kc0 < K) ? p0.x : 0.0f, ((kc0 + 1) < K) ? p0.y : 0.0f);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4 + 2]) =
              __floats2bfloat162_rn(((kc0 + 2) < K) ? p1.x : 0.0f, ((kc0 + 3) < K) ? p1.y : 0.0f);
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 64; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag, &smem.pipe.A[cur_stage][warp_m][k_sub], 72);
      wmma::load_matrix_sync(b_frag, &smem.pipe.B[warp_n][k_sub], 72);
      wmma::mma_sync(acc, a_frag, b_frag, acc);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc, 68, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 32 * 64; idx += 256) {
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gm = block_m + lm;
    const int32_t gn_out = block_n + ln;
    if (gm < M && gn_out < N) {
      float val = smem.C[lm][ln] * w_scale[gn_out];
      if (has_bias) val += __bfloat162float(bias[gn_out]);
      out[static_cast<int64_t>(gm) * N + gn_out] = __float2bfloat16(val);
    }
  }
#else
  __trap();
#endif
}

union SmemAsyncFp8GemmTile {
  struct {
    alignas(16) __nv_bfloat16 A[2][64][40];
    alignas(16) uint8_t Q[2][64][32];
    alignas(16) __nv_bfloat16 B[64][40];
  } pipe;
  float C[64][68];
};

__device__ __forceinline__ void stage_fp8_tile_async(
    SmemAsyncFp8GemmTile& smem,
    int32_t stage,
    int32_t k_tile,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    int32_t block_m,
    int32_t block_n,
    int32_t load_r,
    int32_t load_c0,
    int32_t M,
    int32_t N,
    int32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int32_t gm = block_m + load_r;
  const int32_t gk0 = k_tile + load_c0;
  const __nv_bfloat16* a_src = x + static_cast<int64_t>(gm) * K + gk0;
  if (gm < M && (gk0 + 7) < K && is_aligned16(a_src)) {
    __pipeline_memcpy_async(&smem.pipe.A[stage][load_r][load_c0], a_src, 16);
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem.pipe.A[stage][load_r][load_c0 + i] =
          (gm < M && (gk0 + i) < K) ? x[static_cast<int64_t>(gm) * K + gk0 + i]
                                    : __float2bfloat16(0.0f);
    }
  }

  const int32_t gn = block_n + load_r;
  const uint8_t* q_src = qweight + static_cast<int64_t>(gn) * K + gk0;
  if (gn < N && (gk0 + 7) < K && ((reinterpret_cast<uintptr_t>(q_src) & 7u) == 0u)) {
    __pipeline_memcpy_async(&smem.pipe.Q[stage][load_r][load_c0], q_src, 8);
  } else {
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int32_t kc = gk0 + b;
      smem.pipe.Q[stage][load_r][load_c0 + b] =
          (gn < N && kc < K) ? qweight[static_cast<int64_t>(gn) * K + kc] : 0u;
    }
  }
  __pipeline_commit();
#endif
}

// Asynchronous cp.async double-buffered FP8 W8A16 BF16 Tensor Core GEMM for 2 < M <= 64
// with lossless E4M3->BF16 register unpacking and FP32 WMMA accumulation.
__global__ void fp8_tiled_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    bool has_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  __shared__ SmemAsyncFp8GemmTile smem;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 32;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_m = blockIdx.y * 64;
  const int32_t block_n = blockIdx.x * 64;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);

  const int32_t load_r = tid >> 2;
  const int32_t load_c0 = (tid & 3) * 8;
  const int32_t gn = block_n + load_r;
  const int32_t num_k_tiles = (K + 31) / 32;

  if (num_k_tiles > 0) {
    stage_fp8_tile_async(smem, 0, 0, x, qweight, block_m, block_n, load_r, load_c0, M, N, K);
  }

  for (int32_t tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
    const int32_t cur_stage = tile_idx & 1;
    const int32_t k_tile = tile_idx * 32;
    if (tile_idx + 1 < num_k_tiles) {
      stage_fp8_tile_async(
          smem,
          (tile_idx + 1) & 1,
          (tile_idx + 1) * 32,
          x,
          qweight,
          block_m,
          block_n,
          load_r,
          load_c0,
          M,
          N,
          K);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();

    if (gn < N) {
      const uint2 pk8 =
          *reinterpret_cast<const uint2*>(&smem.pipe.Q[cur_stage][load_r][load_c0]);
      const int32_t gk0 = k_tile + load_c0;
      const float2 p0 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(pk8.x & 0xFFFFu));
      const float2 p1 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((pk8.x >> 16) & 0xFFFFu));
      const float2 p2 = decode_fp8x2_e4m3fn(static_cast<uint16_t>(pk8.y & 0xFFFFu));
      const float2 p3 = decode_fp8x2_e4m3fn(static_cast<uint16_t>((pk8.y >> 16) & 0xFFFFu));
      if ((gk0 + 7) < K) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0]) =
            __floats2bfloat162_rn(p0.x, p0.y);
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 2]) =
            __floats2bfloat162_rn(p1.x, p1.y);
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 4]) =
            __floats2bfloat162_rn(p2.x, p2.y);
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 6]) =
            __floats2bfloat162_rn(p3.x, p3.y);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0]) =
            __floats2bfloat162_rn((gk0 < K) ? p0.x : 0.0f, ((gk0 + 1) < K) ? p0.y : 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 2]) =
            __floats2bfloat162_rn(((gk0 + 2) < K) ? p1.x : 0.0f, ((gk0 + 3) < K) ? p1.y : 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 4]) =
            __floats2bfloat162_rn(((gk0 + 4) < K) ? p2.x : 0.0f, ((gk0 + 5) < K) ? p2.y : 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 6]) =
            __floats2bfloat162_rn(((gk0 + 6) < K) ? p3.x : 0.0f, ((gk0 + 7) < K) ? p3.y : 0.0f);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 32; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag[0], &smem.pipe.A[cur_stage][warp_m][k_sub], 40);
      wmma::load_matrix_sync(a_frag[1], &smem.pipe.A[cur_stage][warp_m + 16][k_sub], 40);
      wmma::load_matrix_sync(b_frag, &smem.pipe.B[warp_n][k_sub], 40);
      wmma::mma_sync(acc[0], a_frag[0], b_frag, acc[0]);
      wmma::mma_sync(acc[1], a_frag[1], b_frag, acc[1]);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc[0], 68, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m + 16][warp_n], acc[1], 68, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 64 * 64; idx += 256) {
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gm = block_m + lm;
    const int32_t gn_out = block_n + ln;
    if (gm < M && gn_out < N) {
      float val = smem.C[lm][ln] * w_scale[gn_out];
      if (has_bias) val += __bfloat162float(bias[gn_out]);
      out[static_cast<int64_t>(gm) * N + gn_out] = __float2bfloat16(val);
    }
  }
#else
  __trap();
#endif
}

// Asynchronous cp.async double-buffered INT8 W8A16 BF16 Tensor Core GEMM for 2 < M <= 32
// (lossless int8->bf16 register unpacking with FP32 epilogue scaling for per-channel weights).
template <bool PerChannelFast, bool HasQBias>
__global__ void int8_tiled_wmma_m32_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ qweight_i8,
    const float* __restrict__ scales,
    const float* __restrict__ qbiases,
    const __nv_bfloat16* __restrict__ bias,
    bool has_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  __shared__ SmemAsyncFp8M32GemmTile smem;

  const uint8_t* qweight_u8 = reinterpret_cast<const uint8_t*>(qweight_i8);
  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 16;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_m = blockIdx.y * 32;
  const int32_t block_n = blockIdx.x * 64;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

  const int32_t num_groups = K / group_size;
  const int32_t q_r = tid >> 2;
  const int32_t q_c0 = (tid & 3) * 16;
  const int32_t gn = block_n + q_r;
  const int32_t num_k_tiles = (K + 63) / 64;

  if (num_k_tiles > 0) {
    stage_fp8_m32_tile_async(smem, 0, 0, x, qweight_u8, block_m, block_n, tid, M, N, K);
  }

  for (int32_t tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
    const int32_t cur_stage = tile_idx & 1;
    const int32_t k_tile = tile_idx * 64;
    if (tile_idx + 1 < num_k_tiles) {
      stage_fp8_m32_tile_async(
          smem, (tile_idx + 1) & 1, (tile_idx + 1) * 64, x, qweight_u8, block_m, block_n, tid, M, N, K);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();

    if (gn < N) {
      const uint4 pk16 = *reinterpret_cast<const uint4*>(&smem.pipe.Q[cur_stage][q_r][q_c0]);
      const uint32_t words[4] = {pk16.x, pk16.y, pk16.z, pk16.w};
      const int32_t gq_k0 = k_tile + q_c0;
      if constexpr (PerChannelFast) {
        if ((gq_k0 + 15) < K) {
          #pragma unroll
          for (int w = 0; w < 4; ++w) {
            float q4[4];
            unpack_int8x4_f32(words[w], q4);
            *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4]) =
                __floats2bfloat162_rn(q4[0], q4[1]);
            *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4 + 2]) =
                __floats2bfloat162_rn(q4[2], q4[3]);
          }
        } else {
          #pragma unroll
          for (int w = 0; w < 4; ++w) {
            const int32_t kc0 = gq_k0 + w * 4;
            float q4[4];
            unpack_int8x4_f32(words[w], q4);
            *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4]) =
                __floats2bfloat162_rn((kc0 < K) ? q4[0] : 0.0f, ((kc0 + 1) < K) ? q4[1] : 0.0f);
            *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4 + 2]) =
                __floats2bfloat162_rn(((kc0 + 2) < K) ? q4[2] : 0.0f, ((kc0 + 3) < K) ? q4[3] : 0.0f);
          }
        }
      } else {
        const float* sc_row = scales + static_cast<int64_t>(gn) * num_groups;
        const float* qbi_row = HasQBias ? (qbiases + static_cast<int64_t>(gn) * num_groups) : nullptr;
        if ((gq_k0 + 15) < K && (group_size & 15) == 0) {
          const int32_t grp = gq_k0 / group_size;
          const float sc = sc_row[grp];
          const float qbi = HasQBias ? qbi_row[grp] : 0.0f;
          #pragma unroll
          for (int w = 0; w < 4; ++w) {
            float q4[4];
            unpack_int8x4_f32(words[w], q4);
            *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4]) =
                __floats2bfloat162_rn(fmaf(q4[0], sc, qbi), fmaf(q4[1], sc, qbi));
            *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + w * 4 + 2]) =
                __floats2bfloat162_rn(fmaf(q4[2], sc, qbi), fmaf(q4[3], sc, qbi));
          }
        } else {
          #pragma unroll
          for (int w = 0; w < 4; ++w) {
            float q4[4];
            unpack_int8x4_f32(words[w], q4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int32_t kc = gq_k0 + w * 4 + j;
              if (kc < K) {
                const int32_t grp = kc / group_size;
                smem.pipe.B[q_r][q_c0 + w * 4 + j] = __float2bfloat16(
                    fmaf(q4[j], sc_row[grp], HasQBias ? qbi_row[grp] : 0.0f));
              } else {
                smem.pipe.B[q_r][q_c0 + w * 4 + j] = __float2bfloat16(0.0f);
              }
            }
          }
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[q_r][q_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 64; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag, &smem.pipe.A[cur_stage][warp_m][k_sub], 72);
      wmma::load_matrix_sync(b_frag, &smem.pipe.B[warp_n][k_sub], 72);
      wmma::mma_sync(acc, a_frag, b_frag, acc);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc, 68, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 32 * 64; idx += 256) {
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gm = block_m + lm;
    const int32_t gn_out = block_n + ln;
    if (gm < M && gn_out < N) {
      float val = PerChannelFast ? (smem.C[lm][ln] * scales[gn_out]) : smem.C[lm][ln];
      if (has_bias) val += __bfloat162float(bias[gn_out]);
      out[static_cast<int64_t>(gm) * N + gn_out] = __float2bfloat16(val);
    }
  }
#else
  __trap();
#endif
}

// Asynchronous cp.async double-buffered INT8 W8A16 BF16 Tensor Core GEMM for M > 32.
template <bool PerChannelFast, bool HasQBias>
__global__ void int8_tiled_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ qweight_i8,
    const float* __restrict__ scales,
    const float* __restrict__ qbiases,
    const __nv_bfloat16* __restrict__ bias,
    bool has_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  __shared__ SmemAsyncFp8GemmTile smem;

  const uint8_t* qweight_u8 = reinterpret_cast<const uint8_t*>(qweight_i8);
  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 32;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_m = blockIdx.y * 64;
  const int32_t block_n = blockIdx.x * 64;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);

  const int32_t num_groups = K / group_size;
  const int32_t load_r = tid >> 2;
  const int32_t load_c0 = (tid & 3) * 8;
  const int32_t gn = block_n + load_r;
  const int32_t num_k_tiles = (K + 31) / 32;

  if (num_k_tiles > 0) {
    stage_fp8_tile_async(smem, 0, 0, x, qweight_u8, block_m, block_n, load_r, load_c0, M, N, K);
  }

  for (int32_t tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
    const int32_t cur_stage = tile_idx & 1;
    const int32_t k_tile = tile_idx * 32;
    if (tile_idx + 1 < num_k_tiles) {
      stage_fp8_tile_async(
          smem,
          (tile_idx + 1) & 1,
          (tile_idx + 1) * 32,
          x,
          qweight_u8,
          block_m,
          block_n,
          load_r,
          load_c0,
          M,
          N,
          K);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();

    if (gn < N) {
      const uint2 pk8 =
          *reinterpret_cast<const uint2*>(&smem.pipe.Q[cur_stage][load_r][load_c0]);
      const int32_t gk0 = k_tile + load_c0;
      float q_lo[4], q_hi[4];
      unpack_int8x4_f32(pk8.x, q_lo);
      unpack_int8x4_f32(pk8.y, q_hi);
      if constexpr (PerChannelFast) {
        if ((gk0 + 7) < K) {
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0]) =
              __floats2bfloat162_rn(q_lo[0], q_lo[1]);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 2]) =
              __floats2bfloat162_rn(q_lo[2], q_lo[3]);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 4]) =
              __floats2bfloat162_rn(q_hi[0], q_hi[1]);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 6]) =
              __floats2bfloat162_rn(q_hi[2], q_hi[3]);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0]) =
              __floats2bfloat162_rn((gk0 < K) ? q_lo[0] : 0.0f, ((gk0 + 1) < K) ? q_lo[1] : 0.0f);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 2]) =
              __floats2bfloat162_rn(((gk0 + 2) < K) ? q_lo[2] : 0.0f, ((gk0 + 3) < K) ? q_lo[3] : 0.0f);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 4]) =
              __floats2bfloat162_rn(((gk0 + 4) < K) ? q_hi[0] : 0.0f, ((gk0 + 5) < K) ? q_hi[1] : 0.0f);
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 6]) =
              __floats2bfloat162_rn(((gk0 + 6) < K) ? q_hi[2] : 0.0f, ((gk0 + 7) < K) ? q_hi[3] : 0.0f);
        }
      } else {
        const float* sc_row = scales + static_cast<int64_t>(gn) * num_groups;
        const float* qbi_row = HasQBias ? (qbiases + static_cast<int64_t>(gn) * num_groups) : nullptr;
        if ((gk0 + 7) < K && (group_size & 7) == 0) {
          const int32_t grp = gk0 / group_size;
          const float sc = sc_row[grp];
          const float qbi = HasQBias ? qbi_row[grp] : 0.0f;
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0]) =
              __floats2bfloat162_rn(fmaf(q_lo[0], sc, qbi), fmaf(q_lo[1], sc, qbi));
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 2]) =
              __floats2bfloat162_rn(fmaf(q_lo[2], sc, qbi), fmaf(q_lo[3], sc, qbi));
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 4]) =
              __floats2bfloat162_rn(fmaf(q_hi[0], sc, qbi), fmaf(q_hi[1], sc, qbi));
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + 6]) =
              __floats2bfloat162_rn(fmaf(q_hi[2], sc, qbi), fmaf(q_hi[3], sc, qbi));
        } else {
          const float q8[8] = {q_lo[0], q_lo[1], q_lo[2], q_lo[3], q_hi[0], q_hi[1], q_hi[2], q_hi[3]};
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int32_t kc = gk0 + i;
            if (kc < K) {
              const int32_t grp = kc / group_size;
              smem.pipe.B[load_r][load_c0 + i] = __float2bfloat16(
                  fmaf(q8[i], sc_row[grp], HasQBias ? qbi_row[grp] : 0.0f));
            } else {
              smem.pipe.B[load_r][load_c0 + i] = __float2bfloat16(0.0f);
            }
          }
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 32; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag[0], &smem.pipe.A[cur_stage][warp_m][k_sub], 40);
      wmma::load_matrix_sync(a_frag[1], &smem.pipe.A[cur_stage][warp_m + 16][k_sub], 40);
      wmma::load_matrix_sync(b_frag, &smem.pipe.B[warp_n][k_sub], 40);
      wmma::mma_sync(acc[0], a_frag[0], b_frag, acc[0]);
      wmma::mma_sync(acc[1], a_frag[1], b_frag, acc[1]);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc[0], 68, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m + 16][warp_n], acc[1], 68, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 64 * 64; idx += 256) {
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gm = block_m + lm;
    const int32_t gn_out = block_n + ln;
    if (gm < M && gn_out < N) {
      float val = PerChannelFast ? (smem.C[lm][ln] * scales[gn_out]) : smem.C[lm][ln];
      if (has_bias) val += __bfloat162float(bias[gn_out]);
      out[static_cast<int64_t>(gm) * N + gn_out] = __float2bfloat16(val);
    }
  }
#else
  __trap();
#endif
}

__device__ __forceinline__ void stage_int4_tile_async(
    SmemAsyncInt4GemmTile& smem,
    int32_t stage,
    int32_t k_tile,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    int32_t block_m,
    int32_t block_n,
    int32_t load_r,
    int32_t load_c0,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t half_K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int32_t gm = block_m + load_r;
  const int32_t gk0 = k_tile + load_c0;
  const __nv_bfloat16* a_src = x + static_cast<int64_t>(gm) * K + gk0;
  if (gm < M && (gk0 + 7) < K && is_aligned16(a_src)) {
    __pipeline_memcpy_async(&smem.pipe.A[stage][load_r][load_c0], a_src, 16);
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem.pipe.A[stage][load_r][load_c0 + i] =
          (gm < M && (gk0 + i) < K) ? x[static_cast<int64_t>(gm) * K + gk0 + i]
                                    : __float2bfloat16(0.0f);
    }
  }

  const int32_t gn = block_n + load_r;
  const int32_t q_col = load_c0 >> 1;
  const uint8_t* q_src = qweight + static_cast<int64_t>(gn) * half_K + (gk0 >> 1);
  if (gn < N && (gk0 + 7) < K && ((reinterpret_cast<uintptr_t>(q_src) & 3u) == 0u)) {
    __pipeline_memcpy_async(&smem.pipe.Q[stage][load_r][q_col], q_src, 4);
  } else {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int32_t kc = gk0 + b * 2;
      smem.pipe.Q[stage][load_r][q_col + b] =
          (gn < N && kc < K) ? qweight[static_cast<int64_t>(gn) * half_K + (kc >> 1)] : 0u;
    }
  }
  __pipeline_commit();
#endif
}

// Asynchronous cp.async double-buffered INT4 W4A16 BF16 Tensor Core GEMM for M > 2
// with register-level 4-bit bit unpacking (zero HBM weight expansion).
template <typename zero_t>
__global__ void int4_tiled_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const __nv_bfloat16* __restrict__ scales,
    const zero_t* __restrict__ zeros,
    const __nv_bfloat16* __restrict__ bias,
    bool has_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  __shared__ SmemAsyncInt4GemmTile smem;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 32;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_m = blockIdx.y * 64;
  const int32_t block_n = blockIdx.x * 64;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);

  const int32_t half_K = K / 2;
  const int32_t num_groups = K / group_size;
  const int32_t zr_stride = int4_zero_row_stride<zero_t>(num_groups);
  const int32_t load_r = tid >> 2;
  const int32_t load_c0 = (tid & 3) * 8;
  const int32_t gn = block_n + load_r;
  const int32_t num_k_tiles = (K + 31) / 32;

  if (num_k_tiles > 0) {
    stage_int4_tile_async(
        smem, 0, 0, x, qweight, block_m, block_n, load_r, load_c0, M, N, K, half_K);
  }

  for (int32_t tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
    const int32_t cur_stage = tile_idx & 1;
    const int32_t k_tile = tile_idx * 32;
    if (tile_idx + 1 < num_k_tiles) {
      stage_int4_tile_async(
          smem,
          (tile_idx + 1) & 1,
          (tile_idx + 1) * 32,
          x,
          qweight,
          block_m,
          block_n,
          load_r,
          load_c0,
          M,
          N,
          K,
          half_K);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();

    if (gn < N) {
      const uint32_t pk4 =
          *reinterpret_cast<const uint32_t*>(&smem.pipe.Q[cur_stage][load_r][load_c0 >> 1]);
      const __nv_bfloat16* sc_row = scales + static_cast<int64_t>(gn) * num_groups;
      const zero_t* zr_row = zeros + static_cast<int64_t>(gn) * zr_stride;
      const int32_t gk0 = k_tile + load_c0;
      if ((group_size & 7) == 0) {
        const int32_t grp = (gk0 < K) ? (gk0 / group_size) : 0;
        const float sc = (gk0 < K) ? __bfloat162float(sc_row[grp]) : 0.0f;
        const float neg_zr_sc = (gk0 < K) ? (-load_int4_zero(zr_row, grp) * sc) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const int32_t kc0 = gk0 + i;
          const float q0 = static_cast<float>((pk4 >> (i * 4)) & 0xFu);
          const float q1 = static_cast<float>((pk4 >> ((i + 1) * 4)) & 0xFu);
          const float v0 = (kc0 < K) ? fmaf(q0, sc, neg_zr_sc) : 0.0f;
          const float v1 = ((kc0 + 1) < K) ? fmaf(q1, sc, neg_zr_sc) : 0.0f;
          *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + i]) =
              __floats2bfloat162_rn(v0, v1);
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int32_t kc = gk0 + i;
          if (kc < K) {
            const int32_t grp = kc / group_size;
            const float sc = __bfloat162float(sc_row[grp]);
            const float zr = load_int4_zero(zr_row, grp);
            const float qv = static_cast<float>((pk4 >> (i * 4)) & 0xFu);
            smem.pipe.B[load_r][load_c0 + i] = __float2bfloat16((qv - zr) * sc);
          } else {
            smem.pipe.B[load_r][load_c0 + i] = __float2bfloat16(0.0f);
          }
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.pipe.B[load_r][load_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 32; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag[0], &smem.pipe.A[cur_stage][warp_m][k_sub], 40);
      wmma::load_matrix_sync(a_frag[1], &smem.pipe.A[cur_stage][warp_m + 16][k_sub], 40);
      wmma::load_matrix_sync(b_frag, &smem.pipe.B[warp_n][k_sub], 40);
      wmma::mma_sync(acc[0], a_frag[0], b_frag, acc[0]);
      wmma::mma_sync(acc[1], a_frag[1], b_frag, acc[1]);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc[0], 68, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m + 16][warp_n], acc[1], 68, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 64 * 64; idx += 256) {
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gm = block_m + lm;
    const int32_t gn_out = block_n + ln;
    if (gm < M && gn_out < N) {
      float val = smem.C[lm][ln];
      if (has_bias) val += __bfloat162float(bias[gn_out]);
      out[static_cast<int64_t>(gm) * N + gn_out] = __float2bfloat16(val);
    }
  }
#else
  __trap();
#endif
}

template <typename scalar_t, typename zero_t>
__global__ void moe_int4_gate_up_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ top_indices,
    const uint8_t* __restrict__ gate_qw,
    const scalar_t* __restrict__ gate_sc,
    const zero_t* __restrict__ gate_zr,
    const uint8_t* __restrict__ up_qw,
    const scalar_t* __restrict__ up_sc,
    const zero_t* __restrict__ up_zr,
    float* __restrict__ inter_out,
    int32_t M,
    int32_t top_k,
    int32_t H_exp,
    int32_t D,
    int32_t gs_in) {
  const int32_t h = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  const int32_t k_idx = blockIdx.z;
  if (m >= M || k_idx >= top_k || h >= H_exp) return;

  const int32_t exp_id = top_indices[m * top_k + k_idx];
  const int32_t half_D = D / 2;
  const int32_t num_groups = D / gs_in;
  const int32_t zr_stride = int4_zero_row_stride<zero_t>(num_groups);
  const scalar_t* x_row = x + static_cast<int64_t>(m) * D;

  const int64_t row_idx = static_cast<int64_t>(exp_id) * H_exp + h;
  const int64_t w_off = row_idx * half_D;
  const int64_t g_off = row_idx * num_groups;
  const int64_t z_off = row_idx * zr_stride;

  const uint8_t* g_qw = gate_qw + w_off;
  const scalar_t* g_sc = gate_sc + g_off;
  const zero_t* g_zr = gate_zr + z_off;
  const uint8_t* u_qw = up_qw + w_off;
  const scalar_t* u_sc = up_sc + g_off;
  const zero_t* u_zr = up_zr + z_off;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  if ((half_D & 15) == 0 && (gs_in & 31) == 0 && is_aligned16(g_qw) && is_aligned16(u_qw) && is_aligned16(x_row)) {
    const int32_t num_vec = half_D / 16;
    const uint4* g_vec = reinterpret_cast<const uint4*>(g_qw);
    const uint4* u_vec = reinterpret_cast<const uint4*>(u_qw);
    for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
      const int32_t d0 = v_idx * 32;
      const int32_t grp = d0 / gs_in;
      g_acc += dot32_int4_vec128<scalar_t>(
          g_vec[v_idx], x_row + d0, to_f32(g_sc[grp]), load_int4_zero(g_zr, grp));
      u_acc += dot32_int4_vec128<scalar_t>(
          u_vec[v_idx], x_row + d0, to_f32(u_sc[grp]), load_int4_zero(u_zr, grp));
    }
  } else {
    for (int32_t byte_idx = lane; byte_idx < half_D; byte_idx += 32) {
      const int32_t d0 = byte_idx * 2;
      const int32_t grp = d0 / gs_in;
      const float x0 = to_f32(x_row[d0]);
      const float x1 = to_f32(x_row[d0 + 1]);
      const uint8_t gp = g_qw[byte_idx];
      const float gsc = to_f32(g_sc[grp]);
      const float gzr = load_int4_zero(g_zr, grp);
      g_acc += x0 * ((static_cast<float>(gp & 0x0F) - gzr) * gsc) +
               x1 * ((static_cast<float>((gp >> 4) & 0x0F) - gzr) * gsc);
      const uint8_t up = u_qw[byte_idx];
      const float usc = to_f32(u_sc[grp]);
      const float uzr = load_int4_zero(u_zr, grp);
      u_acc += x0 * ((static_cast<float>(up & 0x0F) - uzr) * usc) +
               x1 * ((static_cast<float>((up >> 4) & 0x0F) - uzr) * usc);
    }
  }
  g_acc = warp_reduce_sum(g_acc);
  u_acc = warp_reduce_sum(u_acc);
  if (lane == 0) {
    const float silu_g = g_acc / (1.0f + __expf(-g_acc));
    inter_out[(static_cast<int64_t>(m) * top_k + k_idx) * H_exp + h] = silu_g * u_acc;
  }
}

template <typename scalar_t, typename zero_t>
__global__ void moe_int4_down_reduce_kernel(
    const float* __restrict__ inter_in,
    const int32_t* __restrict__ top_indices,
    const float* __restrict__ top_weights,
    const uint8_t* __restrict__ down_qw,
    const scalar_t* __restrict__ down_sc,
    const zero_t* __restrict__ down_zr,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t top_k,
    int32_t D,
    int32_t H_exp,
    int32_t gs_hid) {
  const int32_t d = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || d >= D) return;

  const int32_t half_H = H_exp / 2;
  const int32_t num_groups = H_exp / gs_hid;
  const int32_t zr_stride = int4_zero_row_stride<zero_t>(num_groups);
  float total_acc = 0.0f;

  for (int32_t k_idx = 0; k_idx < top_k; ++k_idx) {
    const int32_t exp_id = top_indices[m * top_k + k_idx];
    const float w_prob = top_weights[m * top_k + k_idx];
    const float* inter_row = inter_in + (static_cast<int64_t>(m) * top_k + k_idx) * H_exp;
    const int64_t row_idx = static_cast<int64_t>(exp_id) * D + d;
    const uint8_t* d_qw = down_qw + row_idx * half_H;
    const scalar_t* d_sc = down_sc + row_idx * num_groups;
    const zero_t* d_zr = down_zr + row_idx * zr_stride;

    float partial = 0.0f;
    if ((half_H & 15) == 0 && (gs_hid & 31) == 0 && is_aligned16(d_qw) && is_aligned16(inter_row)) {
      const int32_t num_vec = half_H / 16;
      const uint4* d_vec = reinterpret_cast<const uint4*>(d_qw);
      for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
        const int32_t h0 = v_idx * 32;
        const int32_t grp = h0 / gs_hid;
        partial += dot32_int4_vec128<float>(
            d_vec[v_idx], inter_row + h0, to_f32(d_sc[grp]), load_int4_zero(d_zr, grp));
      }
    } else {
      for (int32_t byte_idx = lane; byte_idx < half_H; byte_idx += 32) {
        const uint8_t dp = d_qw[byte_idx];
        const int32_t h0 = byte_idx * 2;
        const int32_t grp = h0 / gs_hid;
        const float dsc = to_f32(d_sc[grp]);
        const float dzr = load_int4_zero(d_zr, grp);
        partial += inter_row[h0] * ((static_cast<float>(dp & 0x0F) - dzr) * dsc) +
                   inter_row[h0 + 1] * ((static_cast<float>((dp >> 4) & 0x0F) - dzr) * dsc);
      }
    }
    total_acc += w_prob * warp_reduce_sum(partial);
  }

  if (lane == 0) {
    out[static_cast<int64_t>(m) * D + d] = from_f32<scalar_t>(total_acc);
  }
}

template <typename scalar_t>
__global__ void moe_fp8_gate_up_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ top_indices,
    const uint8_t* __restrict__ gate_u8,
    const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_u8,
    const float* __restrict__ up_sc,
    float* __restrict__ inter_out,
    int32_t M,
    int32_t top_k,
    int32_t H_exp,
    int32_t D) {
  const int32_t h = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  const int32_t k_idx = blockIdx.z;
  if (m >= M || k_idx >= top_k || h >= H_exp) return;

  const int32_t exp_id = top_indices[m * top_k + k_idx];
  const scalar_t* x_row = x + static_cast<int64_t>(m) * D;
  const int64_t row_idx = static_cast<int64_t>(exp_id) * H_exp + h;
  const int64_t w_off = row_idx * D;
  const uint8_t* gw = gate_u8 + w_off;
  const uint8_t* uw = up_u8 + w_off;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  if ((D & 15) == 0 && is_aligned16(gw) && is_aligned16(uw) && is_aligned16(x_row)) {
    const int32_t num_vec = D / 16;
    const uint4* gv = reinterpret_cast<const uint4*>(gw);
    const uint4* uv = reinterpret_cast<const uint4*>(uw);
    for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
      g_acc += dot16_fp8_vec128<scalar_t>(gv[v_idx], x_row + v_idx * 16);
      u_acc += dot16_fp8_vec128<scalar_t>(uv[v_idx], x_row + v_idx * 16);
    }
  } else {
    for (int32_t d = lane; d < D; d += 32) {
      const float xv = to_f32(x_row[d]);
      g_acc += xv * decode_fp8_e4m3fn(gw[d]);
      u_acc += xv * decode_fp8_e4m3fn(uw[d]);
    }
  }
  g_acc = warp_reduce_sum(g_acc) * gate_sc[row_idx];
  u_acc = warp_reduce_sum(u_acc) * up_sc[row_idx];
  if (lane == 0) {
    const float silu_g = g_acc / (1.0f + __expf(-g_acc));
    inter_out[(static_cast<int64_t>(m) * top_k + k_idx) * H_exp + h] = silu_g * u_acc;
  }
}

template <typename scalar_t>
__global__ void moe_fp8_down_reduce_kernel(
    const float* __restrict__ inter_in,
    const int32_t* __restrict__ top_indices,
    const float* __restrict__ top_weights,
    const uint8_t* __restrict__ down_u8,
    const float* __restrict__ down_sc,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t top_k,
    int32_t D,
    int32_t H_exp) {
  const int32_t d = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || d >= D) return;

  float total_acc = 0.0f;
  for (int32_t k_idx = 0; k_idx < top_k; ++k_idx) {
    const int32_t exp_id = top_indices[m * top_k + k_idx];
    const int64_t row_idx = static_cast<int64_t>(exp_id) * D + d;
    const float w_prob = top_weights[m * top_k + k_idx] * down_sc[row_idx];
    const float* inter_row = inter_in + (static_cast<int64_t>(m) * top_k + k_idx) * H_exp;
    const uint8_t* dw = down_u8 + row_idx * H_exp;

    float partial = 0.0f;
    if ((H_exp & 15) == 0 && is_aligned16(dw) && is_aligned16(inter_row)) {
      const int32_t num_vec = H_exp / 16;
      const uint4* dv = reinterpret_cast<const uint4*>(dw);
      for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
        partial += dot16_fp8_vec128<float>(dv[v_idx], inter_row + v_idx * 16);
      }
    } else {
      for (int32_t h = lane; h < H_exp; h += 32) {
        partial += inter_row[h] * decode_fp8_e4m3fn(dw[h]);
      }
    }
    total_acc += w_prob * warp_reduce_sum(partial);
  }
  if (lane == 0) {
    out[static_cast<int64_t>(m) * D + d] = from_f32<scalar_t>(total_acc);
  }
}

template <typename scalar_t, bool HasQBias>
__global__ void moe_int8_gate_up_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ top_indices,
    const int8_t* __restrict__ gate_i8,
    const float* __restrict__ gate_sc,
    const float* __restrict__ gate_bi,
    const int8_t* __restrict__ up_i8,
    const float* __restrict__ up_sc,
    const float* __restrict__ up_bi,
    float* __restrict__ inter_out,
    int32_t M,
    int32_t top_k,
    int32_t H_exp,
    int32_t D,
    int32_t gs_in) {
  const int32_t h = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  const int32_t k_idx = blockIdx.z;
  if (m >= M || k_idx >= top_k || h >= H_exp) return;

  const int32_t exp_id = top_indices[m * top_k + k_idx];
  const int32_t ng_in = D / gs_in;
  const scalar_t* x_row = x + static_cast<int64_t>(m) * D;
  const int64_t row_idx = static_cast<int64_t>(exp_id) * H_exp + h;
  const int64_t w_off = row_idx * D;
  const int64_t g_off = row_idx * ng_in;
  const int8_t* gw = gate_i8 + w_off;
  const int8_t* uw = up_i8 + w_off;
  const float* gsc = gate_sc + g_off;
  const float* usc = up_sc + g_off;
  const float* gbi = HasQBias ? (gate_bi + g_off) : nullptr;
  const float* ubi = HasQBias ? (up_bi + g_off) : nullptr;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  if constexpr (!HasQBias) {
    if (ng_in == 1) {
      if ((D & 15) == 0 && is_aligned16(gw) && is_aligned16(uw) && is_aligned16(x_row)) {
        const int32_t num_vec = D >> 4;
        const uint4* gv = reinterpret_cast<const uint4*>(gw);
        const uint4* uv = reinterpret_cast<const uint4*>(uw);
        for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
          const scalar_t* xp = x_row + (v_idx << 4);
          g_acc += dot16_int8_vec128<scalar_t, false>(gv[v_idx], xp, 1.0f, 0.0f);
          u_acc += dot16_int8_vec128<scalar_t, false>(uv[v_idx], xp, 1.0f, 0.0f);
        }
      } else {
        for (int32_t d = lane; d < D; d += 32) {
          const float xv = to_f32(x_row[d]);
          g_acc += xv * static_cast<float>(gw[d]);
          u_acc += xv * static_cast<float>(uw[d]);
        }
      }
      g_acc = warp_reduce_sum(g_acc) * gsc[0];
      u_acc = warp_reduce_sum(u_acc) * usc[0];
      if (lane == 0) {
        const float silu_g = g_acc / (1.0f + __expf(-g_acc));
        inter_out[(static_cast<int64_t>(m) * top_k + k_idx) * H_exp + h] = silu_g * u_acc;
      }
      return;
    }
  }

  if ((D & 15) == 0 && (gs_in & 15) == 0 && is_aligned16(gw) && is_aligned16(uw) && is_aligned16(x_row)) {
    const int32_t num_vec = D >> 4;
    const uint4* gv = reinterpret_cast<const uint4*>(gw);
    const uint4* uv = reinterpret_cast<const uint4*>(uw);
    for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
      const int32_t d0 = v_idx << 4;
      const int32_t grp = d0 / gs_in;
      g_acc += dot16_int8_vec128<scalar_t, HasQBias>(
          gv[v_idx], x_row + d0, gsc[grp], HasQBias ? gbi[grp] : 0.0f);
      u_acc += dot16_int8_vec128<scalar_t, HasQBias>(
          uv[v_idx], x_row + d0, usc[grp], HasQBias ? ubi[grp] : 0.0f);
    }
  } else {
    for (int32_t d = lane; d < D; d += 32) {
      const int32_t grp = d / gs_in;
      const float xv = to_f32(x_row[d]);
      g_acc += xv * fmaf(static_cast<float>(gw[d]), gsc[grp], HasQBias ? gbi[grp] : 0.0f);
      u_acc += xv * fmaf(static_cast<float>(uw[d]), usc[grp], HasQBias ? ubi[grp] : 0.0f);
    }
  }
  g_acc = warp_reduce_sum(g_acc);
  u_acc = warp_reduce_sum(u_acc);
  if (lane == 0) {
    const float silu_g = g_acc / (1.0f + __expf(-g_acc));
    inter_out[(static_cast<int64_t>(m) * top_k + k_idx) * H_exp + h] = silu_g * u_acc;
  }
}

template <typename scalar_t, bool HasQBias>
__global__ void moe_int8_down_reduce_kernel(
    const float* __restrict__ inter_in,
    const int32_t* __restrict__ top_indices,
    const float* __restrict__ top_weights,
    const int8_t* __restrict__ down_i8,
    const float* __restrict__ down_sc,
    const float* __restrict__ down_bi,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t top_k,
    int32_t D,
    int32_t H_exp,
    int32_t gs_hid) {
  const int32_t d = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || d >= D) return;

  const int32_t ng_hid = H_exp / gs_hid;
  float total_acc = 0.0f;
  for (int32_t k_idx = 0; k_idx < top_k; ++k_idx) {
    const int32_t exp_id = top_indices[m * top_k + k_idx];
    const int64_t row_idx = static_cast<int64_t>(exp_id) * D + d;
    const float* inter_row = inter_in + (static_cast<int64_t>(m) * top_k + k_idx) * H_exp;
    const int8_t* dw = down_i8 + row_idx * H_exp;
    const float* dsc = down_sc + row_idx * ng_hid;
    const float* dbi = HasQBias ? (down_bi + row_idx * ng_hid) : nullptr;

    if constexpr (!HasQBias) {
      if (ng_hid == 1) {
        float partial = 0.0f;
        if ((H_exp & 15) == 0 && is_aligned16(dw) && is_aligned16(inter_row)) {
          const int32_t num_vec = H_exp >> 4;
          const uint4* dv = reinterpret_cast<const uint4*>(dw);
          for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
            partial += dot16_int8_vec128<float, false>(dv[v_idx], inter_row + (v_idx << 4), 1.0f, 0.0f);
          }
        } else {
          for (int32_t h = lane; h < H_exp; h += 32) {
            partial += inter_row[h] * static_cast<float>(dw[h]);
          }
        }
        total_acc += (top_weights[m * top_k + k_idx] * dsc[0]) * warp_reduce_sum(partial);
        continue;
      }
    }

    float partial = 0.0f;
    if ((H_exp & 15) == 0 && (gs_hid & 15) == 0 && is_aligned16(dw) && is_aligned16(inter_row)) {
      const int32_t num_vec = H_exp >> 4;
      const uint4* dv = reinterpret_cast<const uint4*>(dw);
      for (int32_t v_idx = lane; v_idx < num_vec; v_idx += 32) {
        const int32_t h0 = v_idx << 4;
        const int32_t grp = h0 / gs_hid;
        partial += dot16_int8_vec128<float, HasQBias>(
            dv[v_idx], inter_row + h0, dsc[grp], HasQBias ? dbi[grp] : 0.0f);
      }
    } else {
      for (int32_t h = lane; h < H_exp; h += 32) {
        const int32_t grp = h / gs_hid;
        partial += inter_row[h] * fmaf(static_cast<float>(dw[h]), dsc[grp], HasQBias ? dbi[grp] : 0.0f);
      }
    }
    total_acc += top_weights[m * top_k + k_idx] * warp_reduce_sum(partial);
  }
  if (lane == 0) {
    out[static_cast<int64_t>(m) * D + d] = from_f32<scalar_t>(total_acc);
  }
}

template <typename scalar_t>
__global__ void moe_bf16_gate_up_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ top_indices,
    const scalar_t* __restrict__ gate_w,
    const scalar_t* __restrict__ up_w,
    float* __restrict__ inter_out,
    int32_t M,
    int32_t top_k,
    int32_t H_exp,
    int32_t D) {
  const int32_t h = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  const int32_t k_idx = blockIdx.z;
  if (m >= M || k_idx >= top_k || h >= H_exp) return;

  const int32_t exp_id = top_indices[m * top_k + k_idx];
  const scalar_t* x_row = x + static_cast<int64_t>(m) * D;
  const int64_t w_off = (static_cast<int64_t>(exp_id) * H_exp + h) * D;
  const scalar_t* gw = gate_w + w_off;
  const scalar_t* uw = up_w + w_off;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (int32_t d = lane; d < D; d += 32) {
    const float xv = to_f32(x_row[d]);
    g_acc += xv * to_f32(gw[d]);
    u_acc += xv * to_f32(uw[d]);
  }
  g_acc = warp_reduce_sum(g_acc);
  u_acc = warp_reduce_sum(u_acc);
  if (lane == 0) {
    const float silu_g = g_acc / (1.0f + __expf(-g_acc));
    inter_out[(static_cast<int64_t>(m) * top_k + k_idx) * H_exp + h] = silu_g * u_acc;
  }
}

template <typename scalar_t>
__global__ void moe_bf16_down_reduce_kernel(
    const float* __restrict__ inter_in,
    const int32_t* __restrict__ top_indices,
    const float* __restrict__ top_weights,
    const scalar_t* __restrict__ down_w,
    scalar_t* __restrict__ out,
    int32_t M,
    int32_t top_k,
    int32_t D,
    int32_t H_exp) {
  const int32_t d = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t m = blockIdx.y;
  if (m >= M || d >= D) return;

  float total_acc = 0.0f;
  for (int32_t k_idx = 0; k_idx < top_k; ++k_idx) {
    const int32_t exp_id = top_indices[m * top_k + k_idx];
    const float w_prob = top_weights[m * top_k + k_idx];
    const float* inter_row = inter_in + (static_cast<int64_t>(m) * top_k + k_idx) * H_exp;
    const scalar_t* dw = down_w + (static_cast<int64_t>(exp_id) * D + d) * H_exp;

    float partial = 0.0f;
    for (int32_t h = lane; h < H_exp; h += 32) {
      partial += inter_row[h] * to_f32(dw[h]);
    }
    total_acc += w_prob * warp_reduce_sum(partial);
  }
  if (lane == 0) {
    out[static_cast<int64_t>(m) * D + d] = from_f32<scalar_t>(total_acc);
  }
}

enum class MoeWeightFormat : int32_t {
  kInt4PackedZero = 0,
  kFp8 = 1,
  kBf16 = 2,
  kInt4FloatZero = 3,
  kInt8 = 4,
};

// On-device expert histogram, prefix sum, token-expert pair permutation, and 64-row CTA tile builder
// (100% synchronization-free for CUDAGraph capture).
__global__ void moe_build_expert_tiles_kernel(
    const int32_t* __restrict__ top_indices,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ out_num_tiles,
    int32_t total_pairs,
    int32_t num_experts) {
  extern __shared__ int32_t s_buf[];
  int32_t* s_counts = s_buf;
  int32_t* s_offsets = s_buf + num_experts;
  int32_t* s_cursors = s_buf + 2 * num_experts + 1;

  const int32_t tid = threadIdx.x;
  for (int32_t e = tid; e < num_experts; e += blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (int32_t p = tid; p < total_pairs; p += blockDim.x) {
    const int32_t exp_id = top_indices[p];
    if (exp_id >= 0 && exp_id < num_experts) {
      atomicAdd(&s_counts[exp_id], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t running = 0;
    int32_t t_idx = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      s_offsets[e] = running;
      s_cursors[e] = running;
      for (int32_t r = 0; r < cnt; r += 64) {
        tile_expert[t_idx] = e;
        tile_start[t_idx] = running + r;
        tile_count[t_idx] = min(64, cnt - r);
        ++t_idx;
      }
      running += cnt;
    }
    s_offsets[num_experts] = running;
    out_num_tiles[0] = t_idx;
  }
  __syncthreads();

  for (int32_t p = tid; p < total_pairs; p += blockDim.x) {
    const int32_t exp_id = top_indices[p];
    if (exp_id >= 0 && exp_id < num_experts) {
      const int32_t dst = atomicAdd(&s_cursors[exp_id], 1);
      sorted_pair_ids[dst] = p;
    }
  }
}

union alignas(16) SmemMoeGateUpTile {
  struct {
    alignas(16) __nv_bfloat16 A[64][40];
    alignas(16) __nv_bfloat16 Bg[64][40];
    alignas(16) __nv_bfloat16 Bu[64][40];
  } ab;
  float C[64][68];
};

union alignas(16) SmemMoeDownTile {
  struct {
    alignas(16) __nv_bfloat16 A[64][40];
    alignas(16) __nv_bfloat16 B[64][40];
  } ab;
  float C[64][68];
};

template <MoeWeightFormat Fmt>
__device__ __forceinline__ void load_moe_weight_row8(
    __nv_bfloat16* dst_smem8,
    const void* raw_w,
    const void* raw_sc,
    const void* raw_zr,
    int32_t exp_id,
    int32_t out_row,
    int32_t out_rows,
    int32_t gk0,
    int32_t K,
    int32_t group_size) {
  if constexpr (Fmt == MoeWeightFormat::kInt4PackedZero || Fmt == MoeWeightFormat::kInt4FloatZero) {
    using zero_t = std::conditional_t<Fmt == MoeWeightFormat::kInt4PackedZero, uint8_t, __nv_bfloat16>;
    const int32_t half_K = K / 2;
    const int32_t num_groups = K / group_size;
    const int32_t zr_stride = int4_zero_row_stride<zero_t>(num_groups);
    const int64_t row_idx = static_cast<int64_t>(exp_id) * out_rows + out_row;
    const uint8_t* qw_row = static_cast<const uint8_t*>(raw_w) + row_idx * half_K;
    const __nv_bfloat16* sc_row = static_cast<const __nv_bfloat16*>(raw_sc) + row_idx * num_groups;
    const zero_t* zr_row = static_cast<const zero_t*>(raw_zr) + row_idx * zr_stride;
    if ((gk0 + 7) < K && (group_size & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(qw_row + (gk0 >> 1)) & 3u) == 0u)) {
      const uint32_t pk4 = *reinterpret_cast<const uint32_t*>(qw_row + (gk0 >> 1));
      const int32_t grp = gk0 / group_size;
      const float sc = __bfloat162float(sc_row[grp]);
      const float neg_zr_sc = -load_int4_zero(zr_row, grp) * sc;
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float q0 = static_cast<float>((pk4 >> (i * 4)) & 0xFu);
        const float q1 = static_cast<float>((pk4 >> ((i + 1) * 4)) & 0xFu);
        *reinterpret_cast<__nv_bfloat162*>(dst_smem8 + i) =
            __floats2bfloat162_rn(fmaf(q0, sc, neg_zr_sc), fmaf(q1, sc, neg_zr_sc));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int32_t kc = gk0 + i;
        if (kc < K) {
          const uint8_t pk = qw_row[kc >> 1];
          const int32_t grp = kc / group_size;
          const float sc = __bfloat162float(sc_row[grp]);
          const float zr = load_int4_zero(zr_row, grp);
          dst_smem8[i] = __float2bfloat16((static_cast<float>(pk & 0xFu) - zr) * sc);
          dst_smem8[i + 1] = __float2bfloat16((static_cast<float>((pk >> 4) & 0xFu) - zr) * sc);
        } else {
          dst_smem8[i] = __float2bfloat16(0.0f);
          dst_smem8[i + 1] = __float2bfloat16(0.0f);
        }
      }
    }
  } else if constexpr (Fmt == MoeWeightFormat::kFp8) {
    const int64_t row_idx = static_cast<int64_t>(exp_id) * out_rows + out_row;
    const uint8_t* w_row = static_cast<const uint8_t*>(raw_w) + row_idx * K;
    const float sc = static_cast<const float*>(raw_sc)[row_idx];
    if ((gk0 + 7) < K && ((reinterpret_cast<uintptr_t>(w_row + gk0) & 7u) == 0u)) {
      const uint2 v8 = *reinterpret_cast<const uint2*>(w_row + gk0);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst_smem8[i] = __float2bfloat16(
            decode_fp8_e4m3fn(static_cast<uint8_t>((v8.x >> (i * 8)) & 0xFFu)) * sc);
        dst_smem8[4 + i] = __float2bfloat16(
            decode_fp8_e4m3fn(static_cast<uint8_t>((v8.y >> (i * 8)) & 0xFFu)) * sc);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        dst_smem8[i] = ((gk0 + i) < K)
                           ? __float2bfloat16(decode_fp8_e4m3fn(w_row[gk0 + i]) * sc)
                           : __float2bfloat16(0.0f);
      }
    }
  } else if constexpr (Fmt == MoeWeightFormat::kInt8) {
    const int32_t num_groups = K / group_size;
    const int64_t row_idx = static_cast<int64_t>(exp_id) * out_rows + out_row;
    const int8_t* w_row = static_cast<const int8_t*>(raw_w) + row_idx * K;
    const float* sc_row = static_cast<const float*>(raw_sc) + row_idx * num_groups;
    const float* bi_row =
        raw_zr ? (static_cast<const float*>(raw_zr) + row_idx * num_groups) : nullptr;
    if ((gk0 + 7) < K && (group_size & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(w_row + gk0) & 7u) == 0u)) {
      const uint2 v8 = *reinterpret_cast<const uint2*>(w_row + gk0);
      float q_lo[4], q_hi[4];
      unpack_int8x4_f32(v8.x, q_lo);
      unpack_int8x4_f32(v8.y, q_hi);
      const int32_t grp = gk0 / group_size;
      const float sc = sc_row[grp];
      const float bi = bi_row ? bi_row[grp] : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(dst_smem8) =
          __floats2bfloat162_rn(fmaf(q_lo[0], sc, bi), fmaf(q_lo[1], sc, bi));
      *reinterpret_cast<__nv_bfloat162*>(dst_smem8 + 2) =
          __floats2bfloat162_rn(fmaf(q_lo[2], sc, bi), fmaf(q_lo[3], sc, bi));
      *reinterpret_cast<__nv_bfloat162*>(dst_smem8 + 4) =
          __floats2bfloat162_rn(fmaf(q_hi[0], sc, bi), fmaf(q_hi[1], sc, bi));
      *reinterpret_cast<__nv_bfloat162*>(dst_smem8 + 6) =
          __floats2bfloat162_rn(fmaf(q_hi[2], sc, bi), fmaf(q_hi[3], sc, bi));
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int32_t kc = gk0 + i;
        if (kc < K) {
          const int32_t grp = kc / group_size;
          dst_smem8[i] = __float2bfloat16(
              fmaf(static_cast<float>(w_row[kc]), sc_row[grp], bi_row ? bi_row[grp] : 0.0f));
        } else {
          dst_smem8[i] = __float2bfloat16(0.0f);
        }
      }
    }
  } else {
    const int64_t row_idx = static_cast<int64_t>(exp_id) * out_rows + out_row;
    const __nv_bfloat16* w_row = static_cast<const __nv_bfloat16*>(raw_w) + row_idx * K;
    if ((gk0 + 7) < K && is_aligned16(w_row + gk0)) {
      *reinterpret_cast<uint4*>(dst_smem8) = *reinterpret_cast<const uint4*>(w_row + gk0);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        dst_smem8[i] = ((gk0 + i) < K) ? w_row[gk0 + i] : __float2bfloat16(0.0f);
      }
    }
  }
}

template <MoeWeightFormat Fmt>
__global__ void moe_grouped_wmma_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start_arr,
    const int32_t* __restrict__ tile_count_arr,
    const int32_t* __restrict__ num_tiles_ptr,
    const void* __restrict__ gate_w,
    const void* __restrict__ gate_sc,
    const void* __restrict__ gate_zr,
    const void* __restrict__ up_w,
    const void* __restrict__ up_sc,
    const void* __restrict__ up_zr,
    __nv_bfloat16* __restrict__ inter_sorted,
    int32_t top_k,
    int32_t H_exp,
    int32_t D,
    int32_t gs_in) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  const int32_t tile_idx = blockIdx.y;
  if (tile_idx >= num_tiles_ptr[0]) return;

  __shared__ SmemMoeGateUpTile smem;
  const int32_t exp_id = tile_expert[tile_idx];
  const int32_t tile_start = tile_start_arr[tile_idx];
  const int32_t tile_cnt = tile_count_arr[tile_idx];

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 32;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_n = blockIdx.x * 64;
  const int32_t load_r = tid >> 2;
  const int32_t load_c0 = (tid & 3) * 8;
  const int32_t tok_id =
      (load_r < tile_cnt) ? (sorted_pair_ids[tile_start + load_r] / top_k) : -1;
  const int32_t gn = block_n + load_r;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g[2];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_u[2];
  wmma::fill_fragment(acc_g[0], 0.0f);
  wmma::fill_fragment(acc_g[1], 0.0f);
  wmma::fill_fragment(acc_u[0], 0.0f);
  wmma::fill_fragment(acc_u[1], 0.0f);

  for (int32_t k_tile = 0; k_tile < D; k_tile += 32) {
    const int32_t gk0 = k_tile + load_c0;
    if (tok_id >= 0 && (gk0 + 7) < D && is_aligned16(x + static_cast<int64_t>(tok_id) * D + gk0)) {
      *reinterpret_cast<uint4*>(&smem.ab.A[load_r][load_c0]) =
          *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok_id) * D + gk0);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem.ab.A[load_r][load_c0 + i] =
            (tok_id >= 0 && (gk0 + i) < D) ? x[static_cast<int64_t>(tok_id) * D + gk0 + i]
                                           : __float2bfloat16(0.0f);
      }
    }

    if (gn < H_exp) {
      load_moe_weight_row8<Fmt>(
          &smem.ab.Bg[load_r][load_c0], gate_w, gate_sc, gate_zr, exp_id, gn, H_exp, gk0, D, gs_in);
      load_moe_weight_row8<Fmt>(
          &smem.ab.Bu[load_r][load_c0], up_w, up_sc, up_zr, exp_id, gn, H_exp, gk0, D, gs_in);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.ab.Bg[load_r][load_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(&smem.ab.Bu[load_r][load_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 32; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bg_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bu_frag;
      wmma::load_matrix_sync(a_frag[0], &smem.ab.A[warp_m][k_sub], 40);
      wmma::load_matrix_sync(a_frag[1], &smem.ab.A[warp_m + 16][k_sub], 40);
      wmma::load_matrix_sync(bg_frag, &smem.ab.Bg[warp_n][k_sub], 40);
      wmma::load_matrix_sync(bu_frag, &smem.ab.Bu[warp_n][k_sub], 40);
      wmma::mma_sync(acc_g[0], a_frag[0], bg_frag, acc_g[0]);
      wmma::mma_sync(acc_g[1], a_frag[1], bg_frag, acc_g[1]);
      wmma::mma_sync(acc_u[0], a_frag[0], bu_frag, acc_u[0]);
      wmma::mma_sync(acc_u[1], a_frag[1], bu_frag, acc_u[1]);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc_g[0], 68, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m + 16][warp_n], acc_g[1], 68, wmma::mem_row_major);
  __syncthreads();

  float g_reg[16];
  #pragma unroll
  for (int e = 0; e < 16; ++e) {
    const int32_t idx = tid + e * 256;
    g_reg[e] = smem.C[idx >> 6][idx & 63];
  }
  __syncthreads();

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc_u[0], 68, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m + 16][warp_n], acc_u[1], 68, wmma::mem_row_major);
  __syncthreads();

  #pragma unroll
  for (int e = 0; e < 16; ++e) {
    const int32_t idx = tid + e * 256;
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gn_out = block_n + ln;
    if (lm < tile_cnt && gn_out < H_exp) {
      const float g = g_reg[e];
      const float u = smem.C[lm][ln];
      inter_sorted[static_cast<int64_t>(tile_start + lm) * H_exp + gn_out] =
          __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
  }
#else
  __trap();
#endif
}

template <MoeWeightFormat Fmt>
__global__ void moe_grouped_wmma_down_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const int32_t* __restrict__ sorted_pair_ids,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start_arr,
    const int32_t* __restrict__ tile_count_arr,
    const int32_t* __restrict__ num_tiles_ptr,
    const void* __restrict__ down_w,
    const void* __restrict__ down_sc,
    const void* __restrict__ down_zr,
    float* __restrict__ pair_out,
    int32_t D,
    int32_t H_exp,
    int32_t gs_hid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace nvcuda;
  const int32_t tile_idx = blockIdx.y;
  if (tile_idx >= num_tiles_ptr[0]) return;

  __shared__ SmemMoeDownTile smem;
  const int32_t exp_id = tile_expert[tile_idx];
  const int32_t tile_start = tile_start_arr[tile_idx];
  const int32_t tile_cnt = tile_count_arr[tile_idx];

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = (warp_id >> 2) * 32;
  const int32_t warp_n = (warp_id & 3) * 16;
  const int32_t block_n = blockIdx.x * 64;
  const int32_t load_r = tid >> 2;
  const int32_t load_c0 = (tid & 3) * 8;
  const int32_t gd = block_n + load_r;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);

  for (int32_t h_tile = 0; h_tile < H_exp; h_tile += 32) {
    const int32_t gh0 = h_tile + load_c0;
    const __nv_bfloat16* inter_ptr =
        inter_sorted + static_cast<int64_t>(tile_start + load_r) * H_exp + gh0;
    if (load_r < tile_cnt && (gh0 + 7) < H_exp && is_aligned16(inter_ptr)) {
      *reinterpret_cast<uint4*>(&smem.ab.A[load_r][load_c0]) =
          *reinterpret_cast<const uint4*>(inter_ptr);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem.ab.A[load_r][load_c0 + i] =
            (load_r < tile_cnt && (gh0 + i) < H_exp)
                ? inter_sorted[static_cast<int64_t>(tile_start + load_r) * H_exp + gh0 + i]
                : __float2bfloat16(0.0f);
      }
    }

    if (gd < D) {
      load_moe_weight_row8<Fmt>(
          &smem.ab.B[load_r][load_c0], down_w, down_sc, down_zr, exp_id, gd, D, gh0, H_exp, gs_hid);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&smem.ab.B[load_r][load_c0 + i]) =
            __floats2bfloat162_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int h_sub = 0; h_sub < 32; h_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag[0], &smem.ab.A[warp_m][h_sub], 40);
      wmma::load_matrix_sync(a_frag[1], &smem.ab.A[warp_m + 16][h_sub], 40);
      wmma::load_matrix_sync(b_frag, &smem.ab.B[warp_n][h_sub], 40);
      wmma::mma_sync(acc[0], a_frag[0], b_frag, acc[0]);
      wmma::mma_sync(acc[1], a_frag[1], b_frag, acc[1]);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[warp_m][warp_n], acc[0], 68, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m + 16][warp_n], acc[1], 68, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 64 * 64; idx += 256) {
    const int32_t lm = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gd_out = block_n + ln;
    if (lm < tile_cnt && gd_out < D) {
      const int32_t pair_id = sorted_pair_ids[tile_start + lm];
      pair_out[static_cast<int64_t>(pair_id) * D + gd_out] =
          smem.C[lm][ln] * top_weights[pair_id];
    }
  }
#else
  __trap();
#endif
}

__global__ void moe_combine_topk_bf16_kernel(
    const float* __restrict__ pair_out,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t top_k,
    int32_t D) {
  const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t m = blockIdx.y;
  if (m >= M || d >= D) return;
  float sum = 0.0f;
  const int64_t base_p = static_cast<int64_t>(m) * top_k;
  for (int32_t k = 0; k < top_k; ++k) {
    sum += pair_out[(base_p + k) * D + d];
  }
  out[static_cast<int64_t>(m) * D + d] = __float2bfloat16(sum);
}

template <MoeWeightFormat Fmt>
void launch_moe_sorted_wmma_bf16(
    const torch::Tensor& x_2d,
    const torch::Tensor& idx_c,
    const torch::Tensor& wts_f32,
    const void* gate_w,
    const void* gate_sc,
    const void* gate_zr,
    const void* up_w,
    const void* up_sc,
    const void* up_zr,
    const void* down_w,
    const void* down_sc,
    const void* down_zr,
    torch::Tensor& out_2d,
    int32_t M,
    int32_t top_k,
    int32_t num_experts,
    int32_t H_exp,
    int32_t D,
    int32_t gs_in,
    int32_t gs_hid,
    cudaStream_t stream) {
  const int32_t total_pairs = M * top_k;
  const int32_t max_tiles = (total_pairs / 64) + std::min<int32_t>(total_pairs, num_experts) + 1;
  const auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(x_2d.device());
  const auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(x_2d.device());
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(x_2d.device());

  auto sorted_pair_ids = torch::empty({total_pairs}, i32_opts);
  auto tile_expert = torch::empty({max_tiles}, i32_opts);
  auto tile_start = torch::empty({max_tiles}, i32_opts);
  auto tile_count = torch::empty({max_tiles}, i32_opts);
  auto d_num_tiles = torch::empty({1}, i32_opts);
  auto inter_sorted = torch::empty({total_pairs, H_exp}, bf16_opts);
  auto pair_out = torch::zeros({total_pairs, D}, f32_opts);

  const size_t build_smem = static_cast<size_t>(3 * num_experts + 1) * sizeof(int32_t);
  moe_build_expert_tiles_kernel<<<1, 256, build_smem, stream>>>(
      idx_c.data_ptr<int32_t>(),
      sorted_pair_ids.data_ptr<int32_t>(),
      tile_expert.data_ptr<int32_t>(),
      tile_start.data_ptr<int32_t>(),
      tile_count.data_ptr<int32_t>(),
      d_num_tiles.data_ptr<int32_t>(),
      total_pairs,
      num_experts);

  dim3 block_wmma(256);
  dim3 grid_gu((H_exp + 63) / 64, max_tiles);
  moe_grouped_wmma_gate_up_kernel<Fmt><<<grid_gu, block_wmma, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
      sorted_pair_ids.data_ptr<int32_t>(),
      tile_expert.data_ptr<int32_t>(),
      tile_start.data_ptr<int32_t>(),
      tile_count.data_ptr<int32_t>(),
      d_num_tiles.data_ptr<int32_t>(),
      gate_w,
      gate_sc,
      gate_zr,
      up_w,
      up_sc,
      up_zr,
      reinterpret_cast<__nv_bfloat16*>(inter_sorted.data_ptr<at::BFloat16>()),
      top_k,
      H_exp,
      D,
      gs_in);

  dim3 grid_dn((D + 63) / 64, max_tiles);
  moe_grouped_wmma_down_kernel<Fmt><<<grid_dn, block_wmma, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(inter_sorted.data_ptr<at::BFloat16>()),
      sorted_pair_ids.data_ptr<int32_t>(),
      wts_f32.data_ptr<float>(),
      tile_expert.data_ptr<int32_t>(),
      tile_start.data_ptr<int32_t>(),
      tile_count.data_ptr<int32_t>(),
      d_num_tiles.data_ptr<int32_t>(),
      down_w,
      down_sc,
      down_zr,
      pair_out.data_ptr<float>(),
      D,
      H_exp,
      gs_hid);

  dim3 block_comb(256);
  dim3 grid_comb((D + 255) / 256, M);
  moe_combine_topk_bf16_kernel<<<grid_comb, block_comb, 0, stream>>>(
      pair_out.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
      M,
      top_k,
      D);
}

__device__ __forceinline__ float splitmix_uniform01(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  // Map to (1e-7, 1 - 1e-7)
  const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
  return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

template <typename scalar_t>
__global__ void device_gumbel_sample_kernel(
    const scalar_t* __restrict__ logits,
    const int64_t* __restrict__ rng_state,
    const float* __restrict__ temp_vec,
    int32_t* __restrict__ sampled_ids,
    int32_t batch_size,
    int32_t vocab_size,
    float scalar_temperature,
    uint64_t step_salt) {
  const int32_t b = blockIdx.x;
  if (b >= batch_size) return;

  __shared__ float s_vals[256];
  __shared__ int32_t s_idxs[256];

  const int32_t tid = threadIdx.x;
  const uint64_t seed = static_cast<uint64_t>(rng_state[b]) ^ (step_salt * 0xD1B54A32D192ED03ULL);
  const scalar_t* row = logits + static_cast<int64_t>(b) * vocab_size;
  const float temperature = (temp_vec != nullptr) ? temp_vec[b] : scalar_temperature;

  float best_val = -1e30f;
  int32_t best_idx = 0;
  const bool greedy = (temperature <= 1e-5f);
  const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

  for (int32_t v = tid; v < vocab_size; v += blockDim.x) {
    float score = to_f32(row[v]) * inv_temp;
    if (!greedy) {
      const float u = splitmix_uniform01(seed, static_cast<uint64_t>(v));
      score -= __logf(-__logf(u));
    }
    if (score > best_val) {
      best_val = score;
      best_idx = v;
    }
  }

  s_vals[tid] = best_val;
  s_idxs[tid] = best_idx;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_vals[tid + stride] > s_vals[tid]) {
        s_vals[tid] = s_vals[tid + stride];
        s_idxs[tid] = s_idxs[tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    sampled_ids[b] = s_idxs[0];
  }
}

inline bool should_use_sorted_moe_wmma(int32_t M, int32_t top_k, int32_t num_experts) {
  return M > 2 &&
         (static_cast<int64_t>(M) * top_k >= static_cast<int64_t>(std::max<int32_t>(1, num_experts)));
}

template <typename scalar_t>
__global__ void prefill_q_rope_transpose_kernel(
    const scalar_t* __restrict__ q,
    const int64_t* __restrict__ t_now_ns,
    const int32_t* __restrict__ q_spatial,
    bool has_q_sp,
    int32_t t_per_b,
    scalar_t* __restrict__ q_t_out,
    int32_t q_len,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    float time_scale_hz,
    bool rope_half_split,
    int32_t rope_interleaved,
    bool rope_temporal_all_axes) {
  const int32_t q_idx = blockIdx.x;
  const int32_t qh = blockIdx.y;
  if (q_idx >= q_len || qh >= num_q_heads) return;

  const int32_t num_pairs = head_dim / 2;
  const int64_t t_ref = t_now_ns[0];
  const int64_t q_t_ns = (t_per_b == q_len) ? t_now_ns[q_idx] : t_ref;
  const float q_units = static_cast<float>(q_t_ns - t_ref) * (1e-9f * time_scale_hz);
  const int32_t q_h_coord = has_q_sp ? q_spatial[q_idx * 2] : 0;
  const int32_t q_w_coord = has_q_sp ? q_spatial[q_idx * 2 + 1] : 0;

  const int64_t src_base = (static_cast<int64_t>(q_idx) * num_q_heads + qh) * head_dim;
  const int64_t dst_base = (static_cast<int64_t>(qh) * q_len + q_idx) * head_dim;

  for (int32_t pair = threadIdx.x; pair < num_pairs; pair += blockDim.x) {
    const int32_t d0 = rope_half_split ? pair : (pair * 2);
    const int32_t d1 = rope_half_split ? (pair + num_pairs) : (pair * 2 + 1);
    float x0 = to_f32(q[src_base + d0]);
    float x1 = to_f32(q[src_base + d1]);

    const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
    const bool is_t = rope_temporal_all_axes ? (axis >= 0) : (axis == 0);
    const bool has_sp_axis = has_q_sp && (axis == 1 || axis == 2);
    if (is_t || has_sp_axis) {
      const float inv_f =
          powf(rope_base, -static_cast<float>(pair) / static_cast<float>(num_pairs));
      float ang = 0.0f;
      if (has_sp_axis) {
        ang += static_cast<float>((axis == 1) ? q_h_coord : q_w_coord) * inv_f;
      }
      if (is_t) {
        ang += q_units * inv_f;
      }
      float s, c;
      __sincosf(ang, &s, &c);
      const float rx0 = x0 * c - x1 * s;
      const float rx1 = x0 * s + x1 * c;
      x0 = rx0;
      x1 = rx1;
    }

    q_t_out[dst_base + d0] = from_f32<scalar_t>(x0);
    q_t_out[dst_base + d1] = from_f32<scalar_t>(x1);
  }
}

template <typename scalar_t>
__global__ void prefill_kv_gather_rope_gqa_kernel(
    const scalar_t* __restrict__ k_pool,
    const scalar_t* __restrict__ v_pool,
    const int64_t* __restrict__ pool_t_obs_ns,
    const int32_t* __restrict__ page_table,
    const int64_t* __restrict__ t_now_ns,
    scalar_t* __restrict__ k_t_out,
    scalar_t* __restrict__ v_t_out,
    int32_t s_active,
    int32_t s_pad,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    float time_scale_hz,
    bool rope_half_split,
    int32_t rope_interleaved,
    bool rope_temporal_all_axes) {
  const int32_t s_idx = blockIdx.x;
  const int32_t kvh = blockIdx.y;
  if (s_idx >= s_pad || kvh >= num_kv_heads) return;

  const int32_t num_pairs = head_dim / 2;
  const int32_t group_size = num_q_heads / num_kv_heads;

  int32_t phys_slot = -1;
  int64_t obs_raw = std::numeric_limits<int64_t>::min();
  if (s_idx < s_active) {
    const int32_t pid = page_table[s_idx / page_size];
    if (pid >= 0) {
      phys_slot = pid * page_size + (s_idx % page_size);
      obs_raw = pool_t_obs_ns[phys_slot];
    }
  }
  const bool valid_slot =
      (phys_slot >= 0) && (obs_raw != std::numeric_limits<int64_t>::min());
  const float k_units = valid_slot
                            ? (static_cast<float>(obs_raw - t_now_ns[0]) * (1e-9f * time_scale_hz))
                            : 0.0f;

  for (int32_t pair = threadIdx.x; pair < num_pairs; pair += blockDim.x) {
    const int32_t d0 = rope_half_split ? pair : (pair * 2);
    const int32_t d1 = rope_half_split ? (pair + num_pairs) : (pair * 2 + 1);
    float k0 = 0.0f;
    float k1 = 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;

    if (valid_slot) {
      const int64_t src_base = (static_cast<int64_t>(phys_slot) * num_kv_heads + kvh) * head_dim;
      k0 = to_f32(k_pool[src_base + d0]);
      k1 = to_f32(k_pool[src_base + d1]);
      v0 = to_f32(v_pool[src_base + d0]);
      v1 = to_f32(v_pool[src_base + d1]);

      const int32_t axis = rope_pair_axis(pair, t_pairs, h_pairs, w_pairs, rope_interleaved);
      const bool is_t = rope_temporal_all_axes ? (axis >= 0) : (axis == 0);
      if (is_t) {
        const float inv_f =
            powf(rope_base, -static_cast<float>(pair) / static_cast<float>(num_pairs));
        float s, c;
        __sincosf(k_units * inv_f, &s, &c);
        const float rk0 = k0 * c - k1 * s;
        const float rk1 = k0 * s + k1 * c;
        k0 = rk0;
        k1 = rk1;
      }
    }

    const scalar_t sk0 = from_f32<scalar_t>(k0);
    const scalar_t sk1 = from_f32<scalar_t>(k1);
    const scalar_t sv0 = from_f32<scalar_t>(v0);
    const scalar_t sv1 = from_f32<scalar_t>(v1);

    for (int32_t g = 0; g < group_size; ++g) {
      const int64_t dst_base =
          (static_cast<int64_t>(kvh * group_size + g) * s_pad + s_idx) * head_dim;
      k_t_out[dst_base + d0] = sk0;
      k_t_out[dst_base + d1] = sk1;
      v_t_out[dst_base + d0] = sv0;
      v_t_out[dst_base + d1] = sv1;
    }
  }
}

template <typename scalar_t>
__global__ void prefill_build_mask_kernel(
    const int64_t* __restrict__ pool_t_obs_ns,
    const int32_t* __restrict__ pool_causal_rank,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ q_valid_lens,
    const int64_t* __restrict__ t_now_ns,
    const int32_t* __restrict__ q_causal_ranks,
    bool has_q_rk,
    int32_t t_per_b,
    scalar_t* __restrict__ attn_mask,
    uint8_t* __restrict__ row_has_any,
    int32_t q_len,
    int32_t s_active,
    int32_t s_pad,
    int32_t page_size,
    bool causal_tail) {
  const int32_t q_idx = blockIdx.x;
  if (q_idx >= q_len) return;

  const int32_t tid = threadIdx.x;
  const int32_t tot_kv = seq_lens[0];
  const int32_t q_val = q_valid_lens[0];
  const bool row_active = (q_idx < q_val) && (tot_kv > 0);
  const int64_t q_t_ns = (t_per_b == q_len) ? t_now_ns[q_idx] : t_now_ns[0];
  const int32_t q_rk = has_q_rk ? q_causal_ranks[q_idx] : 0;

  auto is_col_valid = [&](int32_t s_idx) -> bool {
    if (!row_active || s_idx >= s_active || s_idx >= tot_kv) return false;
    if (causal_tail && s_idx > (tot_kv - q_val + q_idx)) return false;
    const int32_t pid = page_table[s_idx / page_size];
    if (pid < 0) return false;
    const int32_t phys_slot = pid * page_size + (s_idx % page_size);
    const int64_t obs_raw = pool_t_obs_ns[phys_slot];
    if (obs_raw == std::numeric_limits<int64_t>::min()) return false;
    if (has_q_rk && pool_causal_rank != nullptr) {
      const int32_t k_rk = pool_causal_rank[phys_slot];
      if (!((obs_raw < q_t_ns) || (obs_raw == q_t_ns && k_rk <= q_rk))) return false;
    }
    return true;
  };

  int local_any = 0;
  for (int32_t s_idx = tid; s_idx < s_active; s_idx += blockDim.x) {
    if (is_col_valid(s_idx)) {
      local_any = 1;
      break;
    }
  }
  const int row_any = __syncthreads_or(local_any);
  if (tid == 0) {
    row_has_any[q_idx] = static_cast<uint8_t>(row_any ? 1 : 0);
  }

  const scalar_t zero_v = from_f32<scalar_t>(0.0f);
  const scalar_t neg_inf_v = from_f32<scalar_t>(-1e9f);
  scalar_t* mask_row = attn_mask + static_cast<int64_t>(q_idx) * s_pad;
  for (int32_t s_idx = tid; s_idx < s_pad; s_idx += blockDim.x) {
    const bool ok = (s_idx < s_active) && is_col_valid(s_idx);
    const bool safe_ok = ok || (!row_any && s_idx == 0);
    mask_row[s_idx] = safe_ok ? zero_v : neg_inf_v;
  }
}

template <typename scalar_t>
__global__ void prefill_zero_inactive_rows_kernel(
    scalar_t* __restrict__ out,
    const uint8_t* __restrict__ row_has_any,
    int32_t q_len,
    int32_t row_elems) {
  const int32_t q_idx = blockIdx.x;
  if (q_idx >= q_len || row_has_any[q_idx] != 0) return;
  for (int32_t col = threadIdx.x; col < row_elems; col += blockDim.x) {
    out[static_cast<int64_t>(q_idx) * row_elems + col] = from_f32<scalar_t>(0.0f);
  }
}

}  // namespace

void write_paged_kv(
    const torch::Tensor& k_in,
    const torch::Tensor& v_in,
    const torch::Tensor& write_slots,
    const torch::Tensor& token_t_obs_ns,
    const torch::Tensor& spatial_coords,
    const torch::Tensor& causal_ranks,
    torch::Tensor& k_pool_layer,
    torch::Tensor& v_pool_layer,
    torch::Tensor& pool_t_obs_ns,
    torch::Tensor& pool_causal_rank,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    bool rope_half_split,
    int32_t rope_interleaved) {
  TORCH_CHECK(
      k_in.is_cuda() && v_in.is_cuda() && write_slots.is_cuda() && token_t_obs_ns.is_cuda() &&
          k_pool_layer.is_cuda() && v_pool_layer.is_cuda() && pool_t_obs_ns.is_cuda(),
      "All tensors in write_paged_kv must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(k_in.device());
  const int32_t num_tokens = static_cast<int32_t>(k_in.size(0));
  if (num_tokens == 0) return;

  const int32_t num_kv_heads = static_cast<int32_t>(k_in.size(1));
  const int32_t head_dim = static_cast<int32_t>(k_in.size(2));
  TORCH_CHECK(
      k_in.is_contiguous() && v_in.is_contiguous() && write_slots.is_contiguous() &&
          token_t_obs_ns.is_contiguous() && k_pool_layer.is_contiguous() &&
          v_pool_layer.is_contiguous() && pool_t_obs_ns.is_contiguous(),
      "All tensors in write_paged_kv must be contiguous");
  const bool has_spatial = spatial_coords.defined() && spatial_coords.numel() > 0;
  if (has_spatial) {
    TORCH_CHECK(
        spatial_coords.is_cuda() && spatial_coords.is_contiguous() &&
            spatial_coords.scalar_type() == torch::kInt32 &&
            spatial_coords.numel() >= static_cast<int64_t>(num_tokens) * 2,
        "spatial_coords must be a contiguous CUDA int32 tensor with >= num_tokens * 2 elements");
  }
  const int32_t* sp_ptr = has_spatial ? spatial_coords.data_ptr<int32_t>() : nullptr;
  const bool has_ranks = causal_ranks.defined() && causal_ranks.numel() > 0;
  if (has_ranks) {
    TORCH_CHECK(
        causal_ranks.is_cuda() && causal_ranks.is_contiguous() &&
            causal_ranks.scalar_type() == torch::kInt32 &&
            causal_ranks.numel() >= static_cast<int64_t>(num_tokens),
        "causal_ranks must be a contiguous CUDA int32 tensor with >= num_tokens elements");
  }
  const int32_t* rk_ptr = has_ranks ? causal_ranks.data_ptr<int32_t>() : nullptr;
  int32_t* pool_rk_ptr = (pool_causal_rank.defined() && pool_causal_rank.numel() > 0)
                             ? pool_causal_rank.data_ptr<int32_t>()
                             : nullptr;

  dim3 grid(num_tokens);
  dim3 block(32, std::min<int32_t>(num_kv_heads, 8));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (k_in.scalar_type() == torch::kBFloat16) {
    write_paged_kv_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_in.data_ptr<at::BFloat16>()),
        write_slots.data_ptr<int32_t>(),
        token_t_obs_ns.data_ptr<int64_t>(),
        sp_ptr,
        has_spatial,
        rk_ptr,
        has_ranks,
        reinterpret_cast<__nv_bfloat16*>(k_pool_layer.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_pool_layer.data_ptr<at::BFloat16>()),
        pool_t_obs_ns.data_ptr<int64_t>(),
        pool_rk_ptr,
        num_tokens,
        num_kv_heads,
        head_dim,
        t_pairs,
        h_pairs,
        w_pairs,
        rope_base,
        rope_half_split,
        rope_interleaved);
  } else {
    TORCH_CHECK(k_in.scalar_type() == torch::kFloat32, "Unsupported dtype in write_paged_kv");
    write_paged_kv_kernel<float><<<grid, block, 0, stream>>>(
        k_in.data_ptr<float>(),
        v_in.data_ptr<float>(),
        write_slots.data_ptr<int32_t>(),
        token_t_obs_ns.data_ptr<int64_t>(),
        sp_ptr,
        has_spatial,
        rk_ptr,
        has_ranks,
        k_pool_layer.data_ptr<float>(),
        v_pool_layer.data_ptr<float>(),
        pool_t_obs_ns.data_ptr<int64_t>(),
        pool_rk_ptr,
        num_tokens,
        num_kv_heads,
        head_dim,
        t_pairs,
        h_pairs,
        w_pairs,
        rope_base,
        rope_half_split,
        rope_interleaved);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor paged_temporal_attention(
    const torch::Tensor& q,
    const torch::Tensor& k_pool_layer,
    const torch::Tensor& v_pool_layer,
    const torch::Tensor& pool_t_obs_ns,
    const torch::Tensor& pool_causal_rank,
    const torch::Tensor& page_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& q_valid_lens,
    const torch::Tensor& t_now_ns,
    const torch::Tensor& q_spatial_coords,
    const torch::Tensor& q_causal_ranks,
    int32_t page_size,
    int32_t t_pairs,
    int32_t h_pairs,
    int32_t w_pairs,
    float rope_base,
    float time_scale_hz,
    bool rope_half_split,
    bool causal_tail,
    int32_t rope_interleaved,
    bool rope_temporal_all_axes) {
  TORCH_CHECK(
      q.is_cuda() && k_pool_layer.is_cuda() && v_pool_layer.is_cuda() &&
          pool_t_obs_ns.is_cuda() && page_table.is_cuda() && seq_lens.is_cuda() &&
          q_valid_lens.is_cuda() && t_now_ns.is_cuda(),
      "All tensors in paged_temporal_attention must be CUDA tensors");
  TORCH_CHECK(
      q.is_contiguous() && k_pool_layer.is_contiguous() && v_pool_layer.is_contiguous() &&
          pool_t_obs_ns.is_contiguous() && page_table.is_contiguous() &&
          seq_lens.is_contiguous() && q_valid_lens.is_contiguous() && t_now_ns.is_contiguous(),
      "All tensors in paged_temporal_attention must be contiguous");
  const c10::cuda::CUDAGuard device_guard(q.device());
  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t q_len = static_cast<int32_t>(q.size(1));
  const int32_t num_q_heads = static_cast<int32_t>(q.size(2));
  const int32_t head_dim = static_cast<int32_t>(q.size(3));
  const int32_t num_kv_heads = static_cast<int32_t>(k_pool_layer.size(1));
  const int32_t max_pages = static_cast<int32_t>(page_table.size(1));
  TORCH_CHECK(head_dim <= 256 && (head_dim % 2) == 0, "head_dim must be even and <= 256");
  TORCH_CHECK(
      num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0,
      "num_q_heads must be divisible by num_kv_heads");
  const int32_t group_size = num_q_heads / num_kv_heads;
  const int32_t warps_per_tg = std::min<int32_t>(std::max<int32_t>(1, group_size), 8);
  const int32_t g_tiles = (group_size + warps_per_tg - 1) / warps_per_tg;
  const int32_t num_tg_x = num_kv_heads * g_tiles;

  const bool has_q_sp =
      q_spatial_coords.defined() && q_spatial_coords.numel() > 0 && (h_pairs + w_pairs) > 0;
  if (has_q_sp) {
    TORCH_CHECK(
        q_spatial_coords.is_cuda() && q_spatial_coords.is_contiguous() &&
            q_spatial_coords.scalar_type() == torch::kInt32 &&
            q_spatial_coords.numel() >= static_cast<int64_t>(B) * q_len * 2,
        "q_spatial_coords must be a contiguous CUDA int32 tensor with >= B * q_len * 2 elements");
  }
  const int32_t* q_sp_ptr = has_q_sp ? q_spatial_coords.data_ptr<int32_t>() : nullptr;
  const bool has_q_rk = q_causal_ranks.defined() && q_causal_ranks.numel() > 0;
  if (has_q_rk) {
    TORCH_CHECK(
        q_causal_ranks.is_cuda() && q_causal_ranks.is_contiguous() &&
            q_causal_ranks.scalar_type() == torch::kInt32 &&
            q_causal_ranks.numel() >= static_cast<int64_t>(B) * q_len,
        "q_causal_ranks must be a contiguous CUDA int32 tensor with >= B * q_len elements");
  }
  const int32_t* q_rk_ptr = has_q_rk ? q_causal_ranks.data_ptr<int32_t>() : nullptr;
  const int32_t* pool_rk_ptr = (pool_causal_rank.defined() && pool_causal_rank.numel() > 0)
                                   ? pool_causal_rank.data_ptr<int32_t>()
                                   : nullptr;
  const int32_t t_per_b = (t_now_ns.numel() == static_cast<int64_t>(B) * q_len) ? q_len : 1;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Fused C++/CUDA FlashAttention/Cutlass SDPA prefill fast path for multi-token chunks (q_len >= 16).
  if (q_len >= 16 && max_pages > 0) {
    TORCH_CHECK(page_size > 0, "page_size must be positive in paged_temporal_attention");
    const int32_t s_active = max_pages * page_size;
    const int32_t s_pad = ((s_active + 7) / 8) * 8;
    auto q_t = torch::empty({1, num_q_heads, q_len, head_dim}, q.options());
    auto k_t = torch::empty({1, num_q_heads, s_pad, head_dim}, q.options());
    auto v_t = torch::empty({1, num_q_heads, s_pad, head_dim}, q.options());
    auto attn_mask = torch::empty({1, 1, q_len, s_pad}, q.options());
    auto row_has_any = torch::empty(
        {q_len}, torch::TensorOptions().dtype(torch::kUInt8).device(q.device()));
    torch::Tensor out_all;
    if (B > 1) {
      out_all = torch::empty_like(q);
    }

    const int32_t pair_threads = std::max<int32_t>(32, std::min<int32_t>(128, head_dim / 2));
    dim3 grid_q(q_len, num_q_heads);
    dim3 grid_kv(s_pad, num_kv_heads);
    dim3 grid_mask(q_len);
    const int32_t row_elems = num_q_heads * head_dim;
    const int64_t q_batch_stride = static_cast<int64_t>(q_len) * row_elems;
    const double sdpa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

    for (int32_t b = 0; b < B; ++b) {
      const int64_t* t_now_b = t_now_ns.data_ptr<int64_t>() + static_cast<int64_t>(b) * t_per_b;
      const int32_t* pt_b = page_table.data_ptr<int32_t>() + static_cast<int64_t>(b) * max_pages;
      const int32_t* seq_b = seq_lens.data_ptr<int32_t>() + b;
      const int32_t* qval_b = q_valid_lens.data_ptr<int32_t>() + b;
      const int32_t* q_sp_b =
          has_q_sp ? (q_sp_ptr + static_cast<int64_t>(b) * q_len * 2) : nullptr;
      const int32_t* q_rk_b =
          has_q_rk ? (q_rk_ptr + static_cast<int64_t>(b) * q_len) : nullptr;

      if (q.scalar_type() == torch::kBFloat16) {
        prefill_q_rope_transpose_kernel<__nv_bfloat16><<<grid_q, pair_threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()) + b * q_batch_stride,
            t_now_b,
            q_sp_b,
            has_q_sp,
            t_per_b,
            reinterpret_cast<__nv_bfloat16*>(q_t.data_ptr<at::BFloat16>()),
            q_len,
            num_q_heads,
            head_dim,
            t_pairs,
            h_pairs,
            w_pairs,
            rope_base,
            time_scale_hz,
            rope_half_split,
            rope_interleaved,
            rope_temporal_all_axes);
        prefill_kv_gather_rope_gqa_kernel<__nv_bfloat16><<<grid_kv, pair_threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_pool_layer.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_pool_layer.data_ptr<at::BFloat16>()),
            pool_t_obs_ns.data_ptr<int64_t>(),
            pt_b,
            t_now_b,
            reinterpret_cast<__nv_bfloat16*>(k_t.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_t.data_ptr<at::BFloat16>()),
            s_active,
            s_pad,
            page_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            t_pairs,
            h_pairs,
            w_pairs,
            rope_base,
            time_scale_hz,
            rope_half_split,
            rope_interleaved,
            rope_temporal_all_axes);
        prefill_build_mask_kernel<__nv_bfloat16><<<grid_mask, 256, 0, stream>>>(
            pool_t_obs_ns.data_ptr<int64_t>(),
            pool_rk_ptr,
            pt_b,
            seq_b,
            qval_b,
            t_now_b,
            q_rk_b,
            has_q_rk,
            t_per_b,
            reinterpret_cast<__nv_bfloat16*>(attn_mask.data_ptr<at::BFloat16>()),
            row_has_any.data_ptr<uint8_t>(),
            q_len,
            s_active,
            s_pad,
            page_size,
            causal_tail);
      } else {
        TORCH_CHECK(q.scalar_type() == torch::kFloat32, "Unsupported dtype in paged_temporal_attention");
        prefill_q_rope_transpose_kernel<float><<<grid_q, pair_threads, 0, stream>>>(
            q.data_ptr<float>() + b * q_batch_stride,
            t_now_b,
            q_sp_b,
            has_q_sp,
            t_per_b,
            q_t.data_ptr<float>(),
            q_len,
            num_q_heads,
            head_dim,
            t_pairs,
            h_pairs,
            w_pairs,
            rope_base,
            time_scale_hz,
            rope_half_split,
            rope_interleaved,
            rope_temporal_all_axes);
        prefill_kv_gather_rope_gqa_kernel<float><<<grid_kv, pair_threads, 0, stream>>>(
            k_pool_layer.data_ptr<float>(),
            v_pool_layer.data_ptr<float>(),
            pool_t_obs_ns.data_ptr<int64_t>(),
            pt_b,
            t_now_b,
            k_t.data_ptr<float>(),
            v_t.data_ptr<float>(),
            s_active,
            s_pad,
            page_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            t_pairs,
            h_pairs,
            w_pairs,
            rope_base,
            time_scale_hz,
            rope_half_split,
            rope_interleaved,
            rope_temporal_all_axes);
        prefill_build_mask_kernel<float><<<grid_mask, 256, 0, stream>>>(
            pool_t_obs_ns.data_ptr<int64_t>(),
            pool_rk_ptr,
            pt_b,
            seq_b,
            qval_b,
            t_now_b,
            q_rk_b,
            has_q_rk,
            t_per_b,
            attn_mask.data_ptr<float>(),
            row_has_any.data_ptr<uint8_t>(),
            q_len,
            s_active,
            s_pad,
            page_size,
            causal_tail);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      auto sdpa_out = at::scaled_dot_product_attention(
          q_t,
          k_t,
          v_t,
          attn_mask,
          /*dropout_p=*/0.0,
          /*is_causal=*/false,
          /*scale=*/sdpa_scale);
      auto out_perm = sdpa_out.permute({0, 2, 1, 3}).contiguous();
      if (q.scalar_type() == torch::kBFloat16) {
        prefill_zero_inactive_rows_kernel<__nv_bfloat16><<<grid_mask, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out_perm.data_ptr<at::BFloat16>()),
            row_has_any.data_ptr<uint8_t>(),
            q_len,
            row_elems);
      } else {
        prefill_zero_inactive_rows_kernel<float><<<grid_mask, 256, 0, stream>>>(
            out_perm.data_ptr<float>(),
            row_has_any.data_ptr<uint8_t>(),
            q_len,
            row_elems);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (B == 1) {
        return out_perm;
      }
      out_all.select(0, b).copy_(out_perm.select(0, 0));
    }
    return out_all;
  }

  auto out = torch::empty_like(q);
  dim3 block_gqa(warps_per_tg * 32);
  dim3 block_red(32);

  // Occupancy- & work-aware Split-KV: single fused kernel for very short contexts (<= 128 tokens),
  // otherwise partition up to 64 active GQA CTAs (up to 32 splits) with >= 32 tokens per split.
  const int32_t base_ctas = B * q_len * num_tg_x;
  const int32_t max_kv_tokens = max_pages * page_size;
  const int32_t max_splits_by_work = (max_kv_tokens <= 128) ? 1 : (max_kv_tokens / 32);
  int32_t num_splits = 1;
  if (max_splits_by_work >= 2 && base_ctas < 64) {
    const int32_t target = std::min<int32_t>(
        32,
        std::min<int32_t>(
            max_splits_by_work,
            (64 + base_ctas - 1) / std::max<int32_t>(1, base_ctas)));
    while ((num_splits << 1) <= target) {
      num_splits <<= 1;
    }
  }

  if (num_splits > 1) {
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    const int64_t n_parts = static_cast<int64_t>(B) * q_len * num_q_heads * num_splits;
    auto partial_m = torch::empty({n_parts}, f32_opts);
    auto partial_l = torch::empty({n_parts}, f32_opts);
    auto partial_acc = torch::empty({n_parts, head_dim}, f32_opts);

    dim3 grid_part(num_tg_x, q_len * num_splits, B);
    dim3 grid_red(num_q_heads, q_len, B);

    if (q.scalar_type() == torch::kBFloat16) {
      paged_temporal_attention_splitk_part_kernel<__nv_bfloat16><<<grid_part, block_gqa, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(k_pool_layer.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(v_pool_layer.data_ptr<at::BFloat16>()),
          pool_t_obs_ns.data_ptr<int64_t>(),
          pool_rk_ptr,
          page_table.data_ptr<int32_t>(),
          seq_lens.data_ptr<int32_t>(),
          q_valid_lens.data_ptr<int32_t>(),
          t_now_ns.data_ptr<int64_t>(),
          q_sp_ptr,
          has_q_sp,
          q_rk_ptr,
          has_q_rk,
          t_per_b,
          partial_m.data_ptr<float>(),
          partial_l.data_ptr<float>(),
          partial_acc.data_ptr<float>(),
          B, q_len, num_q_heads, num_kv_heads, head_dim, max_pages, page_size, num_splits,
          t_pairs, h_pairs, w_pairs, rope_base, time_scale_hz, rope_half_split, causal_tail,
          rope_interleaved, rope_temporal_all_axes, warps_per_tg, g_tiles);
      paged_temporal_attention_splitk_reduce_kernel<__nv_bfloat16><<<grid_red, block_red, 0, stream>>>(
          partial_m.data_ptr<float>(),
          partial_l.data_ptr<float>(),
          partial_acc.data_ptr<float>(),
          seq_lens.data_ptr<int32_t>(),
          q_valid_lens.data_ptr<int32_t>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          B, q_len, num_q_heads, head_dim, num_splits, causal_tail);
    } else {
      TORCH_CHECK(q.scalar_type() == torch::kFloat32, "Unsupported dtype in paged_temporal_attention");
      paged_temporal_attention_splitk_part_kernel<float><<<grid_part, block_gqa, 0, stream>>>(
          q.data_ptr<float>(),
          k_pool_layer.data_ptr<float>(),
          v_pool_layer.data_ptr<float>(),
          pool_t_obs_ns.data_ptr<int64_t>(),
          pool_rk_ptr,
          page_table.data_ptr<int32_t>(),
          seq_lens.data_ptr<int32_t>(),
          q_valid_lens.data_ptr<int32_t>(),
          t_now_ns.data_ptr<int64_t>(),
          q_sp_ptr,
          has_q_sp,
          q_rk_ptr,
          has_q_rk,
          t_per_b,
          partial_m.data_ptr<float>(),
          partial_l.data_ptr<float>(),
          partial_acc.data_ptr<float>(),
          B, q_len, num_q_heads, num_kv_heads, head_dim, max_pages, page_size, num_splits,
          t_pairs, h_pairs, w_pairs, rope_base, time_scale_hz, rope_half_split, causal_tail,
          rope_interleaved, rope_temporal_all_axes, warps_per_tg, g_tiles);
      paged_temporal_attention_splitk_reduce_kernel<float><<<grid_red, block_red, 0, stream>>>(
          partial_m.data_ptr<float>(),
          partial_l.data_ptr<float>(),
          partial_acc.data_ptr<float>(),
          seq_lens.data_ptr<int32_t>(),
          q_valid_lens.data_ptr<int32_t>(),
          out.data_ptr<float>(),
          B, q_len, num_q_heads, head_dim, num_splits, causal_tail);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  dim3 grid(num_tg_x, q_len, B);

  if (q.scalar_type() == torch::kBFloat16) {
    paged_temporal_attention_kernel<__nv_bfloat16><<<grid, block_gqa, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_pool_layer.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_pool_layer.data_ptr<at::BFloat16>()),
        pool_t_obs_ns.data_ptr<int64_t>(),
        pool_rk_ptr,
        page_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        q_valid_lens.data_ptr<int32_t>(),
        t_now_ns.data_ptr<int64_t>(),
        q_sp_ptr,
        has_q_sp,
        q_rk_ptr,
        has_q_rk,
        t_per_b,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        B,
        q_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        max_pages,
        page_size,
        t_pairs,
        h_pairs,
        w_pairs,
        rope_base,
        time_scale_hz,
        rope_half_split,
        causal_tail,
        rope_interleaved,
        rope_temporal_all_axes,
        warps_per_tg,
        g_tiles);
  } else {
    TORCH_CHECK(q.scalar_type() == torch::kFloat32, "Unsupported dtype in paged_temporal_attention");
    paged_temporal_attention_kernel<float><<<grid, block_gqa, 0, stream>>>(
        q.data_ptr<float>(),
        k_pool_layer.data_ptr<float>(),
        v_pool_layer.data_ptr<float>(),
        pool_t_obs_ns.data_ptr<int64_t>(),
        pool_rk_ptr,
        page_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        q_valid_lens.data_ptr<int32_t>(),
        t_now_ns.data_ptr<int64_t>(),
        q_sp_ptr,
        has_q_sp,
        q_rk_ptr,
        has_q_rk,
        t_per_b,
        out.data_ptr<float>(),
        B,
        q_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        max_pages,
        page_size,
        t_pairs,
        h_pairs,
        w_pairs,
        rope_base,
        time_scale_hz,
        rope_half_split,
        causal_tail,
        rope_interleaved,
        rope_temporal_all_axes,
        warps_per_tg,
        g_tiles);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor recurrent_chunk_scan(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& decay,
    const torch::Tensor& beta,
    torch::Tensor& state_pool,
    const torch::Tensor& slot_ids,
    const torch::Tensor& valid_lens,
    bool l2norm_q) {
  TORCH_CHECK(
      q.is_cuda() && k.is_cuda() && v.is_cuda() && decay.is_cuda() && beta.is_cuda() &&
          state_pool.is_cuda() && slot_ids.is_cuda() && valid_lens.is_cuda(),
      "All tensors in recurrent_chunk_scan must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(q.device());
  const int32_t B = static_cast<int32_t>(v.size(0));
  const int32_t L = static_cast<int32_t>(v.size(1));
  const int32_t H_v = static_cast<int32_t>(v.size(2));
  const int32_t H_k = static_cast<int32_t>(q.size(2));
  const int32_t D = static_cast<int32_t>(v.size(3));
  TORCH_CHECK(
      H_k > 0 && H_v >= H_k && (H_v % H_k) == 0 && k.size(2) == H_k &&
          q.size(3) == D && k.size(3) == D,
      "recurrent_chunk_scan requires num_v_heads divisible by num_k_heads and matching head_dim");
  TORCH_CHECK(D <= 128, "recurrent_chunk_scan supports head_dim <= 128");
  TORCH_CHECK(state_pool.scalar_type() == torch::kFloat32, "state_pool must be float32");

  auto out = torch::empty_like(v);
  dim3 grid(H_v, B);
  dim3 block(D);
  const size_t smem_bytes = static_cast<size_t>(2 * D) * sizeof(float);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (q.scalar_type() == torch::kBFloat16) {
    recurrent_chunk_scan_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(decay.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr<at::BFloat16>()),
        state_pool.data_ptr<float>(),
        slot_ids.data_ptr<int32_t>(),
        valid_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        B,
        L,
        H_v,
        H_k,
        D,
        l2norm_q);
  } else {
    TORCH_CHECK(q.scalar_type() == torch::kFloat32, "Unsupported dtype in recurrent_chunk_scan");
    recurrent_chunk_scan_kernel<float><<<grid, block, smem_bytes, stream>>>(
        q.data_ptr<float>(),
        k.data_ptr<float>(),
        v.data_ptr<float>(),
        decay.data_ptr<float>(),
        beta.data_ptr<float>(),
        state_pool.data_ptr<float>(),
        slot_ids.data_ptr<int32_t>(),
        valid_lens.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        B,
        L,
        H_v,
        H_k,
        D,
        l2norm_q);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor streaming_causal_conv1d(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    torch::Tensor& conv_state_pool,
    const torch::Tensor& slot_ids,
    const torch::Tensor& valid_lens,
    bool apply_silu) {
  TORCH_CHECK(
      x.is_cuda() && weight.is_cuda() && bias.is_cuda() && conv_state_pool.is_cuda() &&
          slot_ids.is_cuda() && valid_lens.is_cuda(),
      "All tensors in streaming_causal_conv1d must be CUDA tensors");
  TORCH_CHECK(
      weight.scalar_type() == x.scalar_type() && bias.scalar_type() == x.scalar_type(),
      "weight and bias dtype must match x");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t L = static_cast<int32_t>(x.size(1));
  const int32_t C = static_cast<int32_t>(x.size(2));
  const int32_t K = static_cast<int32_t>(weight.size(1));
  TORCH_CHECK(K >= 2 && K <= 17, "kernel_size must be in [2, 17]");
  TORCH_CHECK(conv_state_pool.scalar_type() == torch::kFloat32, "conv_state_pool must be float32");

  auto out = torch::empty_like(x);
  const int32_t threads = 128;
  dim3 grid((C + threads - 1) / threads, B);
  dim3 block(threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (x.scalar_type() == torch::kBFloat16) {
    streaming_causal_conv1d_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        conv_state_pool.data_ptr<float>(),
        slot_ids.data_ptr<int32_t>(),
        valid_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        B,
        L,
        C,
        K,
        apply_silu);
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in streaming_causal_conv1d");
    streaming_causal_conv1d_kernel<float><<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        conv_state_pool.data_ptr<float>(),
        slot_ids.data_ptr<int32_t>(),
        valid_lens.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        B,
        L,
        C,
        K,
        apply_silu);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void copy_or_zero_slots(
    torch::Tensor& pool,
    const torch::Tensor& src_slots,
    const torch::Tensor& dst_slots) {
  TORCH_CHECK(
      pool.is_cuda() && src_slots.is_cuda() && dst_slots.is_cuda(),
      "All tensors in copy_or_zero_slots must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(pool.device());
  const int32_t num_ops = static_cast<int32_t>(dst_slots.size(0));
  if (num_ops == 0) return;
  TORCH_CHECK(pool.scalar_type() == torch::kFloat32, "pool must be float32");

  const int64_t elems_per_slot = pool.numel() / pool.size(0);
  const int32_t threads = 256;
  const int32_t blocks_x =
      static_cast<int32_t>(std::min<int64_t>(256, (elems_per_slot + threads - 1) / threads));
  dim3 grid(std::max<int32_t>(1, blocks_x), num_ops);
  dim3 block(threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  copy_or_zero_slots_f32_kernel<<<grid, block, 0, stream>>>(
      pool.data_ptr<float>(),
      src_slots.data_ptr<int32_t>(),
      dst_slots.data_ptr<int32_t>(),
      elems_per_slot,
      num_ops);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor int4_groupwise_gemm(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    const torch::Tensor& bias,
    int32_t group_size) {
  TORCH_CHECK(
      x.is_cuda() && qweight.is_cuda() && scales.is_cuda() && zeros.is_cuda(),
      "All tensors in int4_groupwise_gemm must be CUDA tensors");
  TORCH_CHECK(
      qweight.is_contiguous() && scales.is_contiguous() && zeros.is_contiguous() &&
          qweight.scalar_type() == torch::kUInt8 && qweight.dim() == 2,
      "qweight, scales, and zeros must be contiguous and qweight must be 2D uint8");
  const bool packed_zeros = (zeros.scalar_type() == torch::kUInt8);
  TORCH_CHECK(
      scales.scalar_type() == x.scalar_type() &&
          (packed_zeros || zeros.scalar_type() == x.scalar_type()),
      "scales dtype must match x and zeros must be uint8 packed nibbles or match x");
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(
        bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == x.scalar_type() &&
            bias.numel() == qweight.size(0),
        "bias must be a contiguous CUDA tensor matching x dtype and output N");
  }
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t K = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / K);
  const int32_t N = static_cast<int32_t>(qweight.size(0));
  TORCH_CHECK(
      group_size > 0 && (group_size % 2) == 0 && (K % 2) == 0 && (K % group_size) == 0 &&
          qweight.size(1) == K / 2,
      "group_size/qweight dimensions mismatch in int4_groupwise_gemm");
  const int32_t num_groups = K / group_size;
  const int32_t expected_zr_cols = packed_zeros ? ((num_groups + 1) / 2) : num_groups;
  TORCH_CHECK(
      scales.numel() == static_cast<int64_t>(N) * num_groups &&
          zeros.dim() == 2 && zeros.size(0) == N && zeros.size(1) == expected_zr_cols,
      "scales/zeros dimensions mismatch in int4_groupwise_gemm");
  if (M == 0) {
    auto out_shape = orig_sizes;
    out_shape.back() = N;
    return torch::empty(out_shape, x.options());
  }

  auto x_2d = x.reshape({M, K}).contiguous();
  auto out_2d = torch::empty({M, N}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (x.scalar_type() == torch::kBFloat16) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    if (M > 2) {
      dim3 block(256);
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      if (packed_zeros) {
        int4_tiled_wmma_bf16_kernel<uint8_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
            qweight.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            zeros.data_ptr<uint8_t>(),
            b_ptr,
            has_bias,
            reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
            M,
            N,
            K,
            group_size);
      } else {
        int4_tiled_wmma_bf16_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
            qweight.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(zeros.data_ptr<at::BFloat16>()),
            b_ptr,
            has_bias,
            reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
            M,
            N,
            K,
            group_size);
      }
    } else {
      constexpr int32_t warps_per_block = 8;
      dim3 block(warps_per_block * 32);
      dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
      if (packed_zeros) {
        int4_groupwise_gemm_kernel<__nv_bfloat16, uint8_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
            qweight.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            zeros.data_ptr<uint8_t>(),
            b_ptr,
            has_bias,
            reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
            M,
            N,
            K,
            group_size);
      } else {
        int4_groupwise_gemm_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
            qweight.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(zeros.data_ptr<at::BFloat16>()),
            b_ptr,
            has_bias,
            reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
            M,
            N,
            K,
            group_size);
      }
    }
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in int4_groupwise_gemm");
    const float* b_ptr = has_bias ? bias.data_ptr<float>() : nullptr;
    constexpr int32_t warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    if (packed_zeros) {
      int4_groupwise_gemm_kernel<float, uint8_t><<<grid, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          qweight.data_ptr<uint8_t>(),
          scales.data_ptr<float>(),
          zeros.data_ptr<uint8_t>(),
          b_ptr,
          has_bias,
          out_2d.data_ptr<float>(),
          M,
          N,
          K,
          group_size);
    } else {
      int4_groupwise_gemm_kernel<float, float><<<grid, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          qweight.data_ptr<uint8_t>(),
          scales.data_ptr<float>(),
          zeros.data_ptr<float>(),
          b_ptr,
          has_bias,
          out_2d.data_ptr<float>(),
          M,
          N,
          K,
          group_size);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto out_shape = orig_sizes;
  out_shape.back() = N;
  return out_2d.reshape(out_shape);
}

torch::Tensor int8_groupwise_gemm(
    const torch::Tensor& x,
    const torch::Tensor& qweight_i8,
    const torch::Tensor& scales,
    const torch::Tensor& qbiases,
    const torch::Tensor& bias,
    int32_t group_size) {
  TORCH_CHECK(
      x.is_cuda() && qweight_i8.is_cuda() && scales.is_cuda(),
      "All tensors in int8_groupwise_gemm must be CUDA tensors");
  TORCH_CHECK(
      qweight_i8.is_contiguous() && scales.is_contiguous() &&
          qweight_i8.scalar_type() == torch::kInt8 && qweight_i8.dim() == 2 &&
          scales.scalar_type() == torch::kFloat32,
      "qweight_i8 must be contiguous 2D int8 and scales contiguous float32");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t K = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / K);
  const int32_t N = static_cast<int32_t>(qweight_i8.size(0));
  TORCH_CHECK(qweight_i8.size(1) == K, "qweight_i8 K dimension mismatch in int8_groupwise_gemm");
  TORCH_CHECK(
      group_size > 0 && (K % group_size) == 0,
      "K must be divisible by positive group_size in int8_groupwise_gemm");
  const int32_t num_groups = K / group_size;
  TORCH_CHECK(
      scales.numel() == static_cast<int64_t>(N) * num_groups,
      "scales numel mismatch in int8_groupwise_gemm");

  const bool has_qbias = qbiases.defined() && qbiases.numel() > 0;
  if (has_qbias) {
    TORCH_CHECK(
        qbiases.is_cuda() && qbiases.is_contiguous() &&
            qbiases.scalar_type() == torch::kFloat32 &&
            qbiases.numel() == static_cast<int64_t>(N) * num_groups,
        "qbiases must be contiguous CUDA float32 matching scales shape");
  }
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(
        bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == x.scalar_type() &&
            bias.numel() == N,
        "bias must be a contiguous CUDA tensor matching x dtype and output N");
  }
  if (M == 0) {
    auto out_shape = orig_sizes;
    out_shape.back() = N;
    return torch::empty(out_shape, x.options());
  }

  auto x_2d = x.reshape({M, K}).contiguous();
  auto out_2d = torch::empty({M, N}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* qbi_ptr = has_qbias ? qbiases.data_ptr<float>() : nullptr;
  const bool per_channel_fast = (num_groups == 1) && (!has_qbias);

  if (x.scalar_type() == torch::kBFloat16 && M > 2 && M <= 32) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    dim3 block(256);
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (per_channel_fast) {
      int8_tiled_wmma_m32_bf16_kernel<true, false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          nullptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    } else if (has_qbias) {
      int8_tiled_wmma_m32_bf16_kernel<false, true><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          qbi_ptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    } else {
      int8_tiled_wmma_m32_bf16_kernel<false, false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          nullptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    }
  } else if (x.scalar_type() == torch::kBFloat16 && M > 32) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    dim3 block(256);
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    if (per_channel_fast) {
      int8_tiled_wmma_bf16_kernel<true, false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          nullptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    } else if (has_qbias) {
      int8_tiled_wmma_bf16_kernel<false, true><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          qbi_ptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    } else {
      int8_tiled_wmma_bf16_kernel<false, false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          nullptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    }
  } else if (x.scalar_type() == torch::kBFloat16) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    constexpr int32_t warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    if (has_qbias) {
      int8_groupwise_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          qbi_ptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    } else {
      int8_groupwise_gemv_kernel<__nv_bfloat16, false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          nullptr,
          b_ptr,
          has_bias,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          N,
          K,
          group_size);
    }
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in int8_groupwise_gemm");
    const float* b_ptr = has_bias ? bias.data_ptr<float>() : nullptr;
    constexpr int32_t warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    if (has_qbias) {
      int8_groupwise_gemv_kernel<float, true><<<grid, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          qbi_ptr,
          b_ptr,
          has_bias,
          out_2d.data_ptr<float>(),
          M,
          N,
          K,
          group_size);
    } else {
      int8_groupwise_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          qweight_i8.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          nullptr,
          b_ptr,
          has_bias,
          out_2d.data_ptr<float>(),
          M,
          N,
          K,
          group_size);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto out_shape = orig_sizes;
  out_shape.back() = N;
  return out_2d.reshape(out_shape);
}

torch::Tensor fp8_gemv(
    const torch::Tensor& x,
    const torch::Tensor& qweight_u8,
    const torch::Tensor& w_scale,
    const torch::Tensor& bias) {
  TORCH_CHECK(
      x.is_cuda() && qweight_u8.is_cuda() && w_scale.is_cuda(),
      "All tensors in fp8_gemv must be CUDA tensors");
  TORCH_CHECK(
      qweight_u8.is_contiguous() && w_scale.is_contiguous() &&
          qweight_u8.scalar_type() == torch::kUInt8 && qweight_u8.dim() == 2 &&
          w_scale.scalar_type() == torch::kFloat32,
      "qweight_u8 must be contiguous 2D uint8 and w_scale contiguous float32");
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(
        bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == x.scalar_type() &&
            bias.numel() == qweight_u8.size(0),
        "bias must be a contiguous CUDA tensor matching x dtype and output N");
  }
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t K = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / K);
  const int32_t N = static_cast<int32_t>(qweight_u8.size(0));
  TORCH_CHECK(qweight_u8.size(1) == K, "qweight_u8 K dimension mismatch in fp8_gemv");
  TORCH_CHECK(
      w_scale.numel() == N,
      "w_scale must be per-channel (N elements) in fp8_gemv");
  if (M == 0) {
    auto out_shape = orig_sizes;
    out_shape.back() = N;
    return torch::empty(out_shape, x.options());
  }

  auto x_2d = x.reshape({M, K}).contiguous();
  auto out_2d = torch::empty({M, N}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (x.scalar_type() == torch::kBFloat16 && M > 2 && M <= 32) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    dim3 block(256);
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    fp8_tiled_wmma_m32_bf16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
        qweight_u8.data_ptr<uint8_t>(),
        w_scale.data_ptr<float>(),
        b_ptr,
        has_bias,
        reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
        M,
        N,
        K);
  } else if (x.scalar_type() == torch::kBFloat16 && M > 32) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    dim3 block(256);
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    fp8_tiled_wmma_bf16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
        qweight_u8.data_ptr<uint8_t>(),
        w_scale.data_ptr<float>(),
        b_ptr,
        has_bias,
        reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
        M,
        N,
        K);
  } else if (x.scalar_type() == torch::kBFloat16) {
    const __nv_bfloat16* b_ptr =
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
    constexpr int32_t warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    fp8_gemv_direct_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
        qweight_u8.data_ptr<uint8_t>(),
        w_scale.data_ptr<float>(),
        b_ptr,
        has_bias,
        reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
        M,
        N,
        K);
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in fp8_gemv");
    const float* b_ptr = has_bias ? bias.data_ptr<float>() : nullptr;
    constexpr int32_t warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    fp8_gemv_direct_kernel<float><<<grid, block, 0, stream>>>(
        x_2d.data_ptr<float>(),
        qweight_u8.data_ptr<uint8_t>(),
        w_scale.data_ptr<float>(),
        b_ptr,
        has_bias,
        out_2d.data_ptr<float>(),
        M,
        N,
        K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto out_shape = orig_sizes;
  out_shape.back() = N;
  return out_2d.reshape(out_shape);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_rowwise(
    const torch::Tensor& x_2d,
    int32_t m_pad) {
  TORCH_CHECK(
      x_2d.is_cuda() && x_2d.dim() == 2 && x_2d.is_contiguous(),
      "x_2d in quantize_fp8_rowwise must be a contiguous 2D CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(x_2d.device());
  const int32_t valid_m = static_cast<int32_t>(x_2d.size(0));
  const int32_t K = static_cast<int32_t>(x_2d.size(1));
  TORCH_CHECK(
      valid_m > 0 && m_pad >= valid_m && K > 0,
      "quantize_fp8_rowwise requires 0 < valid_m <= m_pad and K > 0");

  auto out_u8 = torch::empty(
      {m_pad, K}, torch::TensorOptions().dtype(torch::kUInt8).device(x_2d.device()));
  auto out_scale = torch::empty(
      {m_pad}, torch::TensorOptions().dtype(torch::kFloat32).device(x_2d.device()));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(m_pad);
  dim3 block(128);

  if (x_2d.scalar_type() == torch::kBFloat16) {
    quantize_fp8_rowwise_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
        out_u8.data_ptr<uint8_t>(),
        out_scale.data_ptr<float>(),
        valid_m,
        m_pad,
        K);
  } else {
    TORCH_CHECK(x_2d.scalar_type() == torch::kFloat32, "Unsupported dtype in quantize_fp8_rowwise");
    quantize_fp8_rowwise_kernel<float><<<grid, block, 0, stream>>>(
        x_2d.data_ptr<float>(),
        out_u8.data_ptr<uint8_t>(),
        out_scale.data_ptr<float>(),
        valid_m,
        m_pad,
        K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(out_u8, out_scale);
}

torch::Tensor fp8_rowwise_epilogue(
    const torch::Tensor& raw_mm,
    const torch::Tensor& x_scale,
    const torch::Tensor& w_scale,
    const torch::Tensor& bias,
    int32_t valid_m) {
  TORCH_CHECK(
      raw_mm.is_cuda() && x_scale.is_cuda() && w_scale.is_cuda(),
      "All tensors in fp8_rowwise_epilogue must be CUDA tensors");
  TORCH_CHECK(
      raw_mm.dim() == 2 && raw_mm.scalar_type() == torch::kFloat32 &&
          x_scale.is_contiguous() && w_scale.is_contiguous() &&
          x_scale.scalar_type() == torch::kFloat32 && w_scale.scalar_type() == torch::kFloat32,
      "fp8_rowwise_epilogue expects 2D float32 raw_mm and contiguous float32 x_scale/w_scale");
  const c10::cuda::CUDAGuard device_guard(raw_mm.device());
  const int32_t m_pad = static_cast<int32_t>(raw_mm.size(0));
  const int32_t N = static_cast<int32_t>(raw_mm.size(1));
  TORCH_CHECK(
      valid_m > 0 && valid_m <= m_pad && x_scale.numel() >= valid_m && w_scale.numel() == N,
      "Dimension mismatch in fp8_rowwise_epilogue");
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(
        bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kBFloat16 &&
            bias.numel() == N,
        "bias in fp8_rowwise_epilogue must be contiguous CUDA bf16 of size N");
  }

  auto raw_c = raw_mm.contiguous();
  auto out = torch::empty(
      {valid_m, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(raw_c.device()));
  const __nv_bfloat16* b_ptr =
      has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr;

  constexpr int32_t threads = 256;
  constexpr int32_t cols_per_block = threads * 8;
  dim3 grid((N + cols_per_block - 1) / cols_per_block, std::min<int32_t>(valid_m, 65535));
  dim3 block(threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  fp8_rowwise_epilogue_bf16_kernel<<<grid, block, 0, stream>>>(
      raw_c.data_ptr<float>(),
      x_scale.data_ptr<float>(),
      w_scale.data_ptr<float>(),
      b_ptr,
      has_bias,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      valid_m,
      N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor moe_fp8_grouped_gemm(
    const torch::Tensor& x,
    const torch::Tensor& top_indices,
    const torch::Tensor& top_weights,
    const torch::Tensor& gate_u8,
    const torch::Tensor& gate_sc,
    const torch::Tensor& up_u8,
    const torch::Tensor& up_sc,
    const torch::Tensor& down_u8,
    const torch::Tensor& down_sc) {
  TORCH_CHECK(
      x.is_cuda() && top_indices.is_cuda() && top_weights.is_cuda() && gate_u8.is_cuda() &&
          gate_sc.is_cuda() && up_u8.is_cuda() && up_sc.is_cuda() && down_u8.is_cuda() &&
          down_sc.is_cuda(),
      "All tensors in moe_fp8_grouped_gemm must be CUDA tensors");
  TORCH_CHECK(
      gate_u8.is_contiguous() && gate_sc.is_contiguous() && up_u8.is_contiguous() &&
          up_sc.is_contiguous() && down_u8.is_contiguous() && down_sc.is_contiguous() &&
          gate_sc.scalar_type() == torch::kFloat32 && up_sc.scalar_type() == torch::kFloat32 &&
          down_sc.scalar_type() == torch::kFloat32,
      "moe_fp8_grouped_gemm requires contiguous uint8 weights and float32 per-row scales");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t D = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / D);
  if (M == 0) return torch::empty_like(x);
  const int32_t top_k = static_cast<int32_t>(top_indices.size(1));
  const int32_t num_experts = static_cast<int32_t>(gate_u8.size(0));
  const int32_t H_exp = static_cast<int32_t>(gate_u8.size(1));
  TORCH_CHECK(
      gate_sc.numel() == static_cast<int64_t>(num_experts) * H_exp &&
          up_sc.numel() == static_cast<int64_t>(num_experts) * H_exp &&
          down_sc.numel() == static_cast<int64_t>(num_experts) * D,
      "moe_fp8_grouped_gemm requires per-row expert scales (E, H_exp) and (E, D)");

  auto x_2d = x.reshape({M, D}).contiguous();
  auto idx_c = top_indices.contiguous();
  auto wts_f32 = top_weights.to(torch::kFloat32).contiguous();
  auto out_2d = torch::empty({M, D}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (x.scalar_type() == torch::kBFloat16 && should_use_sorted_moe_wmma(M, top_k, num_experts)) {
    launch_moe_sorted_wmma_bf16<MoeWeightFormat::kFp8>(
        x_2d,
        idx_c,
        wts_f32,
        gate_u8.data_ptr<uint8_t>(),
        gate_sc.data_ptr<float>(),
        nullptr,
        up_u8.data_ptr<uint8_t>(),
        up_sc.data_ptr<float>(),
        nullptr,
        down_u8.data_ptr<uint8_t>(),
        down_sc.data_ptr<float>(),
        nullptr,
        out_2d,
        M,
        top_k,
        num_experts,
        H_exp,
        D,
        1,
        1,
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_2d.reshape(orig_sizes);
  }

  auto inter = torch::empty(
      {M, top_k, H_exp}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));

  constexpr int32_t warps = 8;
  dim3 block(warps * 32);
  dim3 grid_gu((H_exp + warps - 1) / warps, M, top_k);
  dim3 grid_dn((D + warps - 1) / warps, M);

  if (x.scalar_type() == torch::kBFloat16) {
    moe_fp8_gate_up_kernel<__nv_bfloat16><<<grid_gu, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
        idx_c.data_ptr<int32_t>(),
        gate_u8.data_ptr<uint8_t>(),
        gate_sc.data_ptr<float>(),
        up_u8.data_ptr<uint8_t>(),
        up_sc.data_ptr<float>(),
        inter.data_ptr<float>(),
        M, top_k, H_exp, D);
    moe_fp8_down_reduce_kernel<__nv_bfloat16><<<grid_dn, block, 0, stream>>>(
        inter.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        wts_f32.data_ptr<float>(),
        down_u8.data_ptr<uint8_t>(),
        down_sc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
        M, top_k, D, H_exp);
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in moe_fp8_grouped_gemm");
    moe_fp8_gate_up_kernel<float><<<grid_gu, block, 0, stream>>>(
        x_2d.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        gate_u8.data_ptr<uint8_t>(),
        gate_sc.data_ptr<float>(),
        up_u8.data_ptr<uint8_t>(),
        up_sc.data_ptr<float>(),
        inter.data_ptr<float>(),
        M, top_k, H_exp, D);
    moe_fp8_down_reduce_kernel<float><<<grid_dn, block, 0, stream>>>(
        inter.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        wts_f32.data_ptr<float>(),
        down_u8.data_ptr<uint8_t>(),
        down_sc.data_ptr<float>(),
        out_2d.data_ptr<float>(),
        M, top_k, D, H_exp);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_2d.reshape(orig_sizes);
}

torch::Tensor moe_int8_grouped_gemm(
    const torch::Tensor& x,
    const torch::Tensor& top_indices,
    const torch::Tensor& top_weights,
    const torch::Tensor& gate_i8,
    const torch::Tensor& gate_sc,
    const torch::Tensor& gate_bi,
    const torch::Tensor& up_i8,
    const torch::Tensor& up_sc,
    const torch::Tensor& up_bi,
    const torch::Tensor& down_i8,
    const torch::Tensor& down_sc,
    const torch::Tensor& down_bi,
    int32_t gs_in,
    int32_t gs_hid) {
  TORCH_CHECK(
      x.is_cuda() && top_indices.is_cuda() && top_weights.is_cuda() && gate_i8.is_cuda() &&
          gate_sc.is_cuda() && up_i8.is_cuda() && up_sc.is_cuda() && down_i8.is_cuda() &&
          down_sc.is_cuda(),
      "All tensors in moe_int8_grouped_gemm must be CUDA tensors");
  TORCH_CHECK(
      gate_i8.is_contiguous() && gate_sc.is_contiguous() && up_i8.is_contiguous() &&
          up_sc.is_contiguous() && down_i8.is_contiguous() && down_sc.is_contiguous() &&
          gate_i8.scalar_type() == torch::kInt8 && up_i8.scalar_type() == torch::kInt8 &&
          down_i8.scalar_type() == torch::kInt8 &&
          gate_sc.scalar_type() == torch::kFloat32 && up_sc.scalar_type() == torch::kFloat32 &&
          down_sc.scalar_type() == torch::kFloat32,
      "moe_int8_grouped_gemm requires contiguous int8 weights and float32 scales");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t D = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / D);
  if (M == 0) return torch::empty_like(x);
  const int32_t top_k = static_cast<int32_t>(top_indices.size(1));
  const int32_t num_experts = static_cast<int32_t>(gate_i8.size(0));
  const int32_t H_exp = static_cast<int32_t>(gate_i8.size(1));
  TORCH_CHECK(
      gs_in > 0 && gs_hid > 0 && (D % gs_in) == 0 && (H_exp % gs_hid) == 0,
      "D and H_exp must be divisible by positive gs_in and gs_hid in moe_int8_grouped_gemm");
  const int64_t exp_gu_groups =
      static_cast<int64_t>(num_experts) * H_exp * (D / gs_in);
  const int64_t exp_dn_groups =
      static_cast<int64_t>(num_experts) * D * (H_exp / gs_hid);
  TORCH_CHECK(
      gate_sc.numel() == exp_gu_groups && up_sc.numel() == exp_gu_groups &&
          down_sc.numel() == exp_dn_groups,
      "moe_int8_grouped_gemm scale numel mismatch");

  const bool has_qbias = gate_bi.defined() && gate_bi.numel() > 0;
  if (has_qbias) {
    TORCH_CHECK(
        gate_bi.is_cuda() && up_bi.is_cuda() && down_bi.is_cuda() &&
            gate_bi.is_contiguous() && up_bi.is_contiguous() && down_bi.is_contiguous() &&
            gate_bi.scalar_type() == torch::kFloat32 && up_bi.scalar_type() == torch::kFloat32 &&
            down_bi.scalar_type() == torch::kFloat32 &&
            gate_bi.numel() == exp_gu_groups && up_bi.numel() == exp_gu_groups &&
            down_bi.numel() == exp_dn_groups,
        "moe_int8_grouped_gemm qbias tensors must be contiguous CUDA float32 matching scales");
  }

  auto x_2d = x.reshape({M, D}).contiguous();
  auto idx_c = top_indices.contiguous();
  auto wts_f32 = top_weights.to(torch::kFloat32).contiguous();
  auto out_2d = torch::empty({M, D}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const float* gbi_ptr = has_qbias ? gate_bi.data_ptr<float>() : nullptr;
  const float* ubi_ptr = has_qbias ? up_bi.data_ptr<float>() : nullptr;
  const float* dbi_ptr = has_qbias ? down_bi.data_ptr<float>() : nullptr;

  if (x.scalar_type() == torch::kBFloat16 && should_use_sorted_moe_wmma(M, top_k, num_experts)) {
    launch_moe_sorted_wmma_bf16<MoeWeightFormat::kInt8>(
        x_2d,
        idx_c,
        wts_f32,
        gate_i8.data_ptr<int8_t>(),
        gate_sc.data_ptr<float>(),
        gbi_ptr,
        up_i8.data_ptr<int8_t>(),
        up_sc.data_ptr<float>(),
        ubi_ptr,
        down_i8.data_ptr<int8_t>(),
        down_sc.data_ptr<float>(),
        dbi_ptr,
        out_2d,
        M,
        top_k,
        num_experts,
        H_exp,
        D,
        gs_in,
        gs_hid,
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_2d.reshape(orig_sizes);
  }

  auto inter = torch::empty(
      {M, top_k, H_exp}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));

  constexpr int32_t warps = 8;
  dim3 block(warps * 32);
  dim3 grid_gu((H_exp + warps - 1) / warps, M, top_k);
  dim3 grid_dn((D + warps - 1) / warps, M);

  if (x.scalar_type() == torch::kBFloat16) {
    if (has_qbias) {
      moe_int8_gate_up_kernel<__nv_bfloat16, true><<<grid_gu, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          idx_c.data_ptr<int32_t>(),
          gate_i8.data_ptr<int8_t>(),
          gate_sc.data_ptr<float>(),
          gbi_ptr,
          up_i8.data_ptr<int8_t>(),
          up_sc.data_ptr<float>(),
          ubi_ptr,
          inter.data_ptr<float>(),
          M, top_k, H_exp, D, gs_in);
      moe_int8_down_reduce_kernel<__nv_bfloat16, true><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_i8.data_ptr<int8_t>(),
          down_sc.data_ptr<float>(),
          dbi_ptr,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M, top_k, D, H_exp, gs_hid);
    } else {
      moe_int8_gate_up_kernel<__nv_bfloat16, false><<<grid_gu, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          idx_c.data_ptr<int32_t>(),
          gate_i8.data_ptr<int8_t>(),
          gate_sc.data_ptr<float>(),
          nullptr,
          up_i8.data_ptr<int8_t>(),
          up_sc.data_ptr<float>(),
          nullptr,
          inter.data_ptr<float>(),
          M, top_k, H_exp, D, gs_in);
      moe_int8_down_reduce_kernel<__nv_bfloat16, false><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_i8.data_ptr<int8_t>(),
          down_sc.data_ptr<float>(),
          nullptr,
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M, top_k, D, H_exp, gs_hid);
    }
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in moe_int8_grouped_gemm");
    if (has_qbias) {
      moe_int8_gate_up_kernel<float, true><<<grid_gu, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          gate_i8.data_ptr<int8_t>(),
          gate_sc.data_ptr<float>(),
          gbi_ptr,
          up_i8.data_ptr<int8_t>(),
          up_sc.data_ptr<float>(),
          ubi_ptr,
          inter.data_ptr<float>(),
          M, top_k, H_exp, D, gs_in);
      moe_int8_down_reduce_kernel<float, true><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_i8.data_ptr<int8_t>(),
          down_sc.data_ptr<float>(),
          dbi_ptr,
          out_2d.data_ptr<float>(),
          M, top_k, D, H_exp, gs_hid);
    } else {
      moe_int8_gate_up_kernel<float, false><<<grid_gu, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          gate_i8.data_ptr<int8_t>(),
          gate_sc.data_ptr<float>(),
          nullptr,
          up_i8.data_ptr<int8_t>(),
          up_sc.data_ptr<float>(),
          nullptr,
          inter.data_ptr<float>(),
          M, top_k, H_exp, D, gs_in);
      moe_int8_down_reduce_kernel<float, false><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_i8.data_ptr<int8_t>(),
          down_sc.data_ptr<float>(),
          nullptr,
          out_2d.data_ptr<float>(),
          M, top_k, D, H_exp, gs_hid);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_2d.reshape(orig_sizes);
}

torch::Tensor moe_int4_grouped_gemm(
    const torch::Tensor& x,
    const torch::Tensor& top_indices,
    const torch::Tensor& top_weights,
    const torch::Tensor& gate_qw,
    const torch::Tensor& gate_sc,
    const torch::Tensor& gate_zr,
    const torch::Tensor& up_qw,
    const torch::Tensor& up_sc,
    const torch::Tensor& up_zr,
    const torch::Tensor& down_qw,
    const torch::Tensor& down_sc,
    const torch::Tensor& down_zr,
    int32_t gs_in,
    int32_t gs_hid) {
  TORCH_CHECK(
      x.is_cuda() && top_indices.is_cuda() && top_weights.is_cuda() && gate_qw.is_cuda() &&
          gate_sc.is_cuda() && gate_zr.is_cuda() && up_qw.is_cuda() && up_sc.is_cuda() &&
          up_zr.is_cuda() && down_qw.is_cuda() && down_sc.is_cuda() && down_zr.is_cuda(),
      "All tensors in moe_int4_grouped_gemm must be CUDA tensors");
  TORCH_CHECK(
      gate_qw.is_contiguous() && gate_sc.is_contiguous() && gate_zr.is_contiguous() &&
          up_qw.is_contiguous() && up_sc.is_contiguous() && up_zr.is_contiguous() &&
          down_qw.is_contiguous() && down_sc.is_contiguous() && down_zr.is_contiguous(),
      "All MoE INT4 weight/scale/zero tensors must be contiguous");
  const bool packed_zeros = (gate_zr.scalar_type() == torch::kUInt8);
  TORCH_CHECK(
      gate_sc.scalar_type() == x.scalar_type() && up_sc.scalar_type() == x.scalar_type() &&
          down_sc.scalar_type() == x.scalar_type() &&
          ((packed_zeros && up_zr.scalar_type() == torch::kUInt8 &&
            down_zr.scalar_type() == torch::kUInt8) ||
           (!packed_zeros && gate_zr.scalar_type() == x.scalar_type() &&
            up_zr.scalar_type() == x.scalar_type() && down_zr.scalar_type() == x.scalar_type())),
      "MoE INT4 scales must match x and zeros must all be packed uint8 or match x");
  TORCH_CHECK(
      gs_in > 0 && (gs_in % 2) == 0 && gs_hid > 0 && (gs_hid % 2) == 0,
      "gs_in and gs_hid must be positive even integers");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t D = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / D);
  if (M == 0) return torch::empty_like(x);
  const int32_t top_k = static_cast<int32_t>(top_indices.size(1));
  const int32_t num_experts = static_cast<int32_t>(gate_qw.size(0));
  const int32_t H_exp = static_cast<int32_t>(gate_qw.size(1));
  TORCH_CHECK(
      (D % gs_in) == 0 && (H_exp % gs_hid) == 0,
      "D and H_exp must be divisible by gs_in and gs_hid");
  const int32_t ng_in = D / gs_in;
  const int32_t ng_hid = H_exp / gs_hid;
  const int32_t zc_in = packed_zeros ? ((ng_in + 1) / 2) : ng_in;
  const int32_t zc_hid = packed_zeros ? ((ng_hid + 1) / 2) : ng_hid;
  TORCH_CHECK(
      gate_zr.dim() == 3 && gate_zr.size(2) == zc_in &&
          up_zr.dim() == 3 && up_zr.size(2) == zc_in &&
          down_zr.dim() == 3 && down_zr.size(2) == zc_hid,
      "MoE INT4 zero tensor last-dimension mismatch");

  auto x_2d = x.reshape({M, D}).contiguous();
  auto idx_c = top_indices.contiguous();
  auto wts_f32 = top_weights.to(torch::kFloat32).contiguous();
  auto out_2d = torch::empty({M, D}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (x.scalar_type() == torch::kBFloat16 && should_use_sorted_moe_wmma(M, top_k, num_experts)) {
    if (packed_zeros) {
      launch_moe_sorted_wmma_bf16<MoeWeightFormat::kInt4PackedZero>(
          x_2d,
          idx_c,
          wts_f32,
          gate_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(gate_sc.data_ptr<at::BFloat16>()),
          gate_zr.data_ptr<uint8_t>(),
          up_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(up_sc.data_ptr<at::BFloat16>()),
          up_zr.data_ptr<uint8_t>(),
          down_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(down_sc.data_ptr<at::BFloat16>()),
          down_zr.data_ptr<uint8_t>(),
          out_2d,
          M,
          top_k,
          num_experts,
          H_exp,
          D,
          gs_in,
          gs_hid,
          stream);
    } else {
      launch_moe_sorted_wmma_bf16<MoeWeightFormat::kInt4FloatZero>(
          x_2d,
          idx_c,
          wts_f32,
          gate_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(gate_sc.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(gate_zr.data_ptr<at::BFloat16>()),
          up_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(up_sc.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(up_zr.data_ptr<at::BFloat16>()),
          down_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(down_sc.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(down_zr.data_ptr<at::BFloat16>()),
          out_2d,
          M,
          top_k,
          num_experts,
          H_exp,
          D,
          gs_in,
          gs_hid,
          stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_2d.reshape(orig_sizes);
  }

  auto inter = torch::empty(
      {M, top_k, H_exp}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));

  constexpr int32_t warps = 8;
  dim3 block(warps * 32);
  dim3 grid_gu((H_exp + warps - 1) / warps, M, top_k);
  dim3 grid_dn((D + warps - 1) / warps, M);

  if (x.scalar_type() == torch::kBFloat16) {
    if (packed_zeros) {
      moe_int4_gate_up_kernel<__nv_bfloat16, uint8_t><<<grid_gu, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          idx_c.data_ptr<int32_t>(),
          gate_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(gate_sc.data_ptr<at::BFloat16>()),
          gate_zr.data_ptr<uint8_t>(),
          up_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(up_sc.data_ptr<at::BFloat16>()),
          up_zr.data_ptr<uint8_t>(),
          inter.data_ptr<float>(),
          M,
          top_k,
          H_exp,
          D,
          gs_in);
      moe_int4_down_reduce_kernel<__nv_bfloat16, uint8_t><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(down_sc.data_ptr<at::BFloat16>()),
          down_zr.data_ptr<uint8_t>(),
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          top_k,
          D,
          H_exp,
          gs_hid);
    } else {
      moe_int4_gate_up_kernel<__nv_bfloat16, __nv_bfloat16><<<grid_gu, block, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
          idx_c.data_ptr<int32_t>(),
          gate_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(gate_sc.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(gate_zr.data_ptr<at::BFloat16>()),
          up_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(up_sc.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(up_zr.data_ptr<at::BFloat16>()),
          inter.data_ptr<float>(),
          M,
          top_k,
          H_exp,
          D,
          gs_in);
      moe_int4_down_reduce_kernel<__nv_bfloat16, __nv_bfloat16><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_qw.data_ptr<uint8_t>(),
          reinterpret_cast<const __nv_bfloat16*>(down_sc.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(down_zr.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
          M,
          top_k,
          D,
          H_exp,
          gs_hid);
    }
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in moe_int4_grouped_gemm");
    if (packed_zeros) {
      moe_int4_gate_up_kernel<float, uint8_t><<<grid_gu, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          gate_qw.data_ptr<uint8_t>(),
          gate_sc.data_ptr<float>(),
          gate_zr.data_ptr<uint8_t>(),
          up_qw.data_ptr<uint8_t>(),
          up_sc.data_ptr<float>(),
          up_zr.data_ptr<uint8_t>(),
          inter.data_ptr<float>(),
          M,
          top_k,
          H_exp,
          D,
          gs_in);
      moe_int4_down_reduce_kernel<float, uint8_t><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_qw.data_ptr<uint8_t>(),
          down_sc.data_ptr<float>(),
          down_zr.data_ptr<uint8_t>(),
          out_2d.data_ptr<float>(),
          M,
          top_k,
          D,
          H_exp,
          gs_hid);
    } else {
      moe_int4_gate_up_kernel<float, float><<<grid_gu, block, 0, stream>>>(
          x_2d.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          gate_qw.data_ptr<uint8_t>(),
          gate_sc.data_ptr<float>(),
          gate_zr.data_ptr<float>(),
          up_qw.data_ptr<uint8_t>(),
          up_sc.data_ptr<float>(),
          up_zr.data_ptr<float>(),
          inter.data_ptr<float>(),
          M,
          top_k,
          H_exp,
          D,
          gs_in);
      moe_int4_down_reduce_kernel<float, float><<<grid_dn, block, 0, stream>>>(
          inter.data_ptr<float>(),
          idx_c.data_ptr<int32_t>(),
          wts_f32.data_ptr<float>(),
          down_qw.data_ptr<uint8_t>(),
          down_sc.data_ptr<float>(),
          down_zr.data_ptr<float>(),
          out_2d.data_ptr<float>(),
          M,
          top_k,
          D,
          H_exp,
          gs_hid);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_2d.reshape(orig_sizes);
}

torch::Tensor moe_bf16_grouped_gemm(
    const torch::Tensor& x,
    const torch::Tensor& top_indices,
    const torch::Tensor& top_weights,
    const torch::Tensor& gate_w,
    const torch::Tensor& up_w,
    const torch::Tensor& down_w) {
  TORCH_CHECK(
      x.is_cuda() && top_indices.is_cuda() && top_weights.is_cuda() && gate_w.is_cuda() &&
          up_w.is_cuda() && down_w.is_cuda(),
      "All tensors in moe_bf16_grouped_gemm must be CUDA tensors");
  TORCH_CHECK(
      gate_w.scalar_type() == x.scalar_type() && up_w.scalar_type() == x.scalar_type() &&
          down_w.scalar_type() == x.scalar_type(),
      "MoE weight dtypes must match x");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto orig_sizes = x.sizes().vec();
  const int32_t D = static_cast<int32_t>(orig_sizes.back());
  const int32_t M = static_cast<int32_t>(x.numel() / D);
  if (M == 0) return torch::empty_like(x);
  const int32_t top_k = static_cast<int32_t>(top_indices.size(1));
  const int32_t H_exp = static_cast<int32_t>(gate_w.size(1));

  auto x_2d = x.reshape({M, D}).contiguous();
  auto idx_c = top_indices.contiguous();
  auto wts_f32 = top_weights.to(torch::kFloat32).contiguous();
  auto out_2d = torch::empty({M, D}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int32_t num_experts = static_cast<int32_t>(gate_w.size(0));
  if (x.scalar_type() == torch::kBFloat16 && should_use_sorted_moe_wmma(M, top_k, num_experts)) {
    launch_moe_sorted_wmma_bf16<MoeWeightFormat::kBf16>(
        x_2d,
        idx_c,
        wts_f32,
        reinterpret_cast<const __nv_bfloat16*>(gate_w.data_ptr<at::BFloat16>()),
        nullptr,
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(up_w.data_ptr<at::BFloat16>()),
        nullptr,
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(down_w.data_ptr<at::BFloat16>()),
        nullptr,
        nullptr,
        out_2d,
        M,
        top_k,
        num_experts,
        H_exp,
        D,
        1,
        1,
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_2d.reshape(orig_sizes);
  }

  auto inter = torch::empty(
      {M, top_k, H_exp}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));

  constexpr int32_t warps = 8;
  dim3 block(warps * 32);
  dim3 grid_gu((H_exp + warps - 1) / warps, M, top_k);
  dim3 grid_dn((D + warps - 1) / warps, M);

  if (x.scalar_type() == torch::kBFloat16) {
    moe_bf16_gate_up_kernel<__nv_bfloat16><<<grid_gu, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>()),
        idx_c.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(gate_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(up_w.data_ptr<at::BFloat16>()),
        inter.data_ptr<float>(),
        M,
        top_k,
        H_exp,
        D);
    moe_bf16_down_reduce_kernel<__nv_bfloat16><<<grid_dn, block, 0, stream>>>(
        inter.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        wts_f32.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(down_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>()),
        M,
        top_k,
        D,
        H_exp);
  } else {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Unsupported dtype in moe_bf16_grouped_gemm");
    moe_bf16_gate_up_kernel<float><<<grid_gu, block, 0, stream>>>(
        x_2d.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        gate_w.data_ptr<float>(),
        up_w.data_ptr<float>(),
        inter.data_ptr<float>(),
        M,
        top_k,
        H_exp,
        D);
    moe_bf16_down_reduce_kernel<float><<<grid_dn, block, 0, stream>>>(
        inter.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        wts_f32.data_ptr<float>(),
        down_w.data_ptr<float>(),
        out_2d.data_ptr<float>(),
        M,
        top_k,
        D,
        H_exp);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_2d.reshape(orig_sizes);
}

torch::Tensor device_gumbel_sample(
    const torch::Tensor& logits,
    const torch::Tensor& rng_state,
    float temperature,
    int64_t step_salt) {
  TORCH_CHECK(
      logits.is_cuda() && rng_state.is_cuda(),
      "logits and rng_state must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(logits.device());
  const int32_t B = static_cast<int32_t>(logits.size(0));
  const int32_t V = static_cast<int32_t>(logits.size(1));
  TORCH_CHECK(V > 0 && rng_state.numel() >= B, "Invalid vocab_size or rng_state length");
  auto out = torch::empty({B}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
  if (B == 0) return out;

  dim3 grid(B);
  dim3 block(256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (logits.scalar_type() == torch::kBFloat16) {
    device_gumbel_sample_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
        rng_state.data_ptr<int64_t>(),
        nullptr,
        out.data_ptr<int32_t>(),
        B,
        V,
        temperature,
        static_cast<uint64_t>(step_salt));
  } else {
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "Unsupported dtype in device_gumbel_sample");
    device_gumbel_sample_kernel<float><<<grid, block, 0, stream>>>(
        logits.data_ptr<float>(),
        rng_state.data_ptr<int64_t>(),
        nullptr,
        out.data_ptr<int32_t>(),
        B,
        V,
        temperature,
        static_cast<uint64_t>(step_salt));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor device_gumbel_sample_vec(
    const torch::Tensor& logits,
    const torch::Tensor& rng_state,
    const torch::Tensor& temperatures,
    int64_t step_salt) {
  TORCH_CHECK(
      logits.is_cuda() && rng_state.is_cuda() && temperatures.is_cuda(),
      "logits, rng_state, and temperatures must be CUDA tensors");
  TORCH_CHECK(
      temperatures.scalar_type() == torch::kFloat32,
      "temperatures must be float32");
  const c10::cuda::CUDAGuard device_guard(logits.device());
  const int32_t B = static_cast<int32_t>(logits.size(0));
  const int32_t V = static_cast<int32_t>(logits.size(1));
  TORCH_CHECK(
      V > 0 && rng_state.numel() >= B && temperatures.numel() >= B,
      "Invalid vocab_size, rng_state, or temperatures length");
  auto out = torch::empty({B}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
  if (B == 0) return out;

  dim3 grid(B);
  dim3 block(256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (logits.scalar_type() == torch::kBFloat16) {
    device_gumbel_sample_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
        rng_state.data_ptr<int64_t>(),
        temperatures.data_ptr<float>(),
        out.data_ptr<int32_t>(),
        B,
        V,
        1.0f,
        static_cast<uint64_t>(step_salt));
  } else {
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "Unsupported dtype in device_gumbel_sample_vec");
    device_gumbel_sample_kernel<float><<<grid, block, 0, stream>>>(
        logits.data_ptr<float>(),
        rng_state.data_ptr<int64_t>(),
        temperatures.data_ptr<float>(),
        out.data_ptr<int32_t>(),
        B,
        V,
        1.0f,
        static_cast<uint64_t>(step_salt));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace duplexrt::cuda

#endif  // DUPLEXRT_WITH_CUDA
