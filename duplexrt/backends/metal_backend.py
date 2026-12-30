"""Apple Silicon Metal / MLX backend with unified-memory zero-copy buffers and MXFP4 / INT8 kernels."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import mlx.core as mx

from .base import (
    BackendDevice,
    CausalMetadataSlot,
    KVPoolBuffers,
    MoEExpertsHandle,
    QuantizedLinearHandle,
)


class MetalRecurrentPool:
    """Per-slot recurrent/conv state pool enabling zero-copy B=1 execution & O(1) pointer snapshots."""

    def __init__(self, max_slots: int, slot_shape: Sequence[int]) -> None:
        self.max_slots = max_slots
        self.slot_shape = tuple(int(s) for s in slot_shape)
        self.zero_slot = mx.zeros((1, *self.slot_shape), dtype=mx.float32)
        mx.eval(self.zero_slot)
        self.slots: List[mx.array] = [self.zero_slot for _ in range(max_slots)]
        self.active_host_slots: List[int] = []
        self._compiled_batch_buf: Optional[mx.array] = None
        self.dirty_slots: Set[int] = set()


_PAGED_TEMPORAL_ATTN_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg_x = threadgroup_position_in_grid.x;
    uint q_pos = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;

    int batch_size = params[0];
    int q_len = params[1];
    int num_q_heads = params[2];
    int num_kv_heads = params[3];
    int head_dim = params[4];
    int max_pages_per_session = params[5];
    int page_size = params[6];
    int causal_tail = params[7];
    int t_pairs = params[9];
    int h_pairs = params[10];
    int w_pairs = params[11];
    int rope_half_split = params[12];
    int has_q_spatial = params[13];
    int t_per_b = params[14];
    int rope_interleaved = params[15];
    int has_q_rank = params[16];
    int rope_temporal_all_axes = params[17];
    int warps_per_tg = params[18];
    int g_tiles = params[19];

    float rope_base = rope_params[0];
    float time_scale_hz = rope_params[1];

    uint tg_threads = uint(warps_per_tg) * 32u;
    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int group_size = num_q_heads / num_kv_heads;
    int kvh = int(tg_x) / g_tiles;
    int g_local = (int(tg_x) % g_tiles) * warps_per_tg + int(warp_id);
    int qh = kvh * group_size + g_local;
    bool qh_active = (kvh < num_kv_heads) && (g_local < group_size) && (qh < num_q_heads);

    if (int(b) >= batch_size || int(q_pos) >= q_len || kvh >= num_kv_heads) {
        return;
    }

    int total_kv = seq_lens[b];
    int q_valid = q_valid_lens[b];
    ulong out_base = ((ulong(b) * ulong(q_len) + ulong(q_pos)) * ulong(num_q_heads) + ulong(qh)) * ulong(head_dim);
    int max_k_idx = (causal_tail != 0) ? (total_kv - q_valid + int(q_pos)) : (total_kv - 1);
    int limit_kv = metal::min(total_kv, max_k_idx + 1);

    if (total_kv <= 0 || int(q_pos) >= q_valid || limit_kv <= 0) {
        if (qh_active) {
            for (int d = int(lane); d < head_dim; d += 32) {
                out[out_base + ulong(d)] = T(0.0f);
            }
        }
        return;
    }

    constexpr int VEC_N = 16 / sizeof(T);
    struct alignas(16) Vec128 { T elems[VEC_N]; };

    threadgroup float s_k[256];
    threadgroup float s_v[256];
    threadgroup float s_c[128];
    threadgroup float s_s[128];
    threadgroup float s_inv_freq[128];
    threadgroup uchar s_is_t[128];
    threadgroup short s_d0[128];
    threadgroup short s_d1[128];

    int num_pairs = head_dim / 2;
    int sp_pairs = h_pairs + w_pairs;
    for (int pair = int(tid); pair < num_pairs; pair += int(tg_threads)) {
        s_d0[pair] = short((rope_half_split != 0) ? pair : (pair * 2));
        s_d1[pair] = short((rope_half_split != 0) ? (pair + num_pairs) : (pair * 2 + 1));
        s_inv_freq[pair] = metal::pow(rope_base, -float(pair) / float(num_pairs));
        int axis = -1;
        if (rope_interleaved == 2) {
            if (pair < sp_pairs) axis = ((pair % 2) == 0) ? 1 : 2;
            else if (pair < (t_pairs + sp_pairs)) axis = 0;
        } else if (rope_interleaved != 0) {
            if ((pair % 3 == 1) && (pair < h_pairs * 3)) axis = 1;
            else if ((pair % 3 == 2) && (pair < w_pairs * 3)) axis = 2;
            else if (pair < (t_pairs + sp_pairs)) axis = 0;
        } else {
            if (pair < t_pairs) axis = 0;
            else if (pair < t_pairs + h_pairs) axis = 1;
            else if (pair < t_pairs + sp_pairs) axis = 2;
        }
        s_is_t[pair] = uchar(((rope_temporal_all_axes != 0) ? (axis >= 0) : (axis == 0)) ? 1 : 0);
        s_c[pair] = 1.0f;
        s_s[pair] = 0.0f;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float scale = metal::rsqrt(float(head_dim));
    long query_t_ns = (t_per_b == q_len) ? t_now_ns[int(b) * q_len + int(q_pos)] : t_now_ns[b];
    int q_h_coord = (has_q_spatial != 0) ? q_spatial[(int(b) * q_len + int(q_pos)) * 2] : 0;
    int q_w_coord = (has_q_spatial != 0) ? q_spatial[(int(b) * q_len + int(q_pos)) * 2 + 1] : 0;
    int q_rank = (has_q_rank != 0) ? q_causal_ranks[int(b) * q_len + int(q_pos)] : 0;

    float q_reg0[4] = {0.f, 0.f, 0.f, 0.f};
    float q_reg1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    int d0_reg[4] = {0, 0, 0, 0};
    int d1_reg[4] = {0, 0, 0, 0};

    if (qh_active) {
        for (int idx = 0; idx < 4; ++idx) {
            int pair = int(lane) + idx * 32;
            if (pair < num_pairs) {
                int d0 = int(s_d0[pair]);
                int d1 = int(s_d1[pair]);
                d0_reg[idx] = d0;
                d1_reg[idx] = d1;
                float q0 = float(q[out_base + ulong(d0)]) * scale;
                float q1 = float(q[out_base + ulong(d1)]) * scale;
                int axis = -1;
                if (rope_interleaved == 2) {
                    if (pair < sp_pairs) axis = ((pair % 2) == 0) ? 1 : 2;
                    else if (pair < (t_pairs + sp_pairs)) axis = 0;
                } else if (rope_interleaved != 0) {
                    if ((pair % 3 == 1) && (pair < h_pairs * 3)) axis = 1;
                    else if ((pair % 3 == 2) && (pair < w_pairs * 3)) axis = 2;
                    else if (pair < (t_pairs + sp_pairs)) axis = 0;
                } else {
                    if (pair < t_pairs) axis = 0;
                    else if (pair < t_pairs + h_pairs) axis = 1;
                    else if (pair < t_pairs + sp_pairs) axis = 2;
                }
                if (has_q_spatial != 0 && (axis == 1 || axis == 2)) {
                    float qc = (axis == 1) ? float(q_h_coord) : float(q_w_coord);
                    float ang_q = qc * s_inv_freq[pair];
                    float cq = metal::cos(ang_q);
                    float sq = metal::sin(ang_q);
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
    ulong pt_offset = ulong(b) * ulong(max_pages_per_session);
    bool has_cached_trig = false;
    long cached_tok_t_ns = 0;
    bool has_any_t_rot = (rope_temporal_all_axes != 0) ? ((t_pairs + sp_pairs) > 0) : (t_pairs > 0);
    bool vec_aligned = ((head_dim % VEC_N) == 0);

    for (int tok = 0; tok < limit_kv; ++tok) {
        int logical_page = tok / page_size;
        int page_off = tok - logical_page * page_size;
        int phys_page = page_table[pt_offset + ulong(logical_page)];
        if (phys_page < 0) {
            continue;
        }
        int phys_slot = phys_page * page_size + page_off;
        int t_lo = pool_t_obs_ns[phys_slot * 2];
        int t_hi = pool_t_obs_ns[phys_slot * 2 + 1];
        if (t_lo == 0 && uint(t_hi) == 0x80000000u) {
            continue;
        }
        long tok_t_ns = long(uint(t_lo)) | (long(t_hi) << 32);
        if (has_q_rank != 0 && (tok_t_ns > query_t_ns || (tok_t_ns == query_t_ns && pool_causal_rank[phys_slot] > q_rank))) {
            continue;
        }
        ulong kv_base = (ulong(phys_slot) * ulong(num_kv_heads) + ulong(kvh)) * ulong(head_dim);

        if (vec_aligned && ((kv_base % ulong(VEC_N)) == 0UL)) {
            const device Vec128* kp_v = reinterpret_cast<const device Vec128*>(k_pool + kv_base);
            const device Vec128* vp_v = reinterpret_cast<const device Vec128*>(v_pool + kv_base);
            int num_vec = head_dim / VEC_N;
            for (int vi = int(tid); vi < num_vec; vi += int(tg_threads)) {
                Vec128 kv_vec = kp_v[vi];
                Vec128 vv_vec = vp_v[vi];
                int base_d = vi * VEC_N;
                for (int j = 0; j < VEC_N; ++j) {
                    s_k[base_d + j] = float(kv_vec.elems[j]);
                    s_v[base_d + j] = float(vv_vec.elems[j]);
                }
            }
        } else {
            for (int d = int(tid); d < head_dim; d += int(tg_threads)) {
                s_k[d] = float(k_pool[kv_base + ulong(d)]);
                s_v[d] = float(v_pool[kv_base + ulong(d)]);
            }
        }

        if (has_any_t_rot && (!has_cached_trig || tok_t_ns != cached_tok_t_ns)) {
            cached_tok_t_ns = tok_t_ns;
            has_cached_trig = true;
            float dt_units = float(query_t_ns - tok_t_ns) * 1e-9f * time_scale_hz;
            for (int pair = int(tid); pair < num_pairs; pair += int(tg_threads)) {
                if (s_is_t[pair] != 0) {
                    float angle = -dt_units * s_inv_freq[pair];
                    s_c[pair] = metal::cos(angle);
                    s_s[pair] = metal::sin(angle);
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (has_any_t_rot) {
            for (int pair = int(tid); pair < num_pairs; pair += int(tg_threads)) {
                if (s_is_t[pair] != 0) {
                    int d0 = int(s_d0[pair]);
                    int d1 = int(s_d1[pair]);
                    float k0 = s_k[d0];
                    float k1 = s_k[d1];
                    float c = s_c[pair];
                    float s = s_s[pair];
                    s_k[d0] = k0 * c - k1 * s;
                    s_k[d1] = k0 * s + k1 * c;
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (qh_active) {
            float partial_dot = 0.0f;
            for (int idx = 0; idx < 4; ++idx) {
                int pair = int(lane) + idx * 32;
                if (pair < num_pairs) {
                    partial_dot += q_reg0[idx] * s_k[d0_reg[idx]] + q_reg1[idx] * s_k[d1_reg[idx]];
                }
            }
            float score = metal::simd_sum(partial_dot);
            float m_new = metal::max(m_prev, score);
            float exp_prev = metal::exp(m_prev - m_new);
            float exp_cur = metal::exp(score - m_new);
            l_prev = l_prev * exp_prev + exp_cur;
            for (int idx = 0; idx < 4; ++idx) {
                int pair = int(lane) + idx * 32;
                if (pair < num_pairs) {
                    acc0[idx] = acc0[idx] * exp_prev + exp_cur * s_v[d0_reg[idx]];
                    acc1[idx] = acc1[idx] * exp_prev + exp_cur * s_v[d1_reg[idx]];
                }
            }
            m_prev = m_new;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (qh_active) {
        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (int idx = 0; idx < 4; ++idx) {
            int pair = int(lane) + idx * 32;
            if (pair < num_pairs) {
                out[out_base + ulong(d0_reg[idx])] = T(acc0[idx] * inv_l);
                out[out_base + ulong(d1_reg[idx])] = T(acc1[idx] * inv_l);
            }
        }
    }
"""


_PAGED_ATTN_SPLITK_PART_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg_x = threadgroup_position_in_grid.x;
    uint q_split = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;

    int batch_size = params[0];
    int q_len = params[1];
    int num_q_heads = params[2];
    int num_kv_heads = params[3];
    int head_dim = params[4];
    int max_pages_per_session = params[5];
    int page_size = params[6];
    int causal_tail = params[7];
    int num_splits = params[8];
    int t_pairs = params[9];
    int h_pairs = params[10];
    int w_pairs = params[11];
    int rope_half_split = params[12];
    int has_q_spatial = params[13];
    int t_per_b = params[14];
    int rope_interleaved = params[15];
    int has_q_rank = params[16];
    int rope_temporal_all_axes = params[17];
    int warps_per_tg = params[18];
    int g_tiles = params[19];

    int q_pos = int(q_split) / num_splits;
    int split_id = int(q_split) % num_splits;

    uint tg_threads = uint(warps_per_tg) * 32u;
    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int group_size = num_q_heads / num_kv_heads;
    int kvh = int(tg_x) / g_tiles;
    int g_local = (int(tg_x) % g_tiles) * warps_per_tg + int(warp_id);
    int qh = kvh * group_size + g_local;
    bool qh_active = (kvh < num_kv_heads) && (g_local < group_size) && (qh < num_q_heads);

    if (int(b) >= batch_size || q_pos >= q_len || kvh >= num_kv_heads) {
        return;
    }

    ulong split_idx = (((ulong(b) * ulong(q_len) + ulong(q_pos)) * ulong(num_q_heads) + ulong(qh)) * ulong(num_splits)) + ulong(split_id);
    ulong acc_base = split_idx * ulong(head_dim);

    int total_kv = seq_lens[b];
    int q_valid = q_valid_lens[b];
    int max_k_idx = (causal_tail != 0) ? (total_kv - q_valid + q_pos) : (total_kv - 1);
    int limit_kv = metal::min(total_kv, max_k_idx + 1);
    int active_pages = metal::max(1, (limit_kv + page_size - 1) / page_size);
    int pages_per_split = metal::max(1, (active_pages + num_splits - 1) / num_splits);
    int tok_start = split_id * pages_per_split * page_size;
    int tok_end = metal::min(limit_kv, (split_id + 1) * pages_per_split * page_size);

    if (total_kv <= 0 || q_pos >= q_valid || limit_kv <= 0 || tok_start >= tok_end) {
        if (qh_active) {
            if (lane == 0) {
                partial_m[split_idx] = -1e30f;
                partial_l[split_idx] = 0.0f;
            }
            for (int d = int(lane); d < head_dim; d += 32) {
                partial_acc[acc_base + ulong(d)] = 0.0f;
            }
        }
        return;
    }

    constexpr int VEC_N = 16 / sizeof(T);
    struct alignas(16) Vec128 { T elems[VEC_N]; };

    threadgroup float s_k[256];
    threadgroup float s_v[256];
    threadgroup float s_c[128];
    threadgroup float s_s[128];
    threadgroup float s_inv_freq[128];
    threadgroup uchar s_is_t[128];
    threadgroup short s_d0[128];
    threadgroup short s_d1[128];

    float rope_base = rope_params[0];
    float time_scale_hz = rope_params[1];
    int num_pairs = head_dim / 2;
    int sp_pairs = h_pairs + w_pairs;
    for (int pair = int(tid); pair < num_pairs; pair += int(tg_threads)) {
        s_d0[pair] = short((rope_half_split != 0) ? pair : (pair * 2));
        s_d1[pair] = short((rope_half_split != 0) ? (pair + num_pairs) : (pair * 2 + 1));
        s_inv_freq[pair] = metal::pow(rope_base, -float(pair) / float(num_pairs));
        int axis = -1;
        if (rope_interleaved == 2) {
            if (pair < sp_pairs) axis = ((pair % 2) == 0) ? 1 : 2;
            else if (pair < (t_pairs + sp_pairs)) axis = 0;
        } else if (rope_interleaved != 0) {
            if ((pair % 3 == 1) && (pair < h_pairs * 3)) axis = 1;
            else if ((pair % 3 == 2) && (pair < w_pairs * 3)) axis = 2;
            else if (pair < (t_pairs + sp_pairs)) axis = 0;
        } else {
            if (pair < t_pairs) axis = 0;
            else if (pair < t_pairs + h_pairs) axis = 1;
            else if (pair < t_pairs + sp_pairs) axis = 2;
        }
        s_is_t[pair] = uchar(((rope_temporal_all_axes != 0) ? (axis >= 0) : (axis == 0)) ? 1 : 0);
        s_c[pair] = 1.0f;
        s_s[pair] = 0.0f;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    ulong q_base = ((ulong(b) * ulong(q_len) + ulong(q_pos)) * ulong(num_q_heads) + ulong(qh)) * ulong(head_dim);
    float scale = metal::rsqrt(float(head_dim));
    long query_t_ns = (t_per_b == q_len) ? t_now_ns[int(b) * q_len + q_pos] : t_now_ns[b];
    int q_h_coord = (has_q_spatial != 0) ? q_spatial[(int(b) * q_len + q_pos) * 2] : 0;
    int q_w_coord = (has_q_spatial != 0) ? q_spatial[(int(b) * q_len + q_pos) * 2 + 1] : 0;
    int q_rank = (has_q_rank != 0) ? q_causal_ranks[int(b) * q_len + q_pos] : 0;

    float q_reg0[4] = {0.f, 0.f, 0.f, 0.f};
    float q_reg1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    int d0_reg[4] = {0, 0, 0, 0};
    int d1_reg[4] = {0, 0, 0, 0};

    if (qh_active) {
        for (int idx = 0; idx < 4; ++idx) {
            int pair = int(lane) + idx * 32;
            if (pair < num_pairs) {
                int d0 = int(s_d0[pair]);
                int d1 = int(s_d1[pair]);
                d0_reg[idx] = d0;
                d1_reg[idx] = d1;
                float q0 = float(q[q_base + ulong(d0)]) * scale;
                float q1 = float(q[q_base + ulong(d1)]) * scale;
                int axis = -1;
                if (rope_interleaved == 2) {
                    if (pair < sp_pairs) axis = ((pair % 2) == 0) ? 1 : 2;
                    else if (pair < (t_pairs + sp_pairs)) axis = 0;
                } else if (rope_interleaved != 0) {
                    if ((pair % 3 == 1) && (pair < h_pairs * 3)) axis = 1;
                    else if ((pair % 3 == 2) && (pair < w_pairs * 3)) axis = 2;
                    else if (pair < (t_pairs + sp_pairs)) axis = 0;
                } else {
                    if (pair < t_pairs) axis = 0;
                    else if (pair < t_pairs + h_pairs) axis = 1;
                    else if (pair < t_pairs + sp_pairs) axis = 2;
                }
                if (has_q_spatial != 0 && (axis == 1 || axis == 2)) {
                    float qc = (axis == 1) ? float(q_h_coord) : float(q_w_coord);
                    float ang_q = qc * s_inv_freq[pair];
                    float cq = metal::cos(ang_q);
                    float sq = metal::sin(ang_q);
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
    ulong pt_offset = ulong(b) * ulong(max_pages_per_session);
    bool has_cached_trig = false;
    long cached_tok_t_ns = 0;
    bool has_any_t_rot = (rope_temporal_all_axes != 0) ? ((t_pairs + sp_pairs) > 0) : (t_pairs > 0);
    bool vec_aligned = ((head_dim % VEC_N) == 0);

    for (int tok = tok_start; tok < tok_end; ++tok) {
        int logical_page = tok / page_size;
        int page_off = tok - logical_page * page_size;
        int phys_page = page_table[pt_offset + ulong(logical_page)];
        if (phys_page < 0) {
            continue;
        }
        int phys_slot = phys_page * page_size + page_off;
        int t_lo = pool_t_obs_ns[phys_slot * 2];
        int t_hi = pool_t_obs_ns[phys_slot * 2 + 1];
        if (t_lo == 0 && uint(t_hi) == 0x80000000u) {
            continue;
        }
        long tok_t_ns = long(uint(t_lo)) | (long(t_hi) << 32);
        if (has_q_rank != 0 && (tok_t_ns > query_t_ns || (tok_t_ns == query_t_ns && pool_causal_rank[phys_slot] > q_rank))) {
            continue;
        }
        ulong kv_base = (ulong(phys_slot) * ulong(num_kv_heads) + ulong(kvh)) * ulong(head_dim);

        if (vec_aligned && ((kv_base % ulong(VEC_N)) == 0UL)) {
            const device Vec128* kp_v = reinterpret_cast<const device Vec128*>(k_pool + kv_base);
            const device Vec128* vp_v = reinterpret_cast<const device Vec128*>(v_pool + kv_base);
            int num_vec = head_dim / VEC_N;
            for (int vi = int(tid); vi < num_vec; vi += int(tg_threads)) {
                Vec128 kv_vec = kp_v[vi];
                Vec128 vv_vec = vp_v[vi];
                int base_d = vi * VEC_N;
                for (int j = 0; j < VEC_N; ++j) {
                    s_k[base_d + j] = float(kv_vec.elems[j]);
                    s_v[base_d + j] = float(vv_vec.elems[j]);
                }
            }
        } else {
            for (int d = int(tid); d < head_dim; d += int(tg_threads)) {
                s_k[d] = float(k_pool[kv_base + ulong(d)]);
                s_v[d] = float(v_pool[kv_base + ulong(d)]);
            }
        }

        if (has_any_t_rot && (!has_cached_trig || tok_t_ns != cached_tok_t_ns)) {
            cached_tok_t_ns = tok_t_ns;
            has_cached_trig = true;
            float dt_units = float(query_t_ns - tok_t_ns) * 1e-9f * time_scale_hz;
            for (int pair = int(tid); pair < num_pairs; pair += int(tg_threads)) {
                if (s_is_t[pair] != 0) {
                    float angle = -dt_units * s_inv_freq[pair];
                    s_c[pair] = metal::cos(angle);
                    s_s[pair] = metal::sin(angle);
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (has_any_t_rot) {
            for (int pair = int(tid); pair < num_pairs; pair += int(tg_threads)) {
                if (s_is_t[pair] != 0) {
                    int d0 = int(s_d0[pair]);
                    int d1 = int(s_d1[pair]);
                    float k0 = s_k[d0];
                    float k1 = s_k[d1];
                    float c = s_c[pair];
                    float s = s_s[pair];
                    s_k[d0] = k0 * c - k1 * s;
                    s_k[d1] = k0 * s + k1 * c;
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (qh_active) {
            float partial_dot = 0.0f;
            for (int idx = 0; idx < 4; ++idx) {
                int pair = int(lane) + idx * 32;
                if (pair < num_pairs) {
                    partial_dot += q_reg0[idx] * s_k[d0_reg[idx]] + q_reg1[idx] * s_k[d1_reg[idx]];
                }
            }
            float score = metal::simd_sum(partial_dot);
            float m_new = metal::max(m_prev, score);
            float exp_prev = metal::exp(m_prev - m_new);
            float exp_cur = metal::exp(score - m_new);
            l_prev = l_prev * exp_prev + exp_cur;
            for (int idx = 0; idx < 4; ++idx) {
                int pair = int(lane) + idx * 32;
                if (pair < num_pairs) {
                    acc0[idx] = acc0[idx] * exp_prev + exp_cur * s_v[d0_reg[idx]];
                    acc1[idx] = acc1[idx] * exp_prev + exp_cur * s_v[d1_reg[idx]];
                }
            }
            m_prev = m_new;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (qh_active) {
        if (lane == 0) {
            partial_m[split_idx] = m_prev;
            partial_l[split_idx] = l_prev;
        }
        for (int idx = 0; idx < 4; ++idx) {
            int pair = int(lane) + idx * 32;
            if (pair < num_pairs) {
                partial_acc[acc_base + ulong(d0_reg[idx])] = acc0[idx];
                partial_acc[acc_base + ulong(d1_reg[idx])] = acc1[idx];
            }
        }
    }
"""


_PAGED_ATTN_SPLITK_REDUCE_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint qh = threadgroup_position_in_grid.x;
    uint q_pos = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;

    int batch_size = params[0];
    int q_len = params[1];
    int num_q_heads = params[2];
    int head_dim = params[4];
    int causal_tail = params[7];
    int num_splits = params[8];

    if (int(b) >= batch_size || int(q_pos) >= q_len || int(qh) >= num_q_heads) {
        return;
    }

    int total_kv = seq_lens[b];
    int q_valid = q_valid_lens[b];
    int max_k_idx = (causal_tail != 0) ? (total_kv - q_valid + int(q_pos)) : (total_kv - 1);
    int limit_kv = metal::min(total_kv, max_k_idx + 1);
    ulong out_base = ((ulong(b) * ulong(q_len) + ulong(q_pos)) * ulong(num_q_heads) + ulong(qh)) * ulong(head_dim);

    if (total_kv <= 0 || int(q_pos) >= q_valid || limit_kv <= 0) {
        for (int d = int(lane); d < head_dim; d += 32) {
            out[out_base + ulong(d)] = T(0.0f);
        }
        return;
    }

    ulong split_base = ((ulong(b) * ulong(q_len) + ulong(q_pos)) * ulong(num_q_heads) + ulong(qh)) * ulong(num_splits);
    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[split_base + ulong(s)] > 0.0f) {
            m_global = metal::max(m_global, partial_m[split_base + ulong(s)]);
        }
    }

    float l_global = 0.0f;
    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < num_splits; ++s) {
        float ls = partial_l[split_base + ulong(s)];
        if (ls <= 0.0f) {
            continue;
        }
        float w = metal::exp(partial_m[split_base + ulong(s)] - m_global);
        l_global += ls * w;
        ulong acc_off = (split_base + ulong(s)) * ulong(head_dim);
        for (int k = 0; k < 8; ++k) {
            int d = int(lane) + k * 32;
            if (d < head_dim) {
                acc_g[k] += w * partial_acc[acc_off + ulong(d)];
            }
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    for (int k = 0; k < 8; ++k) {
        int d = int(lane) + k * 32;
        if (d < head_dim) {
            out[out_base + ulong(d)] = T(acc_g[k] * inv_l);
        }
    }
"""


_RECURRENT_SCAN_SOURCE = """
    uint j = thread_position_in_threadgroup.x;
    uint h = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;

    int batch_size = params[0];
    int seq_len = params[1];
    int num_v_heads = params[2];
    int head_dim = params[3];
    int num_k_heads = params[4];
    int l2norm_q = params[5];

    if (int(b) >= batch_size || int(h) >= num_v_heads || int(j) >= head_dim) {
        return;
    }

    threadgroup float s_q[128];
    threadgroup float s_k[128];

    int hk = int(h) / (num_v_heads / num_k_heads);
    int slot = slot_ids[b];
    int valid_L = valid_lens[b];
    ulong mat_base = ((ulong(slot) * ulong(num_v_heads) + ulong(h)) * ulong(head_dim)) * ulong(head_dim);

    float col[128];
    for (int i = 0; i < head_dim; ++i) {
        col[i] = state_pool_in[mat_base + ulong(i * head_dim) + ulong(j)];
    }

    float q_scale = metal::rsqrt(float(head_dim));
    for (int t = 0; t < seq_len; ++t) {
        ulong v_base = ((ulong(b) * ulong(seq_len) + ulong(t)) * ulong(num_v_heads) + ulong(h)) * ulong(head_dim);
        if (t >= valid_L) {
            out[v_base + ulong(j)] = T(0.0f);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            continue;
        }
        ulong qk_base = ((ulong(b) * ulong(seq_len) + ulong(t)) * ulong(num_k_heads) + ulong(hk)) * ulong(head_dim);

        s_q[j] = float(q[qk_base + ulong(j)]);
        s_k[j] = float(k[qk_base + ulong(j)]);
        float vj = float(v[v_base + ulong(j)]);
        ulong gate_idx = (ulong(b) * ulong(seq_len) + ulong(t)) * ulong(num_v_heads) + ulong(h);
        float g = float(decay[gate_idx]);
        float b_step = float(beta[gate_idx]);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float k_norm_sq = 0.0f;
        float q_norm_sq = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            k_norm_sq += s_k[i] * s_k[i];
            if (l2norm_q != 0) {
                q_norm_sq += s_q[i] * s_q[i];
            }
        }
        float k_inv = metal::rsqrt(k_norm_sq + 1e-6f);
        float q_eff_scale = (l2norm_q != 0) ? (q_scale * metal::rsqrt(q_norm_sq + 1e-6f)) : q_scale;

        float v_hat_j = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            v_hat_j += col[i] * (s_k[i] * k_inv);
        }
        float delta_j = b_step * (vj - g * v_hat_j);

        float out_j = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            col[i] = g * col[i] + (s_k[i] * k_inv) * delta_j;
            out_j += col[i] * (s_q[i] * q_eff_scale);
        }
        out[v_base + ulong(j)] = T(out_j);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < head_dim; ++i) {
        state_pool_out[mat_base + ulong(i * head_dim) + ulong(j)] = col[i];
    }
"""


_STREAMING_CONV1D_SOURCE = """
    uint c = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;

    int batch_size = params[0];
    int seq_len = params[1];
    int channels = params[2];
    int kernel_size = params[3];
    int apply_silu = params[4];

    if (int(b) >= batch_size || int(c) >= channels) {
        return;
    }

    int state_len = kernel_size - 1;
    int slot = slot_ids[b];
    int valid_L = valid_lens[b];
    ulong st_base = (ulong(slot) * ulong(channels) + ulong(c)) * ulong(state_len);

    float hist[16];
    for (int k = 0; k < state_len; ++k) {
        hist[k] = conv_state_in[st_base + ulong(k)];
    }

    float w_reg[17];
    for (int k = 0; k < kernel_size; ++k) {
        w_reg[k] = float(weight[ulong(c) * ulong(kernel_size) + ulong(k)]);
    }
    float b_val = float(bias[c]);

    for (int t = 0; t < seq_len; ++t) {
        ulong idx = (ulong(b) * ulong(seq_len) + ulong(t)) * ulong(channels) + ulong(c);
        if (t >= valid_L) {
            out[idx] = T(0.0f);
            continue;
        }
        float cur = float(x[idx]);
        float acc = b_val + w_reg[state_len] * cur;
        for (int k = 0; k < state_len; ++k) {
            acc += w_reg[k] * hist[k];
        }
        if (apply_silu != 0) {
            acc = acc / (1.0f + metal::exp(-acc));
        }
        out[idx] = T(acc);

        for (int k = 0; k + 1 < state_len; ++k) {
            hist[k] = hist[k + 1];
        }
        if (state_len > 0) {
            hist[state_len - 1] = cur;
        }
    }

    for (int k = 0; k < state_len; ++k) {
        conv_state_out[st_base + ulong(k)] = hist[k];
    }
"""


_DEVICE_GUMBEL_SAMPLE_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint b = threadgroup_position_in_grid.x;

    int batch_size = params[0];
    int vocab_size = params[1];
    int temp_is_vec = params[2];
    ulong step_salt = ulong(salt_param[0]);

    if (int(b) >= batch_size) {
        return;
    }
    float temperature = temp_is_vec ? temp_param[b] : temp_param[0];

    threadgroup float s_vals[256];
    threadgroup int s_idxs[256];

    ulong seed = ulong(rng_state[b]) ^ (step_salt * 0xD1B54A32D192ED03UL);
    ulong row_base = ulong(b) * ulong(vocab_size);

    float best_val = -1e30f;
    int best_idx = 0;
    bool greedy = (temperature <= 1e-5f);
    float inv_temp = greedy ? 1.0f : (1.0f / temperature);

    for (int v = int(tid); v < vocab_size; v += 256) {
        float score = float(logits[row_base + ulong(v)]) * inv_temp;
        if (!greedy) {
            ulong z = seed + (ulong(v) + 1UL) * 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z = z ^ (z >> 31);
            float u = float(z >> 40) * (1.0f / 16777216.0f);
            u = metal::clamp(u, 1e-7f, 1.0f - 1e-7f);
            score -= metal::log(-metal::log(u));
        }
        if (score > best_val) {
            best_val = score;
            best_idx = v;
        }
    }

    s_vals[tid] = best_val;
    s_idxs[tid] = best_idx;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_vals[tid + stride] > s_vals[tid]) {
                s_vals[tid] = s_vals[tid + stride];
                s_idxs[tid] = s_idxs[tid + stride];
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        sampled_ids[b] = s_idxs[0];
    }
"""


class MetalBackend(BackendDevice):
    """Native Apple Silicon Metal 4 / MLX backend with UMA zero-copy and MXFP4/4-bit TensorOps."""

    name = "metal"
    is_unified_memory = True

    def __init__(self) -> None:
        if not mx.metal.is_available():
            raise RuntimeError("Metal GPU is not available on this host")
        self._paged_attn_kernel = mx.fast.metal_kernel(
            name="mf_paged_temporal_attn",
            input_names=[
                "q",
                "k_pool",
                "v_pool",
                "pool_t_obs_ns",
                "pool_causal_rank",
                "page_table",
                "seq_lens",
                "q_valid_lens",
                "t_now_ns",
                "q_spatial",
                "q_causal_ranks",
                "params",
                "rope_params",
            ],
            output_names=["out"],
            source=_PAGED_TEMPORAL_ATTN_SOURCE,
        )
        self._paged_attn_splitk_part_kernel = mx.fast.metal_kernel(
            name="mf_paged_attn_splitk_part",
            input_names=[
                "q",
                "k_pool",
                "v_pool",
                "pool_t_obs_ns",
                "pool_causal_rank",
                "page_table",
                "seq_lens",
                "q_valid_lens",
                "t_now_ns",
                "q_spatial",
                "q_causal_ranks",
                "params",
                "rope_params",
            ],
            output_names=["partial_m", "partial_l", "partial_acc"],
            source=_PAGED_ATTN_SPLITK_PART_SOURCE,
        )
        self._paged_attn_splitk_reduce_kernel = mx.fast.metal_kernel(
            name="mf_paged_attn_splitk_reduce",
            input_names=[
                "partial_m",
                "partial_l",
                "partial_acc",
                "seq_lens",
                "q_valid_lens",
                "params",
            ],
            output_names=["out"],
            source=_PAGED_ATTN_SPLITK_REDUCE_SOURCE,
        )
        self._gumbel_sample_kernel = mx.fast.metal_kernel(
            name="mf_device_gumbel_sample",
            input_names=["logits", "rng_state", "params", "temp_param", "salt_param"],
            output_names=["sampled_ids"],
            source=_DEVICE_GUMBEL_SAMPLE_SOURCE,
        )
        self._recurrent_local_kernel = mx.fast.metal_kernel(
            name="mf_recurrent_local_scan",
            input_names=[
                "q",
                "k",
                "v",
                "decay",
                "beta",
                "state_pool_in",
                "slot_ids",
                "valid_lens",
                "params",
            ],
            output_names=["out", "state_pool_out"],
            source=_RECURRENT_SCAN_SOURCE,
        )
        self._conv_local_kernel = mx.fast.metal_kernel(
            name="mf_conv1d_local",
            input_names=[
                "x",
                "weight",
                "bias",
                "conv_state_in",
                "slot_ids",
                "valid_lens",
                "params",
            ],
            output_names=["out", "conv_state_out"],
            source=_STREAMING_CONV1D_SOURCE,
        )
        self._compiling_depth: int = 0
        self._active_meta_slots: List[CausalMetadataSlot] = []
        self._pending_meta_outputs: List[Any] = []
        self._pending_meta_kv_pools: List[KVPoolBuffers] = []
        self._last_eval_fence: Optional[mx.array] = None
        self._bg_inflight_fence: Optional[mx.array] = None

    def _track_meta_output(self, out: Any) -> Any:
        if self._compiling_depth == 0 and self._active_meta_slots:
            self._pending_meta_outputs.append(out)
        return out

    def _track_meta_kv_pool(self, kv_pool: KVPoolBuffers) -> None:
        if (
            self._compiling_depth == 0
            and self._active_meta_slots
            and kv_pool not in self._pending_meta_kv_pools
        ):
            self._pending_meta_kv_pools.append(kv_pool)

    @staticmethod
    def _resolve_dtype(dtype: str) -> mx.Dtype:
        if dtype == "bf16":
            return mx.bfloat16
        if dtype == "fp16":
            return mx.float16
        if dtype == "fp32":
            return mx.float32
        if dtype == "int32":
            return mx.int32
        if dtype == "int64":
            return mx.int64
        raise ValueError(f"Unsupported dtype: {dtype}")

    @staticmethod
    def _to_bf16_mx(arr: Any) -> mx.array:
        if isinstance(arr, mx.array):
            return arr if arr.dtype == mx.bfloat16 else arr.astype(mx.bfloat16)
        if isinstance(arr, np.ndarray) and arr.dtype == np.uint16:
            return mx.array(arr).view(mx.bfloat16)
        return mx.array(arr).astype(mx.bfloat16)

    def to_device(self, arr: Any, dtype: str = "bf16") -> mx.array:
        target = self._resolve_dtype(dtype)
        if isinstance(arr, mx.array):
            return arr.astype(target) if arr.dtype != target else arr
        if isinstance(arr, np.ndarray) and arr.dtype == np.uint16:
            bf = mx.array(arr).view(mx.bfloat16)
            return bf if target == mx.bfloat16 else bf.astype(target)
        # Unified Memory Architecture: mx.array wraps host buffer directly on Apple Silicon.
        return mx.array(arr).astype(target)

    def to_numpy_f32(self, tensor: Any) -> np.ndarray:
        t = tensor if tensor.dtype == mx.float32 else tensor.astype(mx.float32)
        mx.eval(t)
        return np.array(t, copy=False)

    def to_numpy_i32(self, tensor: Any) -> np.ndarray:
        t = tensor if tensor.dtype == mx.int32 else tensor.astype(mx.int32)
        mx.eval(t)
        return np.array(t, copy=False)

    def scalar_i32(self, tensor: Any) -> int:
        t = tensor if tensor.dtype == mx.int32 else tensor.astype(mx.int32)
        if t.ndim == 0 or t.size == 1:
            return int(t.item())
        return int(t.reshape((-1,))[0].item())

    def zeros(self, shape: Sequence[int], dtype: str = "bf16") -> mx.array:
        return mx.zeros(tuple(shape), dtype=self._resolve_dtype(dtype))

    def int32_tensor(
        self, values: Sequence[int] | np.ndarray, shape: Optional[Sequence[int]] = None
    ) -> mx.array:
        src = values if isinstance(values, (mx.array, np.ndarray)) else np.asarray(values, dtype=np.int32)
        arr = mx.array(src, dtype=mx.int32)
        if shape is not None:
            arr = arr.reshape(tuple(shape))
        return arr

    def int64_tensor(
        self, values: Sequence[int] | np.ndarray, shape: Optional[Sequence[int]] = None
    ) -> mx.array:
        src = values if isinstance(values, (mx.array, np.ndarray)) else np.asarray(values, dtype=np.int64)
        arr = mx.array(src, dtype=mx.int64)
        if shape is not None:
            arr = arr.reshape(tuple(shape))
        return arr

    def allocate_metadata_slot(
        self, batch_bucket: int, seq_bucket: int, page_table_capacity: int
    ) -> CausalMetadataSlot:
        q_slots = batch_bucket * seq_bucket
        ws_d = mx.full((q_slots,), -1, dtype=mx.int32)
        tobs_d = mx.zeros((q_slots,), dtype=mx.int64)
        pt_d = mx.full((batch_bucket, page_table_capacity), -1, dtype=mx.int32)
        sl_d = mx.zeros((batch_bucket,), dtype=mx.int32)
        qv_d = mx.zeros((batch_bucket,), dtype=mx.int32)
        tn_d = mx.zeros((batch_bucket,), dtype=mx.int64)
        tng_d = mx.zeros((batch_bucket, seq_bucket), dtype=mx.int64)
        ksp_d = mx.zeros((q_slots, 2), dtype=mx.int32)
        qsp_d = mx.zeros((batch_bucket, seq_bucket, 2), dtype=mx.int32)
        krk_d = mx.zeros((q_slots,), dtype=mx.int32)
        qrk_d = mx.zeros((batch_bucket, seq_bucket), dtype=mx.int32)
        li_d = mx.zeros((batch_bucket,), dtype=mx.int32)
        rs_d = mx.zeros((batch_bucket,), dtype=mx.int64)
        rt_d = mx.zeros((batch_bucket,), dtype=mx.float32)
        mx.eval(
            ws_d,
            tobs_d,
            pt_d,
            sl_d,
            qv_d,
            tn_d,
            tng_d,
            ksp_d,
            qsp_d,
            krk_d,
            qrk_d,
            li_d,
            rs_d,
            rt_d,
        )
        dev_bufs: Dict[str, Any] = {
            "ws": ws_d,
            "tobs": tobs_d,
            "pt": pt_d,
            "sl": sl_d,
            "qv": qv_d,
            "tn": tn_d,
            "tng": tng_d,
            "ksp": ksp_d,
            "qsp": qsp_d,
            "krk": krk_d,
            "qrk": qrk_d,
            "li": li_d,
            "rs": rs_d,
            "rt": rt_d,
            "fence": None,
        }
        return CausalMetadataSlot(
            batch_bucket=batch_bucket,
            seq_bucket=seq_bucket,
            page_table_capacity=page_table_capacity,
            write_slots_np=np.array(ws_d, copy=False),
            token_t_obs_ns_np=np.array(tobs_d, copy=False),
            page_table_np=np.array(pt_d, copy=False),
            seq_lens_np=np.array(sl_d, copy=False),
            q_valid_lens_np=np.array(qv_d, copy=False),
            t_now_ns_np=np.array(tn_d, copy=False),
            t_now_grid_np=np.array(tng_d, copy=False),
            k_spatial_np=np.array(ksp_d, copy=False),
            q_spatial_np=np.array(qsp_d, copy=False),
            k_ranks_np=np.array(krk_d, copy=False),
            q_ranks_np=np.array(qrk_d, copy=False),
            last_idx_np=np.array(li_d, copy=False),
            rng_seeds_np=np.array(rs_d, copy=False),
            rng_temps_np=np.array(rt_d, copy=False),
            device_buffers=dev_bufs,
        )

    def wait_metadata_slot(self, slot: CausalMetadataSlot) -> None:
        db = slot.device_buffers
        if db is None:
            return
        if slot.has_pending_lazy_graph:
            self.eval_outputs(())
        fence = db.get("fence")
        if fence is not None:
            mx.eval(fence)
            db["fence"] = None

    def upload_causal_metadata(
        self,
        slot: CausalMetadataSlot,
        *,
        grid_time: bool = False,
        include_spatial: bool = False,
        include_ranks: bool = False,
        include_last_idx: bool = False,
        include_rng: bool = False,
        include_rng_temps: bool = False,
    ) -> Tuple[Any, ...]:
        db = slot.device_buffers
        if db is None:
            return super().upload_causal_metadata(
                slot,
                grid_time=grid_time,
                include_spatial=include_spatial,
                include_ranks=include_ranks,
                include_last_idx=include_last_idx,
                include_rng=include_rng,
                include_rng_temps=include_rng_temps,
            )
        slot.has_pending_lazy_graph = True
        if all(s is not slot for s in self._active_meta_slots):
            self._active_meta_slots.append(slot)

        eff_seq = slot.active_seq_len if slot.active_seq_len > 0 else slot.seq_bucket
        eff_pt = slot.active_page_limit if slot.active_page_limit > 0 else slot.page_table_capacity
        slice_seq = eff_seq < slot.seq_bucket
        slice_pt = eff_pt < slot.page_table_capacity
        q_n = slot.batch_bucket * eff_seq

        ws_t = db["ws"][:q_n] if slice_seq else db["ws"]
        tobs_t = db["tobs"][:q_n] if slice_seq else db["tobs"]
        pt_t = db["pt"][:, :eff_pt] if slice_pt else db["pt"]
        tnow_t = (
            (db["tng"][:, :eff_seq] if slice_seq else db["tng"])
            if grid_time
            else db["tn"]
        )
        base = (ws_t, tobs_t, pt_t, db["sl"], db["qv"], tnow_t)
        if not (include_spatial or include_ranks or include_last_idx or include_rng or include_rng_temps):
            return base
        extra: List[Any] = list(base)
        if include_spatial:
            extra.append(db["ksp"][:q_n] if slice_seq else db["ksp"])
            extra.append(db["qsp"][:, :eff_seq] if slice_seq else db["qsp"])
        if include_ranks:
            extra.append(db["krk"][:q_n] if slice_seq else db["krk"])
            extra.append(db["qrk"][:, :eff_seq] if slice_seq else db["qrk"])
        if include_last_idx:
            extra.append(db["li"])
        if include_rng:
            extra.append(db["rs"])
        if include_rng_temps:
            extra.append(db["rt"])
        return tuple(extra)

    def synchronize(self) -> None:
        mx.synchronize()

    def allocated_bytes(self) -> int:
        return int(mx.get_active_memory())

    def peak_allocated_bytes(self) -> int:
        return int(mx.get_peak_memory())

    def reset_peak_memory(self) -> None:
        mx.reset_peak_memory()

    def reclaim_memory(self) -> None:
        import gc

        self.reset_background_slice_pacing()
        mx.synchronize()
        gc.collect()
        mx.clear_cache()

    def pace_background_slice(self, urgent_sync: bool) -> None:
        if urgent_sync:
            self.reset_background_slice_pacing()
            mx.synchronize()
            return
        if self._bg_inflight_fence is not None:
            mx.eval(self._bg_inflight_fence)
        self._bg_inflight_fence = self._last_eval_fence

    def reset_background_slice_pacing(self) -> None:
        self._bg_inflight_fence = None
        self._last_eval_fence = None

    def allocate_kv_pool(
        self,
        num_layers: int,
        max_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str = "bf16",
        initial_pages: Optional[int] = None,
    ) -> KVPoolBuffers:
        alloc_pages = (
            max_pages
            if initial_pages is None
            else max(1, min(max_pages, int(initial_pages)))
        )
        # Extra final sink slot absorbs negative (-1) ragged padding indices without branching.
        total_slots = alloc_pages * page_size + 1
        dt = self._resolve_dtype(dtype)
        k_layers = [mx.zeros((total_slots, num_kv_heads, head_dim), dtype=dt) for _ in range(num_layers)]
        v_layers = [mx.zeros((total_slots, num_kv_heads, head_dim), dtype=dt) for _ in range(num_layers)]
        pool_t = mx.zeros((total_slots, 2), dtype=mx.int32)
        pool_r = mx.zeros((total_slots,), dtype=mx.int32)
        mx.async_eval(*k_layers, *v_layers, pool_t, pool_r)
        return KVPoolBuffers(
            num_layers=num_layers,
            max_pages=max_pages,
            page_size=page_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            k_layers=k_layers,
            v_layers=v_layers,
            pool_t_obs_ns=pool_t,
            pool_causal_rank=pool_r,
            allocated_pages=alloc_pages,
        )

    def ensure_kv_pool_capacity(self, kv_pool: KVPoolBuffers, required_pages: int) -> bool:
        req = int(required_pages)
        if req <= kv_pool.allocated_pages:
            return False
        if req > kv_pool.max_pages:
            raise RuntimeError(
                f"Requested KV physical pages ({req}) exceeds arena max_pages ({kv_pool.max_pages})"
            )
        new_pages = max(1, kv_pool.allocated_pages)
        while new_pages < req and new_pages < kv_pool.max_pages:
            new_pages <<= 1
        new_pages = max(req, min(kv_pool.max_pages, new_pages))

        self.eval_outputs((kv_pool,))
        old_slots = kv_pool.allocated_pages * kv_pool.page_size
        new_total_slots = new_pages * kv_pool.page_size + 1
        grow_slots = new_total_slots - old_slots
        n_h, h_d = kv_pool.num_kv_heads, kv_pool.head_dim

        for i in range(len(kv_pool.k_layers)):
            kl = kv_pool.k_layers[i]
            kv_pool.k_layers[i] = mx.concatenate(
                [kl[:old_slots], mx.zeros((grow_slots, n_h, h_d), dtype=kl.dtype)], axis=0
            )
            del kl
            vl = kv_pool.v_layers[i]
            kv_pool.v_layers[i] = mx.concatenate(
                [vl[:old_slots], mx.zeros((grow_slots, n_h, h_d), dtype=vl.dtype)], axis=0
            )
            del vl
        kv_pool.pool_t_obs_ns = mx.concatenate(
            [kv_pool.pool_t_obs_ns[:old_slots], mx.zeros((grow_slots, 2), dtype=mx.int32)],
            axis=0,
        )
        if kv_pool.pool_causal_rank is not None:
            kv_pool.pool_causal_rank = mx.concatenate(
                [kv_pool.pool_causal_rank[:old_slots], mx.zeros((grow_slots,), dtype=mx.int32)],
                axis=0,
            )
        kv_pool.allocated_pages = new_pages
        kv_pool.storage_version += 1
        eval_list = [*kv_pool.k_layers, *kv_pool.v_layers, kv_pool.pool_t_obs_ns]
        if kv_pool.pool_causal_rank is not None:
            eval_list.append(kv_pool.pool_causal_rank)
        mx.async_eval(*eval_list)
        return True

    def set_pool_t_obs_ns(
        self,
        kv_pool: KVPoolBuffers,
        phys_slots: Sequence[int] | np.ndarray,
        values_ns: int | Sequence[int] | np.ndarray,
    ) -> None:
        slots_arr = np.asarray(phys_slots, dtype=np.int32).reshape(-1)
        if slots_arr.size == 0:
            return
        max_slot = int(slots_arr.max())
        if max_slot >= kv_pool.allocated_pages * kv_pool.page_size:
            self.ensure_kv_pool_capacity(kv_pool, (max_slot // kv_pool.page_size) + 1)
        if isinstance(values_ns, (int, np.integer)):
            vals_i64 = np.full((slots_arr.size,), int(values_ns), dtype=np.int64)
        else:
            vals_i64 = np.asarray(values_ns, dtype=np.int64).reshape(-1)
        vals_u64 = vals_i64.view(np.uint64)
        lo_i32 = (vals_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
        hi_i32 = (vals_u64 >> np.uint64(32)).astype(np.uint32).view(np.int32)
        t_pool = kv_pool.pool_t_obs_ns
        t_pool[mx.array(slots_arr, dtype=mx.int32)] = mx.array(
            np.stack([lo_i32, hi_i32], axis=-1), dtype=mx.int32
        )
        kv_pool.pool_t_obs_ns = t_pool

    def allocate_recurrent_pool(
        self, max_slots: int, slot_shape: Sequence[int]
    ) -> MetalRecurrentPool:
        return MetalRecurrentPool(max_slots, slot_shape)

    def apply_slot_copies(
        self, pool: MetalRecurrentPool, src_slots: Sequence[int], dst_slots: Sequence[int]
    ) -> None:
        # O(1) zero-byte pointer swap: each recurrent/conv step produces a fresh mx.array buffer,
        # so snapshots and rollbacks alias immutable slot arrays with zero GPU memory traffic.
        for src, dst in zip(src_slots, dst_slots):
            if dst < 0 or src == dst:
                continue
            pool.slots[dst] = pool.zero_slot if src < 0 else pool.slots[src]

    @staticmethod
    def _rotate_pair_range(
        x: mx.array,
        pair_lo: int,
        pair_hi: int,
        angles: mx.array,
        half_split: bool,
    ) -> mx.array:
        if pair_hi <= pair_lo:
            return x
        N, H, D = [int(s) for s in x.shape]
        num_pairs = D // 2
        cos_a = mx.cos(angles)
        sin_a = mx.sin(angles)
        if half_split:
            x0 = x[:, :, pair_lo:pair_hi].astype(mx.float32)
            x1 = x[:, :, num_pairs + pair_lo : num_pairs + pair_hi].astype(mx.float32)
            rx0 = (x0 * cos_a - x1 * sin_a).astype(x.dtype)
            rx1 = (x0 * sin_a + x1 * cos_a).astype(x.dtype)
            parts: List[mx.array] = []
            if pair_lo > 0:
                parts.append(x[:, :, :pair_lo])
            parts.append(rx0)
            if pair_hi < num_pairs:
                parts.append(x[:, :, pair_hi:num_pairs])
            if pair_lo > 0:
                parts.append(x[:, :, num_pairs : num_pairs + pair_lo])
            parts.append(rx1)
            if pair_hi < num_pairs:
                parts.append(x[:, :, num_pairs + pair_hi :])
            return mx.concatenate(parts, axis=-1) if len(parts) > 1 else rx0

        P = pair_hi - pair_lo
        seg = x[:, :, 2 * pair_lo : 2 * pair_hi].astype(mx.float32)
        x0 = seg[:, :, 0::2]
        x1 = seg[:, :, 1::2]
        rseg = mx.stack([x0 * cos_a - x1 * sin_a, x0 * sin_a + x1 * cos_a], axis=-1).reshape(
            (N, H, 2 * P)
        ).astype(x.dtype)
        parts = []
        if pair_lo > 0:
            parts.append(x[:, :, : 2 * pair_lo])
        parts.append(rseg)
        if 2 * pair_hi < D:
            parts.append(x[:, :, 2 * pair_hi :])
        return mx.concatenate(parts, axis=-1) if len(parts) > 1 else rseg

    @staticmethod
    def _rotate_all_pairs(
        x: mx.array,
        angles: mx.array,
        half_split: bool,
    ) -> mx.array:
        N, H, D = [int(s) for s in x.shape]
        num_pairs = D // 2
        cos_a = mx.cos(angles)
        sin_a = mx.sin(angles)
        if half_split:
            x0 = x[:, :, :num_pairs].astype(mx.float32)
            x1 = x[:, :, num_pairs:].astype(mx.float32)
            rx0 = (x0 * cos_a - x1 * sin_a).astype(x.dtype)
            rx1 = (x0 * sin_a + x1 * cos_a).astype(x.dtype)
            return mx.concatenate([rx0, rx1], axis=-1)
        xf = x.astype(mx.float32)
        x0 = xf[:, :, 0::2]
        x1 = xf[:, :, 1::2]
        return (
            mx.stack([x0 * cos_a - x1 * sin_a, x0 * sin_a + x1 * cos_a], axis=-1)
            .reshape((N, H, D))
            .astype(x.dtype)
        )

    @staticmethod
    def _interleaved_axis_masks(
        num_pairs: int,
        t_pairs: int,
        h_pairs: int,
        w_pairs: int,
        mode: int = 1,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        p = np.arange(num_pairs, dtype=np.int32)
        sp_pairs = h_pairs + w_pairs
        if int(mode) == 2:
            h_mask = (p < sp_pairs) & ((p % 2) == 0)
            w_mask = (p < sp_pairs) & ((p % 2) == 1)
            t_mask = (p >= sp_pairs) & (p < (t_pairs + sp_pairs))
        else:
            h_mask = (p % 3 == 1) & (p < h_pairs * 3)
            w_mask = (p % 3 == 2) & (p < w_pairs * 3)
            t_mask = (~h_mask) & (~w_mask) & (p < (t_pairs + sp_pairs))
        return (
            mx.array(t_mask.astype(np.float32)),
            mx.array(h_mask.astype(np.float32)),
            mx.array(w_mask.astype(np.float32)),
        )

    def write_paged_kv(
        self,
        kv_pool: KVPoolBuffers,
        layer_idx: int,
        k_in: mx.array,
        v_in: mx.array,
        write_slots: mx.array,
        token_t_obs_ns: mx.array,
        spatial_coords: Optional[mx.array] = None,
        rope_sections: Tuple[int, int, int] = (0, 0, 0),
        rope_base: float = 10000.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
        causal_ranks: Optional[mx.array] = None,
    ) -> None:
        num_tokens = int(k_in.shape[0])
        if num_tokens == 0:
            return
        head_dim = int(k_in.shape[2])
        num_pairs = head_dim // 2
        t_pairs, h_pairs, w_pairs = (
            int(rope_sections[0]),
            int(rope_sections[1]),
            int(rope_sections[2]),
        )
        rope_mode = int(rope_interleaved)

        k_layer = kv_pool.k_layers[layer_idx]
        v_layer = kv_pool.v_layers[layer_idx]
        t_pool = kv_pool.pool_t_obs_ns

        if spatial_coords is not None and (h_pairs + w_pairs) > 0:
            sp_arr = spatial_coords.astype(mx.float32)
            if rope_mode != 0:
                inv_all = float(rope_base) ** (
                    -mx.arange(0, num_pairs, dtype=mx.float32) / float(num_pairs)
                )
                _, h_m, w_m = self._interleaved_axis_masks(
                    num_pairs, t_pairs, h_pairs, w_pairs, mode=rope_mode
                )
                ang = (
                    sp_arr[:, 0:1] * (inv_all * h_m)[None, :]
                    + sp_arr[:, 1:2] * (inv_all * w_m)[None, :]
                )[:, None, :]
                k_in = self._rotate_all_pairs(k_in, ang, rope_half_split)
            else:
                ang_parts: List[mx.array] = []
                if h_pairs > 0:
                    inv_h = float(rope_base) ** (
                        -mx.arange(t_pairs, t_pairs + h_pairs, dtype=mx.float32) / float(num_pairs)
                    )
                    ang_parts.append(sp_arr[:, 0:1] * inv_h[None, :])
                if w_pairs > 0:
                    inv_w = float(rope_base) ** (
                        -mx.arange(t_pairs + h_pairs, t_pairs + h_pairs + w_pairs, dtype=mx.float32)
                        / float(num_pairs)
                    )
                    ang_parts.append(sp_arr[:, 1:2] * inv_w[None, :])
                ang = (
                    mx.concatenate(ang_parts, axis=-1)[:, None, :]
                    if len(ang_parts) > 1
                    else ang_parts[0][:, None, :]
                )
                k_in = self._rotate_pair_range(
                    k_in, t_pairs, t_pairs + h_pairs + w_pairs, ang, rope_half_split
                )

        sink_slot = kv_pool.allocated_pages * kv_pool.page_size
        safe_slots = mx.where(
            write_slots >= 0, write_slots, mx.array(sink_slot, dtype=mx.int32)
        )
        k_layer[safe_slots] = k_in
        v_layer[safe_slots] = v_in
        kv_pool.k_layers[layer_idx] = k_layer
        kv_pool.v_layers[layer_idx] = v_layer
        if layer_idx == 0:
            lo = (token_t_obs_ns & mx.array(0xFFFFFFFF, dtype=mx.int64)).astype(mx.int32)
            hi = (token_t_obs_ns >> mx.array(32, dtype=mx.int64)).astype(mx.int32)
            t_pool[safe_slots] = mx.stack([lo, hi], axis=-1)
            kv_pool.pool_t_obs_ns = t_pool
            if kv_pool.pool_causal_rank is not None:
                r_pool = kv_pool.pool_causal_rank
                if causal_ranks is not None:
                    r_pool[safe_slots] = causal_ranks.astype(mx.int32).reshape((-1,))
                else:
                    r_pool[safe_slots] = mx.zeros((num_tokens,), dtype=mx.int32)
                kv_pool.pool_causal_rank = r_pool
        self._track_meta_kv_pool(kv_pool)

    def paged_temporal_attention(
        self,
        kv_pool: KVPoolBuffers,
        layer_idx: int,
        q: mx.array,
        page_table: mx.array,
        seq_lens: mx.array,
        t_now_ns: mx.array,
        q_valid_lens: Optional[mx.array] = None,
        q_spatial_coords: Optional[mx.array] = None,
        rope_sections: Tuple[int, int, int] = (0, 0, 0),
        rope_base: float = 10000.0,
        time_scale_hz: float = 10.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
        causal_tail: bool = True,
        q_causal_ranks: Optional[mx.array] = None,
        rope_temporal_all_axes: bool = False,
    ) -> mx.array:
        B, q_len, num_q_heads, head_dim = [int(s) for s in q.shape]
        num_pairs = head_dim // 2
        max_pages_per_sess = int(page_table.shape[1])
        t_pairs, h_pairs, w_pairs = (
            int(rope_sections[0]),
            int(rope_sections[1]),
            int(rope_sections[2]),
        )
        rope_mode = int(rope_interleaved)
        if q_valid_lens is None:
            q_valid_lens = mx.full((B,), q_len, dtype=mx.int32)

        t_flat = t_now_ns.reshape((-1,))
        t_per_b = q_len if int(t_flat.shape[0]) == B * q_len else 1

        # SRAM-tiled FlashAttention fast path for single-session chunk prefill (q_len >= 16)
        if B == 1 and q_len >= 16:
            ps = kv_pool.page_size
            S = max_pages_per_sess * ps
            sink_slot = kv_pool.allocated_pages * ps
            pt0 = page_table[0]
            offs = mx.arange(ps, dtype=mx.int32)[None, :]
            raw_slots = pt0[:, None] * mx.array(ps, dtype=mx.int32) + offs
            page_ok = (pt0[:, None] >= 0) & (mx.zeros((1, ps), dtype=mx.int32) == 0)
            flat_ok = page_ok.reshape((S,))
            flat_slots = mx.where(
                flat_ok, raw_slots.reshape((S,)), mx.array(sink_slot, dtype=mx.int32)
            )

            q0 = q[0]
            k_g = kv_pool.k_layers[layer_idx][flat_slots]
            v_g = kv_pool.v_layers[layer_idx][flat_slots]
            t_pair = kv_pool.pool_t_obs_ns[flat_slots]
            slot_not_pad = ~(
                (t_pair[:, 0] == 0) & (t_pair[:, 1] == mx.array(-2147483648, dtype=mx.int32))
            )

            obs_raw = (
                t_pair[:, 1].astype(mx.int64) << mx.array(32, dtype=mx.int64)
            ) | (t_pair[:, 0].astype(mx.int64) & mx.array(0xFFFFFFFF, dtype=mx.int64))
            q_t_vec = t_flat if t_per_b == q_len else mx.broadcast_to(t_flat[:1], (q_len,))

            if rope_mode != 0 and (t_pairs + h_pairs + w_pairs) > 0:
                inv_all = float(rope_base) ** (
                    -mx.arange(0, num_pairs, dtype=mx.float32) / float(num_pairs)
                )
                t_m, h_m, w_m = self._interleaved_axis_masks(
                    num_pairs, t_pairs, h_pairs, w_pairs, mode=rope_mode
                )
                q_ang = mx.zeros((q_len, num_pairs), dtype=mx.float32)
                if q_spatial_coords is not None and (h_pairs + w_pairs) > 0:
                    qsp = q_spatial_coords.reshape((q_len, 2)).astype(mx.float32)
                    q_ang = (
                        q_ang
                        + qsp[:, 0:1] * (inv_all * h_m)[None, :]
                        + qsp[:, 1:2] * (inv_all * w_m)[None, :]
                    )
                rot_m = (t_m + h_m + w_m) if rope_temporal_all_axes else t_m
                if t_pairs > 0 or rope_temporal_all_axes:
                    t_ref = t_flat[0]
                    obs_ns = mx.where(slot_not_pad, obs_raw, t_ref)
                    q_units = (q_t_vec - t_ref).astype(mx.float32) * (1e-9 * float(time_scale_hz))
                    k_units = (obs_ns - t_ref).astype(mx.float32) * (1e-9 * float(time_scale_hz))
                    q_ang = q_ang + q_units[:, None] * (inv_all * rot_m)[None, :]
                    k_ang = (k_units[:, None] * (inv_all * rot_m)[None, :])[:, None, :]
                    k_g = self._rotate_all_pairs(k_g, k_ang, rope_half_split)
                q0 = self._rotate_all_pairs(q0, q_ang[:, None, :], rope_half_split)
            else:
                if q_spatial_coords is not None and (h_pairs + w_pairs) > 0:
                    qsp = q_spatial_coords.reshape((q_len, 2)).astype(mx.float32)
                    q_ang_parts: List[mx.array] = []
                    if h_pairs > 0:
                        inv_h = float(rope_base) ** (
                            -mx.arange(t_pairs, t_pairs + h_pairs, dtype=mx.float32) / float(num_pairs)
                        )
                        q_ang_parts.append(qsp[:, 0:1] * inv_h[None, :])
                    if w_pairs > 0:
                        inv_w = float(rope_base) ** (
                            -mx.arange(t_pairs + h_pairs, t_pairs + h_pairs + w_pairs, dtype=mx.float32)
                            / float(num_pairs)
                        )
                        q_ang_parts.append(qsp[:, 1:2] * inv_w[None, :])
                    q_sp_ang = (
                        mx.concatenate(q_ang_parts, axis=-1)[:, None, :]
                        if len(q_ang_parts) > 1
                        else q_ang_parts[0][:, None, :]
                    )
                    q0 = self._rotate_pair_range(
                        q0, t_pairs, t_pairs + h_pairs + w_pairs, q_sp_ang, rope_half_split
                    )

                rot_end = (t_pairs + h_pairs + w_pairs) if rope_temporal_all_axes else t_pairs
                if rot_end > 0:
                    t_ref = t_flat[0]
                    obs_ns = mx.where(slot_not_pad, obs_raw, t_ref)
                    q_units = (q_t_vec - t_ref).astype(mx.float32) * (1e-9 * float(time_scale_hz))
                    k_units = (obs_ns - t_ref).astype(mx.float32) * (1e-9 * float(time_scale_hz))
                    inv_t = float(rope_base) ** (
                        -mx.arange(0, rot_end, dtype=mx.float32) / float(num_pairs)
                    )
                    q0 = self._rotate_pair_range(
                        q0, 0, rot_end, (q_units[:, None] * inv_t[None, :])[:, None, :], rope_half_split
                    )
                    k_g = self._rotate_pair_range(
                        k_g, 0, rot_end, (k_units[:, None] * inv_t[None, :])[:, None, :], rope_half_split
                    )

            k_idx = mx.arange(S, dtype=mx.int32)[None, :]
            q_idx = mx.arange(q_len, dtype=mx.int32)[:, None]
            tot_kv = seq_lens[0]
            q_val = q_valid_lens[0]
            valid_k = (k_idx < tot_kv) & flat_ok[None, :] & slot_not_pad[None, :]
            if causal_tail:
                valid_k = valid_k & (k_idx <= (tot_kv - q_val + q_idx))
            if q_causal_ranks is not None and kv_pool.pool_causal_rank is not None:
                k_ranks = kv_pool.pool_causal_rank[flat_slots][None, :]
                q_ranks = q_causal_ranks.reshape((q_len, 1)).astype(mx.int32)
                k_t_row = obs_raw[None, :]
                q_t_col = q_t_vec[:, None]
                valid_k = valid_k & ((k_t_row < q_t_col) | ((k_t_row == q_t_col) & (k_ranks <= q_ranks)))
            row_active = (q_idx < q_val) & (tot_kv > 0)
            valid_k = valid_k & row_active
            row_has_any = mx.max(valid_k.astype(mx.int32), axis=-1, keepdims=True) > 0
            safe_valid = valid_k | ((~row_has_any) & (k_idx == 0))
            attn_mask = mx.where(
                safe_valid,
                mx.array(0.0, dtype=q.dtype),
                mx.array(-1e9, dtype=q.dtype),
            )[None, None, :, :]

            q_t = mx.transpose(q0[None, :, :, :], (0, 2, 1, 3))
            k_t = mx.transpose(k_g[None, :, :, :], (0, 2, 1, 3))
            v_t = mx.transpose(v_g[None, :, :, :], (0, 2, 1, 3))
            out_t = mx.fast.scaled_dot_product_attention(
                q_t, k_t, v_t, scale=float(head_dim) ** -0.5, mask=attn_mask
            )
            out_q = mx.transpose(out_t, (0, 2, 1, 3))
            return self._track_meta_output(out_q * row_has_any[None, :, :, None].astype(q.dtype))

        num_kv_heads = kv_pool.num_kv_heads
        if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        group_size = num_q_heads // num_kv_heads
        warps_per_tg = min(max(1, group_size), 8)
        g_tiles = (group_size + warps_per_tg - 1) // warps_per_tg
        tg_threads = warps_per_tg * 32
        num_tg_x = num_kv_heads * g_tiles
        gqa_grid_x = num_tg_x * tg_threads

        base_ctas = B * q_len * num_tg_x
        max_kv_tokens = max_pages_per_sess * kv_pool.page_size
        max_splits_by_work = 1 if max_kv_tokens <= 128 else (max_kv_tokens // 32)
        num_splits = 1
        if max_splits_by_work >= 2 and base_ctas < 64:
            target = min(
                32,
                min(max_splits_by_work, (64 + base_ctas - 1) // max(1, base_ctas)),
            )
            while (num_splits << 1) <= target:
                num_splits <<= 1

        has_q_sp = 1 if (q_spatial_coords is not None and (h_pairs + w_pairs) > 0) else 0
        q_sp_buf = (
            q_spatial_coords.astype(mx.int32).reshape((-1,))
            if has_q_sp
            else mx.zeros((2,), dtype=mx.int32)
        )
        has_q_rk = 1 if (q_causal_ranks is not None and kv_pool.pool_causal_rank is not None) else 0
        q_rk_buf = (
            q_causal_ranks.astype(mx.int32).reshape((-1,))
            if has_q_rk
            else mx.zeros((1,), dtype=mx.int32)
        )
        pool_rk_buf = (
            kv_pool.pool_causal_rank
            if kv_pool.pool_causal_rank is not None
            else mx.zeros((1,), dtype=mx.int32)
        )

        params = mx.array(
            [
                B,
                q_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                max_pages_per_sess,
                kv_pool.page_size,
                1 if causal_tail else 0,
                num_splits,
                t_pairs,
                h_pairs,
                w_pairs,
                1 if rope_half_split else 0,
                has_q_sp,
                t_per_b,
                rope_mode,
                has_q_rk,
                1 if rope_temporal_all_axes else 0,
                warps_per_tg,
                g_tiles,
            ],
            dtype=mx.int32,
        )
        rope_params = mx.array([rope_base, time_scale_hz], dtype=mx.float32)

        if num_splits > 1:
            n_parts = B * q_len * num_q_heads * num_splits
            pm, pl, pacc = self._paged_attn_splitk_part_kernel(
                inputs=[
                    q,
                    kv_pool.k_layers[layer_idx],
                    kv_pool.v_layers[layer_idx],
                    kv_pool.pool_t_obs_ns,
                    pool_rk_buf,
                    page_table,
                    seq_lens,
                    q_valid_lens,
                    t_flat,
                    q_sp_buf,
                    q_rk_buf,
                    params,
                    rope_params,
                ],
                template=[("T", q.dtype)],
                grid=(gqa_grid_x, q_len * num_splits, B),
                threadgroup=(tg_threads, 1, 1),
                output_shapes=[(n_parts,), (n_parts,), (n_parts, head_dim)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            outs = self._paged_attn_splitk_reduce_kernel(
                inputs=[pm, pl, pacc, seq_lens, q_valid_lens, params],
                template=[("T", q.dtype)],
                grid=(num_q_heads * 32, q_len, B),
                threadgroup=(32, 1, 1),
                output_shapes=[q.shape],
                output_dtypes=[q.dtype],
            )
            return self._track_meta_output(outs[0])

        outs = self._paged_attn_kernel(
            inputs=[
                q,
                kv_pool.k_layers[layer_idx],
                kv_pool.v_layers[layer_idx],
                kv_pool.pool_t_obs_ns,
                pool_rk_buf,
                page_table,
                seq_lens,
                q_valid_lens,
                t_flat,
                q_sp_buf,
                q_rk_buf,
                params,
                rope_params,
            ],
            template=[("T", q.dtype)],
            grid=(gqa_grid_x, q_len, B),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )
        return self._track_meta_output(outs[0])

    def recurrent_chunk_scan(
        self,
        state_pool: MetalRecurrentPool,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        decay: mx.array,
        beta: mx.array,
        slot_ids: mx.array,
        valid_lens: mx.array,
        *,
        l2norm_q: bool = False,
    ) -> mx.array:
        _ = slot_ids
        B, L, H_v, D = [int(s) for s in v.shape]
        H_k = int(q.shape[2])
        if H_k <= 0 or H_v < H_k or (H_v % H_k) != 0:
            raise ValueError(
                f"recurrent_chunk_scan requires num_v_heads ({H_v}) divisible by num_k_heads ({H_k})"
            )
        local_slots = mx.arange(B, dtype=mx.int32)
        params = mx.array([B, L, H_v, D, H_k, 1 if l2norm_q else 0], dtype=mx.int32)

        if state_pool._compiled_batch_buf is not None:
            active_states = state_pool._compiled_batch_buf
            out_y, updated_states = self._recurrent_local_kernel(
                inputs=[q, k, v, decay, beta, active_states, local_slots, valid_lens, params],
                template=[("T", q.dtype)],
                grid=(H_v * D, B, 1),
                threadgroup=(D, 1, 1),
                output_shapes=[v.shape, active_states.shape],
                output_dtypes=[v.dtype, mx.float32],
            )
            state_pool._compiled_batch_buf = updated_states
            return out_y

        h_slots = list(state_pool.active_host_slots)
        if B == 1:
            s0 = h_slots[0]
            active_states = state_pool.slots[s0]
            out_y, updated_states = self._recurrent_local_kernel(
                inputs=[q, k, v, decay, beta, active_states, local_slots, valid_lens, params],
                template=[("T", q.dtype)],
                grid=(H_v * D, 1, 1),
                threadgroup=(D, 1, 1),
                output_shapes=[v.shape, active_states.shape],
                output_dtypes=[v.dtype, mx.float32],
            )
            state_pool.slots[s0] = updated_states
            state_pool.dirty_slots.add(s0)
            self._track_meta_output((out_y, updated_states))
            return out_y

        active_states = mx.concatenate([state_pool.slots[s] for s in h_slots], axis=0)
        out_y, updated_states = self._recurrent_local_kernel(
            inputs=[q, k, v, decay, beta, active_states, local_slots, valid_lens, params],
            template=[("T", q.dtype)],
            grid=(H_v * D, B, 1),
            threadgroup=(D, 1, 1),
            output_shapes=[v.shape, active_states.shape],
            output_dtypes=[v.dtype, mx.float32],
        )
        for i, s in enumerate(h_slots):
            state_pool.slots[s] = updated_states[i : i + 1]
            state_pool.dirty_slots.add(s)
        self._track_meta_output((out_y, updated_states))
        return out_y

    def streaming_causal_conv1d(
        self,
        conv_state_pool: MetalRecurrentPool,
        x: mx.array,
        weight: mx.array,
        bias: mx.array,
        slot_ids: mx.array,
        valid_lens: mx.array,
        apply_silu: bool = True,
    ) -> mx.array:
        _ = slot_ids
        B, L, C = [int(s) for s in x.shape]
        K = int(weight.shape[1])
        if K < 2 or K > 17:
            raise ValueError(f"kernel_size must be in [2, 17], got {K}")
        local_slots = mx.arange(B, dtype=mx.int32)
        params = mx.array([B, L, C, K, 1 if apply_silu else 0], dtype=mx.int32)
        tg = min(128, C)
        grid_x = ((C + tg - 1) // tg) * tg

        if conv_state_pool._compiled_batch_buf is not None:
            active_conv = conv_state_pool._compiled_batch_buf
            out_y, updated_conv = self._conv_local_kernel(
                inputs=[x, weight, bias, active_conv, local_slots, valid_lens, params],
                template=[("T", x.dtype)],
                grid=(grid_x, B, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[x.shape, active_conv.shape],
                output_dtypes=[x.dtype, mx.float32],
            )
            conv_state_pool._compiled_batch_buf = updated_conv
            return out_y

        h_slots = list(conv_state_pool.active_host_slots)
        if B == 1:
            s0 = h_slots[0]
            active_conv = conv_state_pool.slots[s0]
            out_y, updated_conv = self._conv_local_kernel(
                inputs=[x, weight, bias, active_conv, local_slots, valid_lens, params],
                template=[("T", x.dtype)],
                grid=(grid_x, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[x.shape, active_conv.shape],
                output_dtypes=[x.dtype, mx.float32],
            )
            conv_state_pool.slots[s0] = updated_conv
            conv_state_pool.dirty_slots.add(s0)
            self._track_meta_output((out_y, updated_conv))
            return out_y

        active_conv = mx.concatenate([conv_state_pool.slots[s] for s in h_slots], axis=0)
        out_y, updated_conv = self._conv_local_kernel(
            inputs=[x, weight, bias, active_conv, local_slots, valid_lens, params],
            template=[("T", x.dtype)],
            grid=(grid_x, B, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape, active_conv.shape],
            output_dtypes=[x.dtype, mx.float32],
        )
        for i, s in enumerate(h_slots):
            conv_state_pool.slots[s] = updated_conv[i : i + 1]
            conv_state_pool.dirty_slots.add(s)
        self._track_meta_output((out_y, updated_conv))
        return out_y

    def prepare_linear_weight(
        self,
        weight_f32: np.ndarray,
        bias_f32: Optional[np.ndarray] = None,
        precision: str = "bf16",
        group_size: int = 64,
    ) -> QuantizedLinearHandle:
        out_features, in_features = weight_f32.shape
        w_bf16 = self._to_bf16_mx(weight_f32)
        b_bf16 = self._to_bf16_mx(bias_f32) if bias_f32 is not None else None

        if precision == "mxfp4":
            wq, scales = mx.quantize(w_bf16, mode="mxfp4")
            mx.async_eval(wq, scales)
            payload = ("mxfp4", wq, scales, None, 32, 4)
        elif precision == "int4":
            gs = group_size if (in_features % group_size == 0) else 32
            wq, scales, biases = mx.quantize(w_bf16, group_size=gs, bits=4, mode="affine")
            mx.async_eval(wq, scales, biases)
            payload = ("affine", wq, scales, biases, gs, 4)
        elif precision == "int8":
            gs = group_size if (in_features % group_size == 0) else 32
            wq, scales, biases = mx.quantize(w_bf16, group_size=gs, bits=8, mode="affine")
            mx.async_eval(wq, scales, biases)
            payload = ("affine", wq, scales, biases, gs, 8)
        elif precision == "bf16":
            w_t = mx.transpose(w_bf16)
            mx.eval(w_t)
            payload = ("bf16", w_t)
        else:
            raise ValueError(
                f"Unsupported Metal precision '{precision}'; supported: 'bf16', 'int8', 'mxfp4', 'int4'"
            )

        if b_bf16 is not None:
            mx.async_eval(b_bf16)
        return QuantizedLinearHandle(
            in_features=in_features,
            out_features=out_features,
            precision=precision,
            payload=payload,
            bias=b_bf16,
        )

    @staticmethod
    def _coerce_scale_array_f32(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint16:
            return ((arr.astype(np.uint32) << np.uint32(16)).view(np.float32)).copy()
        return arr.astype(np.float32, copy=False)

    def _unpack_prequantized_params(
        self,
        qweight: np.ndarray,
        scales: np.ndarray,
        qbiases: Optional[np.ndarray],
        qzeros: Optional[np.ndarray],
        in_features: int,
        expected_leading: Tuple[int, ...],
    ) -> Tuple[str, mx.array, Optional[mx.array], Optional[mx.array], int, int]:
        qw_c = np.ascontiguousarray(qweight)
        if tuple(int(s) for s in qw_c.shape[:-1]) != expected_leading:
            raise ValueError(
                f"Pre-quantized qweight leading shape mismatch: expected {expected_leading}, got {qw_c.shape}"
            )

        # 1. FP8 E4M3FN pre-quantized tensor (`dtype.names == ('fp8_e4m3',)`): dequantize to BF16 on Metal
        if qw_c.dtype.names == ("fp8_e4m3",):
            from ..checkpoints import decode_fp8_e4m3_to_f32

            if int(qw_c.shape[-1]) != in_features:
                raise ValueError(
                    f"FP8 pre-quantized in_features mismatch: expected {in_features}, got {qw_c.shape}"
                )
            if scales.dtype != np.uint16 and scales.dtype.kind != "f":
                raise ValueError(f"Expected floating-point FP8 scales, got dtype={scales.dtype}")
            w_f32 = decode_fp8_e4m3_to_f32(qw_c)
            sc_f32 = self._coerce_scale_array_f32(scales)
            if sc_f32.size == 1:
                w_f32 = w_f32 * float(sc_f32.reshape(-1)[0])
            elif sc_f32.shape == expected_leading:
                w_f32 = w_f32 * sc_f32[..., None]
            elif (
                tuple(int(s) for s in sc_f32.shape[:-1]) == expected_leading
                and int(sc_f32.shape[-1]) > 0
                and (in_features % int(sc_f32.shape[-1]) == 0)
            ):
                ng = int(sc_f32.shape[-1])
                w_f32 = (
                    w_f32.reshape(*expected_leading, ng, in_features // ng) * sc_f32[..., None]
                ).reshape(*expected_leading, in_features)
            elif len(expected_leading) == 2 and sc_f32.shape in (
                (expected_leading[0],),
                (expected_leading[0], 1),
                (expected_leading[0], 1, 1),
            ):
                w_f32 = w_f32 * sc_f32.reshape(expected_leading[0], 1, 1)
            else:
                raise ValueError(
                    f"Unsupported FP8 scale shape {scales.shape} for qweight {qw_c.shape}"
                )
            return ("bf16", mx.swapaxes(self._to_bf16_mx(w_f32), -1, -2), None, None, 0, 16)

        # 2. MXFP4 (`uint8` E8M0 block-32 scales without biases/zeros)
        if qw_c.dtype not in (np.uint8, np.int8, np.uint32, np.int32):
            raise ValueError(f"Unsupported Metal pre-quantized weight dtype: {qw_c.dtype}")
        if scales.dtype == np.uint8 and qbiases is None and qzeros is None:
            if tuple(int(s) for s in scales.shape[:-1]) != expected_leading:
                raise ValueError(
                    f"MXFP4 scales leading shape mismatch: expected {expected_leading}, got {scales.shape}"
                )
            qw_u32 = qw_c if qw_c.dtype == np.uint32 else qw_c.view(np.uint32)
            if int(qw_u32.shape[-1]) * 8 != in_features or int(scales.shape[-1]) * 32 != in_features:
                raise ValueError(
                    f"MXFP4 pre-quantized shape mismatch for in_features={in_features}: "
                    f"qweight={qweight.shape} ({qweight.dtype}), scales={scales.shape}"
                )
            return ("mxfp4", mx.array(qw_u32), mx.array(np.ascontiguousarray(scales)), None, 32, 4)

        # 3. Normalize per-channel (`expected_leading`) or groupwise (`(*expected_leading, num_groups)`) scales
        sc_arr = scales
        bi_arr = qbiases
        zr_arr = qzeros
        if tuple(int(s) for s in sc_arr.shape) == expected_leading:
            sc_arr = sc_arr[..., None]
            if bi_arr is not None and tuple(int(s) for s in bi_arr.shape) == expected_leading:
                bi_arr = bi_arr[..., None]
            if zr_arr is not None and tuple(int(s) for s in zr_arr.shape) == expected_leading:
                zr_arr = zr_arr[..., None]
        if tuple(int(s) for s in sc_arr.shape[:-1]) != expected_leading:
            raise ValueError(
                f"Pre-quantized leading shape mismatch: expected {expected_leading}, "
                f"got qweight={qw_c.shape}, scales={scales.shape}"
            )
        if bi_arr is not None and bi_arr.shape != sc_arr.shape:
            raise ValueError(f"Pre-quantized biases shape {qbiases.shape} != scales {scales.shape}")
        if zr_arr is not None and zr_arr.shape != sc_arr.shape:
            raise ValueError(f"Pre-quantized zeros shape {qzeros.shape} != scales {scales.shape}")

        num_groups = int(sc_arr.shape[-1])
        if num_groups <= 0 or (in_features % num_groups) != 0:
            raise ValueError(
                f"Pre-quantized scales group count {num_groups} does not divide in_features={in_features}"
            )
        gs = in_features // num_groups
        row_bits = int(qw_c.shape[-1]) * int(qw_c.dtype.itemsize) * 8
        bits = row_bits // in_features
        if bits not in (4, 8) or bits * in_features != row_bits:
            raise ValueError(
                f"Unsupported pre-quantized bit-width ({row_bits} row bits for in_features={in_features})"
            )

        if scales.dtype != np.uint16 and scales.dtype.kind != "f":
            raise ValueError(f"Expected floating-point affine scales, got dtype={scales.dtype}")
        is_signed_int8 = bits == 8 and qw_c.dtype == np.int8
        if is_signed_int8:
            # Two's-complement signed int8 [-128, 127] -> offset-binary unsigned [0, 255] (`q_u8 = q_i8 + 128`)
            qw_c = np.ascontiguousarray(qw_c.view(np.uint8) ^ np.uint8(0x80))

        sc_f32 = self._coerce_scale_array_f32(sc_arr)
        if bi_arr is not None:
            bi_f32 = self._coerce_scale_array_f32(bi_arr)
            if is_signed_int8:
                bi_f32 = bi_f32 - 128.0 * sc_f32
        elif zr_arr is not None:
            bi_f32 = -self._coerce_scale_array_f32(zr_arr) * sc_f32
            if is_signed_int8:
                bi_f32 = bi_f32 - 128.0 * sc_f32
        else:
            bi_f32 = -float(1 << (bits - 1)) * sc_f32

        # MLX affine kernels compile for group_size in (32, 64, 128). Subdivide larger groups (including
        # per-channel gs == in_features) losslessly without expanding the compressed 4/8-bit weights!
        if gs not in (32, 64, 128):
            sub_gs = next((g for g in (64, 128, 32) if gs % g == 0), 0)
            if sub_gs > 0:
                rep = gs // sub_gs
                sc_f32 = np.repeat(sc_f32, rep, axis=-1)
                bi_f32 = np.repeat(bi_f32, rep, axis=-1)
                gs = sub_gs
            else:
                raw_b = qw_c.view(np.uint8)
                if bits == 8:
                    q_u = raw_b.reshape(*expected_leading, num_groups, gs).astype(np.float32)
                else:
                    lo = raw_b & np.uint8(0x0F)
                    hi = raw_b >> np.uint8(4)
                    q_u = np.stack([lo, hi], axis=-1).reshape(*expected_leading, num_groups, gs).astype(np.float32)
                w_deq = (q_u * sc_f32[..., None] + bi_f32[..., None]).reshape(*expected_leading, in_features)
                return ("bf16", mx.swapaxes(self._to_bf16_mx(w_deq), -1, -2), None, None, 0, 16)

        qw_u32 = qw_c if qw_c.dtype == np.uint32 else qw_c.view(np.uint32)
        wq = mx.array(qw_u32)
        sc = self._to_bf16_mx(sc_f32)
        bi = self._to_bf16_mx(bi_f32)
        return ("affine", wq, sc, bi, gs, bits)

    def prepare_prequantized_linear(
        self,
        qweight: np.ndarray,
        scales: np.ndarray,
        *,
        in_features: int,
        out_features: int,
        qbiases: Optional[np.ndarray] = None,
        qzeros: Optional[np.ndarray] = None,
        bias_f32: Optional[np.ndarray] = None,
    ) -> QuantizedLinearHandle:
        mode, wq, sc, bi, gs, bits = self._unpack_prequantized_params(
            qweight, scales, qbiases, qzeros, in_features, (out_features,)
        )
        b_bf16 = self._to_bf16_mx(bias_f32) if bias_f32 is not None else None
        to_eval: List[mx.array] = [wq]
        if sc is not None:
            to_eval.append(sc)
        if bi is not None:
            to_eval.append(bi)
        if b_bf16 is not None:
            to_eval.append(b_bf16)
        mx.async_eval(*to_eval)
        if mode == "bf16":
            return QuantizedLinearHandle(
                in_features=in_features,
                out_features=out_features,
                precision="bf16",
                payload=("bf16", wq),
                bias=b_bf16,
            )
        prec = "mxfp4" if mode == "mxfp4" else f"int{bits}"
        return QuantizedLinearHandle(
            in_features=in_features,
            out_features=out_features,
            precision=prec,
            payload=(mode, wq, sc, bi, gs, bits),
            bias=b_bf16,
        )

    def quantized_linear(self, x: mx.array, handle: QuantizedLinearHandle) -> mx.array:
        tag = handle.payload[0]
        if tag == "bf16":
            y = mx.matmul(x, handle.payload[1])
        elif tag == "mxfp4":
            _, wq, scales, _, _, _ = handle.payload
            y = mx.quantized_matmul(x, wq, scales, transpose=True, mode="mxfp4")
        else:
            _, wq, scales, biases, gs, bits = handle.payload
            y = mx.quantized_matmul(
                x, wq, scales, biases, transpose=True, group_size=gs, bits=bits, mode="affine"
            )
        if handle.bias is not None:
            y = y + handle.bias
        return y

    def prepare_moe_experts(
        self,
        gate_f32: np.ndarray,
        up_f32: np.ndarray,
        down_f32: np.ndarray,
        precision: str = "bf16",
        group_size: int = 64,
    ) -> MoEExpertsHandle:
        num_experts, expert_hidden_dim, dim = gate_f32.shape

        if precision == "mxfp4":
            gw, gsc = mx.quantize(self._to_bf16_mx(gate_f32), mode="mxfp4")
            mx.eval(gw, gsc)
            uw, usc = mx.quantize(self._to_bf16_mx(up_f32), mode="mxfp4")
            mx.eval(uw, usc)
            dw, dsc = mx.quantize(self._to_bf16_mx(down_f32), mode="mxfp4")
            mx.eval(dw, dsc)
            payload = ("mxfp4", gw, gsc, uw, usc, dw, dsc)
        elif precision in ("int4", "int8"):
            bits = 8 if precision == "int8" else 4
            gs_in = group_size if (dim % group_size == 0) else 32
            gs_hid = group_size if (expert_hidden_dim % group_size == 0) else 32
            gw, gsc, gbi = mx.quantize(
                self._to_bf16_mx(gate_f32), group_size=gs_in, bits=bits, mode="affine"
            )
            mx.eval(gw, gsc, gbi)
            uw, usc, ubi = mx.quantize(
                self._to_bf16_mx(up_f32), group_size=gs_in, bits=bits, mode="affine"
            )
            mx.eval(uw, usc, ubi)
            dw, dsc, dbi = mx.quantize(
                self._to_bf16_mx(down_f32), group_size=gs_hid, bits=bits, mode="affine"
            )
            mx.eval(dw, dsc, dbi)
            payload = ("affine", gw, gsc, gbi, uw, usc, ubi, dw, dsc, dbi, gs_in, gs_hid, bits)
        elif precision == "bf16":
            gt = mx.swapaxes(self._to_bf16_mx(gate_f32), -1, -2)
            ut = mx.swapaxes(self._to_bf16_mx(up_f32), -1, -2)
            dt = mx.swapaxes(self._to_bf16_mx(down_f32), -1, -2)
            mx.eval(gt, ut, dt)
            payload = ("bf16", gt, ut, dt)
        else:
            raise ValueError(
                f"Unsupported Metal MoE precision '{precision}'; supported: 'bf16', 'int8', 'mxfp4', 'int4'"
            )

        return MoEExpertsHandle(
            num_experts=num_experts,
            dim=dim,
            expert_hidden_dim=expert_hidden_dim,
            precision=precision,
            payload=payload,
        )

    def prepare_prequantized_moe_experts(
        self,
        gate_qw: np.ndarray,
        gate_scales: np.ndarray,
        up_qw: np.ndarray,
        up_scales: np.ndarray,
        down_qw: np.ndarray,
        down_scales: np.ndarray,
        *,
        num_experts: int,
        dim: int,
        expert_hidden_dim: int,
        gate_biases: Optional[np.ndarray] = None,
        up_biases: Optional[np.ndarray] = None,
        down_biases: Optional[np.ndarray] = None,
        gate_zeros: Optional[np.ndarray] = None,
        up_zeros: Optional[np.ndarray] = None,
        down_zeros: Optional[np.ndarray] = None,
    ) -> MoEExpertsHandle:
        g_mode, gw, gsc, gbi, gs_in, bits = self._unpack_prequantized_params(
            gate_qw, gate_scales, gate_biases, gate_zeros, dim, (num_experts, expert_hidden_dim)
        )
        u_mode, uw, usc, ubi, u_gs, u_bits = self._unpack_prequantized_params(
            up_qw, up_scales, up_biases, up_zeros, dim, (num_experts, expert_hidden_dim)
        )
        d_mode, dw, dsc, dbi, gs_hid, d_bits = self._unpack_prequantized_params(
            down_qw, down_scales, down_biases, down_zeros, expert_hidden_dim, (num_experts, dim)
        )
        if g_mode != u_mode or g_mode != d_mode or bits != u_bits or bits != d_bits or gs_in != u_gs:
            raise ValueError("Mismatched pre-quantized MoE expert quantization modes or bit-widths")
        if g_mode == "bf16":
            mx.eval(gw, uw, dw)
            payload: Any = ("bf16", gw, uw, dw)
            prec = "bf16"
        elif g_mode == "mxfp4":
            assert gsc is not None and usc is not None and dsc is not None
            mx.eval(gw, gsc, uw, usc, dw, dsc)
            payload = ("mxfp4", gw, gsc, uw, usc, dw, dsc)
            prec = "mxfp4"
        else:
            assert (
                gsc is not None
                and usc is not None
                and dsc is not None
                and gbi is not None
                and ubi is not None
                and dbi is not None
            )
            mx.eval(gw, gsc, gbi, uw, usc, ubi, dw, dsc, dbi)
            payload = ("affine", gw, gsc, gbi, uw, usc, ubi, dw, dsc, dbi, gs_in, gs_hid, bits)
            prec = f"int{bits}"
        return MoEExpertsHandle(
            num_experts=num_experts,
            dim=dim,
            expert_hidden_dim=expert_hidden_dim,
            precision=prec,
            payload=payload,
        )

    def group_limited_sigmoid_topk(
        self,
        logits: mx.array,
        expert_bias: mx.array,
        *,
        n_group: int = 1,
        topk_group: int = 1,
        top_k: int = 2,
        routed_scaling_factor: float = 1.0,
        norm_topk_prob: bool = True,
    ) -> Tuple[mx.array, mx.array]:
        E = int(logits.shape[-1])
        logits_2d = logits.reshape(-1, E).astype(mx.float32)
        N = int(logits_2d.shape[0])
        if N == 0:
            return (
                mx.zeros((0, top_k), dtype=mx.uint32),
                mx.zeros((0, top_k), dtype=mx.float32),
            )
        scores = mx.sigmoid(logits_2d)
        s_bias = scores + expert_bias.astype(mx.float32).reshape((1, E))
        if n_group > 1 and topk_group < n_group:
            per_group = E // n_group
            s_bias_g = s_bias.reshape((N, n_group, per_group))
            group_scores = mx.sum(mx.topk(s_bias_g, k=min(2, per_group), axis=-1), axis=-1)
            g_idx = mx.argpartition(-group_scores, kth=topk_group - 1, axis=-1)[:, :topk_group]
            g_ids = mx.arange(n_group, dtype=g_idx.dtype)[None, None, :]
            g_mask = mx.any(g_idx[:, :, None] == g_ids, axis=1)
            s_bias = mx.where(
                g_mask[:, :, None],
                s_bias_g,
                mx.array(-float("inf"), dtype=mx.float32),
            ).reshape((N, E))
        top_indices = mx.argpartition(-s_bias, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.uint32)
        scores_k = mx.take_along_axis(scores, top_indices, axis=-1)
        if top_k > 1 and norm_topk_prob:
            scores_k = scores_k / (mx.sum(scores_k, axis=-1, keepdims=True) + 1e-20)
        top_weights = scores_k * float(routed_scaling_factor)
        return top_indices, top_weights

    def moe_dispatch_experts(
        self,
        x: mx.array,
        top_indices: mx.array,
        top_weights: mx.array,
        experts_handle: MoEExpertsHandle,
    ) -> mx.array:
        orig_shape = x.shape
        D = int(orig_shape[-1])
        x_flat = x.reshape(-1, D)
        N = int(x_flat.shape[0])
        if N == 0:
            return x
        top_idx_u32 = top_indices.astype(mx.uint32)
        top_k = int(top_idx_u32.shape[1])
        wts_f32 = top_weights.astype(mx.float32)
        tag = experts_handle.payload[0]

        # Expert-sorted grouped GEMM once routed pairs reach num_experts (eliminating duplicate DRAM reads)
        if N > 1 and (N * top_k >= experts_handle.num_experts):
            flat_idx = top_idx_u32.reshape(-1)
            order = mx.argsort(flat_idx)
            inv_order = mx.argsort(order)
            sorted_idx = flat_idx[order]
            x_sorted = x_flat[(order // top_k)][:, None, :]
            if tag == "mxfp4":
                _, gw, gsc, uw, usc, dw, dsc = experts_handle.payload
                gate = mx.gather_qmm(
                    x_sorted, gw, gsc, rhs_indices=sorted_idx, transpose=True, mode="mxfp4", sorted_indices=True
                )
                up = mx.gather_qmm(
                    x_sorted, uw, usc, rhs_indices=sorted_idx, transpose=True, mode="mxfp4", sorted_indices=True
                )
                act = self.silu(gate) * up
                down = mx.gather_qmm(
                    act, dw, dsc, rhs_indices=sorted_idx, transpose=True, mode="mxfp4", sorted_indices=True
                )
            elif tag == "affine":
                _, gw, gsc, gbi, uw, usc, ubi, dw, dsc, dbi, gs_in, gs_hid, bits = experts_handle.payload
                gate = mx.gather_qmm(
                    x_sorted, gw, gsc, gbi, rhs_indices=sorted_idx, transpose=True, group_size=gs_in, bits=bits, mode="affine", sorted_indices=True
                )
                up = mx.gather_qmm(
                    x_sorted, uw, usc, ubi, rhs_indices=sorted_idx, transpose=True, group_size=gs_in, bits=bits, mode="affine", sorted_indices=True
                )
                act = self.silu(gate) * up
                down = mx.gather_qmm(
                    act, dw, dsc, dbi, rhs_indices=sorted_idx, transpose=True, group_size=gs_hid, bits=bits, mode="affine", sorted_indices=True
                )
            else:
                _, gt, ut, dt = experts_handle.payload
                gate = mx.gather_mm(x_sorted, gt, rhs_indices=sorted_idx, sorted_indices=True)
                up = mx.gather_mm(x_sorted, ut, rhs_indices=sorted_idx, sorted_indices=True)
                act = self.silu(gate) * up
                down = mx.gather_mm(act, dt, rhs_indices=sorted_idx, sorted_indices=True)
            down_u = down[inv_order, 0, :].reshape(N, top_k, D).astype(mx.float32)
            out = mx.sum(down_u * wts_f32[:, :, None], axis=1).astype(x_flat.dtype)
            return out.reshape(orig_shape)

        # Low-latency unsorted sparse gather GEMV for single-token / micro-batch decode.
        x_in = x_flat[:, None, None, :]  # [N, 1, 1, D]
        if tag == "mxfp4":
            _, gw, gsc, uw, usc, dw, dsc = experts_handle.payload
            gate = mx.gather_qmm(x_in, gw, gsc, rhs_indices=top_idx_u32, transpose=True, mode="mxfp4")
            up = mx.gather_qmm(x_in, uw, usc, rhs_indices=top_idx_u32, transpose=True, mode="mxfp4")
            act = self.silu(gate) * up
            down = mx.gather_qmm(act, dw, dsc, rhs_indices=top_idx_u32, transpose=True, mode="mxfp4")
        elif tag == "affine":
            _, gw, gsc, gbi, uw, usc, ubi, dw, dsc, dbi, gs_in, gs_hid, bits = experts_handle.payload
            gate = mx.gather_qmm(
                x_in, gw, gsc, gbi, rhs_indices=top_idx_u32, transpose=True, group_size=gs_in, bits=bits, mode="affine"
            )
            up = mx.gather_qmm(
                x_in, uw, usc, ubi, rhs_indices=top_idx_u32, transpose=True, group_size=gs_in, bits=bits, mode="affine"
            )
            act = self.silu(gate) * up
            down = mx.gather_qmm(
                act, dw, dsc, dbi, rhs_indices=top_idx_u32, transpose=True, group_size=gs_hid, bits=bits, mode="affine"
            )
        else:
            _, gt, ut, dt = experts_handle.payload
            gate = mx.gather_mm(x_in, gt, rhs_indices=top_idx_u32)
            up = mx.gather_mm(x_in, ut, rhs_indices=top_idx_u32)
            act = self.silu(gate) * up
            down = mx.gather_mm(act, dt, rhs_indices=top_idx_u32)

        out = mx.sum(down[:, :, 0, :].astype(mx.float32) * wts_f32[:, :, None], axis=1).astype(x_flat.dtype)
        return out.reshape(orig_shape)

    def moe_grouped_gemm(
        self,
        x: mx.array,
        router_handle: QuantizedLinearHandle,
        experts_handle: MoEExpertsHandle,
        top_k: int = 2,
    ) -> mx.array:
        orig_shape = x.shape
        D = int(orig_shape[-1])
        x_flat = x.reshape(-1, D)
        router_logits = self.quantized_linear(x_flat, router_handle).astype(mx.float32)
        probs = mx.softmax(router_logits, axis=-1)
        top_indices = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.uint32)
        top_weights = mx.take_along_axis(probs, top_indices, axis=-1)
        top_weights = top_weights / mx.maximum(mx.sum(top_weights, axis=-1, keepdims=True), 1e-8)
        return self.moe_dispatch_experts(x, top_indices, top_weights, experts_handle)

    def filter_logits_top_k_top_p(
        self,
        logits: mx.array,
        *,
        top_k: int = -1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> mx.array:
        V = int(logits.shape[-1])
        cur = logits.astype(mx.float32)
        neg_inf = mx.array(-1e30, dtype=mx.float32)
        if 1 < top_k < V:
            part = mx.partition(-cur, kth=top_k - 1, axis=-1)
            kth_val = -part[:, top_k - 1 : top_k]
            cur = mx.where(cur >= kth_val, cur, neg_inf)
        if 0.0 < top_p < 1.0:
            inv_t = 1.0 / max(float(temperature), 1e-5)
            desc_idx = mx.argsort(-cur, axis=-1)
            desc_vals = mx.take_along_axis(cur, desc_idx, axis=-1)
            probs = mx.softmax(desc_vals * inv_t, axis=-1)
            cum_probs = mx.cumsum(probs, axis=-1)
            # Always keep the highest-logit token even when its probability alone exceeds top_p
            drop_sorted = (cum_probs - probs) >= float(top_p)
            inv_idx = mx.argsort(desc_idx, axis=-1)
            drop_orig = mx.take_along_axis(drop_sorted, inv_idx, axis=-1)
            cur = mx.where(drop_orig, neg_inf, cur)
        return cur.astype(logits.dtype)

    def device_gumbel_sample(
        self,
        logits: mx.array,
        rng_state: mx.array,
        temperature: Any = 1.0,
        step_salt: int = 0,
    ) -> mx.array:
        if not isinstance(temperature, mx.array) and float(temperature) <= 0.0:
            return self._track_meta_output(mx.argmax(logits, axis=-1).astype(mx.int32))
        B, V = int(logits.shape[0]), int(logits.shape[1])
        if isinstance(temperature, mx.array):
            temp_p = temperature.astype(mx.float32).reshape((-1,))
            is_vec = 1 if int(temp_p.size) >= B and B > 1 else 0
        else:
            temp_p = mx.array([float(temperature)], dtype=mx.float32)
            is_vec = 0
        params = mx.array([B, V, is_vec], dtype=mx.int32)
        salt_p = mx.array([step_salt], dtype=mx.int64)

        outs = self._gumbel_sample_kernel(
            inputs=[logits, rng_state, params, temp_p, salt_p],
            template=[("T", logits.dtype)],
            grid=(B * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B,)],
            output_dtypes=[mx.int32],
        )
        return self._track_meta_output(outs[0])

    def materialize_state_tree(self, root: Any) -> None:
        seen: Set[int] = set()
        arrays: List[mx.array] = []

        def _walk(obj: Any) -> None:
            oid = id(obj)
            if oid in seen:
                return
            seen.add(oid)
            if isinstance(obj, mx.array):
                arrays.append(obj)
            elif isinstance(obj, dict):
                for val in obj.values():
                    _walk(val)
            elif isinstance(obj, (list, tuple, set)):
                for val in obj:
                    _walk(val)
            elif hasattr(obj, "__dict__"):
                _walk(obj.__dict__)

        _walk(root)
        for off in range(0, len(arrays), 256):
            mx.eval(*arrays[off : off + 256])
        mx.synchronize()

    def rms_norm(self, x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:
        return mx.fast.rms_norm(x, weight, eps).astype(x.dtype)

    def layer_norm(
        self, x: mx.array, weight: mx.array, bias: Optional[mx.array] = None, eps: float = 1e-5
    ) -> mx.array:
        return mx.fast.layer_norm(x, weight, bias, eps)

    def prepare_conv1d_weight(self, weight: np.ndarray) -> mx.array:
        w = mx.contiguous(mx.transpose(self._to_bf16_mx(weight), (0, 2, 1)))
        mx.eval(w)
        return w

    def prepare_conv_transpose1d_weight(self, weight: np.ndarray) -> mx.array:
        w = mx.contiguous(mx.transpose(self._to_bf16_mx(weight), (1, 2, 0)))
        mx.eval(w)
        return w

    def prepare_conv2d_weight(self, weight: np.ndarray) -> mx.array:
        w = mx.contiguous(mx.transpose(self._to_bf16_mx(weight), (0, 2, 3, 1)))
        mx.eval(w)
        return w

    def conv1d(
        self,
        x: mx.array,
        weight: mx.array,
        bias: Optional[mx.array] = None,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> mx.array:
        y = mx.conv1d(
            x, weight, stride=stride, padding=padding, dilation=dilation, groups=groups
        )
        return y + bias if bias is not None else y

    def conv_transpose1d(
        self,
        x: mx.array,
        weight: mx.array,
        bias: Optional[mx.array] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> mx.array:
        y = mx.conv_transpose1d(x, weight, stride=stride, padding=padding)
        return y + bias if bias is not None else y

    def conv2d(
        self,
        x: mx.array,
        weight: mx.array,
        bias: Optional[mx.array] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> mx.array:
        y = mx.conv2d(x, weight, stride=stride, padding=padding)
        return y + bias if bias is not None else y

    def silu(self, x: mx.array) -> mx.array:
        return x * mx.sigmoid(x)

    def gelu(self, x: mx.array, approximate: bool = False) -> mx.array:
        xf = x.astype(mx.float32)
        if approximate:
            return (
                0.5 * xf * (1.0 + mx.tanh(0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)))
            ).astype(x.dtype)
        return (0.5 * xf * (1.0 + mx.erf(xf * 0.7071067811865475))).astype(x.dtype)

    def sigmoid(self, x: mx.array) -> mx.array:
        return mx.sigmoid(x)

    def sin(self, x: mx.array) -> mx.array:
        return mx.sin(x.astype(mx.float32)).astype(x.dtype)

    def clamp(self, x: mx.array, min_val: float, max_val: float) -> mx.array:
        return mx.clip(x, min_val, max_val)

    def mean(self, x: mx.array, axis: int = -1, keepdims: bool = False) -> mx.array:
        return mx.mean(x.astype(mx.float32), axis=axis, keepdims=keepdims).astype(x.dtype)

    def l2_normalize(self, x: mx.array, axis: int = -1, eps: float = 1e-12) -> mx.array:
        xf = x.astype(mx.float32)
        denom = mx.maximum(mx.sqrt(mx.sum(xf * xf, axis=axis, keepdims=True)), float(eps))
        return (xf / denom).astype(x.dtype)

    def softplus_exp_decay(self, a: mx.array, neg_a: mx.array, dt_bias: mx.array) -> mx.array:
        u = a.astype(mx.float32) + dt_bias.astype(mx.float32)
        sp = mx.maximum(u, 0.0) + mx.log1p(mx.exp(-mx.abs(u)))
        return mx.exp(neg_a.astype(mx.float32) * sp).astype(a.dtype)

    def pad_axis1(self, x: mx.array, left: int, right: int = 0) -> mx.array:
        if left == 0 and right == 0:
            return x
        widths = [(0, 0), (left, right)] + [(0, 0)] * (x.ndim - 2)
        return mx.pad(x, widths)

    def apply_rotary_half_split(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        half = int(x.shape[-1]) // 2
        xf = x.astype(mx.float32)
        cf = cos.astype(mx.float32)
        sf = sin.astype(mx.float32)
        x1 = xf[..., :half]
        x2 = xf[..., half:]
        rot = mx.concatenate([-x2, x1], axis=-1)
        return (xf * cf + rot * sf).astype(x.dtype)

    def embedding(self, weight: Any, token_ids: mx.array) -> mx.array:
        if isinstance(weight, QuantizedLinearHandle):
            tag = weight.payload[0]
            if tag == "bf16":
                # Note: bf16 linear payload[1] is transposed [in_features, out_features]
                return self._track_meta_output(mx.swapaxes(weight.payload[1], -1, -2)[token_ids])
            if tag == "mxfp4":
                _, wq, scales, _, _, _ = weight.payload
                return self._track_meta_output(
                    mx.dequantize(
                        wq[token_ids], scales[token_ids], mode="mxfp4", dtype=mx.bfloat16
                    )
                )
            _, wq, scales, biases, gs, bits = weight.payload
            return self._track_meta_output(
                mx.dequantize(
                    wq[token_ids],
                    scales[token_ids],
                    biases[token_ids] if biases is not None else None,
                    group_size=gs,
                    bits=bits,
                    mode="affine",
                    dtype=mx.bfloat16,
                )
            )
        return self._track_meta_output(weight[token_ids])

    def reshape(self, x: mx.array, shape: Sequence[int]) -> mx.array:
        return x.reshape(tuple(shape))

    def transpose(self, x: mx.array, axes: Sequence[int]) -> mx.array:
        return mx.transpose(x, tuple(axes))

    def sdpa(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        scale: float,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        if mask is not None:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

    def concat(self, tensors: Sequence[mx.array], axis: int = 0) -> mx.array:
        return mx.concatenate(list(tensors), axis=axis)

    def where_positive(self, cond_i32: mx.array, x_true: mx.array, x_false: mx.array) -> mx.array:
        return self._track_meta_output(mx.where(cond_i32 > 0, x_true, x_false))

    def pad_first_dim(self, x: mx.array, target_size: int) -> mx.array:
        cur = int(x.shape[0])
        if cur == target_size:
            return x
        if cur > target_size:
            raise ValueError(f"Input length {cur} exceeds target bucket size {target_size}")
        pad_widths = [(0, target_size - cur)] + [(0, 0)] * (x.ndim - 1)
        return mx.pad(x, pad_widths)

    def slice_first_dim(self, x: mx.array, count: int) -> mx.array:
        return x[:count]

    def compile_slice(
        self, fn: Callable[..., Any], stateful_pools: Sequence[Any] = ()
    ) -> Callable[..., Any]:
        """Compiles whole stage slices via stateful mx.compile with zero KV list unpacking."""
        kv_pools = [p for p in stateful_pools if isinstance(p, KVPoolBuffers)]
        rec_pools = [p for p in stateful_pools if isinstance(p, MetalRecurrentPool)]
        kv_state_tree = [kv.state_tree for kv in kv_pools]
        compiled_cache: Dict[Tuple[Any, ...], Callable[..., Any]] = {}
        last_kv_versions: List[int] = [kv.storage_version for kv in kv_pools]

        def _check_kv_versions() -> None:
            if kv_pools:
                cur_v = [kv.storage_version for kv in kv_pools]
                if cur_v != last_kv_versions:
                    compiled_cache.clear()
                    last_kv_versions[:] = cur_v

        def _signature(args: Tuple[Any, ...]) -> Tuple[Any, ...]:
            sig = []
            for a in args:
                if isinstance(a, mx.array):
                    sig.append(("T", tuple(a.shape), a.dtype))
                elif isinstance(a, (int, float, bool, str)):
                    sig.append(("S", a))
                else:
                    return ()
            for rp in rec_pools:
                sig.append(("R", len(rp.active_host_slots)))
            return tuple(sig)

        if not rec_pools:

            def wrapped_kv_only(*args: Any) -> Any:
                _check_kv_versions()
                sig = _signature(args)
                if not sig:
                    return fn(*args)
                cfn = compiled_cache.get(sig)
                if cfn is None:
                    cfn = (
                        mx.compile(fn, inputs=kv_state_tree, outputs=kv_state_tree)
                        if kv_state_tree
                        else mx.compile(fn)
                    )
                    compiled_cache[sig] = cfn
                self._compiling_depth += 1
                try:
                    out = cfn(*args)
                finally:
                    self._compiling_depth -= 1
                for kvp in kv_pools:
                    self._track_meta_kv_pool(kvp)
                return self._track_meta_output(out)

            return wrapped_kv_only

        def wrapped_hybrid(*args: Any) -> Any:
            _check_kv_versions()
            sig = _signature(args)
            if not sig:
                return fn(*args)

            cfn = compiled_cache.get(sig)
            if cfn is None:

                def _hybrid_step(c_args: Tuple[Any, ...], rec_state: List[mx.array]):
                    for rp, r_buf in zip(rec_pools, rec_state):
                        rp._compiled_batch_buf = r_buf
                    try:
                        out = fn(*c_args)
                        new_rec = [rp._compiled_batch_buf for rp in rec_pools]
                        return out, new_rec
                    finally:
                        for rp in rec_pools:
                            rp._compiled_batch_buf = None

                cfn = (
                    mx.compile(_hybrid_step, inputs=kv_state_tree, outputs=kv_state_tree)
                    if kv_state_tree
                    else mx.compile(_hybrid_step)
                )
                compiled_cache[sig] = cfn

            rec_in: List[mx.array] = []
            for rp in rec_pools:
                h_slots = rp.active_host_slots
                if len(h_slots) == 1:
                    rec_in.append(rp.slots[h_slots[0]])
                else:
                    rec_in.append(mx.concatenate([rp.slots[s] for s in h_slots], axis=0))

            self._compiling_depth += 1
            try:
                out, rec_out = cfn(args, rec_in)
            finally:
                self._compiling_depth -= 1

            for rp, r_buf in zip(rec_pools, rec_out):
                h_slots = rp.active_host_slots
                if len(h_slots) == 1:
                    s0 = h_slots[0]
                    rp.slots[s0] = r_buf
                    rp.dirty_slots.add(s0)
                else:
                    for i, s in enumerate(h_slots):
                        rp.slots[s] = r_buf[i : i + 1]
                        rp.dirty_slots.add(s)

            for kvp in kv_pools:
                self._track_meta_kv_pool(kvp)
            self._track_meta_output(rec_out)
            return self._track_meta_output(out)

        return wrapped_hybrid

    def eval_outputs(self, outputs: Any) -> Any:
        out_arrays: List[mx.array] = []
        state_arrays: List[mx.array] = []
        state_roots: List[mx.array] = []

        def _collect(obj: Any, *, is_state: bool = False) -> None:
            if isinstance(obj, mx.array):
                if is_state:
                    state_arrays.append(obj)
                    state_roots.append(obj)
                else:
                    out_arrays.append(obj)
            elif isinstance(obj, MetalRecurrentPool):
                if obj.dirty_slots:
                    for s in obj.dirty_slots:
                        state_arrays.append(obj.slots[s])
                        state_roots.append(obj.slots[s])
                    obj.dirty_slots.clear()
            elif isinstance(obj, KVPoolBuffers):
                state_arrays.extend(obj.k_layers)
                state_arrays.extend(obj.v_layers)
                if obj.k_layers:
                    state_roots.append(obj.k_layers[-1])
                if obj.v_layers:
                    state_roots.append(obj.v_layers[-1])
                if obj.pool_t_obs_ns is not None:
                    state_arrays.append(obj.pool_t_obs_ns)
                    state_roots.append(obj.pool_t_obs_ns)
                if obj.pool_causal_rank is not None:
                    state_arrays.append(obj.pool_causal_rank)
                    state_roots.append(obj.pool_causal_rank)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    _collect(item, is_state=is_state)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _collect(item, is_state=is_state)

        _collect(outputs, is_state=False)
        if self._pending_meta_outputs:
            _collect(self._pending_meta_outputs, is_state=False)
            self._pending_meta_outputs.clear()
        if self._pending_meta_kv_pools:
            _collect(self._pending_meta_kv_pools, is_state=True)
            self._pending_meta_kv_pools.clear()

        # Build a standalone 2-byte int16 completion sentinel that data-depends on every
        # active output subgraph and stateful pool root without retaining KVPoolBuffers views.
        fence_terms: List[mx.array] = []
        for arr in out_arrays:
            if arr.size > 0:
                fence_terms.append(arr.reshape((-1,))[:1].astype(mx.int16))
        for arr in state_roots:
            if arr.size > 0:
                fence_terms.append(arr.reshape((-1,))[:1].astype(mx.int16))
        state_roots.clear()

        fence: Optional[mx.array] = None
        if len(fence_terms) == 1:
            fence = fence_terms[0]
        elif len(fence_terms) > 1:
            fence = mx.sum(mx.stack(fence_terms), keepdims=False)
        fence_terms.clear()

        if state_arrays or out_arrays:
            batch_eval = [*state_arrays, *out_arrays]
            if fence is not None:
                batch_eval.append(fence)
            mx.async_eval(batch_eval)
            del batch_eval
        state_arrays.clear()
        out_arrays.clear()

        self._last_eval_fence = fence
        if self._active_meta_slots:
            for s in self._active_meta_slots:
                s.has_pending_lazy_graph = False
                if isinstance(s.device_buffers, dict):
                    s.device_buffers["fence"] = fence
            self._active_meta_slots.clear()
        return fence
