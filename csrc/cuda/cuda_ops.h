#pragma once

#ifdef DUPLEXRT_WITH_CUDA

#include <torch/types.h>
#include <cstdint>
#include <tuple>

namespace duplexrt::cuda {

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
    int32_t rope_interleaved = 0);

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
    int32_t rope_interleaved = 0,
    bool rope_temporal_all_axes = false);

torch::Tensor recurrent_chunk_scan(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& decay,
    const torch::Tensor& beta,
    torch::Tensor& state_pool,
    const torch::Tensor& slot_ids,
    const torch::Tensor& valid_lens,
    bool l2norm_q = false);

torch::Tensor streaming_causal_conv1d(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    torch::Tensor& conv_state_pool,
    const torch::Tensor& slot_ids,
    const torch::Tensor& valid_lens,
    bool apply_silu);

void copy_or_zero_slots(
    torch::Tensor& pool,
    const torch::Tensor& src_slots,
    const torch::Tensor& dst_slots);

torch::Tensor int4_groupwise_gemm(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    const torch::Tensor& bias,
    int32_t group_size);

torch::Tensor int8_groupwise_gemm(
    const torch::Tensor& x,
    const torch::Tensor& qweight_i8,
    const torch::Tensor& scales,
    const torch::Tensor& qbiases,
    const torch::Tensor& bias,
    int32_t group_size);

torch::Tensor fp8_gemv(
    const torch::Tensor& x,
    const torch::Tensor& qweight_u8,
    const torch::Tensor& w_scale,
    const torch::Tensor& bias);

std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_rowwise(
    const torch::Tensor& x_2d,
    int32_t m_pad);

torch::Tensor fp8_rowwise_epilogue(
    const torch::Tensor& raw_mm,
    const torch::Tensor& x_scale,
    const torch::Tensor& w_scale,
    const torch::Tensor& bias,
    int32_t valid_m);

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
    int32_t gs_hid);

torch::Tensor moe_fp8_grouped_gemm(
    const torch::Tensor& x,
    const torch::Tensor& top_indices,
    const torch::Tensor& top_weights,
    const torch::Tensor& gate_u8,
    const torch::Tensor& gate_sc,
    const torch::Tensor& up_u8,
    const torch::Tensor& up_sc,
    const torch::Tensor& down_u8,
    const torch::Tensor& down_sc);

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
    int32_t gs_hid);

torch::Tensor moe_bf16_grouped_gemm(
    const torch::Tensor& x,
    const torch::Tensor& top_indices,
    const torch::Tensor& top_weights,
    const torch::Tensor& gate_w,
    const torch::Tensor& up_w,
    const torch::Tensor& down_w);

torch::Tensor device_gumbel_sample(
    const torch::Tensor& logits,
    const torch::Tensor& rng_state,
    float temperature,
    int64_t step_salt);

torch::Tensor device_gumbel_sample_vec(
    const torch::Tensor& logits,
    const torch::Tensor& rng_state,
    const torch::Tensor& temperatures,
    int64_t step_salt);

}  // namespace duplexrt::cuda

#endif  // DUPLEXRT_WITH_CUDA
