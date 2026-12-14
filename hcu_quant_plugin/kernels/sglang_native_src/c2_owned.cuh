// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

#include "c2_reference.cuh"

namespace sglang {

struct OwnedC2Params {
  const float* projected;
  float* state;
  bf16_t* kv_output;
  const bf16_t* norm_weight;
  const float* freqs_cis;
  uint8_t* kvcache;
  const int32_t* slots;
  const int32_t* state_ids;
  const int32_t* lengths;
  const int32_t* cu_q;
  const int32_t* cu_k;
  const int32_t* cu_c;
  const int32_t* mapping;
  const int32_t* reverse;
  int64_t projected_stride;
  int64_t state_stride;
  int64_t ring_stride;
  int64_t half_stride;
  int64_t cache_stride;
  int64_t cache_capacity;
  int32_t ring_size;
  int32_t state_capacity;
  int32_t rows;
  float eps;
};

struct OwnedC2Row { uint8_t* data; uint8_t* scale; };

__device__ __forceinline__ OwnedC2Row owned_c2_row(const OwnedC2Params& p, int64_t loc) {
  auto* page = p.kvcache + (loc / 128) * p.cache_stride;
  const auto token = loc % 128;
  return {page + token * 576, page + 128 * 576 + token * 8};
}

template <bool Prefill>
__global__ __launch_bounds__(256) void owned_c2_compute(const OwnedC2Params params) {
  using namespace device;
  using deepseek_v4::KVLayout;
  using deepseek_v4::fp8::cast_to_ue8m0;
  using deepseek_v4::fp8::inv_scale_ue8m0;
  using deepseek_v4::fp8::pack_fp8;
  constexpr uint32_t kVecSize = 2, kCTASize = 256;
  constexpr int64_t kHeadDim = 512, kRopeDim = 64;
  constexpr uint32_t kNopeThreads = 224, kFp8Lanes = 32, kFp4Lanes = 8;
  constexpr bool kUsePDL = false;
  constexpr auto kLayout = KVLayout::V4;
  using fp32_vec_t = AlignedVector<float, kVecSize>;
  using bf16_vec_t = AlignedVector<bf16x2_t, kVecSize / 2>;
  const auto tx = threadIdx.x;
  const auto row = blockIdx.x;
  const auto slot = params.slots[row];
  const int64_t raw_out_loc = static_cast<int64_t>(slot) * 2 + 1;
  int32_t pos = 0, rid = 0, previous = -1, current = -1;
  bool valid = true;
  if constexpr (Prefill) {
    const auto seq = params.mapping[row];
    const auto qs = params.cu_q[seq], qe = params.cu_q[seq + 1];
    const auto kl = params.cu_k[seq + 1] - params.cu_k[seq];
    const auto first_pos = kl - (qe - qs);
    const auto group = static_cast<int32_t>(row) - params.cu_c[seq];
    valid = group >= 0 && group < kl / 2 - first_pos / 2;
    pos = (first_pos / 2 + group) * 2 + 1;
    rid = params.state_ids[seq];
    current = qs + pos - first_pos;
    previous = pos - 1 >= first_pos ? current - 1 : -1;
    if (params.reverse && valid) {
      current = params.reverse[current];
      if (previous >= 0) previous = params.reverse[previous];
    }
  } else {
    pos = params.lengths[row] - 1;
    rid = params.state_ids[row];
    valid = pos >= 0 && (pos & 1);
  }
  valid = valid && rid >= 0 && rid < params.state_capacity;
  if (!valid) {
    bf16_vec_t zero;
    zero[0] = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
    zero.store(params.kv_output, static_cast<int64_t>(row) * kCTASize + tx);
    return;
  }
  const auto old_ring = (pos - 1) % params.ring_size;
  const auto new_ring = pos % params.ring_size;
  const auto* old_state = params.state + static_cast<int64_t>(rid) * params.state_stride
                          + old_ring * params.ring_stride;
  const auto* new_state = params.state + static_cast<int64_t>(rid) * params.state_stride
                          + new_ring * params.ring_stride;
  fp32_vec_t kv_new, score_new, kv_old, score_old;
  if constexpr (Prefill) {
    const auto* ptr = params.projected + static_cast<int64_t>(current) * params.projected_stride;
    score_new.load(ptr, tx);
    kv_new.load(ptr + 512, tx);
    if (previous >= 0) {
      ptr = params.projected + static_cast<int64_t>(previous) * params.projected_stride;
      score_old.load(ptr, tx);
      kv_old.load(ptr + 512, tx);
    } else {
      score_old.load(old_state, tx);
      kv_old.load(old_state + params.half_stride, tx);
    }
  } else {
    score_new.load(new_state, tx);
    kv_new.load(new_state + params.half_stride, tx);
    score_old.load(old_state, tx);
    kv_old.load(old_state + params.half_stride, tx);
  }
  constexpr uint32_t kNumWarps = kCTASize / kWarpThreads;
  __shared__ float s_warp_sum[kNumWarps];
  fp32_vec_t staged, freq;
  bf16_vec_t weight, out;
  weight.load(params.norm_weight, tx);
  if (tx >= kNopeThreads) freq.load(params.freqs_cis + (pos - 1) * kRopeDim, tx - kNopeThreads);

  // With two scores `exp(-|s0 - s1|)` is the whole softmax: one exp, argument
  // always <= 0, so no max-subtraction pass and no overflow.
#pragma unroll
  for (uint32_t i = 0; i < kVecSize; ++i) {
    const auto delta = score_old[i] - score_new[i];
    const auto scale = expf(-fabsf(delta));
    const auto scale_0 = delta > 0 ? 1.0f : scale;
    const auto scale_1 = delta > 0 ? scale : 1.0f;
    staged[i] = (kv_old[i] * scale_0 + kv_new[i] * scale_1) / (1.0f + scale);
  }

  // `finish` casts to bf16 before the norm, so the sum of squares must see the rounded values.
  float local_sqrsum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto packed = fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]};
    const auto xy = cast<fp32x2_t>(cast<bf16x2_t>(packed));
    const auto x = xy.x;
    const auto y = xy.y;
    local_sqrsum += x * x;
    local_sqrsum += y * y;
    staged[i * 2 + 0] = x;
    staged[i * 2 + 1] = y;
  }
  const auto warp_sum = warp::reduce_sum(local_sqrsum);
  s_warp_sum[tx / kWarpThreads] = warp_sum;
  __syncthreads();

  float sqrsum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kNumWarps; ++i) {
    sqrsum += s_warp_sum[i];
  }
  constexpr float kInvScale = 1.0f / static_cast<float>(kHeadDim);
  const auto norm_factor = math::rsqrt(sqrsum * kInvScale + params.eps);

#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto wxy = cast<fp32x2_t>(weight[i]);
    const auto wx = wxy.x;
    const auto wy = wxy.y;
    const auto x = staged[i * 2 + 0] * norm_factor * wx;
    const auto y = staged[i * 2 + 1] * norm_factor * wy;
    out[i] = cast<bf16x2_t>(fp32x2_t{x, y});
  }
  // The pre-RoPE latent, for the index-K branch's `wk` projection. Published
  // before the trigger because that GEMM is the successor that reads it.
  out.store(params.kv_output, static_cast<int64_t>(row) * kCTASize + tx);
  PDLTriggerSecondary<kUsePDL>();
  // Pair-state writes and the replicated index latent are needed on every CP
  // rank; only the owner has a persistent main-KV destination.
  if (slot < 0 || slot >= params.cache_capacity) return;

  // ---- main-KV branch: RoPE tail, fp4 fake-quant, cache store ----
  // Match finish()'s bf16 rounding before RoPE.
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto xy = cast<fp32x2_t>(out[i]);
    const auto x = xy.x;
    const auto y = xy.y;
    staged[i * 2 + 0] = x;
    staged[i * 2 + 1] = y;
  }

  if (tx >= kNopeThreads) {
    // Match rope_tail()'s bf16 rounding before fake quantization.
    // Only odd positions reach here; the latent represents `pos - 1`.
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      const auto x_real = staged[i * 2 + 0];
      const auto x_imag = staged[i * 2 + 1];
      const auto f_real = x_real * freq[i * 2 + 0] - x_imag * freq[i * 2 + 1];
      const auto f_imag = x_real * freq[i * 2 + 1] + x_imag * freq[i * 2 + 0];
      const auto rotated = cast<bf16x2_t>(fp32x2_t{f_real, f_imag});
      const auto r = cast<fp32x2_t>(rotated);
      const auto r0 = r.x;
      const auto r1 = r.y;
      staged[i * 2 + 0] = r0;
      staged[i * 2 + 1] = r1;
    }
  }

  const int32_t out_loc = static_cast<uint32_t>(raw_out_loc) >> 1;
  if constexpr (kLayout == KVLayout::V41_FP4) {
    // The fp4 cache takes the rotated bf16 value as is: its row quantizer is the fake quant, minus the dequant.
    const auto kv_row = owned_c2_row(params, out_loc);
    return deepseek_v4::v41::store_row<kLayout>(kv_row.data, kv_row.scale, tx, staged);
  }

  // FP4/E4M3 fake-quant over 16 elements, i.e. kFp4Lanes threads.
  {
    float amax = fabsf(staged[0]);
#pragma unroll
    for (uint32_t i = 1; i < kVecSize; ++i) {
      amax = fmaxf(amax, fabsf(staged[i]));
    }
    amax = warp::reduce_max<kFp4Lanes>(amax);
    const auto scale = deepseek_v4::fp4::compressed_kv_scale(amax);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      const auto q = deepseek_v4::fp4::fake_quant_compressed_kv_x2(
          fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]}, scale);
      staged[i * 2 + 0] = q.x;
      staged[i * 2 + 1] = q.y;
    }
  }

  // `raw_out_loc / ratio`; ratio 2 makes it a shift.
  const auto kv_row = owned_c2_row(params, out_loc);

  if constexpr (kLayout == KVLayout::V41 || kLayout == KVLayout::UNIFORM_FP8) {
    // FP8 over the whole row, RoPE included; the layout selects the scaling.
    return deepseek_v4::v41::store_row<kLayout>(kv_row.data, kv_row.scale, tx, staged);
  }

  const auto value_ptr = kv_row.data;

  if (tx >= kNopeThreads) {
    bf16_vec_t rope_out;
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      rope_out[i] = cast<bf16x2_t>(fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]});
    }
    rope_out.store(value_ptr + (kHeadDim - kRopeDim), tx - kNopeThreads);
  } else {
    // fp8 e4m3 with one ue8m0 scale per 64 elements.
    auto abs_max = fabsf(staged[0]);
#pragma unroll
    for (uint32_t i = 1; i < kVecSize; ++i) {
      abs_max = fmaxf(abs_max, fabsf(staged[i]));
    }
    abs_max = warp::reduce_max<kFp8Lanes>(abs_max);
    const auto scale_ue8m0 = cast_to_ue8m0(fmaxf(1e-4f, abs_max) / math::FP8_E4M3_MAX);
    const auto inv_scale = inv_scale_ue8m0(scale_ue8m0);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      reinterpret_cast<fp8x2_e4m3_t*>(value_ptr)[tx * (kVecSize / 2) + i] =
          pack_fp8(staged[i * 2 + 0] * inv_scale, staged[i * 2 + 1] * inv_scale);
    }
    kv_row.scale[tx / kFp8Lanes] = scale_ue8m0;
  }
}

template <bool Prefill>
__global__ __launch_bounds__(256) void owned_c2_store_state(const OwnedC2Params p) {
  using namespace device;
  using vec_t = AlignedVector<float, 2>;
  int32_t row, rid, pos;
  if constexpr (Prefill) {
    const auto seq = blockIdx.y;
    const auto qs = p.cu_q[seq], qe = p.cu_q[seq + 1];
    if (blockIdx.x >= qe - qs) return;
    row = qe - 1 - blockIdx.x;
    pos = p.cu_k[seq + 1] - p.cu_k[seq] - 1 - blockIdx.x;
    rid = p.state_ids[seq];
    if (p.reverse) row = p.reverse[row];
  } else {
    row = blockIdx.x;
    rid = p.state_ids[row];
    pos = p.lengths[row] - 1;
    if (pos < 0) return;
    for (auto j = row + 1; j < p.rows; ++j) {
      if (p.state_ids[j] == rid && (p.lengths[j] - 1) % p.ring_size == pos % p.ring_size) return;
    }
  }
  if (rid < 0 || rid >= p.state_capacity || pos < 0) return;
  const auto* input = p.projected + static_cast<int64_t>(row) * p.projected_stride;
  auto* state = p.state + static_cast<int64_t>(rid) * p.state_stride + (pos % p.ring_size) * p.ring_stride;
  vec_t score, kv;
  score.load(input, threadIdx.x);
  kv.load(input + 512, threadIdx.x);
  score.store(state, threadIdx.x);
  kv.store(state + p.half_stride, threadIdx.x);
}

inline OwnedC2Params owned_c2_params(
    tvm::ffi::TensorView projected, tvm::ffi::TensorView state,
    tvm::ffi::TensorView weight, tvm::ffi::TensorView freqs,
    tvm::ffi::TensorView cache, tvm::ffi::TensorView slots,
    tvm::ffi::TensorView state_ids, tvm::ffi::TensorView out, float eps) {
  return {.projected = static_cast<const float*>(projected.data_ptr()),
          .state = static_cast<float*>(state.data_ptr()),
          .kv_output = static_cast<bf16_t*>(out.data_ptr()),
          .norm_weight = static_cast<const bf16_t*>(weight.data_ptr()),
          .freqs_cis = static_cast<const float*>(freqs.data_ptr()),
          .kvcache = static_cast<uint8_t*>(cache.data_ptr()),
          .slots = static_cast<const int32_t*>(slots.data_ptr()),
          .state_ids = static_cast<const int32_t*>(state_ids.data_ptr()),
          .lengths = nullptr, .cu_q = nullptr, .cu_k = nullptr, .cu_c = nullptr,
          .mapping = nullptr, .reverse = nullptr,
          .projected_stride = projected.stride(0), .state_stride = state.stride(0),
          .ring_stride = state.stride(1), .half_stride = state.stride(2),
          .cache_stride = cache.stride(0), .cache_capacity = cache.size(0) * 128,
          .ring_size = static_cast<int32_t>(state.size(1)),
          .state_capacity = static_cast<int32_t>(state.size(0)),
          .rows = static_cast<int32_t>(projected.size(0)), .eps = eps};
}

inline void owned_c2_prefill(
    tvm::ffi::TensorView projected, tvm::ffi::TensorView state,
    tvm::ffi::TensorView weight, tvm::ffi::TensorView freqs,
    tvm::ffi::TensorView cache, tvm::ffi::TensorView slots,
    tvm::ffi::TensorView state_ids, tvm::ffi::TensorView out,
    tvm::ffi::TensorView cu_q, tvm::ffi::TensorView cu_k,
    tvm::ffi::TensorView cu_c, tvm::ffi::TensorView mapping,
    tvm::ffi::TensorView reverse, bool has_reverse, float eps) {
  auto p = owned_c2_params(projected, state, weight, freqs, cache, slots, state_ids, out, eps);
  p.cu_q = static_cast<const int32_t*>(cu_q.data_ptr());
  p.cu_k = static_cast<const int32_t*>(cu_k.data_ptr());
  p.cu_c = static_cast<const int32_t*>(cu_c.data_ptr());
  p.mapping = static_cast<const int32_t*>(mapping.data_ptr());
  if (has_reverse) p.reverse = static_cast<const int32_t*>(reverse.data_ptr());
  if (out.size(0)) host::LaunchKernel(out.size(0), 256, out.device())(owned_c2_compute<true>, p);
  if (state_ids.size(0)) {
    const auto grid = dim3{static_cast<uint32_t>(p.ring_size), static_cast<uint32_t>(state_ids.size(0))};
    host::LaunchKernel(grid, 256, out.device())(owned_c2_store_state<true>, p);
  }
}

inline void owned_c2_decode(
    tvm::ffi::TensorView projected, tvm::ffi::TensorView state,
    tvm::ffi::TensorView weight, tvm::ffi::TensorView freqs,
    tvm::ffi::TensorView cache, tvm::ffi::TensorView slots,
    tvm::ffi::TensorView state_ids, tvm::ffi::TensorView out,
    tvm::ffi::TensorView lengths, float eps) {
  auto p = owned_c2_params(projected, state, weight, freqs, cache, slots, state_ids, out, eps);
  p.lengths = static_cast<const int32_t*>(lengths.data_ptr());
  if (out.size(0)) {
    host::LaunchKernel(out.size(0), 256, out.device())(owned_c2_store_state<false>, p);
    host::LaunchKernel(out.size(0), 256, out.device())(owned_c2_compute<false>, p);
  }
}
}
