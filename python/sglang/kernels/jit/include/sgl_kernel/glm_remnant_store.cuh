// Author: Winston Cai.
// TileLang device helper for the raw 512-coordinate GLM BF16 latent.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

template <int Keep>
__device__ __forceinline__ int remnant_glm_store(
    const void* raw, const void* norm_weight, const int64_t* locations,
    uint8_t* payload, uint64_t* bitmap, void* normalized,
    uint32_t* keys, float* sums, uint32_t* masks,
    int64_t row, int64_t slots, int64_t row_stride, float epsilon, int first_slot) {
  static_assert(Keep >= 64 && Keep <= 448 && Keep % 64 == 0);
  const auto* input = static_cast<const __nv_bfloat16*>(raw) + row * row_stride;
  const auto* weight = static_cast<const __nv_bfloat16*>(norm_weight);
  auto* output = static_cast<__nv_bfloat16*>(normalized) + row * 512;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  uint32_t key[2];
  float x[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    const auto v = input[c];
    // The ascending coordinate orders equal-magnitude pruning candidates.
    key[half] = (uint32_t(__bfloat16_as_ushort(v) & 0x7fff) << 9) | c;
    keys[c] = key[half];
    x[half] = __bfloat162float(v);
  }
  __syncthreads();
  // Bitonic merge. Each thread owns a disjoint pair at each comparison step.
  for (int width = 2; width <= 512; width *= 2) {
    for (int gap = width / 2; gap > 0; gap /= 2) {
      const int left = 2 * tid - (tid & (gap - 1));
      const int right = left + gap;
      const uint32_t a = keys[left], b = keys[right];
      bool ascending = (left & width) == 0;
      keys[left] = ascending ? min(a, b) : max(a, b);
      keys[right] = ascending ? max(a, b) : min(a, b);
      __syncthreads();
    }
  }
  const uint32_t cutoff = keys[512 - Keep];
  __syncthreads();  // All warps have read the cutoff before reusing keys.
  bool selected[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    selected[half] = key[half] >= cutoff;
    if (!selected[half]) x[half] = 0.0f;
    keys[tid + half * 256] = __float_as_uint(x[half]);
    const uint32_t bits = __ballot_sync(0xffffffffu, selected[half]);
    if (lane == 0) masks[warp + 8 * half] = bits;
  }
  __syncthreads();
  // Stock sgl-kernel calls FlashInfer RMSNorm. A 512-wide BF16 row uses
  // 64 threads, eight contiguous coordinates per lane, then XOR reductions.
  // Keeping this order also preserves exact BF16 rounding at FP8 boundaries.
  if (tid < 64) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = __uint_as_float(keys[tid * 8 + j]);
      sum = fmaf(v, v, sum);
    }
#pragma unroll
    for (int step = 16; step > 0; step /= 2)
      sum += __shfl_xor_sync(0xffffffffu, sum, step);
    if (lane == 0) sums[warp] = sum;
  }
  __syncthreads();
  if (tid == 0) {
    float variance = (sums[0] + sums[1]) * (1.0f / 512.0f) + epsilon;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(sums[0]) : "f"(variance));
  }
  __syncthreads();

  const int64_t loc = locations[row];
  const bool valid = loc >= first_slot && loc < slots;
  if (valid && tid < 8) {
    bitmap[loc * 8 + tid] =
        (uint64_t(__brev(masks[2 * tid])) << 32) | __brev(masks[2 * tid + 1]);
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    const auto y = __float2bfloat16_rn((x[half] * sums[0]) * (0.0f + __bfloat162float(weight[c])));
    output[c] = y;
    if (valid && selected[half]) {
      const int group = c / 32;
      int rank = __popc(masks[group] & ((uint32_t(1) << lane) - 1));
      for (int g = 0; g < group; ++g) rank += __popc(masks[g]);
      payload[loc * Keep + rank] = __nv_cvt_float_to_fp8(__bfloat162float(y), __NV_NOSAT, __NV_E4M3);
    }
  }
  return 0;
}
