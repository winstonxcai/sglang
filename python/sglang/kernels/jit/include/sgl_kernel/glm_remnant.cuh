// Author: Winston Cai.
// TileLang device helpers for GLM's pruned rows: `Keep` raw E4M3 bytes, then the 64-byte bitmap.
// Compiled after remnant_rows.cuh, whose text TileLang embeds in front of this one.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

/// \brief Store coordinate `tid + half * 256` of a row, whose bitmap is in `masks`.
template <int Keep>
__device__ __forceinline__ void glm_remnant_store_value(
    uint8_t* packed, int half, __nv_bfloat16 value, bool selected, const uint32_t* masks) {
  const int tid = threadIdx.x;
  if (half == 0 && tid < 8) reinterpret_cast<uint64_t*>(packed + Keep)[tid] = remnant_bitmap_word(masks, tid);
  if (selected) {
    packed[remnant_rank(masks, tid + half * 256)] =
        __nv_cvt_float_to_fp8(__bfloat162float(value), __NV_NOSAT, __NV_E4M3);
  }
}

/// \brief One warp per row: prune the raw latent, RMSNorm what is left, store it as E4M3.
/// `cache` holds rows of Keep + 64 bytes. `normalized` receives the pruned BF16 row.
template <int Keep>
__device__ __forceinline__ int glm_remnant_store(
    const void* raw, const void* norm_weight, const int64_t* locations, uint8_t* cache, void* normalized,
    int64_t row, int64_t row_stride, float epsilon) {
  const int lane = threadIdx.x;  // has coordinates 32 * g + lane
  const auto* input = static_cast<const __nv_bfloat16*>(raw) + row * row_stride + lane;
  const auto* weight = static_cast<const __nv_bfloat16*>(norm_weight) + lane;
  auto* output = static_cast<__nv_bfloat16*>(normalized) + row * 512 + lane;
  uint32_t bits[16], magnitude[16], masks[16];
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    bits[g] = __bfloat16_as_ushort(input[32 * g]);
    magnitude[g] = bits[g] & 0x7fff;
  }
  // The higher coordinate wins a tie.
  remnant_select<Keep, 15, false>(magnitude, masks);

  float x[16], sum = 0.0f;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    x[g] = masks[g] >> lane & 1 ? __uint_as_float(bits[g] << 16) : 0.0f;
    sum = fmaf(x[g], x[g], sum);
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
  float inverse_rms;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inverse_rms) : "f"(sum * (1.0f / 512.0f) + epsilon));

  // Slot 0 pads several rows of a batch at once, so no row may write it.
  const int64_t loc = locations[row];
  uint8_t* packed = cache + loc * (Keep + 64);
  if (loc > 0 && lane < 8) reinterpret_cast<uint64_t*>(packed + Keep)[lane] = remnant_bitmap_word(masks, lane);
  int before = 0;  // Kept coordinates in the groups before this one.
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const auto y = __float2bfloat16_rn((x[g] * inverse_rms) * (0.0f + __bfloat162float(weight[32 * g])));
    output[32 * g] = y;
    if (loc > 0 && (masks[g] >> lane & 1))
      packed[before + __popc(masks[g] & ((uint32_t(1) << lane) - 1))] =
          __nv_cvt_float_to_fp8(__bfloat162float(y), __NV_NOSAT, __NV_E4M3);
    before += __popc(masks[g]);
  }
  return 0;
}

/// \brief One block per row of features, the normalized latent in a trained basis: keep the largest
/// `|feature| * selection`, scale them up to the full row's energy and store them as E4M3.
/// `stored` receives the BF16 row.
template <int Keep>
__device__ __forceinline__ int glm_rotated_store(
    const float* features, const float* selection, const int64_t* locations, uint8_t* cache, void* stored,
    uint64_t* keys, float* sums, uint32_t* masks, int64_t row) {
  const float* x = features + row * 512;
  auto* output = static_cast<__nv_bfloat16*>(stored) + row * 512;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  uint64_t key[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    // The lower coordinate wins a tie.
    key[half] = (uint64_t(__float_as_uint(fabsf(x[c]) * selection[c])) << 9) | (511 - c);
    keys[c] = key[half];
  }
  const uint64_t cutoff = remnant_cutoff<Keep>(keys);
  bool selected[2];
  float total = 0.0f, retained = 0.0f;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    selected[half] = key[half] >= cutoff;
    const float v = x[tid + half * 256];
    total += v * v;
    if (selected[half]) retained += v * v;
    const uint32_t bits = __ballot_sync(0xffffffffu, selected[half]);
    if (lane == 0) masks[warp + 8 * half] = bits;
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    total += __shfl_xor_sync(0xffffffffu, total, step);
    retained += __shfl_xor_sync(0xffffffffu, retained, step);
  }
  if (lane == 0) {
    sums[warp] = total;
    sums[warp + 8] = retained;
  }
  __syncthreads();
  total = retained = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    total += sums[i];
    retained += sums[i + 8];
  }
  const float gain = remnant_energy_gain(total, retained);

  // Slot 0 pads several rows of a batch at once, so no row may write it.
  const int64_t loc = locations[row];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    const auto y = __float2bfloat16_rn(selected[half] ? x[c] * gain : 0.0f);
    output[c] = y;
    if (loc > 0) glm_remnant_store_value<Keep>(cache + loc * (Keep + 64), half, y, selected[half], masks);
  }
  return 0;
}

/// \brief Expand 32 rows into the four 128-coordinate tiles of the stock FP8 attention.
/// `scratch` is [32, Keep + 16].
template <int Keep>
__device__ __forceinline__ int glm_remnant_expand_tile(
    const void* cache, const int32_t* indices, void* scratch,
    void* tile0, void* tile1, void* tile2, void* tile3) {
  const int row = threadIdx.x / 4, part = threadIdx.x % 4;
  // Address multiplication must be 64-bit: B64 histories exceed 2 GiB.
  const int64_t index = indices[row];
  uint8_t* staged = static_cast<uint8_t*>(scratch) + row * (Keep + 16);
  const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache) + index * (Keep + 64));
#pragma unroll
  for (int i = 0; i < Keep / 64; ++i) {
    const int vector = (Keep / 64) * part + i;
    reinterpret_cast<uint4*>(staged)[vector] = __ldg(src + vector);
  }
  const ulonglong2 words = __ldg(reinterpret_cast<const ulonglong2*>(src + Keep / 16) + part);
  const uint64_t word0 = words.x, word1 = words.y;
  if (part == 0) *reinterpret_cast<uint4*>(staged + Keep) = uint4{0, 0, 0, 0};
  const int count0 = __popcll(word0);
  int count = count0 + __popcll(word1);
  // Four-lane groups never cross a warp, and none depends on another's scratch.
  int previous = __shfl_up_sync(0xffffffffu, count, 1, 4);
  if (part >= 1) count += previous;
  previous = __shfl_up_sync(0xffffffffu, count, 2, 4);
  if (part >= 2) count += previous;
  const int prefix0 = count - count0 - __popcll(word1);
  __syncwarp();
  uint8_t* tile = static_cast<uint8_t*>(part == 0 ? tile0 : part == 1 ? tile1 : part == 2 ? tile2 : tile3);
#pragma unroll
  for (int fragment = 0; fragment < 8; ++fragment) {
    const uint64_t word = fragment < 4 ? word0 : word1;
    const int offset = (fragment & 3) * 16;
    int rank = prefix0 + (fragment < 4 ? 0 : count0);
    if (offset != 0) rank += __popcll(word >> (64 - offset));
    const uint32_t bits = static_cast<uint32_t>(word >> (48 - offset)) & 0xffff;
    const uint2 a = remnant_expand8<Keep>(staged, rank, bits >> 8);
    const uint2 b = remnant_expand8<Keep>(staged, rank + __popc(bits >> 8), bits & 255);
    const int j = fragment * 16;
    // Native's inferred 128-byte-row XOR layout; explicitly annotated in TIR.
    *reinterpret_cast<uint4*>(tile + row * 128 + (j ^ ((row & 7) << 4))) = uint4{a.x, a.y, b.x, b.y};
  }
  return 0;
}
