// Author: Winston Cai.
// Device-only expansion of DeepSeek V4 packed C4 rows into BF16.
// A row is Keep E4M3 bytes in coordinate order, a 512-bit MSB-first bitmap
// and eight UE8M0 scales, one per 64 coordinates.
#pragma once

#include <sgl_kernel/glm_packed_decode.cuh>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace sglang::deepseek_v4::packed_rows {

constexpr uint64_t kLanes = 0x0001000100010001ull;
constexpr int kStageGuard = 16;  // Zero bytes after a staged row; glm_expand8 reads up to 12.

/// \brief One thread's quarter of a row: 128 coordinates, two bitmap words.
struct RowPart {
  uint64_t word0, word1;
  uint32_t scale0, scale1;  // UE8M0 bytes of the two 64-coordinate groups.
  int prefix;               // Retained coordinates before this part.
};

// Exact for 7 <= scale <= 246, where every normal code scales to a normal BF16:
// three mantissa bits survive, and the exponent field is e + scale - 7.
__device__ __forceinline__ uint64_t fast_bf16x4(uint32_t codes, uint64_t exponent, uint64_t& slow) {
  const uint32_t lo = __byte_perm(codes, 0u, 0x4140u);
  const uint32_t hi = __byte_perm(codes, 0u, 0x4342u);
  const uint64_t x = lo | (static_cast<uint64_t>(hi) << 32);
  const uint64_t magnitude = x & (0x7f * kLanes);
  const uint64_t nonzero = (magnitude + 0x7f * kLanes) & (0x80 * kLanes);
  const uint64_t normal = ((magnitude & (0x78 * kLanes)) + 0x78 * kLanes) & (0x80 * kLanes);
  // Subnormal and NaN codes leave the exact-bits path.
  slow |= (nonzero & ~normal) | ((magnitude + kLanes) & (0x80 * kLanes));
  const uint64_t ones = nonzero >> 7;
  const uint64_t keep = (ones << 16) - ones;
  return (((magnitude << 4) + exponent) & keep) | ((x & (0x80 * kLanes)) << 8);
}

__device__ __forceinline__ uint64_t generic_bf16x4(uint32_t codes, uint32_t scale) {
  uint64_t out = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_fp8_e4m3 code;
    code.__x = (codes >> (8 * i)) & 0xff;
    const __nv_bfloat16 value =
        __float2bfloat16_rn(ldexpf(static_cast<float>(code), static_cast<int>(scale) - 127));
    out |= static_cast<uint64_t>(__bfloat16_as_ushort(value)) << (16 * i);
  }
  return out;
}

/// \brief Sixteen E4M3 codes sharing one UE8M0 scale as BF16, low code first.
__device__ __forceinline__ void codes16_to_bf16(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t scale, ulonglong2& first, ulonglong2& second) {
  const uint64_t exponent = (static_cast<uint64_t>(scale - 7) << 7) * kLanes;
  uint64_t slow = scale - 7 > 239u;
  first.x = fast_bf16x4(c0, exponent, slow);
  first.y = fast_bf16x4(c1, exponent, slow);
  second.x = fast_bf16x4(c2, exponent, slow);
  second.y = fast_bf16x4(c3, exponent, slow);
  if (slow) {
    first.x = generic_bf16x4(c0, scale);
    first.y = generic_bf16x4(c1, scale);
    second.x = generic_bf16x4(c2, scale);
    second.y = generic_bf16x4(c3, scale);
  }
}

/// \brief Stage one row's bytes and load this thread's bitmap words and scales.
///
/// Thread (row, part) with part = lane % 4; all four lanes of a row must call
/// this together, and the caller reads `scratch` only after a `__syncwarp()`.
/// \param scratch Keep + kStageGuard bytes for this row, 16-byte aligned.
template <int Keep>
__device__ __forceinline__ RowPart stage_row_part(
    const uint8_t* values,
    const uint64_t* bitmap,
    const uint8_t* scales,
    int64_t slot,
    bool valid,
    uint8_t* scratch,
    int part) {
  RowPart row{0, 0, 127, 127, 0};
  if (valid) {
    const uint4* src = reinterpret_cast<const uint4*>(values + slot * Keep);
#pragma unroll
    for (int i = 0; i < Keep / 64; ++i) {
      reinterpret_cast<uint4*>(scratch)[4 * i + part] = __ldg(src + 4 * i + part);
    }
    const ulonglong2 words = __ldg(reinterpret_cast<const ulonglong2*>(bitmap + slot * 8 + part * 2));
    row.word0 = words.x;
    row.word1 = words.y;
    const uint32_t pair = __ldg(reinterpret_cast<const uint16_t*>(scales + slot * 8 + part * 2));
    row.scale0 = pair & 0xff;
    row.scale1 = pair >> 8;
  }
  if (part == 0) *reinterpret_cast<uint4*>(scratch + Keep) = uint4{0, 0, 0, 0};
  const int count = __popcll(row.word0) + __popcll(row.word1);
  int total = count;
  int previous = __shfl_up_sync(0xffffffffu, total, 1, 4);
  if (part >= 1) total += previous;
  previous = __shfl_up_sync(0xffffffffu, total, 2, 4);
  if (part >= 2) total += previous;
  row.prefix = total - count;
  return row;
}

/// \brief Sixteen coordinates of a staged row as BF16, low coordinate first.
/// \param fragment 0..7 within the part; fragments 0..3 lie in word0.
template <int Keep>
__device__ __forceinline__ void expand_fragment(
    const uint8_t* scratch, const RowPart& row, int fragment, ulonglong2& first, ulonglong2& second) {
  const uint64_t word = fragment < 4 ? row.word0 : row.word1;
  const uint32_t scale = fragment < 4 ? row.scale0 : row.scale1;
  const int offset = (fragment & 3) * 16;
  const uint32_t high = static_cast<uint32_t>(word >> 32);
  const uint32_t low = static_cast<uint32_t>(word);
  int rank = row.prefix + (fragment < 4 ? 0 : __popcll(row.word0));
  if (offset >= 32) rank += __popc(high);
  if (offset & 16) rank += __popc((offset < 32 ? high : low) >> 16);
  const uint32_t bits = static_cast<uint32_t>(word >> (48 - offset)) & 0xffff;
  const uint2 a = glm_expand8<true, Keep>(scratch, rank, bits >> 8);
  const uint2 b = glm_expand8<true, Keep>(scratch, rank + __popc(bits >> 8), bits & 255);
  codes16_to_bf16(a.x, a.y, b.x, b.y, scale, first, second);
}

__device__ __forceinline__ float bf16_bits_to_float(uint64_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits & 0xffff) << 16);
}

__device__ __forceinline__ uint64_t rounded_bf16_bits(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

/// \brief Rotate two (even, odd) BF16 pairs by two (cos, sin) pairs.
/// Each result is one fused multiply-add rounded once to BF16.
__device__ __forceinline__ uint64_t rotate_bf16x4(uint64_t pairs, float4 f) {
  const float e0 = bf16_bits_to_float(pairs), o0 = bf16_bits_to_float(pairs >> 16);
  const float e1 = bf16_bits_to_float(pairs >> 32), o1 = bf16_bits_to_float(pairs >> 48);
  return rounded_bf16_bits(fmaf(e0, f.x, -o0 * f.y)) | (rounded_bf16_bits(fmaf(e0, f.y, o0 * f.x)) << 16) |
         (rounded_bf16_bits(fmaf(e1, f.z, -o1 * f.w)) << 32) | (rounded_bf16_bits(fmaf(e1, f.w, o1 * f.z)) << 48);
}

}  // namespace sglang::deepseek_v4::packed_rows
