// Author: Winston Cai.
// Device-only expansion of DeepSeek V4 packed C4 rows into BF16.
// A row is Keep E4M3 bytes in coordinate order, a 512-bit MSB-first bitmap
// and eight UE8M0 scales, one per 64 coordinates.
#pragma once

#include <sgl_kernel/glm_packed_decode.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace sglang::deepseek_v4::packed_rows {

constexpr int kStageGuard = 16;  // Zero bytes after a staged row; glm_expand8 reads up to 12.

/// \brief One thread's quarter of a row: 128 coordinates, two bitmap words.
struct RowPart {
  uint64_t word0, word1;
  uint32_t scale0, scale1;  // UE8M0 bytes of the two 64-coordinate groups.
  int prefix;               // Retained coordinates before this part.
};

// Four E4M3 codes times a power of two, as BF16 bits with the low code first.
// Every conversion is a hardware instruction on SM90.
__device__ __forceinline__ uint64_t scaled_bf16x4(uint32_t codes, __nv_bfloat162 factor) {
  const __nv_fp8x2_storage_t low_codes = static_cast<__nv_fp8x2_storage_t>(codes);
  const __nv_fp8x2_storage_t high_codes = static_cast<__nv_fp8x2_storage_t>(codes >> 16);
  const float2 low = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(low_codes, __NV_E4M3)));
  const float2 high = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(high_codes, __NV_E4M3)));
  const __nv_bfloat162 first = __hmul2(__floats2bfloat162_rn(low.x, low.y), factor);
  const __nv_bfloat162 second = __hmul2(__floats2bfloat162_rn(high.x, high.y), factor);
  return *reinterpret_cast<const uint32_t*>(&first) |
         (static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(&second)) << 32);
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

// For 16 <= scale <= 246 the factor and every product are normal BF16 or
// zero, so the BF16 multiply is exact; other scales round once in float.
__device__ __forceinline__ bool exact_bf16_scale(uint32_t scale) { return scale - 16u <= 230u; }

// 2^(scale - 127) in both halves; the scale byte is its BF16 exponent field.
__device__ __forceinline__ __nv_bfloat162 bf16_scale_factor(uint32_t scale) {
  const uint32_t bits = (scale << 7) * 0x10001u;
  return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

/// \brief Eight E4M3 codes sharing one UE8M0 scale as BF16, low code first.
__device__ __forceinline__ ulonglong2 codes8_to_bf16(uint2 codes, uint32_t scale) {
  if (!exact_bf16_scale(scale)) {
    return ulonglong2{generic_bf16x4(codes.x, scale), generic_bf16x4(codes.y, scale)};
  }
  const __nv_bfloat162 factor = bf16_scale_factor(scale);
  return ulonglong2{scaled_bf16x4(codes.x, factor), scaled_bf16x4(codes.y, factor)};
}

/// \brief Sixteen E4M3 codes sharing one UE8M0 scale as BF16, low code first.
__device__ __forceinline__ void codes16_to_bf16(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t scale, ulonglong2& first, ulonglong2& second) {
  if (!exact_bf16_scale(scale)) {
    first.x = generic_bf16x4(c0, scale);
    first.y = generic_bf16x4(c1, scale);
    second.x = generic_bf16x4(c2, scale);
    second.y = generic_bf16x4(c3, scale);
    return;
  }
  const __nv_bfloat162 factor = bf16_scale_factor(scale);
  first.x = scaled_bf16x4(c0, factor);
  first.y = scaled_bf16x4(c1, factor);
  second.x = scaled_bf16x4(c2, factor);
  second.y = scaled_bf16x4(c3, factor);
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
