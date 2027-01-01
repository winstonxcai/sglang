// SPDX-License-Identifier: Apache-2.0
// Pieces of SM90 attention readers over pruned rows whose groups of 16 coordinates keep equally many values
// (kvcache/pruned_groups.py): where a group's codes start is known, so nothing is counted across the row.
// A row is a bitmap of all coordinates in their stored order, then the E4M3 codes of the kept ones in the same order.
//
// SM90 has no 8-bit float products: its e4m3 instructions widen both sides to F16 first. So the codes, once back in
// their places, are widened here, and meet F16 queries and weights, which are more exact. Author: Winston Cai.

#pragma once

#include <cstdint>

namespace sglang::pruned_groups {

constexpr int kGroup = 16;
constexpr float kLog2E = 1.4426950408889634f;

/// Where stored coordinate `i` stands in the vector: group g has coordinates g, g + DIM / 16, g + 2 * DIM / 16, ...
template <int DIM>
__device__ __forceinline__ constexpr int place_of(int i) {
  return i / kGroup + i % kGroup * (DIM / kGroup);
}

/// Key x of the four of a tile of 32 that lanes of row r score, and that share a word of weights.
__device__ __forceinline__ constexpr int key_of(int r, int x) {
  return r % 4 + 4 * x + r / 4 * 16;
}

// Machine instructions.

__device__ __forceinline__ uint32_t shared_address(void const* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

/// 16 bytes to shared memory, there after the group's wait.
__device__ __forceinline__ void copy_async(void* to, void const* from) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(to)), "l"(from) : "memory");
}
__device__ __forceinline__ void commit_copies() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
/// Until only the last `left` groups of copies may still be on their way.
__device__ __forceinline__ void wait_copies(int left) {
  if (left >= 2)
    asm volatile("cp.async.wait_group 2;" ::: "memory");
  else if (left == 1)
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  else
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

/// Wait for the kernels before this one, and let the ones after it start.
__device__ __forceinline__ void start_with_dependents() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
}

/// d += a x b, m16n8k16. Lane (r, c) holds rows r and r + 8 of a, column r of b, and rows r and r + 8 of columns
/// 2 c and 2 c + 1 of d. The sum's places are 2 c, 2 c + 1 (a[..][0], b[0]) and those plus 8.
__device__ __forceinline__ void mma(float (&d)[4], uint32_t const (&a)[2][2], uint32_t const (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0][0]), "r"(a[1][0]), "r"(a[0][1]), "r"(a[1][1]), "r"(b[0]), "r"(b[1]));
}

/// Two FP32 values as F16.
__device__ __forceinline__ uint32_t f16x2(float low, float high) {
  uint32_t out;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(high), "f"(low));
  return out;
}

/// Two FP32 values as BF16.
__device__ __forceinline__ uint32_t bf16x2(float low, float high) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(high), "f"(low));
  return out;
}

#ifndef BENCH_BITS
constexpr float kWidenedBy = 1.0f;
/// Four E4M3 codes as F16, which holds each exactly.
__device__ __forceinline__ void widen(uint32_t codes, uint32_t& low, uint32_t& high) {
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(low) : "h"(static_cast<uint16_t>(codes)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(high) : "h"(static_cast<uint16_t>(codes >> 16)));
}
#else
/// Four E4M3 codes as F16, times 2^-8: the exponent's bias stays.
constexpr float kWidenedBy = 256.0f;
__device__ __forceinline__ void widen(uint32_t codes, uint32_t& low, uint32_t& high) {
  low = __byte_perm(codes, 0, 0x1404), high = __byte_perm(codes, 0, 0x3424);
  low = (low >> 1 & 0x3F803F80) | (low & 0x80008000);
  high = (high >> 1 & 0x3F803F80) | (high & 0x80008000);
}
#endif

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

/// The low word of the 64 bits (high, low) >> by, for `by` from 0 to 64.
__device__ __forceinline__ uint32_t shift_right(uint32_t low, uint32_t high, uint32_t by) {
  uint64_t out;
  asm("shr.u64 %0, %1, %2;" : "=l"(out) : "l"(static_cast<uint64_t>(high) << 32 | low), "r"(by));
  return static_cast<uint32_t>(out);
}

/// The table's permutation `entry` of four codes. __byte_perm() would mask the entry first.
__device__ __forceinline__ uint32_t place(uint32_t codes, uint32_t entry) {
  uint32_t out;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(out) : "r"(codes), "r"(entry));
  return out;
}

// End of the machine instructions.

/// Entry `bits` of the table that expand_group() reads: byte i takes the next code if bit i is set, else a zero
/// byte. Above that permutation is the length of the codes, in bits, << 16.
__device__ __forceinline__ uint32_t permutation(uint32_t bits) {
  uint32_t selector = 0, next = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t const kept = bits >> i & 1;
    selector |= (kept ? next : 4u) << (4 * i);
    next += kept;
  }
  return next << 19 | selector;
}

/// Codes of a group's 16 coordinates, zero where pruned. The group is number `G` of a run whose codes are `words`,
/// each with `K` codes, and its bitmap starts at bit `G % 2 * 16` of `bits`.
template <int K, int G, int WORDS>
__device__ __forceinline__ void
expand_group(uint32_t const (&table)[16], uint32_t bits, uint32_t const (&words)[WORDS], uint32_t* out) {
  static_assert(K % 2 == 0 && K > 0 && K < kGroup);
  constexpr int kStart = K * G / 4, kEnd = (K * (G + 1) + 3) / 4;
  auto const word = [&](int i) -> uint32_t {  // codes 4 i to 4 i + 3 of the group
    uint32_t const low = kStart + i < kEnd ? words[kStart + i] : 0;
    if constexpr (K * G % 4 == 0) return low;
    return __funnelshift_r(low, kStart + i + 1 < kEnd ? words[kStart + i + 1] : 0, 16);
  };
  uint32_t at = 0;  // counts bits
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    int const from = G % 2 * 16 + 4 * n;
    uint32_t const index = (from < 2 ? bits << (2 - from) : bits >> (from - 2)) & 0x3C;
    uint32_t const entry = *reinterpret_cast<uint32_t const*>(reinterpret_cast<uint8_t const*>(table) + index);
    // From `least` to `most` codes come before these four, and mostly two words hold every case.
    int const least = max(0, K - kGroup + 4 * n), most = min(4 * n, K), base = least / 4;
    uint32_t codes;
    if (n == 0) {
      codes = word(0);
    } else if (most + 4 <= 4 * base + 8 || K <= 4 * base + 8) {
      codes = shift_right(word(base), word(base + 1), at - 32 * base);
    } else {
      bool const next = at >= static_cast<uint32_t>(32 * (base + 1));
      codes = shift_right(
          next ? word(base + 1) : word(base), next ? word(base + 2) : word(base + 1), at - (next ? 32 : 0) - 32 * base);
    }
    out[n] = place(codes, entry);
    at += entry >> 16;
  }
}

}  // namespace sglang::pruned_groups
