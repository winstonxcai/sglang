// Author: Winston Cai.
// Device helpers for a 512-coordinate row that keeps its largest magnitudes: `Keep` E4M3 bytes in
// coordinate order and a 64-byte bitmap whose word w holds coordinate 64 * w + b at bit 63 - b.
#pragma once

#include <stdint.h>

/// \brief Sort 512 distinct keys with 256 threads; keys >= the result are the largest `Keep`.
/// Distinct because a key is a magnitude above a coordinate tie-break. Destroys `keys`.
template <int Keep, typename Key>
__device__ __forceinline__ Key remnant_cutoff(Key* keys) {
  static_assert(Keep >= 64 && Keep <= 448 && Keep % 64 == 0);
  const int tid = threadIdx.x;
  __syncthreads();
  // Bitonic merge. Each thread owns a disjoint pair at each comparison step.
  for (int width = 2; width <= 512; width *= 2) {
    for (int gap = width / 2; gap > 0; gap /= 2) {
      const int left = 2 * tid - (tid & (gap - 1));
      const int right = left + gap;
      const Key a = keys[left], b = keys[right];
      const bool ascending = (left & width) == 0;
      keys[left] = ascending ? min(a, b) : max(a, b);
      keys[right] = ascending ? max(a, b) : min(a, b);
      __syncthreads();
    }
  }
  const Key cutoff = keys[512 - Keep];
  __syncthreads();  // Every thread has read the cutoff before `keys` is reused.
  return cutoff;
}

/// \brief Bitmap of the largest `Keep` of 512 magnitudes, found by one warp without a block barrier.
/// Lane b holds coordinates 32 * g + b, and masks[g] has them at bit b, as remnant_rank wants.
/// \param magnitude Unsigned keys below 2^Bits, such as a float's bits without its sign.
/// \tparam LowerWins Whether the lower or the higher coordinate wins a tie.
template <int Keep, int Bits, bool LowerWins>
__device__ __forceinline__ void remnant_select(const uint32_t (&magnitude)[16], uint32_t (&masks)[16]) {
  constexpr uint32_t kWarp = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  // The Keep-th largest magnitude, one bit at a time from the top.
  uint32_t cutoff = 0;
  for (int bit = Bits - 1; bit >= 0; --bit) {
    const uint32_t candidate = cutoff | (uint32_t(1) << bit);
    int count = 0;
#pragma unroll
    for (int g = 0; g < 16; ++g)
      count += magnitude[g] >= candidate;
    count = __reduce_add_sync(kWarp, count);
    if (count >= Keep) cutoff = candidate;
    if (count == Keep) break;
  }
  int spare = Keep;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    masks[g] = __ballot_sync(kWarp, magnitude[g] > cutoff);
    spare -= __popc(masks[g]);
  }
  // What is left goes to the first or the last coordinates at the cutoff.
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int g = LowerWins ? i : 15 - i;
    const uint32_t ties = __ballot_sync(kWarp, magnitude[g] == cutoff);
    const int before = __popc(LowerWins ? ties & ((uint32_t(1) << lane) - 1) : ties >> lane >> 1);
    masks[g] |= __ballot_sync(kWarp, magnitude[g] == cutoff && before < spare);
    spare = max(spare - __popc(ties), 0);
  }
}

/// \brief What the kept values are multiplied by so that the row keeps its energy.
__device__ __forceinline__ float remnant_energy_gain(float total, float retained) {
  constexpr float kEps = 1e-12f;
  return sqrtf((total + kEps) / (retained + kEps));
}

/// \brief Kept coordinates before `c`. masks[g] holds coordinates 32 * g + b at bit b.
__device__ __forceinline__ int remnant_rank(const uint32_t* masks, int c) {
  int rank = __popc(masks[c / 32] & ((uint32_t(1) << (c % 32)) - 1));
  for (int g = 0; g < c / 32; ++g)
    rank += __popc(masks[g]);
  return rank;
}

__device__ __forceinline__ uint64_t remnant_bitmap_word(const uint32_t* masks, int word) {
  return (uint64_t(__brev(masks[2 * word])) << 32) | __brev(masks[2 * word + 1]);
}

// The four bitmap bits describe coordinates in MSB-first order. Each output
// selector nibble (low nibble first) counts retained coordinates BEFORE that
// coordinate. Contributions 0x222, 0x440 and 0x800 add one to all later ranks;
// the final bitmap bit cannot affect a preceding-coordinate count.
// Example: mask 0b1011 -> ranks [0, 1, 1, 2] -> selectors 0x2110.
// Selecting compact bytes [a, b, c, ...] and then masking emits [a, 0, b, c].
__device__ __forceinline__ uint32_t remnant_nibble_ranks(uint32_t x) {
  return (x & 8u) * 0x222u + (x & 4u) * 0x440u + (x & 2u) * 0x800u;
}

__device__ __forceinline__ uint32_t remnant_expand4(uint32_t a, uint32_t b, uint32_t selectors, uint32_t mask) {
  // Scatter bitmap bits 3..0 into the sign bits of output bytes 0..3.
  // PRMT selectors 8,9,a,b replicate those sign bits to whole 0xff/0x00 bytes.
  // AND after byte selection supplies raw FP8 zero without a numerical cast.
  const uint32_t signs = (mask * 0x80402010u) & 0x80808080u;
  uint32_t bytes;
  asm("prmt.b32 %0, %1, %2, 0xba98;" : "=r"(bytes) : "r"(signs), "r"(0u));
  return __byte_perm(a, b, selectors) & bytes;
}

/// \brief Eight coordinates as E4M3 bytes, low coordinate first; pruned ones are zero.
/// \param row 8-byte aligned kept bytes followed by at least 16 more readable bytes.
/// \param rank Kept coordinates before these eight.
/// \param mask Their bitmap bits, first coordinate in bit 7.
template <int Keep>
__device__ __forceinline__ uint2 remnant_expand8(const uint8_t* row, int rank, uint32_t mask) {
  rank = min(rank, Keep);
  const uint2* p = reinterpret_cast<const uint2*>(row + (rank & ~7));
  const uint2 a = p[0], b = p[1];
  const bool upper = (rank & 4) != 0;
  const uint32_t w0 = upper ? a.y : a.x;
  const uint32_t w1 = upper ? b.x : a.y;
  const uint32_t w2 = upper ? b.y : b.x;
  const uint32_t shift = (rank & 3) * 8;
  const uint32_t lo = __funnelshift_r(w0, w1, shift);
  const uint32_t hi = __funnelshift_r(w1, w2, shift);
  // The upper bitmap nibble describes the first four output coordinates.
  // The second four start after popcount(upper), added to each selector nibble.
  const uint32_t second_base = __popc(mask >> 4) * 0x1111u;
  const uint32_t first = remnant_nibble_ranks(mask >> 4);
  const uint32_t second = remnant_nibble_ranks(mask & 15) + second_base;
  return uint2{remnant_expand4(lo, hi, first, mask >> 4), remnant_expand4(lo, hi, second, mask & 15)};
}
