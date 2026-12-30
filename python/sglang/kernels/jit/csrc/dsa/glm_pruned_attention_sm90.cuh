// Author: Winston Cai.
// GLM's sparse attention over pruned rows (`KEEP` E4M3 codes in coordinate order, then the 64-byte bitmap of
// sgl_kernel/remnant_rows.cuh) on SM90. A row is key and value at once, so it is unpacked once for both products.
//
// One block takes 16 heads of one query and one split of its selected rows, 32 rows (a tile) at a time. Each of
// its warps owns 512 / WARPS coordinates:
//   1. cp.async brings the codes of a tile to shared memory, two tiles ahead, and registers hold its bitmaps.
//   2. Each lane reads in order the codes that its own fragments of the products need. A table turns four bits of
//      the bitmap into the byte permutation that puts up to four codes in place. The places go to shared memory
//      for step 4, and to queries x rows, as m16n8k16 products of F16, straight from registers.
//   3. Each warp takes some heads, adds up the warps' scores and writes the weights.
//   4. Weights x rows. The sums stay on one scale until a score exceeds it by 2^kSlack, which is rare.
//
// SM90's warp-wide products widen 8-bit floats to F16 first, so F16 queries and weights cost nothing more.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::glm_pruned_attention {

constexpr int kDim = 512;
constexpr int kHeads = 16;  // of a block
constexpr int kTile = 32;   // rows at a time
constexpr int kBitmapBytes = 64;
constexpr float kSlack = 4.0f;  // in powers of two; F16 weights hold up to 2^15
constexpr float kNone = -1e30f;
constexpr uint32_t kAll = 0xFFFFFFFF;

template <int KEEP, int WARPS>
struct Shared {
  static constexpr int kRowWords = KEEP / 4 + 4;  // the gap spreads the rows over the memory banks
  static constexpr int kPlaceWords = kDim / WARPS / 4;

  uint32_t codes[2][kTile * kRowWords];       // [tile parity]; reads past a row's codes are not used
  uint4 places[WARPS][kTile][kPlaceWords / 4];  // the warp's coordinates of each row, see place_at()
  uint2 header[kTile][kDim / 32];             // of 32 coordinates: bitmap, first one in bit 0, and codes before
  float scores[WARPS][kHeads][kTile];         // what each warp's coordinates add, see score_at()
  uint4 weights[kHeads / 2][kTile / 4];       // F16, see weight_at()
  float bias[kTile];                          // -inf for an index that selects no row
  float factor[kHeads];                       // what the sums so far are multiplied by
  uint32_t table[16];  // of each four bits: the length of their codes, in bits, << 16 | byte permutation

  /// Both keep the lanes that access them together in different banks.
  __device__ __forceinline__ static constexpr int place_at(int row, int i) { return i ^ (row & 1); }
  __device__ __forceinline__ static constexpr int score_at(int head, int row) { return row ^ (head % 4 * 8); }
  /// The word of rows `row` and `row` + 1: weights[] holds the products' fragments, of heads g and g + 8.
  __device__ __forceinline__ static constexpr int weight_at(int head, int row) {
    return (head % 8 * (kTile / 4) + row / 4) * 4 + row / 2 % 2 * 2 + head / 8;
  }
};

// -- instructions ------------------------------------------------------------------------------------------------

/// d += a x b of F16. Lane (g, c) holds rows g and g + 8 of a and d, columns 2c, 2c+1 and those plus 8 of a,
/// column g of b, and columns 2c and 2c + 1 of d.
__device__ __forceinline__ void mma(float (&d)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

/// Four E4M3 codes as F16, which holds each exactly.
__device__ __forceinline__ void widen(uint32_t codes, uint32_t& low, uint32_t& high) {
  uint16_t first, second;
  asm("mov.b32 {%0, %1}, %2;" : "=h"(first), "=h"(second) : "r"(codes));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(low) : "h"(first));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(high) : "h"(second));
}

/// __byte_perm(codes, 0, selector) without its masking of the selector, whose digits here are at most 7.
__device__ __forceinline__ uint32_t place(uint32_t codes, uint32_t selector) {
  uint32_t out;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(out) : "r"(codes), "r"(selector));
  return out;
}

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void copy_async(void* to, void const* from) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(to))),
               "l"(from)
               : "memory");
}

__device__ __forceinline__ void commit_copies() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

/// Wait for all copies but the last group's, or for all.
__device__ __forceinline__ void wait_copies(bool but_last) {
  if (but_last) {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  } else {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
  }
}

__device__ __forceinline__ void start_with_dependents() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
}

// -- end of instructions -----------------------------------------------------------------------------------------

/// The table's entry for `bits`: byte i takes the next code if bit i is set, else a zero byte.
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

/// Bytes [row][column] of four words as bytes [column][row].
__device__ __forceinline__ void transpose(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t (&out)[4]) {
  uint32_t const ab = __byte_perm(a, b, 0x5140), cd = __byte_perm(c, d, 0x5140);
  uint32_t const AB = __byte_perm(a, b, 0x7362), CD = __byte_perm(c, d, 0x7362);
  out[0] = __byte_perm(ab, cd, 0x5410);
  out[1] = __byte_perm(ab, cd, 0x7632);
  out[2] = __byte_perm(AB, CD, 0x5410);
  out[3] = __byte_perm(AB, CD, 0x7632);
}

/// Rows on their way to shared memory: what one lane holds of a tile. Lane i % 4 of row i / 4.
struct Pending {
  uint4 bitmap;
  bool valid;
};

template <int KEEP>
__device__ __forceinline__ Pending fetch(uint32_t* codes, uint8_t const* cache, int index, int lane) {
  constexpr int kRowWords = Shared<KEEP, 4>::kRowWords;
  int const row = lane / 4, part = lane % 4;
  Pending pending;
  pending.valid = index >= 0;
  // An index that selects no row fetches the first one, and then clears its bitmap.
  uint8_t const* from = cache + static_cast<int64_t>(max(index, 0)) * (KEEP + kBitmapBytes) + 16 * part;
#pragma unroll
  for (int i = 0; i < KEEP / 64; ++i)
    copy_async(codes + row * kRowWords + 16 * i + 4 * part, from + 64 * i);
  pending.bitmap = *reinterpret_cast<uint4 const*>(from + KEEP);
  if (!pending.valid) pending.bitmap = make_uint4(0, 0, 0, 0);
  return pending;
}

template <int KEEP, int WARPS>
__device__ __forceinline__ void write_header(Shared<KEEP, WARPS>& s, Pending const& pending, int lane) {
  int const row = lane / 4, part = lane % 4;
  // The stored 64-bit words have their first coordinate in the highest bit.
  uint32_t const bits[4] = {
      __brev(pending.bitmap.y), __brev(pending.bitmap.x), __brev(pending.bitmap.w), __brev(pending.bitmap.z)};
  int count[4], total = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    count[i] = total;
    total += __popc(bits[i]);
  }
  // Codes in the parts before this one.
  int before = 0, sum = total;
  int previous = __shfl_up_sync(kAll, sum, 1, 4);
  if (part >= 1) sum += previous;
  previous = __shfl_up_sync(kAll, sum, 2, 4);
  if (part >= 2) sum += previous;
  before = sum - total;
  uint4* to = reinterpret_cast<uint4*>(s.header[row] + 4 * part);
  to[0] = make_uint4(bits[0], before, bits[1], before + count[1]);
  to[1] = make_uint4(bits[2], before + count[2], bits[3], before + count[3]);
  if (part == 0) s.bias[row] = pending.valid ? 0.0f : -INFINITY;
}

/// `QUADS` * 4 coordinates of each of `ROWS` rows in their places, zero where pruned.
template <int ROWS, int QUADS>
__device__ __forceinline__ void unpack(
    uint32_t const* table,
    uint32_t const* const (&codes)[ROWS],
    uint2 const (&header)[ROWS],
    uint32_t (&out)[ROWS][QUADS]) {
  uint32_t bits[ROWS], at[ROWS], low[ROWS], high[ROWS];
  uint32_t const* next[ROWS];
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
    bits[i] = header[i].x;
    at[i] = header[i].y * 8;
    next[i] = codes[i] + header[i].y / 4;
    low[i] = next[i][0];
    high[i] = next[i][1];
  }
#pragma unroll
  for (int n = 0; n < QUADS; ++n) {
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      uint32_t const entry = table[bits[i] & 15];
      out[i][n] = place(__funnelshift_r(low[i], high[i], at[i]), entry);
      if (n + 1 == QUADS) continue;
      bits[i] >>= 4;
      uint32_t const end = at[i] + (entry >> 16);
      if ((end ^ at[i]) & 32) {
        low[i] = high[i];
        high[i] = next[i][2];
        ++next[i];
      }
      at[i] = end;
    }
  }
}

template <int KEEP, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) attention_kernel(
    __nv_bfloat16 const* __restrict__ q,
    uint8_t const* __restrict__ cache,
    int const* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    float scale,
    int queries,
    int heads,
    int columns,
    int splits) {
  static_assert(KEEP >= 64 && KEEP <= 448 && KEEP % 64 == 0 && (WARPS == 4 || WARPS == 8));
  using S = Shared<KEEP, WARPS>;
  constexpr int kWarpDims = kDim / WARPS;
  constexpr int kQuads = kWarpDims / 16;      // that a lane unpacks of a row, four coordinates each
  constexpr int kGroups = kWarpDims / 8;      // of eight coordinates, a product's columns
  constexpr int kScoreRows = kTile * kHeads / (32 * WARPS);  // whose scores a lane adds up
  constexpr int kLanes = kTile / kScoreRows;  // of a head, when they do
  __shared__ __align__(16) S s;

  int const thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
  int const g = lane / 4, c = lane % 4;  // a fragment's row or column, and its place in it

  int const head_blocks = heads / kHeads;
  int const split = blockIdx.x % splits;
  int const query = blockIdx.x / splits / head_blocks, first_head = blockIdx.x / splits % head_blocks * kHeads;
  int const tiles = columns / kTile, share = (tiles + splits - 1) / splits;
  int const begin = min(split * share, tiles), end = min(begin + share, tiles);

  start_with_dependents();

  if (thread < 16) s.table[thread] = permutation(thread);

  // Queries. Lane (g, c) holds heads g and g + 8, coordinates [16 / WARPS * 8 * c, ...) of its warp's.
  int const own = warp * kWarpDims + c * 4 * kQuads;
  uint32_t qa[kQuads][4];
  float unscale[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float x[4 * kQuads], top = 0.0f;
    __nv_bfloat16 const* from = q + (static_cast<int64_t>(query) * heads + first_head + g + 8 * h) * kDim + own;
#pragma unroll
    for (int i = 0; i < kQuads; ++i) {
      uint2 const four = reinterpret_cast<uint2 const*>(from)[i];
      x[4 * i] = __int_as_float(four.x << 16);
      x[4 * i + 1] = __int_as_float(four.x & 0xFFFF0000);
      x[4 * i + 2] = __int_as_float(four.y << 16);
      x[4 * i + 3] = __int_as_float(four.y & 0xFFFF0000);
    }
#pragma unroll
    for (int i = 0; i < 4 * kQuads; ++i)
      top = fmaxf(top, fabsf(x[i]));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 1));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 2));
    // A power of two that brings the largest magnitude into [128, 256); the FP32 exponent field.
    int const exponent = max(__float_as_int(top) >> 23, 20);
    float const up = __int_as_float((127 + 127 + 7 - exponent) << 23);
    unscale[h] = __int_as_float((exponent - 7) << 23) * scale;
#pragma unroll
    for (int i = 0; i < kQuads; ++i) {
      qa[i][h] = f16x2(x[4 * i] * up, x[4 * i + 1] * up);
      qa[i][h + 2] = f16x2(x[4 * i + 2] * up, x[4 * i + 3] * up);
    }
  }

  // Rows. Threads from 128 on have none to fetch.
  int const* const mine = indices + static_cast<int64_t>(query) * columns + (thread / 4) % kTile;
  bool const fetches = thread < 4 * kTile;
  auto const index_of = [&](int tile) { return fetches && tile < end ? mine[tile * kTile] : 0; };
  auto const fetch_tile = [&](int tile, int index) {
    Pending pending = {};
    if (tile < end && fetches) pending = fetch<KEEP>(s.codes[tile & 1], cache, index, thread);
    if (tile < end) commit_copies();
    return pending;
  };
  Pending current, following;
  int index;
  {
    int const first = index_of(begin), second = index_of(begin + 1);
    index = index_of(begin + 2);
    current = fetch_tile(begin, first);
    following = fetch_tile(begin + 1, second);
  }

  float acc[kGroups][4] = {};
  // Of the lane's head in step 3.
  int const scored = thread / kLanes, scored_row = thread % kLanes * kScoreRows;
  float reference = kNone, total = 0.0f;

  for (int tile = begin; tile < end; ++tile) {
    if (fetches) write_header(s, current, thread);
    wait_copies(tile + 1 < end);
    __syncthreads();

    // Queries x rows. Column g of the products is row g + 8 x of the tile.
    {
      uint32_t const* codes[4];
      uint2 header[4];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        int const row = g + 8 * x;
        codes[x] = s.codes[tile & 1] + row * S::kRowWords;
        header[x] = s.header[row][own / 32];
        if (WARPS == 8 && c % 2 == 1) {
          // The second half of the 32 coordinates.
          header[x].y += __popc(header[x].x & 0xFFFF);
          header[x].x >>= 16;
        }
      }
      uint32_t w[4][kQuads];
      unpack(s.table, codes, header, w);
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        int const row = g + 8 * x;
#pragma unroll
        for (int i = 0; i < kQuads; i += 4)
          s.places[warp][row][S::place_at(row, (c * kQuads + i) / 4)] =
              make_uint4(w[x][i], w[x][i + 1], w[x][i + 2], w[x][i + 3]);
        float d[4] = {};
#pragma unroll
        for (int i = 0; i < kQuads; ++i) {
          uint32_t b0, b1;
          widen(w[x][i], b0, b1);
          mma(d, qa[i], b0, b1);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float* to = s.scores[warp][g + 8 * h] + S::score_at(g + 8 * h, 2 * c + 8 * x);
          *reinterpret_cast<float2*>(to) = make_float2(d[2 * h] * unscale[h], d[2 * h + 1] * unscale[h]);
        }
      }
    }
    __syncthreads();

    // The codes of this tile are done with.
    Pending const later = fetch_tile(tile + 2, index);
    index = index_of(tile + 3);

    // Weights.
    {
      float x[kScoreRows], top = -INFINITY;
#pragma unroll
      for (int i = 0; i < kScoreRows; ++i)
        x[i] = s.bias[scored_row + i];
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        float const* from = s.scores[w][scored] + S::score_at(scored, scored_row);
        if constexpr (kScoreRows == 4) {
          float4 const four = *reinterpret_cast<float4 const*>(from);
          x[0] += four.x;
          x[1] += four.y;
          x[2] += four.z;
          x[3] += four.w;
        } else {
          float2 const two = *reinterpret_cast<float2 const*>(from);
          x[0] += two.x;
          x[1] += two.y;
        }
      }
#pragma unroll
      for (int i = 0; i < kScoreRows; ++i)
        top = fmaxf(top, x[i]);
#pragma unroll
      for (int by = 1; by < kLanes; by *= 2)
        top = fmaxf(top, __shfl_xor_sync(kAll, top, by));
      float factor = 1.0f;
      if (top > reference + kSlack) {
        factor = exp2_approx(reference - top);
        reference = top;
      }
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < kScoreRows; ++i) {
        x[i] = exp2_approx(x[i] - reference);
        sum += x[i];
      }
#pragma unroll
      for (int by = 1; by < kLanes; by *= 2)
        sum += __shfl_xor_sync(kAll, sum, by);
      total = total * factor + sum;
      if (thread % kLanes == 0) s.factor[scored] = factor;
#pragma unroll
      for (int i = 0; i < kScoreRows; i += 2)
        reinterpret_cast<uint32_t*>(s.weights)[S::weight_at(scored, scored_row + i)] = f16x2(x[i], x[i + 1]);
    }
    __syncthreads();

    // Weights x rows. Lane (g, c) reads rows [8 c, 8 c + 8), and of its warp's coordinates [kGroups * g, ...).
    {
      float const factor[2] = {s.factor[g], s.factor[g + 8]};
      if (factor[0] != 1.0f || factor[1] != 1.0f) {
#pragma unroll
        for (int z = 0; z < kGroups; ++z) {
          acc[z][0] *= factor[0];
          acc[z][1] *= factor[0];
          acc[z][2] *= factor[1];
          acc[z][3] *= factor[1];
        }
      }
#pragma unroll
      for (int y = 0; y < 2; ++y) {
        uint4 const four_rows = s.weights[g][2 * c + y];
        uint32_t const wa[4] = {four_rows.x, four_rows.y, four_rows.z, four_rows.w};
        uint32_t w[4][kGroups / 4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int const row = 8 * c + 4 * y + i;
          if constexpr (kGroups == 16) {
            uint4 const four = s.places[warp][row][S::place_at(row, g)];
            w[i][0] = four.x;
            w[i][1] = four.y;
            w[i][2] = four.z;
            w[i][3] = four.w;
          } else {
            uint2 const two = reinterpret_cast<uint2 const*>(&s.places[warp][row][S::place_at(row, g / 2)])[g % 2];
            w[i][0] = two.x;
            w[i][1] = two.y;
          }
        }
#pragma unroll
        for (int n = 0; n < kGroups / 4; ++n) {
          uint32_t b[4];
          transpose(w[0][n], w[1][n], w[2][n], w[3][n], b);
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            uint32_t b0, b1;
            widen(b[z], b0, b1);
            mma(acc[4 * n + z], wa, b0, b1);
          }
        }
      }
    }
    current = following;
    following = later;
  }

  // factor[] now takes what the sums are divided by, once every warp has read the last factors.
  __syncthreads();
  if (thread % kLanes == 0) {
    s.factor[scored] = total > 0.0f ? 1.0f / total : 0.0f;
    if (lse != nullptr) {
      int64_t const at = (static_cast<int64_t>(query) * splits + split) * heads + first_head + scored;
      lse[at] = total > 0.0f ? __log2f(total) + reference : kNone;
    }
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float const by = s.factor[g + 8 * h];
    __nv_bfloat16* to =
        out + ((static_cast<int64_t>(query) * splits + split) * heads + first_head + g + 8 * h) * kDim +
        warp * kWarpDims + 2 * c * kGroups;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < kGroups; z += 4)
        *reinterpret_cast<uint2*>(to + n * kGroups + z) = make_uint2(
            bf16x2(acc[z][2 * h + n] * by, acc[z + 1][2 * h + n] * by),
            bf16x2(acc[z + 2][2 * h + n] * by, acc[z + 3][2 * h + n] * by));
    }
  }
}

/// One block per query and head: the splits' averages, weighted by their sums.
__global__ void __launch_bounds__(128) combine_kernel(
    __nv_bfloat16 const* __restrict__ partial,
    float const* __restrict__ lse,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int splits) {
  int const query = blockIdx.x / heads, head = blockIdx.x % heads, thread = threadIdx.x;
  start_with_dependents();
  int64_t const at = static_cast<int64_t>(query) * splits * heads + head;
  float top = kNone, total = 0.0f, sum[4] = {};
  for (int i = 0; i < splits; ++i)
    top = fmaxf(top, lse[at + i * heads]);
  for (int i = 0; i < splits; ++i) {
    float const weight = exp2_approx(lse[at + i * heads] - top);
    uint2 const four = reinterpret_cast<uint2 const*>(partial + (at + i * heads) * kDim)[thread];
    total += weight;
    sum[0] += weight * __int_as_float(four.x << 16);
    sum[1] += weight * __int_as_float(four.x & 0xFFFF0000);
    sum[2] += weight * __int_as_float(four.y << 16);
    sum[3] += weight * __int_as_float(four.y & 0xFFFF0000);
  }
  float const by = 1.0f / total;
  reinterpret_cast<uint2*>(out + static_cast<int64_t>(blockIdx.x) * kDim)[thread] = make_uint2(
      bf16x2(sum[0] * by, sum[1] * by),
      bf16x2(sum[2] * by, sum[3] * by));
}

/// `partial` and `lse` are used only with more than one split.
template <int KEEP, int WARPS>
void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView cache,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView partial,
    tvm::ffi::TensorView lse,
    int splits,
    double scale) {
  int const queries = q.size(0), heads = q.size(1);
  bool const split = splits > 1;
  auto* const to = static_cast<__nv_bfloat16*>(out.data_ptr());
  auto* const parts = static_cast<__nv_bfloat16*>(partial.data_ptr());
  auto* const sums = static_cast<float*>(lse.data_ptr());
  host::LaunchKernel(queries * (heads / kHeads) * splits, 32 * WARPS, q.device())
      .enable_pdl(true)(
          attention_kernel<KEEP, WARPS>,
          static_cast<__nv_bfloat16 const*>(q.data_ptr()),
          static_cast<uint8_t const*>(cache.data_ptr()),
          static_cast<int const*>(indices.data_ptr()),
          split ? parts : to,
          split ? sums : static_cast<float*>(nullptr),
          static_cast<float>(scale * 1.4426950408889634),
          queries,
          heads,
          static_cast<int>(indices.size(1)),
          splits);
  if (split) {
    host::LaunchKernel(queries * heads, 128, q.device())
        .enable_pdl(true)(
            combine_kernel,
            static_cast<__nv_bfloat16 const*>(parts),
            static_cast<float const*>(sums),
            to,
            heads,
            splits);
  }
}

}  // namespace sglang::glm_pruned_attention
