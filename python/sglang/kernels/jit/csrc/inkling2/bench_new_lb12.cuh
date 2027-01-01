// SPDX-License-Identifier: Apache-2.0
// Split-KV decode attention of Inkling 2 over pruned rows (kvcache/inkling2_pruned_rows.py), for one
// query per sequence on SM90: the partials (unnormalized o, max, sum) of _decode_partials in
// ops/attention/inkling2_decode_attention_sm90.py. Author: Winston Cai.
//
// SM90 has no 8-bit float products: its e4m3 instructions widen both sides to F16 first. So the codes,
// once back in their places, are widened here, and meet F16 queries and weights, which are more exact.
//
// One block is one warp and one split. It takes 32 keys at a time and needs no other warp:
//   1. cp.async brings the 32 rows of keys and of values to shared memory, one tile ahead.
//   2. Each lane reads the codes that its own fragments of the products need, four dimensions at a time and
//      in order, so that a new word of codes is due at most once per four dimensions. A table turns their
//      four bits of the bitmap into the byte permutation that puts the codes in place.
//   3. Keys x queries, then values x weights, as m16n8k16 products, straight from registers. Which key is
//      which row or summed place is free, and key_of() chooses it so that lanes meet in few memory banks.

#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::inkling2_pruned_decode {

constexpr int kDim = 128;
constexpr int kTile = 32;  // keys at a time
constexpr int kPage = 128;
constexpr int kBitmapBytes = kDim / 8;
constexpr float kLog2E = 1.4426950408889634f;

/// Key x of the four that lanes of row r score, and that share a word of weights.
__device__ __forceinline__ constexpr int key_of(int r, int x) {
  return r % 4 + 4 * x + r / 4 * 16;
}

/// Where coordinate `i` of a stored vector stands in the vector itself: a group of 16 has every eighth one.
__device__ __forceinline__ constexpr int place_of(int i) {
  return i / 16 + i % 16 * (kDim / 16);
}

template <int KEEP>
struct Shared {
  static constexpr int kRowWords = (kBitmapBytes + KEEP) / 4;
  static constexpr int kGap = 16;  // words between the tile's halves, to put them in different banks
  // [tile parity][key or value]; the end pads reads past the last row
  uint32_t rows[2][2][kTile * kRowWords + kGap + 4];
  // Per 16 bits of bitmap: where its codes start, in bits, << 18 | bitmap << 2; see header_at()
  uint32_t header[kTile][8];
  uint32_t table[16];  // of each four bits: the length of their codes, in bits, << 16 | byte permutation
  uint2 weight[4][8];  // [query][group of four keys], F16

  __device__ __forceinline__ static constexpr int row_at(int t) {
    return t * kRowWords + t / 16 * kGap;
  }
  // The second half of a tile has its headers swapped in pairs, for the banks again.
  __device__ __forceinline__ static constexpr int header_at(int t, int i) {
    return i ^ (t / 16);
  }
};

__device__ __forceinline__ uint32_t shared_address(void const* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

/// d += a x b. Lane (r, c) holds rows r and r + 8 of a, column r of b, and rows r and r + 8 of column 2 c of d;
/// the odd columns are not used. The sum's places are 2 c, 2 c + 1 (a[..][0], b[0]) and those plus 8.
__device__ __forceinline__ void mma(float (&d)[2], uint32_t const (&a)[2][2], uint32_t const (&b)[2]) {
  float odd[2] = {};
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(odd[0]), "+f"(d[1]), "+f"(odd[1])
      : "r"(a[0][0]), "r"(a[1][0]), "r"(a[0][1]), "r"(a[1][1]), "r"(b[0]), "r"(b[1]));
}

/// Two FP32 values as F16.
__device__ __forceinline__ uint32_t f16x2(float low, float high) {
  uint32_t out;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(high), "f"(low));
  return out;
}

/// Four E4M3 codes as F16, which holds each exactly.
__device__ __forceinline__ void widen(uint32_t codes, uint32_t& low, uint32_t& high) {
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(low) : "h"(static_cast<uint16_t>(codes)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(high) : "h"(static_cast<uint16_t>(codes >> 16)));
}

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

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

/// A tile's rows are next to each other, 16 bytes to a chunk.
template <int KEEP>
__device__ __forceinline__ void fetch(uint32_t* to, uint8_t const* from, int lane) {
  constexpr int kChunks = (kBitmapBytes + KEEP) / 16;
#pragma unroll
  for (int at = 0; at < kTile * kChunks; at += 32) {
    int const chunk = at + lane;  // kTile * kChunks is a multiple of 32
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                     shared_address(to) + chunk * 16 + chunk / (kTile / 2 * kChunks) * (Shared<KEEP>::kGap * 4)),
                 "l"(from + chunk * 16)
                 : "memory");
  }
}

/// Lane t writes the header of row t.
template <int KEEP>
__device__ __forceinline__ void write_header(Shared<KEEP>& s, uint32_t const* rows, int lane) {
  uint4 const bitmap = *reinterpret_cast<uint4 const*>(rows + Shared<KEEP>::row_at(lane));
  uint32_t const words[4] = {bitmap.x, bitmap.y, bitmap.z, bitmap.w};
  uint32_t rank = 0, out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const half = i % 2 ? words[i / 2] >> 16 : words[i / 2] & 0xFFFF;
    out[i] = rank << 21 | half << 2;
    rank += __popc(half);
  }
  // As header_at() has them.
  bool const swap = lane >= 16;
  *reinterpret_cast<uint4*>(s.header[lane]) =
      swap ? make_uint4(out[1], out[0], out[3], out[2]) : make_uint4(out[0], out[1], out[2], out[3]);
  *reinterpret_cast<uint4*>(s.header[lane] + 4) =
      swap ? make_uint4(out[5], out[4], out[7], out[6]) : make_uint4(out[4], out[5], out[6], out[7]);
}

/// Codes of `HALVES` * 16 dimensions of each of `ROWS` rows, from the 16 bits `half` on, zero where pruned.
template <int KEEP, int ROWS, int HALVES>
__device__ __forceinline__ void
expand(Shared<KEEP> const& s, uint32_t const* rows, int const (&t)[ROWS], int half, uint32_t (&out)[ROWS][4 * HALVES]) {
  uint32_t const* codes[ROWS];
  uint32_t header[ROWS], at[ROWS], low[ROWS], high[ROWS];  // `at` counts bits
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
    header[i] = s.header[t[i]][Shared<KEEP>::header_at(t[i], half)];
    at[i] = header[i] >> 18;
    codes[i] = rows + Shared<KEEP>::row_at(t[i]) + kBitmapBytes / 4;
    low[i] = codes[i][at[i] / 32];
  }
#pragma unroll
  for (int n = 0; n < 4 * HALVES; ++n) {
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      if (n > 0 && n % 4 == 0) header[i] = s.header[t[i]][Shared<KEEP>::header_at(t[i], half + n / 4)];
      // This word may be past the row, and then nothing takes it.
      high[i] = codes[i][at[i] / 32 + 1];
      uint32_t const entry = *reinterpret_cast<uint32_t const*>(
          reinterpret_cast<uint8_t const*>(s.table) + (header[i] >> (n % 4 * 4) & 0x3C));
      out[i][n] = __byte_perm(__funnelshift_r(low[i], high[i], at[i]), 0, entry);
      uint32_t const next = at[i] + (entry >> 16);
      if ((next ^ at[i]) & 32) low[i] = high[i];
      at[i] = next;
    }
  }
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

/// Codes of a group's 16 coordinates, zero where pruned. Exactly 8 are kept, and (low, high) has them all,
/// so nothing is counted and nothing more is loaded. `bits` is their bitmap from bit `FROM` on.
template <int FROM>
__device__ __forceinline__ void
expand_group(uint32_t const (&table)[16], uint32_t bits, uint32_t low, uint32_t high, uint32_t* out) {
  uint32_t at = 0;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    constexpr int kFrom = FROM;
    int const from = kFrom + 4 * n;
    uint32_t const index = (from < 2 ? bits << (2 - from) : bits >> (from - 2)) & 0x3C;
    uint32_t const entry = *reinterpret_cast<uint32_t const*>(reinterpret_cast<uint8_t const*>(table) + index);
    out[n] = place(n == 0 ? low : shift_right(low, high, at), entry);
    at += entry >> 16;
  }
}

/// GROUP query heads share a KV head.
template <int KEEP, int KV_HEADS, int GROUP>
__global__ void __launch_bounds__(32, 12) decode_kernel(
    __nv_bfloat16 const* __restrict__ q,
    uint8_t const* __restrict__ keys,
    uint8_t const* __restrict__ values,
    int const* __restrict__ page_table,
    int const* __restrict__ lengths,
    __nv_bfloat16 const* __restrict__ bias,
    float* __restrict__ o_partial,
    float* __restrict__ m_partial,
    float* __restrict__ l_partial,
    float scale,
    int batch,
    int splits,
    int extent,
    int64_t sq0,
    int64_t sq1,
    int64_t sp,
    int64_t sb0,
    int64_t sb1) {
  static_assert(kTile == 32 && KEEP % 16 == 0 && KEEP < kDim && GROUP <= 4);
  constexpr int kRow = kBitmapBytes + KEEP;
  constexpr uint32_t kAll = 0xFFFFFFFF;
  __shared__ __align__(16) Shared<KEEP> s;

  int const lane = threadIdx.x;
  int const r = lane / 4, c = lane % 4;  // an m16n8k32 fragment's row (or column), and its place in it
  int const pairs = batch * KV_HEADS;
  int const pair = blockIdx.x % pairs, split = blockIdx.x / pairs;
  int const b = pair / KV_HEADS, kv_head = pair % KV_HEADS;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");

  int const length = lengths[b];
  int const tiles = (length + kTile - 1) / kTile;
  int const share = (tiles + splits - 1) / splits;
  int const begin = min(split * share, tiles), end = min(begin + share, tiles);

  float m = -INFINITY, l = 0.0f;
  float acc[16] = {};

  if (lane < 16) s.table[lane] = permutation(lane);

  // Query g is column 2 g of the products. Lane (r, c) holds dimensions [32 c, 32 c + 32) of its column.
  uint32_t qb[8][2] = {};
  float unscale = 0.0f;
  {
    float x[32] = {};
    if (r % 2 == 0 && r / 2 < GROUP) {
      __nv_bfloat16 const* from = q + b * sq0 + (kv_head * GROUP + r / 2) * sq1;
#pragma unroll
      for (int i = 0; i < 32; ++i)
        x[i] = __bfloat162float(from[place_of(32 * c + i)]);
    }
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      top = fmaxf(top, fabsf(x[i]));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 1));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 2));
    // A power of two that brings the largest magnitude into [128, 256); the FP32 exponent field.
    int const exponent = max(__float_as_int(top) >> 23, 20);
    float const up = __int_as_float((127 + 127 + 7 - exponent) << 23);
    unscale = __int_as_float((exponent - 7) << 23);
#pragma unroll
    for (int j = 0; j < 16; ++j)
      qb[j / 2][j % 2] = f16x2(x[2 * j] * up, x[2 * j + 1] * up);
    // Lane (r, c) will hold the scores of query c.
    unscale = __shfl_sync(kAll, unscale, 8 * c);
  }
  float const to_score = unscale * scale;

  auto const page_of = [&](int tile) { return static_cast<int64_t>(page_table[b * sp + tile / (kPage / kTile)]); };
  auto const fetch_tile = [&](int tile, int64_t page) {
    int64_t const at = ((page * KV_HEADS + kv_head) * kPage + tile % (kPage / kTile) * kTile) * kRow;
    fetch<KEEP>(s.rows[tile & 1][0], keys + at, lane);
    fetch<KEEP>(s.rows[tile & 1][1], values + at, lane);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  int64_t next_page = 0;
  if (begin < end) {
    fetch_tile(begin, page_of(begin));
    if (begin + 1 < end) next_page = page_of(begin + 1);
  }
  for (int tile = begin; tile < end; ++tile) {
    if (tile + 1 < end) {
      fetch_tile(tile + 1, next_page);
      if (tile + 2 < end) next_page = page_of(tile + 2);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    // Keys. Row r + 8 x is key key_of(r, x), so that lane (r, c) gets the scores of query c for those keys.
    uint32_t const* rows = s.rows[tile & 1][0];
    float score[4];
    {
      uint32_t a[4][8];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        uint32_t const* row = rows + Shared<KEEP>::row_at(key_of(r, x));
        uint32_t const bits = row[c];
        uint4 const codes = *reinterpret_cast<uint4 const*>(row + kBitmapBytes / 4 + 4 * c);
        expand_group<0>(s.table, bits, codes.x, codes.y, a[x]);
        expand_group<16>(s.table, bits, codes.z, codes.w, a[x] + 4);
      }
#pragma unroll
      for (int x = 0; x < 4; x += 2) {
        float d[2] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t wide[2][2];
          widen(a[x][j], wide[0][0], wide[0][1]);
          widen(a[x + 1][j], wide[1][0], wide[1][1]);
          mma(d, wide, qb[j]);
        }
        score[x] = d[0] * to_score;
        score[x + 1] = d[1] * to_score;
      }
    }

    // Bias and mask, only near the end of the sequence. Lanes with c >= GROUP have no query.
    int const last = length - 1;
    if (last - tile * kTile - (kTile - 1) < extent) {
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        int const distance = last - (tile * kTile + key_of(r, x));
        if (distance < 0) {
          score[x] = -INFINITY;
        } else if (distance < extent && c < GROUP) {
          score[x] += __bfloat162float(bias[b * sb0 + (kv_head * GROUP + c) * sb1 + distance]);
        }
      }
    }
    float top = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
#pragma unroll
    for (int by = 4; by < 32; by *= 2)
      top = fmaxf(top, __shfl_xor_sync(kAll, top, by));
    float weight[4], sum = 0.0f;
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      float const p = exp2_approx((score[x] - top) * kLog2E);
      sum += p;
      weight[x] = c < GROUP ? p : 0.0f;
    }
#pragma unroll
    for (int by = 4; by < 32; by *= 2)
      sum += __shfl_xor_sync(kAll, sum, by);
    s.weight[c][r] = make_uint2(f16x2(weight[0], weight[1]), f16x2(weight[2], weight[3]));

    float const m_new = fmaxf(m, top);
    float const keep = exp2_approx((m - m_new) * kLog2E), take = exp2_approx((top - m_new) * kLog2E);
    l = l * keep + sum * take;
    m = m_new;

    // Values. Summed places [4 g, 4 g + 4) are the keys key_of(g, 0..3), as in the weights. Lane (r, c) reads
    // dimensions [16 r, 16 r + 16) for the groups c and c + 4, and gets them of query c's output.
    rows = s.rows[tile & 1][1];
    __syncwarp();
    uint32_t a[2][8][2];  // [group][two coordinates][two keys]: a code of each key for the one, then for the other
    uint32_t wb[2][2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint2 const pair = r % 2 == 0 ? s.weight[r / 2][c + 4 * g] : make_uint2(0, 0);
      wb[g][0] = pair.x;
      wb[g][1] = pair.y;
      uint32_t w[4][4];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        uint32_t const* row = rows + Shared<KEEP>::row_at(key_of(c + 4 * g, x));
        uint32_t const bits = reinterpret_cast<uint16_t const*>(row)[r];
        uint2 const codes = *reinterpret_cast<uint2 const*>(row + kBitmapBytes / 4 + 2 * r);
        expand_group<0>(s.table, bits, codes.x, codes.y, w[x]);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          a[g][2 * n][x] = __byte_perm(w[2 * x][n], w[2 * x + 1][n], 0x5140);
          a[g][2 * n + 1][x] = __byte_perm(w[2 * x][n], w[2 * x + 1][n], 0x7362);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float d[2][2] = {};  // [of the two coordinates]
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        uint32_t wide[2][2][2];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          widen(a[g][i][x], wide[0][0][x], wide[1][0][x]);
          widen(a[g][i + 4][x], wide[0][1][x], wide[1][1][x]);
        }
        mma(d[0], wide[0], wb[g]);
        mma(d[1], wide[1], wb[g]);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        acc[2 * i + j] = acc[2 * i + j] * keep + d[j][0] * take;
        acc[2 * i + j + 8] = acc[2 * i + j + 8] * keep + d[j][1] * take;
      }
    }
    __syncwarp();
  }

  if (c < GROUP) {
    int64_t const stat = (static_cast<int64_t>(split) * batch + b) * (KV_HEADS * GROUP) + kv_head * GROUP + c;
    if (r == 0) {
      m_partial[stat] = m;
      l_partial[stat] = l;
    }
    float* out = o_partial + stat * kDim;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      out[place_of(16 * r + i)] = acc[i];
  }
}

template <int KEEP, int KV_HEADS, int GROUP>
void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView keys,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView o_partial,
    tvm::ffi::TensorView m_partial,
    tvm::ffi::TensorView l_partial,
    double scale) {
  int const batch = lengths.size(0), splits = o_partial.size(0);
  host::LaunchKernel(batch * KV_HEADS * splits, 32, q.device())
      .enable_pdl(true)(
          decode_kernel<KEEP, KV_HEADS, GROUP>,
          static_cast<__nv_bfloat16 const*>(q.data_ptr()),
          static_cast<uint8_t const*>(keys.data_ptr()),
          static_cast<uint8_t const*>(values.data_ptr()),
          static_cast<int const*>(page_table.data_ptr()),
          static_cast<int const*>(lengths.data_ptr()),
          static_cast<__nv_bfloat16 const*>(bias.data_ptr()),
          static_cast<float*>(o_partial.data_ptr()),
          static_cast<float*>(m_partial.data_ptr()),
          static_cast<float*>(l_partial.data_ptr()),
          static_cast<float>(scale),
          batch,
          splits,
          static_cast<int>(bias.size(2)),
          q.stride(0),
          q.stride(1),
          page_table.stride(0),
          bias.stride(0),
          bias.stride(1));
}

}  // namespace sglang::inkling2_pruned_decode
