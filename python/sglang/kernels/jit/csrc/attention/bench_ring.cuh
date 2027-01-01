// SPDX-License-Identifier: Apache-2.0
// Qwen sparse attention over the KV pool on SM90: every query row reads the pool slots that it selected, in place.
// Rows are either pruned (pruned_groups_sm90.cuh) or native's plain E4M3 vectors, KEEP == DIM.
//
// One block is one warp, one query row and one KV head with its 8 query heads. It takes 32 tokens at a time:
//   1. cp.async brings the rows of 32 keys and values to shared memory, one tile ahead. Lane t has token t.
//   2. Each lane reads the codes that its own fragments of the products need, and puts pruned ones in place.
//   3. Keys x queries, then values x weights, as m16n8k16 products, straight from registers.
// Author: Winston Cai.

#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::qsa_prefill {

using namespace sglang::pruned_groups;

constexpr int kTile = 32;  // tokens at a time
constexpr int kQueries = 8;
#ifndef BENCH_AHEAD
#define BENCH_AHEAD 1
#endif
constexpr int kAhead = BENCH_AHEAD, kRing = kAhead + 1;  // tiles fetched before they are needed


template <int KEEP, int DIM>
struct Rows {
  static constexpr bool kPruned = KEEP < DIM;
  static constexpr int kBitmapWords = kPruned ? DIM / 32 : 0;
  static constexpr int kChunks = (4 * kBitmapWords + KEEP) / 16;  // of 16 bytes
  // Paddings that make lanes meet in different memory banks: after each dense row, between a pruned tile's halves.
  static constexpr int kPitch = 4 * (kChunks + !kPruned);
  __device__ __forceinline__ static constexpr int at(int token) {
    return token * kPitch + (kPruned ? token / 16 * 4 : 0);
  }

  uint32_t rows[kRing][2][kTile * kPitch + 4];  // [tile modulo kRing][key or value]
  uint32_t table[16];                       // permutation()
  uint2 weight[kQueries][8];                // [query][group of four keys], F16
};

/// The E4M3 codes of the 16 * `GROUPS` stored coordinates from group `first` on. `first` is a multiple of GROUPS.
template <int KEEP, int DIM, int GROUPS>
__device__ __forceinline__ void
read_groups(uint32_t const (&table)[16], uint32_t const* row, int first, uint32_t (&out)[4 * GROUPS]) {
  if constexpr (KEEP == DIM) {
#pragma unroll
    for (int i = 0; i < GROUPS; ++i) {
      uint4 const four = *reinterpret_cast<uint4 const*>(row + 4 * (first + i));
      out[4 * i] = four.x, out[4 * i + 1] = four.y, out[4 * i + 2] = four.z, out[4 * i + 3] = four.w;
    }
  } else {
    constexpr int kKept = KEEP / (DIM / kGroup), kWords = kKept * GROUPS / 4;
    static_assert(GROUPS % 2 == 0);
    uint32_t bits[GROUPS / 2], words[kWords];
    uint32_t const* codes = row + DIM / 32 + first / GROUPS * kWords;
    if constexpr (GROUPS == 4) {
      uint2 const two = *reinterpret_cast<uint2 const*>(row + first / 2);
      bits[0] = two.x, bits[1] = two.y;
    } else {
      bits[0] = row[first / 2];
    }
    if constexpr (kWords % 4 == 0) {
#pragma unroll
      for (int i = 0; i < kWords; i += 4) {
        uint4 const four = *reinterpret_cast<uint4 const*>(codes + i);
        words[i] = four.x, words[i + 1] = four.y, words[i + 2] = four.z, words[i + 3] = four.w;
      }
    } else if constexpr (kWords % 2 == 0) {
#pragma unroll
      for (int i = 0; i < kWords; i += 2) {
        uint2 const two = *reinterpret_cast<uint2 const*>(codes + i);
        words[i] = two.x, words[i + 1] = two.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kWords; ++i)
        words[i] = codes[i];
    }
    expand_group<kKept, 0>(table, bits[0], words, out);
    expand_group<kKept, 1>(table, bits[0], words, out + 4);
    if constexpr (GROUPS == 4) {
      expand_group<kKept, 2>(table, bits[1], words, out + 8);
      expand_group<kKept, 3>(table, bits[1], words, out + 12);
    }
  }
}

/// `slots` [rows, selected] are pool slots, negative where there is none. A cache is [slots, KV_HEADS, row bytes].
template <int KEEP, int DIM, int KV_HEADS>
__global__ void __launch_bounds__(32) prefill_kernel(
    __nv_bfloat16 const* __restrict__ q,
    uint8_t const* __restrict__ keys,
    uint8_t const* __restrict__ values,
    int const* __restrict__ slots,
    __nv_bfloat16* __restrict__ out,
    float scale,
    int selected,
    int64_t slot_stride,
    int64_t sq0,
    int64_t sq1) {
  using Tile = Rows<KEEP, DIM>;
  static_assert(DIM == 256 && KEEP % (DIM / kGroup) == 0);
  constexpr uint32_t kAll = 0xFFFFFFFF;
  constexpr int kLaneDims = DIM / 4;      // of a query, and of a key, that a lane multiplies
  constexpr int kOutDims = DIM / 8;       // of the output that a lane sums
  constexpr int kKeyGroups = kLaneDims / kGroup, kValueGroups = kOutDims / kGroup;
  __shared__ __align__(16) Tile s;

  int const lane = threadIdx.x;
  int const r = lane / 4, c = lane % 4;  // a fragment's row (or column), and its place in it
  int const row = blockIdx.x / KV_HEADS, kv_head = blockIdx.x % KV_HEADS;

  start_with_dependents();

  if (lane < 16) s.table[lane] = permutation(lane);

  // Lane (r, c) holds stored coordinates [64 c, 64 c + 64) of query head r.
  uint32_t qb[kLaneDims / 4][2];
  float unscale[2];
  {
    __nv_bfloat16 const* from = q + row * sq0 + (kv_head * kQueries + r) * sq1;
    float x[kLaneDims];
    if constexpr (Tile::kPruned) {  // place_of() puts groups side by side
#pragma unroll
      for (int i = 0; i < kGroup; ++i) {
        uint2 const four = *reinterpret_cast<uint2 const*>(from + place_of<DIM>(kLaneDims * c + i));
        x[i] = __int_as_float(four.x << 16), x[kGroup + i] = __int_as_float(four.x & 0xFFFF0000);
        x[2 * kGroup + i] = __int_as_float(four.y << 16), x[3 * kGroup + i] = __int_as_float(four.y & 0xFFFF0000);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kLaneDims / 2; i += 4) {
        uint4 const four = *reinterpret_cast<uint4 const*>(from + kLaneDims * c + 2 * i);
        uint32_t const words[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          x[2 * (i + j)] = __int_as_float(words[j] << 16);
          x[2 * (i + j) + 1] = __int_as_float(words[j] & 0xFFFF0000);
        }
      }
    }
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i)
      top = fmaxf(top, fabsf(x[i]));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 1));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 2));
    // A power of two that brings the largest magnitude into [128, 256); the FP32 exponent field.
    int const exponent = max(__float_as_int(top) >> 23, 20);
    float const up = __int_as_float((127 + 127 + 7 - exponent) << 23);
#pragma unroll
    for (int j = 0; j < kLaneDims / 2; ++j)
      qb[j / 2][j % 2] = f16x2(x[2 * j] * up, x[2 * j + 1] * up);
    // Lane (r, c) will hold the scores of query heads 2 c and 2 c + 1.
    float const down = __int_as_float((exponent - 7) << 23) * scale * kLog2E * kWidenedBy;
    unscale[0] = __shfl_sync(kAll, down, 8 * c);
    unscale[1] = __shfl_sync(kAll, down, 8 * c + 4);
  }

  float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
  float acc[kOutDims / 2][4] = {};  // [i]: coordinates i and i + 16 of each of the two heads

  int const tiles = (selected + kTile - 1) / kTile;
  auto const slot_of = [&](int tile) {
    int const at = tile * kTile + lane;
    return at < selected ? slots[row * slot_stride + at] : -1;
  };
  auto const fetch = [&](int ring, int slot) {
    // Only the padding slot 0 can hold a NaN, which no weight would silence.
    int64_t const at = (static_cast<int64_t>(slot < 0 ? 1 : slot) * KV_HEADS + kv_head) * (16 * Tile::kChunks);
    uint32_t* const to = s.rows[ring][0] + Tile::at(lane);
    uint32_t* const to_values = s.rows[ring][1] + Tile::at(lane);
#ifndef BENCH_NO_FETCH
#pragma unroll
    for (int i = 0; i < Tile::kChunks; ++i) {
      copy_async(to + 4 * i, keys + at + 16 * i);
      copy_async(to_values + 4 * i, values + at + 16 * i);
    }
#endif
    commit_copies();
  };

#ifdef BENCH_NO_FETCH
  for (int i = lane; i < static_cast<int>(sizeof(s.rows) / 4); i += 32)
    reinterpret_cast<uint32_t*>(s.rows)[i] = 0x0F0F0F0F;
  __syncwarp();
#endif
  int queue[kAhead + 2];  // slots of this tile, and of the next ones
  queue[0] = slot_of(0);
#pragma unroll
  for (int i = 1; i < kAhead + 2; ++i)
    queue[i] = i < tiles ? slot_of(i) : -1;
#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    if (i < tiles) fetch(i, queue[i]);
#ifdef BENCH_FETCH_ONLY
  uint32_t read = 0;
#endif
  for (int tile = 0, ring = 0; tile < tiles; ++tile, ring = ring == kAhead ? 0 : ring + 1) {
    int const here = queue[0];
    if (tile + kAhead < tiles) fetch(ring == 0 ? kAhead : ring - 1, queue[kAhead]);
#pragma unroll
    for (int i = 0; i < kAhead + 1; ++i)
      queue[i] = queue[i + 1];
    if (tile + kAhead + 1 < tiles) queue[kAhead] = slot_of(tile + kAhead + 1);
    wait_copies(min(kAhead, tiles - 1 - tile));
    __syncwarp();

#ifdef BENCH_FETCH_ONLY
    read ^= s.rows[ring][0][Tile::at(lane)] ^ s.rows[ring][1][Tile::at(lane)] ^ here;
    __syncwarp();
  }
  acc[0][0] = __int_as_float(read);
#else
    // Keys. Row r + 8 x is token key_of(r, x), so that lane (r, c) gets the scores of heads 2 c, 2 c + 1 for those.
    uint32_t const* rows = s.rows[ring][0];
    float score[4][2];
#pragma unroll
    for (int x = 0; x < 4; x += 2) {
      uint32_t a[2][kLaneDims / 4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
        read_groups<KEEP, DIM, kKeyGroups>(s.table, rows + Tile::at(key_of(r, x + i)), kKeyGroups * c, a[i]);
      float d[4] = {};
#pragma unroll
      for (int j = 0; j < kLaneDims / 4; ++j) {
        uint32_t wide[2][2];
        widen(a[0][j], wide[0][0], wide[0][1]);
        widen(a[1][j], wide[1][0], wide[1][1]);
        mma(d, wide, qb[j]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        score[x + i / 2][i % 2] = d[i] * unscale[i % 2];
    }

    // Which of the 32 tokens are there. Lane t has token t's slot.
    uint32_t const valid = __ballot_sync(kAll, here >= 0);
    if (valid != kAll) {
#pragma unroll
      for (int x = 0; x < 4; ++x)
        if (!(valid >> key_of(r, x) & 1)) score[x][0] = score[x][1] = -INFINITY;
    }
    bool rises = false;
    float keep[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float top = fmaxf(fmaxf(score[0][h], score[1][h]), fmaxf(score[2][h], score[3][h]));
#pragma unroll
      for (int by = 4; by < 32; by *= 2)
        top = fmaxf(top, __shfl_xor_sync(kAll, top, by));
      rises |= top > m[h];
      float const m_new = fmaxf(fmaxf(m[h], top), -1e30f);
      keep[h] = exp2_approx(m[h] - m_new);
      m[h] = m_new;
      float weight[4], sum = 0.0f;
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        weight[x] = exp2_approx(score[x][h] - m_new);
        sum += weight[x];
      }
      l[h] = l[h] * keep[h] + sum;  // of this lane's tokens
      s.weight[2 * c + h][r] = make_uint2(f16x2(weight[0], weight[1]), f16x2(weight[2], weight[3]));
    }
    if (rises) {
#pragma unroll
      for (int i = 0; i < kOutDims / 2; ++i) {
        acc[i][0] *= keep[0], acc[i][1] *= keep[1];
        acc[i][2] *= keep[0], acc[i][3] *= keep[1];
      }
    }
    __syncwarp();

    // Values. Summed places [4 g, 4 g + 4) are the tokens key_of(g, 0..3), as in the weights. Lane (r, c) reads
    // stored coordinates [32 r, 32 r + 32) for the groups c and c + 4, and gets them of heads 2 c, 2 c + 1.
    rows = s.rows[ring][1];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint2 const pair = s.weight[r][c + 4 * g];
      uint32_t const wb[2] = {pair.x, pair.y};
      uint32_t w[4][kOutDims / 4];
#pragma unroll
      for (int x = 0; x < 4; ++x)
        read_groups<KEEP, DIM, kValueGroups>(s.table, rows + Tile::at(key_of(c + 4 * g, x)), kValueGroups * r, w[x]);
#pragma unroll
      for (int n = 0; n < kOutDims / 8; ++n) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t wide[2][2][2];  // [of two coordinates][row][two keys]
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            int const from = n + i * (kOutDims / 8);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              uint32_t const codes = __byte_perm(w[2 * p][from], w[2 * p + 1][from], half ? 0x7362 : 0x5140);
              widen(codes, wide[0][i][p], wide[1][i][p]);
            }
          }
          mma(acc[4 * n + 2 * half], wide[0], wb);
          mma(acc[4 * n + 2 * half + 1], wide[1], wb);
        }
      }
    }
    __syncwarp();
  }
#endif

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float sum = l[h];
#pragma unroll
    for (int by = 4; by < 32; by *= 2)
      sum += __shfl_xor_sync(kAll, sum, by);
    float const over = kWidenedBy / fmaxf(sum, 1e-30f);
    __nv_bfloat16* const to = out + (static_cast<int64_t>(row) * (KV_HEADS * kQueries) + kv_head * kQueries + 2 * c + h) * DIM;
    if constexpr (Tile::kPruned) {
#pragma unroll
      for (int i = 0; i < kGroup; ++i)  // coordinate i + 16 stands next to coordinate i
        *reinterpret_cast<uint32_t*>(to + place_of<DIM>(kOutDims * r + i)) = bf16x2(acc[i][h] * over, acc[i][2 + h] * over);
    } else {
#pragma unroll
      for (int i = 0; i < kOutDims; i += 8) {
        uint32_t words[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int const at = (i + 2 * j) % kGroup, part = (i + 2 * j) / kGroup * 2;
          words[j] = bf16x2(acc[at][part + h] * over, acc[at + 1][part + h] * over);
        }
        *reinterpret_cast<uint4*>(to + kOutDims * r + i) = make_uint4(words[0], words[1], words[2], words[3]);
      }
    }
  }
}

template <int KEEP, int DIM, int KV_HEADS>
void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView keys,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView out,
    double scale) {
  host::LaunchKernel(q.size(0) * KV_HEADS, 32, q.device())
      .enable_pdl(true)(
          prefill_kernel<KEEP, DIM, KV_HEADS>,
          static_cast<__nv_bfloat16 const*>(q.data_ptr()),
          static_cast<uint8_t const*>(keys.data_ptr()),
          static_cast<uint8_t const*>(values.data_ptr()),
          static_cast<int const*>(slots.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<float>(scale),
          static_cast<int>(slots.size(1)),
          slots.stride(0),
          q.stride(0),
          q.stride(1));
}

}  // namespace sglang::qsa_prefill
