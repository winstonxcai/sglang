// SPDX-License-Identifier: Apache-2.0
// Split-KV decode attention of Inkling 2 over rows of 4-bit integers (kvcache/inkling2_int4_rows.py), for
// one query per sequence on SM90. It returns the partials that pruned_decode_sm90.cuh does and has its blocks,
// splits and tiles; include it after that file.
//
// The stored vectors are rotated (signs, then Walsh-Hadamard), so the query is rotated here and the sums are
// rotated back before they are written. That changes no score. After the rotation no coordinate stands out, so a
// whole vector shares one scale, and the products are integer products, which SM90 has:
//   scores:  scale_k * (sum of code * q  -  middle * sum of q)
//   outputs: sum over keys of (weight * scale_v) * (code - middle)
// Queries and weights are 16-bit integers, split in two bytes that take two of the eight columns of a product.
// The three queries of a KV head would leave those columns empty.
//
// Byte b of word i of 32 coordinates holds the codes of coordinates 8 i + b and 8 i + 4 + b. All bytes are cut
// alike, so four rows' bytes can change places (values need four keys to a word) before they are cut.
// Author: Winston Cai.

#pragma once

namespace sglang::inkling2_int4_decode {

using inkling2_pruned_decode::exp2_approx;
using inkling2_pruned_decode::kDim;
using inkling2_pruned_decode::key_of;
using inkling2_pruned_decode::kLog2E;
using inkling2_pruned_decode::kPage;
using inkling2_pruned_decode::kTile;
using inkling2_pruned_decode::shared_address;

template <int BYTES>
__device__ __forceinline__ void copy_async(void* to, void const* from) {
  if constexpr (BYTES == 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(to)), "l"(from) : "memory");
  } else {
    static_assert(BYTES == 4);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(shared_address(to)), "l"(from) : "memory");
  }
}
__device__ __forceinline__ void commit_copies() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void wait_copies(bool but_last) {
  if (but_last)
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  else
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void start_with_dependents() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
}

/// d += a x b, m16n8k32, unsigned a. Lane (r, c) holds rows r and r + 8 of a and column r of b, at the summed
/// places 4 c .. 4 c + 3 (a[..][0], b[0]) and those plus 16; and rows r and r + 8 of columns 2 c and 2 c + 1 of d.
__device__ __forceinline__ void
mma_signed(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void
mma_unsigned(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// End of the machine instructions.

constexpr int kUnitWords = 4;  // of 32 coordinates
constexpr int kRow = kDim / 2, kChunks = kRow / 16;
constexpr int kBlock = kPage * (kRow + 2);  // one head's rows of a page, then their BF16 scales
constexpr float kMiddle = 7.5f;
constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)

/// The codes of 32 coordinates: coordinate 4 n + b is byte b of out[n].
__device__ __forceinline__ void cut(uint32_t const (&w)[kUnitWords], uint32_t (&out)[8]) {
#pragma unroll
  for (int i = 0; i < kUnitWords; ++i) {
    out[2 * i] = w[i] & 0x0F0F0F0F;
    out[2 * i + 1] = w[i] >> 4 & 0x0F0F0F0F;
  }
}

/// -1 where the rotation flips the sign of `coordinate`, times kNorm.
template <uint32_t S0, uint32_t S1, uint32_t S2, uint32_t S3>
__device__ __forceinline__ float sign_of(int coordinate) {
  int const unit = coordinate / 32;
  uint32_t const word = unit == 0 ? S0 : unit == 1 ? S1 : unit == 2 ? S2 : S3;
  return word >> (coordinate % 32) & 1 ? -kNorm : kNorm;
}

/// Walsh-Hadamard steps between elements that are `by` apart.
template <int N>
__device__ __forceinline__ void mix(float (&x)[N], int by) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    if (!(i & by)) {
      float const a = x[i], b = x[i + by];
      x[i] = a + b;
      x[i + by] = a - b;
    }
  }
}

/// The same between this lane and lane ^ `by`.
template <int N>
__device__ __forceinline__ void mix_lanes(float (&x)[N], int lane, int by) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float const other = __shfl_xor_sync(0xFFFFFFFF, x[i], by);
    x[i] = lane & by ? other - x[i] : x[i] + other;
  }
}

struct SharedRows {
  static constexpr int kRowWords = kRow / 4;
  static constexpr int kGap = 16;  // words between a tile's halves, to put them in different banks
  __device__ __forceinline__ static constexpr int at(int t) {
    return t * kRowWords + t / 16 * kGap;
  }
  uint32_t rows[2][2][kTile * kRowWords + kGap];  // [tile parity][key or value]
  __nv_bfloat16 scales[2][2][kTile];
  uint32_t weight[8][8];  // [column: a query's high or low bytes][group of four keys]
};

/// GROUP query heads share a KV head. S0..S3 have a bit for each coordinate whose sign the rotation flips.
template <int KV_HEADS, int GROUP, uint32_t S0, uint32_t S1, uint32_t S2, uint32_t S3>
__global__ void __launch_bounds__(32) decode_kernel(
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
  static_assert(kTile == 32 && GROUP <= 4);
  constexpr uint32_t kAll = 0xFFFFFFFF;
  using Shared = SharedRows;
  __shared__ __align__(16) Shared s;

  int const lane = threadIdx.x;
  int const r = lane / 4, c = lane % 4;
  int const pairs = batch * KV_HEADS;
  int const pair = blockIdx.x % pairs, split = blockIdx.x / pairs;
  int const b = pair / KV_HEADS, kv_head = pair % KV_HEADS;

  start_with_dependents();

  int const length = lengths[b];
  int const tiles = (length + kTile - 1) / kTile;
  int const share = (tiles + splits - 1) / splits;
  int const begin = min(split * share, tiles), end = min(begin + share, tiles);

  float m = -INFINITY, l = 0.0f;
  float acc[16] = {}, shift = 0.0f;  // the output is acc - shift

  // Query g is 128 * (column 2 g) + (column 2 g + 1). Lane (r, c) holds coordinates [32 c, 32 c + 32) of column r.
  uint32_t qb[8] = {};
  float to_score, middle_sum;
  {
    float x[32] = {};
    if (r / 2 < GROUP) {
      __nv_bfloat16 const* from = q + b * sq0 + (kv_head * GROUP + r / 2) * sq1 + 32 * c;
#pragma unroll
      for (int i = 0; i < 32; ++i)
        x[i] = __bfloat162float(from[i]) * sign_of<S0, S1, S2, S3>(32 * c + i);
    }
#pragma unroll
    for (int by = 1; by < 32; by *= 2)
      mix(x, by);
    mix_lanes(x, lane, 1);
    mix_lanes(x, lane, 2);
    float top = 1e-30f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      top = fmaxf(top, fabsf(x[i]));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 1));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 2));
    float const up = 16200.0f / top;
    int total = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      int const whole = static_cast<int>(rintf(x[i] * up));
      int const high = (whole + 64) >> 7, low = whole - high * 128;
      total += whole;
      qb[i / 4] |= static_cast<uint32_t>((r % 2 ? low : high) & 0xFF) << (i % 4 * 8);
    }
    total += __shfl_xor_sync(kAll, total, 1);
    total += __shfl_xor_sync(kAll, total, 2);
    // Lane (r, c) will hold the scores of query c.
    to_score = __shfl_sync(kAll, top / 16200.0f, 8 * c) * scale;
    middle_sum = __shfl_sync(kAll, static_cast<float>(total), 8 * c) * kMiddle;
  }

  auto const page_of = [&](int tile) { return static_cast<int64_t>(page_table[b * sp + tile / (kPage / kTile)]); };
  auto const fetch_tile = [&](int tile, int64_t page) {
    int64_t const block = (page * KV_HEADS + kv_head) * kBlock;
    int const first = tile % (kPage / kTile) * kTile;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      int const chunk = i * kTile + lane, to = chunk * 4 + chunk / (kTile / 2 * kChunks) * Shared::kGap;
      copy_async<16>(s.rows[tile & 1][0] + to, keys + block + first * kRow + chunk * 16);
      copy_async<16>(s.rows[tile & 1][1] + to, values + block + first * kRow + chunk * 16);
    }
    copy_async<4>(
        s.scales[tile & 1][lane / 16] + lane % 16 * 2,
        (lane < 16 ? keys : values) + block + kPage * kRow + (first + lane % 16 * 2) * 2);
    commit_copies();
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
      wait_copies(true);
    } else {
      wait_copies(false);
    }
    __syncwarp();

    // Keys. Row r + 8 x is key key_of(r, x), so that lane (r, c) gets the scores of query c for those keys.
    float score[4];
    {
      uint32_t a[4][8];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        uint32_t const* from = s.rows[tile & 1][0] + Shared::at(key_of(r, x)) + kUnitWords * c;
        uint32_t w[kUnitWords];
#pragma unroll
        for (int i = 0; i < kUnitWords; ++i)
          w[i] = from[i];
        cut(w, a[x]);
      }
#pragma unroll
      for (int x = 0; x < 4; x += 2) {
        int d[4] = {};
#pragma unroll
        for (int j = 0; j < 8; j += 2)
          mma_signed(d, a[x][j], a[x + 1][j], a[x][j + 1], a[x + 1][j + 1], qb[j], qb[j + 1]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          float const unit = __bfloat162float(s.scales[tile & 1][0][key_of(r, x + i)]) * to_score;
          score[x + i] = (static_cast<float>(d[2 * i] * 128 + d[2 * i + 1]) - middle_sum) * unit;
        }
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
    float weight[4], sum = 0.0f, most = 1e-30f;
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      float const p = exp2_approx((score[x] - top) * kLog2E);
      sum += p;
      // A slot past the end can hold any scale, NaN too: fmaxf() makes that zero.
      weight[x] = fmaxf(p * __bfloat162float(s.scales[tile & 1][1][key_of(r, x)]), 0.0f);
      most = fmaxf(most, weight[x]);
    }
#pragma unroll
    for (int by = 4; by < 32; by *= 2) {
      sum += __shfl_xor_sync(kAll, sum, by);
      most = fmaxf(most, __shfl_xor_sync(kAll, most, by));
    }
    // As 16-bit integers: adding 2 ** 23 leaves them in the low bits.
    float const up = 65535.0f / most;
    uint32_t whole[4], total = 0;
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      whole[x] = __float_as_int(weight[x] * up + 8388608.0f);
      total += whole[x] & 0xFFFF;
    }
#pragma unroll
    for (int by = 4; by < 32; by *= 2)
      total += __shfl_xor_sync(kAll, total, by);
    {
      uint32_t const two = __byte_perm(whole[0], whole[1], 0x5140), more = __byte_perm(whole[2], whole[3], 0x5140);
      bool const mine = c < GROUP;
      s.weight[2 * c][r] = mine ? __byte_perm(two, more, 0x7632) : 0;
      s.weight[2 * c + 1][r] = mine ? __byte_perm(two, more, 0x5410) : 0;
    }

    float const m_new = fmaxf(m, top);
    float const keep = exp2_approx((m - m_new) * kLog2E), take = exp2_approx((top - m_new) * kLog2E);
    l = l * keep + sum * take;
    m = m_new;
    float const put = take * most * (1.0f / 65535.0f);
    shift = shift * keep + static_cast<float>(total) * (kMiddle * put);

    // Values. Summed places [4 g, 4 g + 4) are the keys key_of(g, 0..3), as in the weights. Lane (r, c) takes the
    // groups c and c + 4, and of unit r / 2 two bytes of each word: coordinates 4 n + half and 4 n + half + 1.
    __syncwarp();
    uint32_t a[2][2][8], wb[2];  // [group][byte][n], four keys to a word
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      wb[g] = s.weight[r][c + 4 * g];
      uint32_t w[4][kUnitWords], turned[2][kUnitWords];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        uint32_t const* from = s.rows[tile & 1][1] + Shared::at(key_of(c + 4 * g, x)) + kUnitWords * (r / 2);
#pragma unroll
        for (int i = 0; i < kUnitWords; ++i)
          w[x][i] = from[i];
      }
      uint32_t const pick = r % 2 ? 0x7362 : 0x5140;
#pragma unroll
      for (int i = 0; i < kUnitWords; ++i) {
        uint32_t const two = __byte_perm(w[0][i], w[1][i], pick), more = __byte_perm(w[2][i], w[3][i], pick);
        turned[0][i] = __byte_perm(two, more, 0x5410);
        turned[1][i] = __byte_perm(two, more, 0x7632);
      }
      cut(turned[0], a[g][0]);
      cut(turned[1], a[g][1]);
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      int d[4] = {};
      mma_unsigned(d, a[0][0][n], a[0][1][n], a[1][0][n], a[1][1][n], wb[0], wb[1]);
      acc[n] = acc[n] * keep + static_cast<float>(d[0] * 256 + d[1]) * put;
      acc[n + 8] = acc[n + 8] * keep + static_cast<float>(d[2] * 256 + d[3]) * put;
    }
    __syncwarp();
  }

  // Back to the model's coordinates: all lanes take part. acc[n + 8 i] is coordinate 32 (r / 2) + 4 n + 2 (r % 2) + i.
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] -= shift;
#pragma unroll
  for (int by = 1; by < 16; by *= 2)
    mix(acc, by);
#pragma unroll
  for (int by = 4; by < 32; by *= 2)
    mix_lanes(acc, lane, by);

  if (c < GROUP) {
    int64_t const stat = (static_cast<int64_t>(split) * batch + b) * (KV_HEADS * GROUP) + kv_head * GROUP + c;
    if (r == 0) {
      m_partial[stat] = m;
      l_partial[stat] = l;
    }
    int const half = 2 * (r % 2);
    float* out = o_partial + stat * kDim + 32 * (r / 2);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int const at = 4 * n + half + i;
        out[at] = acc[n + 8 * i] * sign_of<S0, S1, S2, S3>(32 * (r / 2) + at);
      }
    }
  }
}

// End of the kernel.

template <int KV_HEADS, int GROUP, uint32_t S0, uint32_t S1, uint32_t S2, uint32_t S3>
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
          decode_kernel<KV_HEADS, GROUP, S0, S1, S2, S3>,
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

}  // namespace sglang::inkling2_int4_decode
