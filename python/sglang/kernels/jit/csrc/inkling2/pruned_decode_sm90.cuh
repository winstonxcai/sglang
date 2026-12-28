// SPDX-License-Identifier: Apache-2.0
// Split-KV decode attention of Inkling 2 over pruned rows (kvcache/inkling2_pruned_rows.py), for one
// query per sequence on SM90: the partials (unnormalized o, max, sum) of _decode_partials in
// ops/attention/inkling2_decode_attention_sm90.py. Author: Winston Cai.
//
// A pruned row holds plain E4M3 codes without scales, so once its codes are back in their places they
// go into the FP8 tensor cores as they are. The queries and the attention weights, which have more
// bits, are each split into two E4M3 terms: a value rounded to 4 bits, and 32 times what that left.
//
// One block is one warp and one split. It takes 32 keys at a time and needs no other warp:
//   1. cp.async brings the 32 rows of keys and of values to shared memory, one tile ahead.
//   2. expand(): lane n puts dimensions [4n, 4n + 4) of one row in place. A table turns the four bits of
//      the bitmap into the byte permutation that does it.
//   3. Keys x queries, then values x weights, as m16n8k32 products. Their operands' order within the
//      summed dimension is free, and is chosen so that no two lanes meet in a shared memory bank.

#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::inkling2_pruned_decode {

constexpr int kDim = 128;
constexpr int kNibbles = kDim / 4;  // one per lane
constexpr int kTile = 32;           // keys at a time
constexpr int kPage = 128;
constexpr int kBitmapBytes = kDim / 8;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kTerm = 32.0f;     // the second E4M3 term's scale over the first's
constexpr float kWeight = 256.0f;  // the first term's scale for weights in [0, 1]

// Shared memory of a block. The strides put lanes that read together in different banks.
constexpr int kKeyStride = 36;     // words per expanded key
constexpr int kValueStride = 132;  // words per group of four expanded values

template <int KEEP>
struct Shared {
  static constexpr int kRowWords = (kBitmapBytes + KEEP) / 4;
  uint32_t rows[2][2][kTile * kRowWords + 4];  // [tile parity][key or value]; the end pads reads past the last row
  uint32_t header[kTile][8];                   // per 16 bits of bitmap: rank of the first << 18 | bits << 2
  uint32_t table[16];                          // byte permutation of each four bits
  uint32_t weight[8][8];                       // [query and term][group of four keys]
  union {
    uint32_t key[kTile * kKeyStride];
    uint32_t value[kTile / 4 * kValueStride];
  };
};

__device__ __forceinline__ uint32_t shared_address(void const* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e4m3x2(float low, float high) {
  uint16_t code;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(code) : "f"(high), "f"(low));
  return code;
}

/// Four FP32 values of magnitude <= 256 as two words of E4M3 codes, x ~ first + second / 32.
__device__ __forceinline__ void split_terms(float const (&x)[4], uint32_t& first, uint32_t& second) {
  first = e4m3x2(x[0], x[1]) | e4m3x2(x[2], x[3]) << 16;
  float rest[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t const code = first >> (8 * i);
    // The code's bits where FP32 has them; 2 ** 120 corrects the exponent, subnormals included.
    float const value = __uint_as_float((code & 0x80) << 24 | (code & 0x7F) << 20) * 0x1p120f;
    rest[i] = (x[i] - value) * kTerm;
  }
  second = e4m3x2(rest[0], rest[1]) | e4m3x2(rest[2], rest[3]) << 16;
}

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

/// The permutation for `bits`: byte i takes the next code if bit i is set, else a zero byte.
__device__ __forceinline__ uint32_t permutation(uint32_t bits) {
  uint32_t selector = 0, next = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t const kept = bits >> i & 1;
    selector |= (kept ? next : 4u) << (4 * i);
    next += kept;
  }
  return selector;
}

template <int KEEP, int KV_HEADS>
__device__ __forceinline__ void fetch(uint32_t* to, uint8_t const* from, int lane) {
  constexpr int kChunks = 1 + KEEP / 16, kRow = kBitmapBytes + KEEP;
#pragma unroll
  for (int at = 0; at < kTile * kChunks; at += 32) {
    int const chunk = at + lane;  // kTile * kChunks is a multiple of 32
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(shared_address(to) + chunk * 16),
                    "l"(from + static_cast<int64_t>(chunk / kChunks) * (KV_HEADS * kRow) + chunk % kChunks * 16)
                 : "memory");
  }
}

/// Lane t writes the header of row t.
template <int KEEP>
__device__ __forceinline__ void write_header(Shared<KEEP>& s, uint32_t const* rows, int lane) {
  uint4 const bitmap = *reinterpret_cast<uint4 const*>(rows + lane * Shared<KEEP>::kRowWords);
  uint32_t const words[4] = {bitmap.x, bitmap.y, bitmap.z, bitmap.w};
  uint32_t rank = 0, out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const half = i % 2 ? words[i / 2] >> 16 : words[i / 2] & 0xFFFF;
    out[i] = rank << 18 | half << 2;
    rank += __popc(half);
  }
  *reinterpret_cast<uint4*>(s.header[lane]) = make_uint4(out[0], out[1], out[2], out[3]);
  *reinterpret_cast<uint4*>(s.header[lane] + 4) = make_uint4(out[4], out[5], out[6], out[7]);
}

/// Codes of dimensions [4 * lane, 4 * lane + 4) of row `t`, zero where pruned.
template <int KEEP>
__device__ __forceinline__ uint32_t expand(Shared<KEEP> const& s, uint32_t const* rows, int t, int lane) {
  uint32_t const shift = lane % 4 * 4;
  uint32_t const header = s.header[t][lane / 4];
  uint32_t const rank = (header >> 18) + __popc(header & (((1u << shift) - 1) << 2));
  uint32_t const selector =
      *reinterpret_cast<uint32_t const*>(reinterpret_cast<uint8_t const*>(s.table) + (header >> shift & 0x3C));
  // The codes lie in these two words; the second may be past the row, and then nothing takes it.
  uint32_t const* codes = reinterpret_cast<uint32_t const*>(
      reinterpret_cast<uint8_t const*>(rows + t * Shared<KEEP>::kRowWords + kBitmapBytes / 4) + (rank & ~3u));
  return __byte_perm(__funnelshift_r(codes[0], codes[1], rank * 8), 0, selector);
}

/// GROUP query heads share a KV head.
template <int KEEP, int KV_HEADS, int GROUP>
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
  static_assert(KEEP % 16 == 0 && KEEP < kDim && GROUP <= 4);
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

  // Queries as the products' columns: column 2 g + e is term e of query g. Columns past GROUP stay empty.
  // Lane (r, c) holds dimensions [32 c, 32 c + 32) of its column.
  uint32_t qb[8] = {};
  float unscale = 0.0f;
  {
    int const g = r / 2;
    float x[32] = {};
    if (g < GROUP) {
      __nv_bfloat16 const* from = q + b * sq0 + (kv_head * GROUP + g) * sq1 + 32 * c;
#pragma unroll
      for (int i = 0; i < 32; ++i) x[i] = __bfloat162float(from[i]);
    }
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) top = fmaxf(top, fabsf(x[i]));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 1));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 2));
    // A power of two that brings the largest magnitude into (128, 256]; the FP32 exponent field.
    int const exponent = max(__float_as_int(top) >> 23, 20);
    float const up = __int_as_float((127 + 127 + 7 - exponent) << 23);
    unscale = __int_as_float((exponent - 7) << 23);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float part[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) part[i] = x[4 * j + i] * up;
      uint32_t first, second;
      split_terms(part, first, second);
      qb[j] = r % 2 ? second : first;
    }
    // Lane (r, c) will hold the scores of query c.
    unscale = __shfl_sync(kAll, unscale, 8 * c);
  }
  float const to_score = unscale * scale;

  auto const page_of = [&](int tile) {
    return static_cast<int64_t>(page_table[b * sp + tile / (kPage / kTile)]);
  };
  auto const fetch_tile = [&](int tile, int64_t page) {
    int64_t const slot = page * kPage + tile % (kPage / kTile) * kTile;
    int64_t const at = (slot * KV_HEADS + kv_head) * kRow;
    fetch<KEEP, KV_HEADS>(s.rows[tile & 1][0], keys + at, lane);
    fetch<KEEP, KV_HEADS>(s.rows[tile & 1][1], values + at, lane);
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

    // Keys. Key 4 r + x goes to row r + 8 x, so that lane (r, c) gets the scores of keys [4 r, 4 r + 4).
    uint32_t const* rows = s.rows[tile & 1][0];
    write_header(s, rows, lane);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < kTile; ++t)
      s.key[(t / 4 + t % 4 * 8) * kKeyStride + lane] = expand<KEEP>(s, rows, t, lane);
    __syncwarp();
    float score[4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint4 const* row = reinterpret_cast<uint4 const*>(s.key + (r + half * 16) * kKeyStride + 8 * c);
      uint4 const* row8 = reinterpret_cast<uint4 const*>(s.key + (r + 8 + half * 16) * kKeyStride + 8 * c);
      uint4 const a0 = row[0], a2 = row[1], a1 = row8[0], a3 = row8[1];
      float d[4] = {};
      mma_e4m3(d, a0.x, a1.x, a2.x, a3.x, qb[0], qb[4]);
      mma_e4m3(d, a0.y, a1.y, a2.y, a3.y, qb[1], qb[5]);
      mma_e4m3(d, a0.z, a1.z, a2.z, a3.z, qb[2], qb[6]);
      mma_e4m3(d, a0.w, a1.w, a2.w, a3.w, qb[3], qb[7]);
      score[2 * half] = (d[0] + d[1] * (1.0f / kTerm)) * to_score;
      score[2 * half + 1] = (d[2] + d[3] * (1.0f / kTerm)) * to_score;
    }

    // Bias and mask, only near the end of the sequence. Lanes with c >= GROUP have no query.
    int const last = length - 1;
    if (last - tile * kTile - (kTile - 1) < extent) {
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        int const distance = last - (tile * kTile + 4 * r + x);
        if (distance < 0) {
          score[x] = -INFINITY;
        } else if (distance < extent && c < GROUP) {
          score[x] += __bfloat162float(bias[b * sb0 + (kv_head * GROUP + c) * sb1 + distance]);
        }
      }
    }
    float top = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
#pragma unroll
    for (int by = 4; by < 32; by *= 2) top = fmaxf(top, __shfl_xor_sync(kAll, top, by));
    float weight[4], sum = 0.0f;
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      float const p = exp2_approx((score[x] - top) * kLog2E);
      sum += p;
      weight[x] = p * kWeight;
    }
#pragma unroll
    for (int by = 4; by < 32; by *= 2) sum += __shfl_xor_sync(kAll, sum, by);
    uint32_t first, second;
    split_terms(weight, first, second);
    if (c >= GROUP) first = second = 0;
    s.weight[2 * c][r] = first;
    s.weight[2 * c + 1][r] = second;

    float const m_new = fmaxf(m, top);
    float const keep = exp2_approx((m - m_new) * kLog2E), take = exp2_approx((top - m_new) * kLog2E);
    l = l * keep + sum * take;
    m = m_new;

    // Values, four keys to a word: word d of group g holds dimension d of keys [4 g, 4 g + 4).
    rows = s.rows[tile & 1][1];
    write_header(s, rows, lane);
    __syncwarp();
    uint32_t const wb0 = s.weight[r][c], wb1 = s.weight[r][c + 4];
#pragma unroll
    for (int g = 0; g < kTile / 4; ++g) {
      uint32_t const w0 = expand<KEEP>(s, rows, 4 * g, lane), w1 = expand<KEEP>(s, rows, 4 * g + 1, lane);
      uint32_t const w2 = expand<KEEP>(s, rows, 4 * g + 2, lane), w3 = expand<KEEP>(s, rows, 4 * g + 3, lane);
      uint32_t const low01 = __byte_perm(w0, w1, 0x5140), low23 = __byte_perm(w2, w3, 0x5140);
      uint32_t const high01 = __byte_perm(w0, w1, 0x7362), high23 = __byte_perm(w2, w3, 0x7362);
      *reinterpret_cast<uint4*>(s.value + g * kValueStride + 4 * lane) = make_uint4(
          __byte_perm(low01, low23, 0x5410), __byte_perm(low01, low23, 0x7632),
          __byte_perm(high01, high23, 0x5410), __byte_perm(high01, high23, 0x7632));
    }
    __syncwarp();
    // Lane (r, c) gets dimensions [16 r, 16 r + 16) of query c's output.
    {
      uint4 const* near = reinterpret_cast<uint4 const*>(s.value + c * kValueStride + 16 * r);
      uint4 const* far = reinterpret_cast<uint4 const*>(s.value + (c + 4) * kValueStride + 16 * r);
      float const gain = take * (1.0f / kWeight);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint4 const a0 = near[i], a1 = near[i + 2], a2 = far[i], a3 = far[i + 2];
        uint32_t const a[4][4] = {{a0.x, a1.x, a2.x, a3.x}, {a0.y, a1.y, a2.y, a3.y}, {a0.z, a1.z, a2.z, a3.z}, {a0.w, a1.w, a2.w, a3.w}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float d[4] = {};
          mma_e4m3(d, a[j][0], a[j][1], a[j][2], a[j][3], wb0, wb1);
          int const at = 4 * i + j;
          acc[at] = acc[at] * keep + (d[0] + d[1] * (1.0f / kTerm)) * gain;
          acc[at + 8] = acc[at + 8] * keep + (d[2] + d[3] * (1.0f / kTerm)) * gain;
        }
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
    float4* out = reinterpret_cast<float4*>(o_partial + stat * kDim + 16 * r);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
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
