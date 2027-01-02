// SPDX-License-Identifier: Apache-2.0
// The decode reader of pruned_decode_sm90.cuh for native's unpruned MXFP8 cache. It is a control: with it,
// native has every speed-up of that reader that doesn't come from pruning, so what is left of Mustafar's
// lead does. Same blocks, splits, tiles, products and softmax. Only the rows differ: 128 codes in place, and
// a power of two for each 32 of them, where a pruned row has a bitmap and its kept codes.
// Include it after pruned_decode_sm90.cuh. Author: Winston Cai.

#pragma once

namespace sglang::inkling2_mxfp8_decode {

using namespace sglang::inkling2_pruned_decode;

/// `BYTES` bytes to shared memory, there after the group's wait.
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

/// Two F16 products.
__device__ __forceinline__ uint32_t times(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

/// The larger ones of two pairs of 16-bit integers.
__device__ __forceinline__ uint32_t larger(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("max.u16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

// End of the machine instructions.

constexpr int kRowWords = kDim / 4;

struct SharedRows {
  uint32_t rows[2][2][kTile * kRowWords];  // [tile parity][key or value]
  uint32_t scales[2][2][kTile];            // a byte e for each 32 dimensions, which scales them by 2 ** (e - 127)
  uint2 weight[4][8];                      // [query][group of four keys], F16
};

/// 2 ** (e - top) for e <= top; zero if it is far too small for F16.
__device__ __forceinline__ float relative(int e, int top) {
  return __int_as_float(max(127 + e - top, 0) << 23);
}

/// `BY_HEAD`: a page holds the codes of one head after another, as a pruned page does.
template <int KV_HEADS, int GROUP, bool BY_HEAD>
__global__ void __launch_bounds__(32) decode_kernel(
    __nv_bfloat16 const* __restrict__ q,
    uint8_t const* __restrict__ keys,
    uint8_t const* __restrict__ values,
    uint32_t const* __restrict__ key_scales,
    uint32_t const* __restrict__ value_scales,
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
  __shared__ __align__(16) SharedRows s;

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
  float acc[16] = {};

  // Query g is column 2 g of the products. Lane (r, c) holds dimensions [32 c, 32 c + 32) of its column.
  uint32_t qb[8][2] = {};
  float unscale = 0.0f;
  {
    float x[32] = {};
    if (r % 2 == 0 && r / 2 < GROUP) {
      __nv_bfloat16 const* from = q + b * sq0 + (kv_head * GROUP + r / 2) * sq1 + 32 * c;
#pragma unroll
      for (int i = 0; i < 32; ++i)
        x[i] = __bfloat162float(from[i]);
    }
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      top = fmaxf(top, fabsf(x[i]));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 1));
    top = fmaxf(top, __shfl_xor_sync(kAll, top, 2));
    int const exponent = max(__float_as_int(top) >> 23, 20);
    float const up = __int_as_float((127 + 127 + 7 - exponent) << 23);
    unscale = __int_as_float((exponent - 7) << 23);
#pragma unroll
    for (int j = 0; j < 16; ++j)
      qb[j / 2][j % 2] = f16x2(x[2 * j] * up, x[2 * j + 1] * up);
    unscale = __shfl_sync(kAll, unscale, 8 * c);
  }
  float const to_score = unscale * scale;

  auto const page_of = [&](int tile) { return static_cast<int64_t>(page_table[b * sp + tile / (kPage / kTile)]); };
  auto const fetch_tile = [&](int tile, int64_t page) {
    // Otherwise a page's slots each hold all heads. Its scales are 32 rows of the words of slots i, i + 32, i + 64, i + 96.
    int const part = tile % (kPage / kTile), chunks = kDim / 16;
    int64_t const at = BY_HEAD ? ((page * KV_HEADS + kv_head) * kPage + part * kTile) * kDim
                               : ((page * kPage + part * kTile) * KV_HEADS + kv_head) * kDim;
    constexpr int kRowStride = BY_HEAD ? kDim : KV_HEADS * kDim;
    int64_t const scale_at = (page * KV_HEADS + kv_head) * kPage + lane * (kPage / kTile) + part;
#pragma unroll
    for (int i = 0; i < chunks; ++i) {
      int const row = (lane + i * kTile) / chunks, chunk = lane % chunks;
      int64_t const from = at + row * kRowStride + chunk * 16;
      copy_async<16>(s.rows[tile & 1][0] + row * kRowWords + chunk * 4, keys + from);
      copy_async<16>(s.rows[tile & 1][1] + row * kRowWords + chunk * 4, values + from);
    }
    copy_async<4>(s.scales[tile & 1][0] + lane, key_scales + scale_at);
    copy_async<4>(s.scales[tile & 1][1] + lane, value_scales + scale_at);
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
    uint32_t const* rows = s.rows[tile & 1][0];
    uint32_t const* scales = s.scales[tile & 1][0];
    float score[4];
    {
      uint32_t a[4][8], fit[4];
      float unfit[4];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        int const t = key_of(r, x);
        // Odd r read their second half first, so that lanes meet in half as many memory banks.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint4 const four = *reinterpret_cast<uint4 const*>(rows + t * kRowWords + 8 * c + 4 * (i ^ (r & 1)));
          a[x][4 * i] = four.x, a[x][4 * i + 1] = four.y, a[x][4 * i + 2] = four.z, a[x][4 * i + 3] = four.w;
        }
        if (r & 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            uint32_t const first = a[x][i];
            a[x][i] = a[x][i + 4], a[x][i + 4] = first;
          }
        }
        // F16 holds a key relative to its largest scale, whatever that is.
        uint32_t const e = scales[t];
        int const top = max(max(e & 0xFF, e >> 8 & 0xFF), max(e >> 16 & 0xFF, e >> 24));
        float const part = relative(e >> (8 * c) & 0xFF, top);
        fit[x] = f16x2(part, part);
        unfit[x] = __int_as_float(top << 23) * to_score;
      }
#pragma unroll
      for (int x = 0; x < 4; x += 2) {
        float d[2] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t wide[2][2];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            widen(a[x + i][j], wide[i][0], wide[i][1]);
            wide[i][0] = times(wide[i][0], fit[x + i]);
            wide[i][1] = times(wide[i][1], fit[x + i]);
          }
          mma(d, wide, qb[j]);
        }
        score[x] = d[0] * unfit[x];
        score[x + 1] = d[1] * unfit[x + 1];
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
    scales = s.scales[tile & 1][1];
    // The tile's largest scale of each 32 dimensions.
    uint32_t even = scales[lane] & 0xFF00FF, odd = scales[lane] >> 8 & 0xFF00FF;
#pragma unroll
    for (int by = 1; by < 32; by *= 2) {
      even = larger(even, __shfl_xor_sync(kAll, even, by));
      odd = larger(odd, __shfl_xor_sync(kAll, odd, by));
    }
    __syncwarp();
    int const part = r / 2;
    int const largest = (part % 2 ? odd : even) >> (part / 2 * 16) & 0xFF;
    float const put = __int_as_float(largest << 23) * take;
    uint32_t a[2][16];  // [group][dimension], four keys to a word
    uint32_t wb[2][2], fit[2][2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint2 const pair = r % 2 == 0 ? s.weight[r / 2][c + 4 * g] : make_uint2(0, 0);
      wb[g][0] = pair.x;
      wb[g][1] = pair.y;
      uint32_t w[4][4];
      float f[4];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        int const t = key_of(c + 4 * g, x);
        uint4 const four = *reinterpret_cast<uint4 const*>(rows + t * kRowWords + 4 * r);
        w[x][0] = four.x, w[x][1] = four.y, w[x][2] = four.z, w[x][3] = four.w;
        f[x] = relative(scales[t] >> (8 * part) & 0xFF, largest);
      }
      fit[g][0] = f16x2(f[0], f[1]);
      fit[g][1] = f16x2(f[2], f[3]);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t const low01 = __byte_perm(w[0][n], w[1][n], 0x5140), low23 = __byte_perm(w[2][n], w[3][n], 0x5140);
        uint32_t const high01 = __byte_perm(w[0][n], w[1][n], 0x7362), high23 = __byte_perm(w[2][n], w[3][n], 0x7362);
        a[g][4 * n] = __byte_perm(low01, low23, 0x5410);
        a[g][4 * n + 1] = __byte_perm(low01, low23, 0x7632);
        a[g][4 * n + 2] = __byte_perm(high01, high23, 0x5410);
        a[g][4 * n + 3] = __byte_perm(high01, high23, 0x7632);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float d[2] = {};
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        uint32_t wide[2][2];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          widen(a[g][i + 8 * x], wide[x][0], wide[x][1]);
          wide[x][0] = times(wide[x][0], fit[g][0]);
          wide[x][1] = times(wide[x][1], fit[g][1]);
        }
        mma(d, wide, wb[g]);
      }
      acc[i] = acc[i] * keep + d[0] * put;
      acc[i + 8] = acc[i + 8] * keep + d[1] * put;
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
    for (int i = 0; i < 4; ++i)
      out[i] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
  }
}

// End of the kernel.

template <int KV_HEADS, int GROUP, bool BY_HEAD>
void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView keys,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView key_scales,
    tvm::ffi::TensorView value_scales,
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
          decode_kernel<KV_HEADS, GROUP, BY_HEAD>,
          static_cast<__nv_bfloat16 const*>(q.data_ptr()),
          static_cast<uint8_t const*>(keys.data_ptr()),
          static_cast<uint8_t const*>(values.data_ptr()),
          static_cast<uint32_t const*>(key_scales.data_ptr()),
          static_cast<uint32_t const*>(value_scales.data_ptr()),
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

}  // namespace sglang::inkling2_mxfp8_decode
