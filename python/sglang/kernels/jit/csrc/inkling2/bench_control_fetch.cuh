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

template <int KV_HEADS, int GROUP>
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
    // A page's slots each hold all heads. Its scales are 32 rows of the words of slots i, i + 32, i + 64, i + 96.
    int const part = tile % (kPage / kTile), chunks = kDim / 16;
    int64_t const at = ((page * kPage + part * kTile) * KV_HEADS + kv_head) * kDim;
    int64_t const scale_at = (page * KV_HEADS + kv_head) * kPage + lane * (kPage / kTile) + part;
#pragma unroll
    for (int i = 0; i < chunks; ++i) {
      int const row = (lane + i * kTile) / chunks, chunk = lane % chunks;
      int64_t const from = at + row * (KV_HEADS * kDim) + chunk * 16;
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
    acc[0] += static_cast<float>(s.rows[tile & 1][tile & 1][lane]);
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

template <int KV_HEADS, int GROUP>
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
          decode_kernel<KV_HEADS, GROUP>,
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
