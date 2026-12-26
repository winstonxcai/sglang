// Author: Winston Cai.
// Pruned rows of the DeepSeek-V4.1 compressed cache. A page holds `page_size` rows of `kKeep` e4m3
// codes and a 64-byte bitmap, then `page_size` rows of 8 ue8m0 scales, one per 64 coordinates.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/remnant_rows.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>

namespace sglang {

template <int kKeep, uint32_t kPageBits>
struct RemnantPage {
  static constexpr int64_t kPageSize = int64_t{1} << kPageBits;
  static constexpr int64_t kRowBytes = kKeep + 64;
  static constexpr int64_t kPageBytes = kPageSize * (kRowBytes + 8);

  static constexpr int64_t row_offset(int64_t slot) {
    return (slot >> kPageBits) * kPageBytes + (slot & (kPageSize - 1)) * kRowBytes;
  }
  static constexpr int64_t scale_offset(int64_t slot) {
    return (slot >> kPageBits) * kPageBytes + kPageSize * kRowBytes + (slot & (kPageSize - 1)) * 8;
  }
};

/// \brief One 256-thread block per finished bf16 row; each thread owns coordinates tid and tid + 256.
template <int kKeep, uint32_t kPageBits, typename IndicesT>
__global__ void remnant_store_kernel(
    const bf16_t* __restrict__ input, uint8_t* __restrict__ cache, const IndicesT* __restrict__ indices) {
  using Page = RemnantPage<kKeep, kPageBits>;
  __shared__ uint32_t keys[512];
  __shared__ uint32_t masks[16];
  __shared__ float amax[16];

  // Slot 0 pads several rows of a batch at once, so no row may write it.
  const int64_t slot = indices[blockIdx.x];
  if (slot <= 0) return;

  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const bf16_t* x = input + int64_t{blockIdx.x} * 512;
  uint32_t key[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    // The lower coordinate wins a tie.
    key[half] = (uint32_t(__bfloat16_as_ushort(x[c]) & 0x7fff) << 9) | (511 - c);
    keys[c] = key[half];
    float peak = fabsf(__bfloat162float(x[c]));
#pragma unroll
    for (int step = 16; step > 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (lane == 0) amax[warp + 8 * half] = peak;
  }
  const uint32_t cutoff = remnant_cutoff<kKeep>(keys);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const uint32_t bits = __ballot_sync(0xffffffffu, key[half] >= cutoff);
    if (lane == 0) masks[warp + 8 * half] = bits;
  }
  __syncthreads();

  uint8_t* row = cache + Page::row_offset(slot);
  if (tid < 8) reinterpret_cast<uint64_t*>(row + kKeep)[tid] = remnant_bitmap_word(masks, tid);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256, tile = c / 64;
    // The V4 store's scale: from every coordinate of the tile, kept or not.
    const float scale = fmaxf(1e-4f, fmaxf(amax[2 * tile], amax[2 * tile + 1])) / kFP8E4M3Max;
    const int32_t exponent = deepseek_v4::fp8::cast_to_ue8m0(scale);
    if (c % 64 == 0) cache[Page::scale_offset(slot) + tile] = exponent;
    if (key[half] >= cutoff) {
      const float v = __bfloat162float(x[c]) * deepseek_v4::fp8::inv_scale_ue8m0(exponent);
      row[remnant_rank(masks, c)] = __nv_fp8_e4m3(deepseek_v4::fp8::fp8_e4m3_clip(v)).__x;
    }
  }
}

/// \brief Expand rows into bf16 rows, or into pages of the 584-byte V4 layout, 32 rows per block.
/// Thread 4 * row + part writes coordinate octets part, part + 4, ... of one row.
template <int kKeep, uint32_t kPageBits, bool kToBf16, typename IndicesT>
__global__ void remnant_expand_kernel(
    const uint8_t* __restrict__ cache, const IndicesT* __restrict__ indices, uint8_t* __restrict__ out, int64_t rows) {
  using Page = RemnantPage<kKeep, kPageBits>;
  using Dense = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V4, kPageBits>;
  __shared__ __align__(16) uint8_t staged[32][Page::kRowBytes];

  const int part = threadIdx.x % 4;
  const int64_t i = int64_t{blockIdx.x} * 32 + threadIdx.x / 4;
  // Padding entries are negative. They read slot 0, which stays zero.
  const int64_t slot = i < rows ? max(int64_t{indices[i]}, int64_t{0}) : 0;
  uint8_t* row = staged[threadIdx.x / 4];
  const uint4* src = reinterpret_cast<const uint4*>(cache + Page::row_offset(slot));
#pragma unroll
  for (int v = part; v < Page::kRowBytes / 16; v += 4) reinterpret_cast<uint4*>(row)[v] = __ldg(src + v);
  const uint2 scales = __ldg(reinterpret_cast<const uint2*>(cache + Page::scale_offset(slot)));
  __syncwarp();
  if (i >= rows) return;

  uint8_t* data = kToBf16 ? out + i * 1024 : out + Dense::data_offset(i);
  int before = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint64_t word = reinterpret_cast<const uint64_t*>(row + kKeep)[j / 2];
    const int octet = 4 * (j % 2) + part;
    const int rank = before + __popcll(word & ~(~uint64_t{0} >> (8 * octet)));
    const uint2 codes = remnant_expand8<kKeep>(row, rank, uint32_t(word >> (56 - 8 * octet)) & 0xff);
    if (j % 2 == 1) before += __popcll(word);
    const int c = 32 * j + 8 * part;
    if (kToBf16 || c >= 448) {
      const uint32_t exponent = ((j < 8 ? scales.x : scales.y) >> (8 * (j / 2 % 4))) & 0xff;
      const float scale = __uint_as_float(exponent << 23);
      const uint32_t code[2] = {codes.x, codes.y};
      uint32_t pairs[4] = {};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        __nv_fp8_e4m3 value;
        value.__x = code[k / 4] >> (8 * (k % 4));
        pairs[k / 2] |= uint32_t{__bfloat16_as_ushort(__float2bfloat16_rn(float(value) * scale))} << (16 * (k % 2));
      }
      *reinterpret_cast<uint4*>(data + (kToBf16 ? 2 * c : 2 * c - 448)) = uint4{pairs[0], pairs[1], pairs[2], pairs[3]};
    } else {
      *reinterpret_cast<uint2*>(data + c) = codes;
    }
  }
  if (!kToBf16 && part == 0) *reinterpret_cast<uint2*>(out + Dense::scale_offset(i)) = scales;
}

template <int kKeep, uint32_t kPageSize, typename IndicesT>
struct RemnantRowsKernel {
  static_assert(std::has_single_bit(kPageSize) && kPageSize >= 2, "row data must start 16-byte aligned");
  static constexpr uint32_t kPageBits = std::countr_zero(kPageSize);
  static constexpr int64_t kPageBytes = RemnantPage<kKeep, kPageBits>::kPageBytes;
  static constexpr int64_t kDensePageBytes = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V4, kPageBits>::kPageBytes;

  /// Prune and quantize finished (normed and rotated) bf16 rows into `cache`.
  static void store(tvm::ffi::TensorView input, tvm::ffi::TensorView cache, tvm::ffi::TensorView indices) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, 512}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({N}).with_dtype<IndicesT>().with_device(device).verify(indices);
    match_cache(cache, device);
    if (N.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>(N.unwrap()), 256, device.unwrap())(
        remnant_store_kernel<kKeep, kPageBits, IndicesT>,
        static_cast<const bf16_t*>(input.data_ptr()),
        static_cast<uint8_t*>(cache.data_ptr()),
        static_cast<const IndicesT*>(indices.data_ptr()));
  }

  /// Expand the rows at `indices` into contiguous bf16 rows.
  static void to_bf16(tvm::ffi::TensorView cache, tvm::ffi::TensorView indices, tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, 512}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
    expand<true>(cache, indices, out, N, device);
  }

  /// Expand the rows at `indices` into consecutive slots of V4 pages.
  static void to_pages(tvm::ffi::TensorView cache, tvm::ffi::TensorView indices, tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1})
        .with_strides({kDensePageBytes, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(out);
    expand<false>(cache, indices, out, N, device);
  }

 private:
  static void match_cache(tvm::ffi::TensorView cache, host::SymbolicDevice& device) {
    host::TensorMatcher({-1, -1})
        .with_strides({kPageBytes, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(cache);
  }

  template <bool kToBf16>
  static void expand(
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView out,
      host::SymbolicSize& N,
      host::SymbolicDevice& device) {
    using namespace host;
    TensorMatcher({N}).with_dtype<IndicesT>().with_device(device).verify(indices);
    match_cache(cache, device);
    const int64_t rows = N.unwrap();
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(div_ceil(rows, int64_t{32})), 128, device.unwrap())(
        remnant_expand_kernel<kKeep, kPageBits, kToBf16, IndicesT>,
        static_cast<const uint8_t*>(cache.data_ptr()),
        static_cast<const IndicesT*>(indices.data_ptr()),
        static_cast<uint8_t*>(out.data_ptr()),
        rows);
  }
};

}  // namespace sglang
