// Author: Winston Cai.
// Pruned rows of the DeepSeek-V4 and V4.1 compressed caches. A page holds `page_size` rows of `kKeep` e4m3
// codes and a 64-byte bitmap, then `page_size` rows of 8 ue8m0 scales, one per 64 coordinates.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/remnant_rows.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/compress_v2.cuh>
#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>

namespace sglang {

constexpr int kRemnantStoreRows = 8;  // Rows of a block of remnant_store_kernel.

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

/// \brief Quantize and store a row from its 256-thread block. A thread owns coordinates tid and tid + 256.
/// \param v The bf16-rounded values each tile's scale covers.
/// \param masks Scratch for the bitmap.
template <int kKeep, uint32_t kPageBits>
__device__ __forceinline__ void remnant_store_row(
    uint8_t* cache, int64_t slot, const float (&v)[2], const bool (&kept)[2], uint32_t* masks, float* amax) {
  using Page = RemnantPage<kKeep, kPageBits>;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float peak = fabsf(v[half]);
#pragma unroll
    for (int step = 16; step > 0; step /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    const uint32_t bits = __ballot_sync(0xffffffffu, kept[half]);
    if (lane == 0) amax[warp + 8 * half] = peak;
    if (lane == 0) masks[warp + 8 * half] = bits;
  }
  __syncthreads();

  uint8_t* row = cache + Page::row_offset(slot);
  if (tid < 8) reinterpret_cast<uint64_t*>(row + kKeep)[tid] = remnant_bitmap_word(masks, tid);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256, tile = c / 64;
    const float scale = fmaxf(1e-4f, fmaxf(amax[2 * tile], amax[2 * tile + 1])) / kFP8E4M3Max;
    const int32_t exponent = deepseek_v4::fp8::cast_to_ue8m0(scale);
    if (c % 64 == 0) cache[Page::scale_offset(slot) + tile] = exponent;
    if (kept[half]) {
      const float code = v[half] * deepseek_v4::fp8::inv_scale_ue8m0(exponent);
      row[remnant_rank(masks, c)] = __nv_fp8_e4m3(deepseek_v4::fp8::fp8_e4m3_clip(code)).__x;
    }
  }
}

/// \brief V4.1: prune and store finished (normed and rotated) bf16 rows, one warp per row.
template <int kKeep, uint32_t kPageBits, typename IndicesT>
__global__ void remnant_store_kernel(
    const bf16_t* __restrict__ input, uint8_t* __restrict__ cache, const IndicesT* __restrict__ indices, int64_t rows) {
  using Page = RemnantPage<kKeep, kPageBits>;
  const int lane = threadIdx.x % 32;
  const int64_t i = int64_t{blockIdx.x} * kRemnantStoreRows + threadIdx.x / 32;
  if (i >= rows) return;
  // Slot 0 pads several rows of a batch at once, so no row may write it.
  const int64_t slot = indices[i];
  if (slot <= 0) return;

  const uint16_t* x = reinterpret_cast<const uint16_t*>(input) + i * 512 + lane;
  uint32_t bits[16], magnitude[16], masks[16];
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    bits[g] = x[32 * g];
    magnitude[g] = bits[g] & 0x7fff;
  }
  remnant_select<kKeep, 15, true>(magnitude, masks);

  uint8_t* row = cache + Page::row_offset(slot);
  int before = 0;  // Kept coordinates in the tiles before this one.
#pragma unroll
  for (int tile = 0; tile < 8; ++tile) {
    // Like the V4 store, a scale covers every coordinate of its tile, kept or not.
    const uint32_t peak = __reduce_max_sync(0xffffffffu, max(magnitude[2 * tile], magnitude[2 * tile + 1]));
    const float scale = fmaxf(1e-4f, __uint_as_float(peak << 16)) / kFP8E4M3Max;
    const int32_t exponent = deepseek_v4::fp8::cast_to_ue8m0(scale);
    if (lane == tile) {
      reinterpret_cast<uint64_t*>(row + kKeep)[tile] = remnant_bitmap_word(masks, tile);
      cache[Page::scale_offset(slot) + tile] = exponent;
    }
    const float inverse = deepseek_v4::fp8::inv_scale_ue8m0(exponent);
#pragma unroll
    for (int g = 2 * tile; g < 2 * tile + 2; ++g) {
      if (masks[g] >> lane & 1) {
        const float code = __uint_as_float(bits[g] << 16) * inverse;
        row[before + __popc(masks[g] & ((uint32_t{1} << lane) - 1))] =
            __nv_fp8_e4m3(deepseek_v4::fp8::fp8_e4m3_clip(code)).__x;
      }
      before += __popc(masks[g]);
    }
  }
}

/// \brief V4: prune raw fp32 latents, RMSNorm what is left and store it, one block per row.
/// Rotating first would mix kept and pruned coordinates, so `positions` keeps each slot's RoPE
/// position and rows are rotated when they are expanded. Plans are used as in fused_norm_rope_v2.cuh.
template <int kKeep, uint32_t kPageBits, bool kIsDecode>
__global__ void remnant_norm_store_kernel(
    const float* __restrict__ input,
    const void* __restrict__ plans,
    const float* __restrict__ weight,
    const float eps,
    const int64_t* __restrict__ out_loc,
    uint8_t* __restrict__ cache,
    int32_t* __restrict__ positions,
    const uint32_t compress_ratio) {
  __shared__ uint64_t keys[512];
  __shared__ uint32_t masks[16];
  __shared__ float scratch[16];

  uint32_t seq_len;
  int64_t slot;
  if constexpr (kIsDecode) {
    seq_len = static_cast<const device::compress::DecodePlan*>(plans)[blockIdx.x].seq_len;
    if (seq_len % compress_ratio != 0) return;
    slot = out_loc[blockIdx.x];
  } else {
    const auto plan = static_cast<const device::compress::CompressPlan*>(plans)[blockIdx.x];
    if (plan.is_invalid()) return;
    seq_len = plan.seq_len;
    slot = out_loc[plan.ragged_id];
  }
  if (slot <= 0) return;

  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  if (tid == 0) positions[slot] = seq_len - compress_ratio;
  const float* x = input + int64_t{blockIdx.x} * 512;
  uint64_t key[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    // The higher coordinate wins a tie.
    key[half] = (uint64_t(__float_as_uint(x[c]) & 0x7fffffff) << 9) | c;
    keys[c] = key[half];
  }
  const uint64_t cutoff = remnant_cutoff<kKeep>(keys);
  const bool kept[2] = {key[0] >= cutoff, key[1] >= cutoff};
  float v[2] = {kept[0] ? x[tid] : 0.0f, kept[1] ? x[tid + 256] : 0.0f};

  float sum = v[0] * v[0] + v[1] * v[1];
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
  if (lane == 0) scratch[warp] = sum;
  __syncthreads();
  sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    sum += scratch[i];
  __syncthreads();  // Every thread has read the sums before `scratch` is reused.
  const float norm = rsqrtf(sum / 512 + eps);
#pragma unroll
  for (int half = 0; half < 2; ++half)
    v[half] = __bfloat162float(__float2bfloat16_rn(v[half] * norm * weight[tid + half * 256]));
  remnant_store_row<kKeep, kPageBits>(cache, slot, v, kept, masks, scratch);
}

/// \brief Eight E4M3 codes times the power of two of their ue8m0 scale, as bf16 with the low code first.
/// Exact, since a stored scale is at least 2^-22 and so every product is a normal bf16 or zero.
__device__ __forceinline__ uint4 remnant_bf16x8(uint2 codes, uint32_t scale) {
  const uint32_t factor_bits = (scale << 7) * 0x10001u;  // The scale byte is a bf16's exponent field.
  const __nv_bfloat162 factor = reinterpret_cast<const __nv_bfloat162&>(factor_bits);
  const uint32_t pairs[4] = {codes.x, codes.x >> 16, codes.y, codes.y >> 16};
  uint32_t out[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const __half2 half{__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pairs[k]), __NV_E4M3)};
    const float2 v = __half22float2(half);
    reinterpret_cast<__nv_bfloat162&>(out[k]) = __hmul2(__floats2bfloat162_rn(v.x, v.y), factor);
  }
  return uint4{out[0], out[1], out[2], out[3]};
}

/// \brief Four (real, imaginary) bf16 pairs times four complex values, rounded to bf16 once.
__device__ __forceinline__ uint4 remnant_rotate(uint4 values, const float2* freqs) {
  const uint32_t pairs[4] = {values.x, values.y, values.z, values.w};
  uint32_t out[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 v = {__uint_as_float(pairs[k] << 16), __uint_as_float(pairs[k] & 0xffff0000u)};
    const float2 f = freqs[k];
    reinterpret_cast<__nv_bfloat162&>(out[k]) = __floats2bfloat162_rn(v.x * f.x - v.y * f.y, v.x * f.y + v.y * f.x);
  }
  return uint4{out[0], out[1], out[2], out[3]};
}

/// \brief Expand rows into pages of the 584-byte V4 layout or, with kBf16, into consecutive bf16
/// rows, 32 rows per block. Thread 4 * row + part writes octets part, part + 4, ... of one row.
/// \param freqs With kRotate, the RoPE table: 32 interleaved complex values per position.
template <int kKeep, uint32_t kPageBits, bool kBf16, bool kRotate, typename IndicesT>
__global__ void remnant_expand_kernel(
    const uint8_t* __restrict__ cache,
    const IndicesT* __restrict__ indices,
    uint8_t* __restrict__ out,
    const float* __restrict__ freqs,
    const int32_t* __restrict__ positions,
    int64_t rows) {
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
  for (int v = part; v < Page::kRowBytes / 16; v += 4)
    reinterpret_cast<uint4*>(row)[v] = __ldg(src + v);
  const uint2 scales = __ldg(reinterpret_cast<const uint2*>(cache + Page::scale_offset(slot)));
  __syncwarp();
  if (i >= rows) return;

  uint8_t* data = out + (kBf16 ? i * 1024 : Dense::data_offset(i));
  int before = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint64_t word = reinterpret_cast<const uint64_t*>(row + kKeep)[j / 2];
    const int octet = 4 * (j % 2) + part;
    const int rank = before + __popcll(word & ~(~uint64_t{0} >> (8 * octet)));
    const uint2 codes = remnant_expand8<kKeep>(row, rank, uint32_t(word >> (56 - 8 * octet)) & 0xff);
    if (j % 2 == 1) before += __popcll(word);
    const int c = 32 * j + 8 * part;
    if (kBf16 || c >= 448) {
      const uint32_t scale = (j < 8 ? scales.x : scales.y) >> (8 * (j / 2 % 4)) & 0xff;
      uint4 values = remnant_bf16x8(codes, scale);
      if (kRotate && c >= 448)
        values = remnant_rotate(
            values, reinterpret_cast<const float2*>(freqs) + int64_t{positions[slot]} * 32 + (c - 448) / 2);
      *reinterpret_cast<uint4*>(data + (kBf16 ? 2 * c : 2 * c - 448)) = values;
    } else {
      *reinterpret_cast<uint2*>(data + c) = codes;
    }
  }
  if (!kBf16 && part == 0) *reinterpret_cast<uint2*>(out + Dense::scale_offset(i)) = scales;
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
    const int64_t rows = N.unwrap();
    LaunchKernel(
        static_cast<uint32_t>(div_ceil(rows, int64_t{kRemnantStoreRows})), 32 * kRemnantStoreRows, device.unwrap())(
        remnant_store_kernel<kKeep, kPageBits, IndicesT>,
        static_cast<const bf16_t*>(input.data_ptr()),
        static_cast<uint8_t*>(cache.data_ptr()),
        static_cast<const IndicesT*>(indices.data_ptr()),
        rows);
  }

  /// Prune, normalize and quantize raw fp32 latents into `cache`; see remnant_norm_store_kernel.
  static void norm_store(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView plan,
      tvm::ffi::TensorView weight,
      float eps,
      tvm::ffi::TensorView out_loc,
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView positions,
      bool is_decode,
      uint32_t compress_ratio) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, 512}).with_dtype<float>().with_device(device).verify(input);
    TensorMatcher({512}).with_dtype<float>().with_device(device).verify(weight);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(out_loc);
    match_cache(cache, device);
    TensorMatcher({cache.size(0) * int64_t{kPageSize}}).with_dtype<int32_t>().with_device(device).verify(positions);
    if (is_decode) {
      compress::verify_plan_d(plan, N, device);
    } else {
      compress::verify_plan_c(plan, N, device);
    }
    if (N.unwrap() == 0) return;
    const auto kernel = is_decode ? remnant_norm_store_kernel<kKeep, kPageBits, true>
                                  : remnant_norm_store_kernel<kKeep, kPageBits, false>;
    LaunchKernel(static_cast<uint32_t>(N.unwrap()), 256, device.unwrap())(
        kernel,
        static_cast<const float*>(input.data_ptr()),
        static_cast<const void*>(plan.data_ptr()),
        static_cast<const float*>(weight.data_ptr()),
        eps,
        static_cast<const int64_t*>(out_loc.data_ptr()),
        static_cast<uint8_t*>(cache.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()),
        compress_ratio);
  }

  /// Expand the rows at `indices` into consecutive slots of V4 pages. With a RoPE table, rotate the
  /// last 64 coordinates by `freqs[positions[slot]]`.
  static void to_pages(
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView out,
      tvm::ffi::Optional<tvm::ffi::TensorView> freqs,
      tvm::ffi::Optional<tvm::ffi::TensorView> positions) {
    host::TensorMatcher({-1, -1}).with_strides({kDensePageBytes, 1}).with_dtype<uint8_t>().verify(out);
    expand<false>(cache, indices, out, freqs, positions);
  }

  /// `to_pages` into consecutive bf16 rows.
  static void to_rows(
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView out,
      tvm::ffi::Optional<tvm::ffi::TensorView> freqs,
      tvm::ffi::Optional<tvm::ffi::TensorView> positions) {
    host::TensorMatcher({indices.size(0), 512}).with_dtype<bf16_t>().ensure_alignment(16).verify(out);
    expand<true>(cache, indices, out, freqs, positions);
  }

 private:
  template <bool kBf16>
  static void expand(
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView out,
      tvm::ffi::Optional<tvm::ffi::TensorView> freqs,
      tvm::ffi::Optional<tvm::ffi::TensorView> positions) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N}).with_dtype<IndicesT>().with_device(device).verify(indices);
    match_cache(cache, device);
    const bool rotate = freqs.has_value();
    if (rotate) {
      TensorMatcher({-1, 64}).with_dtype<float>().with_device(device).verify(freqs.value());
      TensorMatcher({cache.size(0) * int64_t{kPageSize}})
          .with_dtype<int32_t>()
          .with_device(device)
          .verify(positions.value());
    }
    const int64_t rows = N.unwrap();
    if (rows == 0) return;
    const auto kernel = rotate ? remnant_expand_kernel<kKeep, kPageBits, kBf16, true, IndicesT>
                               : remnant_expand_kernel<kKeep, kPageBits, kBf16, false, IndicesT>;
    LaunchKernel(static_cast<uint32_t>(div_ceil(rows, int64_t{32})), 128, device.unwrap())(
        kernel,
        static_cast<const uint8_t*>(cache.data_ptr()),
        static_cast<const IndicesT*>(indices.data_ptr()),
        static_cast<uint8_t*>(out.data_ptr()),
        rotate ? static_cast<const float*>(freqs.value().data_ptr()) : nullptr,
        rotate ? static_cast<const int32_t*>(positions.value().data_ptr()) : nullptr,
        rows);
  }

  static void match_cache(tvm::ffi::TensorView cache, host::SymbolicDevice& device) {
    host::TensorMatcher({-1, -1})
        .with_strides({kPageBytes, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(cache);
  }
};

}  // namespace sglang
