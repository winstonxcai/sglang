// Author: Winston Cai.
// Window (SWA) rows of a DeepSeek V4 rotation-mask layer. One launch does the
// RMSNorm, RoPE on the tail, the 448 non-RoPE values times the decoder and the
// V4 FP8 row; a second kernel stores values a GEMM has already rotated.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>
#include <sgl_kernel/deepseek_v4/rotation_tile.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace deepseek_v4::rotated_window {

using namespace rotation_tile;
using Layout = KVLayoutTraits<KVLayout::V4>;

constexpr int kWarps = kThreads / 32;
// A tile is the 64 values under one UE8M0 scale.
static_assert(kTile == Layout::kTileSize);

struct Params {
  const bf16_t* rows;     // [tokens, 512], row_stride elements apart
  const bf16_t* weight;   // [512] RMSNorm weight
  const float* freqs;     // [positions, 64] (real, imag) pairs
  const void* positions;  // [tokens] int32 or int64
  const void* locations;  // [tokens] int32 or int64 window slots
  const float* decoder;   // [448, 448] D; a row stores its first 448 values @ D
  uint8_t* cache;         // [pages, page_bytes]
  int64_t row_stride, page_bytes, slots;
  int32_t page_bits;
  float eps;
  bool wide_positions, wide_locations;
};

/// Rotated FP32 rows for the stock V4 quantization.
struct ValueParams {
  const float* values;    // [tokens, 512]; RoPE is already on the last 64
  const void* locations;  // [tokens] int32 or int64 window slots
  uint8_t* cache;         // [pages, page_bytes]
  int64_t page_bytes, slots;
  int32_t page_bits;
  bool wide_locations;
};

SGL_DEVICE int64_t index_at(const void* values, bool wide, int64_t i) {
  return wide ? static_cast<const int64_t*>(values)[i] : static_cast<const int32_t*>(values)[i];
}

struct Row {
  uint8_t* data;   // 448 E4M3 bytes, then 64 BF16 values
  uint8_t* scale;  // 7 UE8M0 bytes and a pad
};

SGL_DEVICE Row row_at(uint8_t* cache, int64_t slot, int32_t page_bits, int64_t page_bytes) {
  uint8_t* page = cache + (slot >> page_bits) * page_bytes;
  const int64_t offset = slot & ((int64_t{1} << page_bits) - 1);
  return {
      page + offset * Layout::kDataBytes,
      page + (Layout::kDataBytes << page_bits) + offset * Layout::kScaleBytes,
  };
}

// Block (token, tile): tiles 0..6 each write 64 rotated values and their scale,
// tile 7 writes the RoPE tail. A token without a slot writes nothing.
__global__ __launch_bounds__(kThreads) void store_rotated_window_rows_kernel(const __grid_constant__ Params p) {
  const int64_t token = blockIdx.x / (kTiles + 1);
  const int tile = blockIdx.x % (kTiles + 1);
  const int t = threadIdx.x;
  const int64_t slot = index_at(p.locations, p.wide_locations, token);
  if (slot < 0 || slot >= p.slots) return;

  __shared__ float normed[kDim];
  __shared__ float sums[kWarps];
  __shared__ float4 partial[kThreads];

  const float x = __bfloat162float(p.rows[token * p.row_stride + t]);
  float sum = x * x;
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if ((t & 31) == 0) sums[t / 32] = sum;
  __syncthreads();
  float total = sums[t & (kWarps - 1)];
#pragma unroll
  for (int offset = kWarps / 2; offset; offset /= 2)
    total += __shfl_down_sync(0xffffffffu, total, offset);
  total = __shfl_sync(0xffffffffu, total, 0);
  const float factor = device::math::rsqrt(total / kDim + p.eps);
  // Rounded to BF16 here, as the two-launch path rounds its normed rows.
  normed[t] = __bfloat162float(__float2bfloat16_rn(x * factor * __bfloat162float(p.weight[t])));
  __syncthreads();

  const Row row = row_at(p.cache, slot, p.page_bits, p.page_bytes);
  if (tile == kTiles) {
    if (t < (kDim - kNope) / 2) {
      const int64_t position = index_at(p.positions, p.wide_positions, token);
      const float2 freq = reinterpret_cast<const float2*>(p.freqs + position * (kDim - kNope))[t];
      const float real = normed[kNope + 2 * t], imag = normed[kNope + 2 * t + 1];
      reinterpret_cast<bf16x2_t*>(row.data + kNope)[t] =
          __floats2bfloat162_rn(real * freq.x - imag * freq.y, real * freq.y + imag * freq.x);
    }
    return;
  }

  // Threads 0..15 hold the tile's 64 values, which share one scale.
  const float4 value = tile_outputs(p.decoder, kNope, tile, normed, partial);
  float peak = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)), fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
  for (int step = 16; step; step /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
  if (t >= kQuads) return;
  const int32_t scale = fp8::cast_to_ue8m0(fmaxf(1e-4f, peak) / kFP8E4M3Max);
  const float inverse = fp8::inv_scale_ue8m0(scale);
  // Pairs go through the stock pack, so the bytes match its rounding.
  auto* codes = reinterpret_cast<fp8x2_e4m3_t*>(row.data) + (tile * kTile + 4 * t) / 2;
  codes[0] = fp8::pack_fp8(value.x * inverse, value.y * inverse);
  codes[1] = fp8::pack_fp8(value.z * inverse, value.w * inverse);
  if (t == 0) row.scale[tile] = static_cast<uint8_t>(scale);
}

// One block per token and two values per thread, quantized as the stock
// fused_store_flashmla_cache does. A token without a slot writes nothing.
__global__ __launch_bounds__(kDim / 2) void store_rotated_window_values_kernel(const __grid_constant__ ValueParams p) {
  const int64_t token = blockIdx.x;
  const int t = threadIdx.x, warp = t / 32;
  const int64_t slot = index_at(p.locations, p.wide_locations, token);
  if (slot < 0 || slot >= p.slots) return;
  const float2 pair = reinterpret_cast<const float2*>(p.values + token * kDim)[t];
  const Row row = row_at(p.cache, slot, p.page_bits, p.page_bytes);
  if (warp == kTiles) {
    reinterpret_cast<bf16x2_t*>(row.data + kNope)[t - kTiles * 32] = __float22bfloat162_rn(pair);
    return;
  }
  float peak = fmaxf(fabsf(pair.x), fabsf(pair.y));
#pragma unroll
  for (int step = 16; step; step /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
  const int32_t scale = fp8::cast_to_ue8m0(fmaxf(1e-4f, peak) / kFP8E4M3Max);
  const float inverse = fp8::inv_scale_ue8m0(scale);
  reinterpret_cast<fp8x2_e4m3_t*>(row.data)[t] = fp8::pack_fp8(pair.x * inverse, pair.y * inverse);
  if ((t & 31) == 0) row.scale[warp] = static_cast<uint8_t>(scale);
}

inline void check_pages(int64_t page_size, int64_t page_bytes) {
  using namespace host;
  RuntimeCheck(
      page_size > 0 && std::has_single_bit(static_cast<uint64_t>(page_size)), "page_size must be a power of 2");
  RuntimeCheck(page_bytes == kv_page_bytes<KVLayout::V4>(page_size), "cache pages do not hold ", page_size, " V4 rows");
}

}  // namespace deepseek_v4::rotated_window

/// \brief Write a rotation-mask layer's window rows into V4 FlashMLA pages.
///
/// Each row is RMSNorm-ed and rounded to BF16, its last 64 values rotated by
/// RoPE and stored as BF16, and its first 448 multiplied by the decoder and
/// stored as E4M3 with one UE8M0 scale per 64.
/// \param rows bfloat16 [tokens, 512]; rows may be strided.
/// \param weight bfloat16 [512] RMSNorm weight.
/// \param eps RMSNorm epsilon.
/// \param freqs float32 [positions, 64] RoPE (real, imag) pairs.
/// \param positions int32 or int64 [tokens] RoPE positions.
/// \param locations int32 or int64 [tokens] window slots; a negative slot skips its row.
/// \param decoder float32 [448, 448] D, 16-byte aligned; the first 448 values
///   are stored as `values @ D`.
/// \param cache uint8 [pages, page_bytes] V4 pages of `page_size` rows.
/// \param page_size Rows per page, a power of two.
void store_rotated_window_rows(
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView weight,
    double eps,
    tvm::ffi::TensorView freqs,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView locations,
    tvm::ffi::TensorView decoder,
    tvm::ffi::TensorView cache,
    int64_t page_size) {
  using namespace host;
  namespace window = deepseek_v4::rotated_window;

  auto N = SymbolicSize{"tokens"};
  auto P = SymbolicSize{"pages"};
  auto B = SymbolicSize{"page_bytes"};
  auto position_dtype = SymbolicDType{};
  auto location_dtype = SymbolicDType{};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({N, window::kDim}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(rows);
  TensorMatcher({window::kDim}).with_dtype<bf16_t>().with_device(device_).verify(weight);
  TensorMatcher({-1, window::kDim - window::kNope}).with_dtype<float>().with_device(device_).verify(freqs);
  TensorMatcher({N}).with_dtype<int32_t, int64_t>(position_dtype).with_device(device_).verify(positions);
  TensorMatcher({N}).with_dtype<int32_t, int64_t>(location_dtype).with_device(device_).verify(locations);
  TensorMatcher({window::kNope, window::kNope})
      .with_dtype<float>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(decoder);
  TensorMatcher({P, B}).with_dtype<uint8_t>().with_device(device_).verify(cache);

  window::check_pages(page_size, B.unwrap());
  RuntimeCheck(std::isfinite(eps) && eps > 0, "RMSNorm epsilon must be positive and finite");
  if (N.unwrap() == 0) return;

  const auto params = window::Params{
      .rows = static_cast<const bf16_t*>(rows.data_ptr()),
      .weight = static_cast<const bf16_t*>(weight.data_ptr()),
      .freqs = static_cast<const float*>(freqs.data_ptr()),
      .positions = positions.data_ptr(),
      .locations = locations.data_ptr(),
      .decoder = static_cast<const float*>(decoder.data_ptr()),
      .cache = static_cast<uint8_t*>(cache.data_ptr()),
      .row_stride = rows.stride(0),
      .page_bytes = B.unwrap(),
      .slots = P.unwrap() * page_size,
      .page_bits = std::countr_zero(static_cast<uint64_t>(page_size)),
      .eps = static_cast<float>(eps),
      .wide_positions = position_dtype.is_type<int64_t>(),
      .wide_locations = location_dtype.is_type<int64_t>(),
  };
  const auto blocks = static_cast<uint32_t>(N.unwrap() * (window::kTiles + 1));
  LaunchKernel(blocks, window::kThreads, device_.unwrap())(window::store_rotated_window_rows_kernel, params);
}

/// \brief Store rotated window values into V4 FlashMLA pages.
///
/// The first 448 values become E4M3 with one UE8M0 scale per 64 and the last
/// 64 BF16, as `fused_store_flashmla_cache` writes them.
/// \param values float32 [tokens, 512], rotated, with RoPE on the last 64.
/// \param locations int32 or int64 [tokens] window slots; a negative slot skips its row.
/// \param cache uint8 [pages, page_bytes] V4 pages of `page_size` rows.
/// \param page_size Rows per page, a power of two.
void store_rotated_window_values(
    tvm::ffi::TensorView values, tvm::ffi::TensorView locations, tvm::ffi::TensorView cache, int64_t page_size) {
  using namespace host;
  namespace window = deepseek_v4::rotated_window;

  auto N = SymbolicSize{"tokens"};
  auto P = SymbolicSize{"pages"};
  auto B = SymbolicSize{"page_bytes"};
  auto location_dtype = SymbolicDType{};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({N, window::kDim}).with_dtype<float>().with_device(device_).verify(values);
  TensorMatcher({N}).with_dtype<int32_t, int64_t>(location_dtype).with_device(device_).verify(locations);
  TensorMatcher({P, B}).with_dtype<uint8_t>().with_device(device_).verify(cache);
  window::check_pages(page_size, B.unwrap());
  if (N.unwrap() == 0) return;

  const auto params = window::ValueParams{
      .values = static_cast<const float*>(values.data_ptr()),
      .locations = locations.data_ptr(),
      .cache = static_cast<uint8_t*>(cache.data_ptr()),
      .page_bytes = B.unwrap(),
      .slots = P.unwrap() * page_size,
      .page_bits = std::countr_zero(static_cast<uint64_t>(page_size)),
      .wide_locations = location_dtype.is_type<int64_t>(),
  };
  const auto blocks = static_cast<uint32_t>(N.unwrap());
  LaunchKernel(blocks, window::kDim / 2, device_.unwrap())(window::store_rotated_window_values_kernel, params);
}

}  // namespace sglang
