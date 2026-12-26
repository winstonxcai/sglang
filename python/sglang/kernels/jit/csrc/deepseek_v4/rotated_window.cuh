// Author: Winston Cai.
// Window (SWA) rows of a DeepSeek V4 rotation-mask layer. One cluster launch does
// the RMSNorm, RoPE on the tail, the 448 non-RoPE values times the decoder and the
// V4 FP8 row; a second kernel stores values a GEMM has already rotated.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>
#include <sgl_kernel/deepseek_v4/rotation_cluster.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace deepseek_v4::rotated_window {

namespace cluster = rotation_cluster;
using Layout = KVLayoutTraits<KVLayout::V4>;

constexpr int kDim = 512;
constexpr int kNope = cluster::kNope;
constexpr int kThreads = cluster::kThreads;
constexpr int kWarps = kThreads / 32;
constexpr int kTile = Layout::kTileSize;  // Values under one UE8M0 scale.
constexpr int kTiles = kNope / kTile;

struct Params {
  const bf16_t* rows;     // [tokens, 512], row_stride elements apart
  const bf16_t* weight;   // [512] RMSNorm weight
  const float* freqs;     // [positions, 64] (real, imag) pairs
  const void* positions;  // [tokens] int32 or int64
  const void* locations;  // [tokens] int32 or int64 window slots
  const float* decoder;   // [448, 448] D; a row stores its first 448 values @ D
  uint8_t* cache;         // [pages, page_bytes]
  int64_t tokens, row_stride, page_bytes, slots;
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

// A cluster of 16 blocks writes groups of `Tokens` rows, group g by cluster
// g % clusters. Block b multiplies each row's normed values at decoder rows
// 28b..28b+27 into partials of every output and pushes row r's to block r,
// which sums, quantizes and stores the row.
template <int Tokens>
__global__ __launch_bounds__(kThreads, 1) void store_rotated_window_rows_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) float slice[];  // [28, 448] decoder rows
  __shared__ float inputs[Tokens][cluster::kSliceRows];
  __shared__ __align__(16) float inbox[cluster::kBlocks][kNope];  // Partials of this block's row.
  __shared__ __align__(8) uint64_t loaded, gathered;
  __shared__ float factors[Tokens];
  __shared__ float peaks[kWarps];

  const int rank = static_cast<int>(cooperative_groups::this_cluster().block_rank());
  const int clusters = static_cast<int>(gridDim.x) / cluster::kBlocks;
  const int t = threadIdx.x, lane = t & 31, warp = t / 32;
  const int base = rank * cluster::kSliceRows;
  const int r_in = t / cluster::kSliceRows, k_in = t % cluster::kSliceRows;
  const int pair = t - kNope;

  if (t == 0) {
    device::ptx::mbar_init(&loaded, 1);
    device::ptx::mbar_init(&gathered, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Peers push only after this arrival, once the barriers above are initialized.
  cluster::cluster_arrive();
  if (t == 0 && rank < Tokens) device::ptx::mbar_arrive_expect_tx(&gathered, sizeof(inbox));
  if (warp == 0) cluster::load_slice(slice, p.decoder, kNope, rank, &loaded);
  // Weights only until here: with PDL the previous kernel may still be writing the rows.
  const float slice_weight = t < Tokens * cluster::kSliceRows ? __bfloat162float(p.weight[base + k_in]) : 0.f;
  const float2 tail_weight =
      pair >= 0 && pair < (kDim - kNope) / 2
          ? float2{__bfloat162float(p.weight[kNope + 2 * pair]), __bfloat162float(p.weight[kNope + 2 * pair + 1])}
          : float2{0.f, 0.f};
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  uint32_t phase = 0;
  for (int64_t first = static_cast<int64_t>(blockIdx.x / cluster::kBlocks) * Tokens; first < p.tokens;
       first += static_cast<int64_t>(clusters) * Tokens, phase ^= 1) {
    // Every row read is issued here, so the block waits on one round trip.
    const bool has_input = t < Tokens * cluster::kSliceRows && first + r_in < p.tokens;
    const float raw_input = has_input ? __bfloat162float(p.rows[(first + r_in) * p.row_stride + base + k_in]) : 0.f;
    const int64_t token = first + rank;
    const bool owns = rank < Tokens && token < p.tokens;
    const int64_t slot = owns ? index_at(p.locations, p.wide_locations, token) : -1;
    const bool tail = owns && pair >= 0 && pair < (kDim - kNope) / 2;
    const int64_t position = tail ? index_at(p.positions, p.wide_positions, token) : 0;
    const bf16_t* tail_values = p.rows + token * p.row_stride + kNope + 2 * pair;
    const float2 raw_tail =
        tail ? float2{__bfloat162float(tail_values[0]), __bfloat162float(tail_values[1])} : float2{0.f, 0.f};
    // Warp w finds row w's RMSNorm factor; rows may be strided, so loads stay scalar.
    if (warp < Tokens) {
      float sum = 0.f;
      if (first + warp < p.tokens) {
        const bf16_t* row = p.rows + (first + warp) * p.row_stride;
#pragma unroll
        for (int i = 0; i < kDim / 32; ++i) {
          const float x = __bfloat162float(row[lane + 32 * i]);
          sum = fmaf(x, x, sum);
        }
      }
#pragma unroll
      for (int offset = 16; offset; offset /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
      if (lane == 0) factors[warp] = device::math::rsqrt(sum / kDim + p.eps);
    }
    const float2 freq =
        tail ? reinterpret_cast<const float2*>(p.freqs + position * (kDim - kNope))[pair] : float2{0.f, 0.f};
    __syncthreads();
    // Rounded to BF16, as the two-launch path rounds its normed rows.
    if (t < Tokens * cluster::kSliceRows)
      inputs[r_in][k_in] =
          has_input ? __bfloat162float(__float2bfloat16_rn(raw_input * factors[r_in] * slice_weight)) : 0.f;
    // Read now: the next group rewrites factors once this block passes its next barrier.
    const float factor = owns ? factors[rank] : 0.f;
    __syncthreads();
    device::ptx::mbar_wait_parity(&loaded, 0);

    // The wait pairs with the last arrival: every row's block has emptied its inbox.
    if (t < kNope) {
      float4 sums[cluster::kPerThread<Tokens>];
      cluster::slice_partials<Tokens>(slice, inputs, sums);
      cluster::cluster_wait();
      cluster::push_partials<Tokens>(sums, inbox, &gathered, rank);
    } else {
      cluster::cluster_wait();
    }
    // Only a later group needs every inbox emptied before this block arrives.
    const bool more = first + static_cast<int64_t>(clusters) * Tokens < p.tokens;
    if (!more) cluster::cluster_arrive();

    if (rank < Tokens) device::ptx::mbar_wait_parity(&gathered, phase);
    const bool stores = slot >= 0 && slot < p.slots;
    const Row row = row_at(p.cache, stores ? slot : 0, p.page_bits, p.page_bytes);
    float value = 0.f;
    if (rank < Tokens && t < kNope) {
#pragma unroll
      for (int b = 0; b < cluster::kBlocks; ++b)
        value += inbox[b][t];
    }
    if (more) {
      __syncthreads();
      // The inbox is read; the next group's partials may land once this block arrives.
      if (t == 0 && rank < Tokens) device::ptx::mbar_arrive_expect_tx(&gathered, sizeof(inbox));
      cluster::cluster_arrive();
    }

    if (stores && tail) {
      const float real = __bfloat162float(__float2bfloat16_rn(raw_tail.x * factor * tail_weight.x));
      const float imag = __bfloat162float(__float2bfloat16_rn(raw_tail.y * factor * tail_weight.y));
      reinterpret_cast<bf16x2_t*>(row.data + kNope)[pair] =
          __floats2bfloat162_rn(real * freq.x - imag * freq.y, real * freq.y + imag * freq.x);
    }
    if (stores && t < kNope) {
      float peak = fabsf(value);
#pragma unroll
      for (int step = 16; step; step /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
      if (lane == 0) peaks[warp] = peak;
      // Only the 14 warps of the first 448 threads sync here.
      asm volatile("bar.sync 1, %0;" ::"n"(kNope) : "memory");
      peak = fmaxf(peaks[t / kTile * 2], peaks[t / kTile * 2 + 1]);
      const int32_t scale = fp8::cast_to_ue8m0(fmaxf(1e-4f, peak) / kFP8E4M3Max);
      const float inverse = fp8::inv_scale_ue8m0(scale);
      const float next = __shfl_down_sync(0xffffffffu, value, 1);
      // Pairs go through the stock pack, so the bytes match its rounding.
      if (!(t & 1)) reinterpret_cast<fp8x2_e4m3_t*>(row.data)[t / 2] = fp8::pack_fp8(value * inverse, next * inverse);
      if (!(t % kTile)) row.scale[t / kTile] = static_cast<uint8_t>(scale);
    }
  }
  cluster::cluster_wait();
}

// Rows a cluster writes per group: as few as keep every group's cluster on the GPU
// at once, up to 16; past 16 * clusters rows each cluster takes several groups.
template <int Tokens = 1>
void launch_rows(const Params& params, int64_t tokens, int clusters, DLDevice device) {
  if constexpr (Tokens < cluster::kBlocks) {
    if ((tokens + Tokens - 1) / Tokens > clusters) return launch_rows<Tokens * 2>(params, tokens, clusters, device);
  }
  const int64_t groups = std::min<int64_t>((tokens + Tokens - 1) / Tokens, clusters);
  const auto blocks = static_cast<uint32_t>(groups * cluster::kBlocks);
  host::LaunchKernel(blocks, kThreads, device, cluster::kSliceBytes)
      .enable_cluster(dim3{cluster::kBlocks, 1, 1})
      .enable_pdl()(cluster::prepared<store_rotated_window_rows_kernel<Tokens>>(), params);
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
      .tokens = N.unwrap(),
      .row_stride = rows.stride(0),
      .page_bytes = B.unwrap(),
      .slots = P.unwrap() * page_size,
      .page_bits = std::countr_zero(static_cast<uint64_t>(page_size)),
      .eps = static_cast<float>(eps),
      .wide_positions = position_dtype.is_type<int64_t>(),
      .wide_locations = location_dtype.is_type<int64_t>(),
  };
  const int clusters =
      window::cluster::resident_clusters<window::store_rotated_window_rows_kernel<window::cluster::kBlocks>>();
  window::launch_rows(params, N.unwrap(), clusters, device_.unwrap());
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
