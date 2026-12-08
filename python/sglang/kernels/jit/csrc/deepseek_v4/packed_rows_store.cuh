// Author: Winston Cai.
// Rotation-mask writer of DeepSeek V4 packed C4 rows: the K largest biased
// features of a row, rescaled to the row's energy, as E4M3 with UE8M0 scales.
// A decode step computes the features in a launch of its own.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/rotation_tile.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace deepseek_v4::packed_store {

namespace tile = rotation_tile;

constexpr int kDim = 512;
constexpr int kWords = 8;
constexpr float kEnergyEps = 1.0e-12f;  // ROTATION_ENERGY_EPS of the Torch reference.

struct Params {
  const float* features;   // [rows, 512]
  const float* selection;  // [512] exp(score bias)
  const int32_t* plan;     // [rows, 4] compressor plan words
  const void* locations;   // [location_count] int32 or int64 destination slots
  uint8_t* values;         // [slots, keep] E4M3 bytes in coordinate order
  uint64_t* bitmap;        // [slots, 8], MSB-first per word
  uint8_t* scales;         // [slots, 8] UE8M0
  int64_t location_count, slots;
  int32_t keep;
  bool decode;
};

struct FeatureParams {
  const float* rows;     // [rows, 512] latents before RMSNorm
  const float* encoder;  // [512, 512]; features = normalized row @ encoder, diagonal past 448
  const int32_t* plan;   // [rows, 4] decode plan words
  float* features;       // [rows, 512]
  float eps;
};

// Sum of one value per thread over the block's 512 threads, returned to all.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
  const int d = threadIdx.x;
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  if ((d & 31) == 0) scratch[d / 32] = value;
  __syncthreads();
  if (d < 32) {
    float total = d < 16 ? scratch[d] : 0.f;
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
      total += __shfl_down_sync(0xffffffffu, total, offset);
    if (d == 0) scratch[16] = total;
  }
  __syncthreads();
  const float total = scratch[16];
  __syncthreads();
  return total;
}

constexpr int kKeyBits = 41;  // A float score's 32 bits above a 9-bit coordinate.

// Whether this thread's key is among the `keep` largest; every key is unique.
// Builds the keep-th largest key a bit at a time, one block-wide count per bit.
__device__ __forceinline__ bool among_largest(uint64_t key, int keep) {
  uint64_t threshold = 0;
  for (int bit = kKeyBits - 1; bit >= 0; --bit) {
    const uint64_t candidate = threshold | (1ull << bit);
    if (__syncthreads_count(key >= candidate) >= keep) threshold = candidate;
  }
  return key >= threshold;
}

// Writes the row's bitmap and returns the number of kept coordinates before this one.
__device__ __forceinline__ int compact_rank(bool kept, uint32_t* halves, uint64_t* bitmap) {
  const int d = threadIdx.x, warp = d / 32;
  const uint32_t bits = __ballot_sync(0xffffffffu, kept);
  if ((d & 31) == 0) halves[warp] = __brev(bits);
  __syncthreads();
  if (d < kWords) bitmap[d] = (static_cast<uint64_t>(halves[2 * d]) << 32) | halves[2 * d + 1];
  int rank = __popc(bits & ((1u << (d & 31)) - 1u));
  for (int i = 0; i < warp; ++i)
    rank += __popc(halves[i]);
  return rank;
}

// Block (row, part): parts 0..6 each compute 64 features, part 7 scales the 64
// RoPE coordinates. A row the decode plan skips is left unwritten.
__global__ __launch_bounds__(kDim) void encode_rotation_rows_kernel(const __grid_constant__ FeatureParams p) {
  const int64_t row = blockIdx.x / (tile::kTiles + 1);
  const int part = blockIdx.x % (tile::kTiles + 1);
  const int d = threadIdx.x;
  const int seq = p.plan[row * 4];
  if (seq < 0 || (seq & 3)) return;

  __shared__ float normed[kDim];
  __shared__ float sums[17];  // block_sum: 16 warp sums and their total.
  __shared__ float4 partial[kDim];

  const float x = p.rows[row * kDim + d];
  const float mean = block_sum(x * x, sums) / kDim;
  normed[d] = x * rsqrtf(mean + p.eps);
  __syncthreads();
  float* features = p.features + row * kDim;
  if (part == tile::kTiles) {
    const int tail = tile::kNope + d;
    if (tail < kDim) features[tail] = normed[tail] * __ldg(p.encoder + static_cast<int64_t>(tail) * kDim + tail);
    return;
  }
  const float4 feature = tile::tile_outputs(p.encoder, kDim, part, normed, partial);
  if (d < tile::kQuads) {
    float* out = features + part * tile::kTile + 4 * d;
    out[0] = feature.x, out[1] = feature.y, out[2] = feature.z, out[3] = feature.w;
  }
}

// One block per row and one thread per coordinate. A row that the plan skips,
// or whose destination is out of range, writes nothing.
template <typename Location, int Stop = 0>
__global__ __launch_bounds__(kDim) void store_rotation_rows_kernel(const __grid_constant__ Params p) {
  const int64_t row = blockIdx.x;
  const int d = threadIdx.x;
  const int seq = p.plan[row * 4];
  const int64_t ragged = p.decode ? row : (p.plan[row * 4 + 1] & 0xffff);
  if (seq < 0 || (p.decode && (seq & 3)) || ragged >= p.location_count) return;
  const int64_t slot = static_cast<const Location*>(p.locations)[ragged];
  if (slot < 0 || slot >= p.slots) return;

  __shared__ float scratch[kDim];
  __shared__ uint32_t halves[16];

  const float feature = p.features[row * kDim + d];
  if constexpr (Stop == 1) {
    if (feature == 12345.f) p.values[0] = 1;
    return;
  }

  // Ties keep the lower coordinate, as the stable descending sort of the reference does.
  const float score = fabsf(feature) * p.selection[d];
  const uint64_t key = (static_cast<uint64_t>(__float_as_uint(score)) << 9) | static_cast<uint64_t>(kDim - 1 - d);
  const bool kept = among_largest(key, p.keep);
  if constexpr (Stop == 2) {
    if (kept && feature == 12345.f) p.values[0] = 1;
    return;
  }
  const int rank = compact_rank(kept, halves, p.bitmap + slot * kWords);

  const float energy = feature * feature;
  const float total = block_sum(energy, scratch);
  const float retained = block_sum(kept ? energy : 0.f, scratch);
  const float gain = sqrtf((total + kEnergyEps) / (retained + kEnergyEps));
  if constexpr (Stop == 3) {
    if (gain == 12345.f && rank == 7) p.values[0] = 1;
    return;
  }
  const float value = kept ? __bfloat162float(__float2bfloat16_rn(feature * gain)) : 0.f;

  // A 64-coordinate scale group is two warps: each takes its maximum, then the pair's.
  float maximum = fabsf(value);
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  if ((d & 31) == 0) scratch[d / 32] = maximum;
  __syncthreads();
  maximum = fmaxf(scratch[d / 64 * 2], scratch[d / 64 * 2 + 1]);
  const float scale = __fdiv_rn(fmaxf(maximum, 1.e-4f), 448.f);
  // ceil(log2(scale)); frexpf returns a mantissa in [0.5, 1).
  int exponent;
  const float mantissa = frexpf(scale, &exponent);
  exponent -= mantissa == .5f;
  if (!(d & 63)) p.scales[slot * kWords + d / 64] = static_cast<uint8_t>(exponent + 127);
  if (kept) p.values[slot * p.keep + rank] = __nv_fp8_e4m3(ldexpf(value, -exponent)).__x;
}

}  // namespace deepseek_v4::packed_store

/// \brief Features of a decode step's latent rows under a rotation mask.
///
/// features = rmsnorm(row) @ encoder for each row whose sequence length (plan
/// word 0) is a non-negative multiple of 4. `store_rotation_rows` skips the
/// other rows, whose features stay unwritten.
/// \param rows float32 [rows, 512] latents before RMSNorm.
/// \param encoder float32 [512, 512], 16-byte aligned, with the norm weight
///   folded into its rows. The 64 RoPE coordinates must be diagonal: only the
///   leading [448, 448] block and that diagonal are read.
/// \param eps RMSNorm epsilon.
/// \param plan int32 [rows, 4] decode plan words.
/// \param features float32 [rows, 512] output.
void encode_rotation_rows(
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView encoder,
    double eps,
    tvm::ffi::TensorView plan,
    tvm::ffi::TensorView features) {
  using namespace host;
  namespace store = deepseek_v4::packed_store;

  auto N = SymbolicSize{"rows"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({N, store::kDim}).with_dtype<float>().with_device(device_).verify(rows);
  TensorMatcher({store::kDim, store::kDim})
      .with_dtype<float>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(encoder);
  TensorMatcher({N, 4}).with_dtype<int32_t>().with_device(device_).verify(plan);
  TensorMatcher({N, store::kDim}).with_dtype<float>().with_device(device_).verify(features);
  RuntimeCheck(std::isfinite(eps) && eps > 0, "RMSNorm epsilon must be positive and finite");
  if (N.unwrap() == 0) return;

  const auto params = store::FeatureParams{
      .rows = static_cast<const float*>(rows.data_ptr()),
      .encoder = static_cast<const float*>(encoder.data_ptr()),
      .plan = static_cast<const int32_t*>(plan.data_ptr()),
      .features = static_cast<float*>(features.data_ptr()),
      .eps = static_cast<float>(eps),
  };
  const auto blocks = static_cast<uint32_t>(N.unwrap() * (store::tile::kTiles + 1));
  LaunchKernel(blocks, store::kDim, device_.unwrap())(store::encode_rotation_rows_kernel, params);
}

/// \brief Write rotation-mask packed C4 rows into caller-owned planes.
///
/// A row keeps the `keep` coordinates with the largest |feature| * selection,
/// ties to the lower coordinate, scaled so the kept energy equals the row's.
/// \param features float32 [rows, 512].
/// \param selection float32 [512], exp of the score bias.
/// \param plan int32 [rows, 4] compressor plan words.
/// \param locations int32 or int64 [n] destination slots; negative skips a row.
/// \param decode Whether `plan` is a decode plan (one location per row).
/// \param values uint8 [pages, page_size, keep], keep in 64..448 step 64.
/// \param bitmap uint64 [pages, page_size, 8].
/// \param scales uint8 [pages, page_size, 8].
void store_rotation_rows(
    tvm::ffi::TensorView features,
    tvm::ffi::TensorView selection,
    tvm::ffi::TensorView plan,
    tvm::ffi::TensorView locations,
    bool decode,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView bitmap,
    tvm::ffi::TensorView scales) {
  using namespace host;
  namespace store = deepseek_v4::packed_store;

  auto N = SymbolicSize{"rows"};
  auto L = SymbolicSize{"locations"};
  auto P = SymbolicSize{"pages"};
  auto S = SymbolicSize{"page_size"};
  auto K = SymbolicSize{"keep"};
  auto location_dtype = SymbolicDType{};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({N, store::kDim}).with_dtype<float>().with_device(device_).verify(features);
  TensorMatcher({store::kDim}).with_dtype<float>().with_device(device_).verify(selection);
  TensorMatcher({N, 4}).with_dtype<int32_t>().with_device(device_).verify(plan);
  TensorMatcher({L}).with_dtype<int32_t, int64_t>(location_dtype).with_device(device_).verify(locations);
  TensorMatcher({P, S, K}).with_dtype<uint8_t>().with_device(device_).verify(values);
  TensorMatcher({P, S, store::kWords}).with_dtype<uint64_t>().with_device(device_).verify(bitmap);
  TensorMatcher({P, S, store::kWords}).with_dtype<uint8_t>().with_device(device_).verify(scales);

  const int64_t keep = K.unwrap();
  RuntimeCheck(keep >= 64 && keep <= 448 && keep % 64 == 0, "keep must be a multiple of 64 in 64..448, got ", keep);
  // A decode plan names one destination per row; a prefill plan indexes them.
  RuntimeCheck(
      decode ? L.unwrap() == N.unwrap() : L.unwrap() >= N.unwrap(),
      "decode needs exactly one location per row and prefill at least one, got ",
      L.unwrap(),
      " for ",
      N.unwrap(),
      " rows");

  const auto params = store::Params{
      .features = static_cast<const float*>(features.data_ptr()),
      .selection = static_cast<const float*>(selection.data_ptr()),
      .plan = static_cast<const int32_t*>(plan.data_ptr()),
      .locations = locations.data_ptr(),
      .values = static_cast<uint8_t*>(values.data_ptr()),
      .bitmap = static_cast<uint64_t*>(bitmap.data_ptr()),
      .scales = static_cast<uint8_t*>(scales.data_ptr()),
      .location_count = L.unwrap(),
      .slots = P.unwrap() * S.unwrap(),
      .keep = static_cast<int32_t>(keep),
      .decode = decode,
  };
  if (N.unwrap() == 0) return;
  const auto blocks = static_cast<uint32_t>(N.unwrap());
  const auto device = device_.unwrap();
  if (location_dtype.is_type<int32_t>()) {
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int32_t>, params);
  } else {
    // Scratch ablation: each stage alone, then the full write.
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int64_t, 1>, params);
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int64_t, 2>, params);
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int64_t, 3>, params);
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int64_t>, params);
  }
}

}  // namespace sglang
