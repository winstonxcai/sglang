// Author: Winston Cai.
// Rotation-mask writer of DeepSeek V4 packed C4 rows: the K largest biased
// features of a row, rescaled to the row's energy, as E4M3 with UE8M0 scales.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace sglang {
namespace deepseek_v4::packed_store {

constexpr int kDim = 512;
constexpr int kWords = 8;
constexpr float kEnergyEps = 1.0e-12f;  // ROTATION_ENERGY_EPS of the Torch reference.

struct Params {
  const float* rows;       // [rows, 512] latents, or features when encoder is null
  const float* encoder;    // [512, 512]; features = normalized row @ encoder
  const float* selection;  // [512] exp(score bias)
  const int32_t* plan;     // [rows, 4] compressor plan words
  const void* locations;   // [location_count] int32 or int64 destination slots
  uint8_t* values;         // [slots, keep] E4M3 bytes in coordinate order
  uint64_t* bitmap;        // [slots, 8], MSB-first per word
  uint8_t* scales;         // [slots, 8] UE8M0
  int64_t location_count, slots;
  float eps;
  int32_t keep;
  bool decode;
};

// Sum of one value per thread over the block's 512 threads, returned to all.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
  const int d = threadIdx.x;
#pragma unroll
  for (int offset = 16; offset; offset /= 2) value += __shfl_down_sync(0xffffffffu, value, offset);
  if ((d & 31) == 0) scratch[d / 32] = value;
  __syncthreads();
  if (d < 32) {
    float total = d < 16 ? scratch[d] : 0.f;
#pragma unroll
    for (int offset = 8; offset; offset /= 2) total += __shfl_down_sync(0xffffffffu, total, offset);
    if (d == 0) scratch[16] = total;
  }
  __syncthreads();
  const float total = scratch[16];
  __syncthreads();
  return total;
}

// Whether this thread's key is among the `keep` largest; every key is unique.
__device__ __forceinline__ bool among_largest(uint64_t key, int keep, uint64_t* sort) {
  const int d = threadIdx.x;
  sort[d] = key;
  __syncthreads();
  for (int span = 2; span <= kDim; span *= 2) {
    for (int step = span / 2; step > 0; step /= 2) {
      const int peer = d ^ step;
      if (peer > d) {
        const uint64_t a = sort[d], b = sort[peer];
        if ((a > b) == ((d & span) == 0)) {
          sort[d] = b;
          sort[peer] = a;
        }
      }
      __syncthreads();
    }
  }
  return key >= sort[kDim - keep];
}

// Writes the row's bitmap and returns the number of kept coordinates before this one.
__device__ __forceinline__ int compact_rank(bool kept, uint32_t* halves, uint64_t* bitmap) {
  const int d = threadIdx.x, warp = d / 32;
  const uint32_t bits = __ballot_sync(0xffffffffu, kept);
  if ((d & 31) == 0) halves[warp] = __brev(bits);
  __syncthreads();
  if (d < kWords) bitmap[d] = (static_cast<uint64_t>(halves[2 * d]) << 32) | halves[2 * d + 1];
  int rank = __popc(bits & ((1u << (d & 31)) - 1u));
  for (int i = 0; i < warp; ++i) rank += __popc(halves[i]);
  return rank;
}

// One block per row and one thread per coordinate. A row that the plan skips,
// or whose destination is out of range, writes nothing.
template <typename Location>
__global__ __launch_bounds__(kDim) void store_rotation_rows_kernel(const __grid_constant__ Params p) {
  const int64_t row = blockIdx.x;
  const int d = threadIdx.x;
  const int seq = p.plan[row * 4];
  const int64_t ragged = p.decode ? row : (p.plan[row * 4 + 1] & 0xffff);
  if (seq < 0 || (p.decode && (seq & 3)) || ragged >= p.location_count) return;
  const int64_t slot = static_cast<const Location*>(p.locations)[ragged];
  if (slot < 0 || slot >= p.slots) return;

  __shared__ uint64_t sort[kDim];
  __shared__ float scratch[kDim];
  __shared__ uint32_t halves[16];

  float feature = p.rows[row * kDim + d];
  if (p.encoder != nullptr) {
    const float mean = block_sum(feature * feature, scratch) / kDim;
    scratch[d] = feature * rsqrtf(mean + p.eps);
    __syncthreads();
    // Column d of the encoder: a warp reads 32 adjacent floats per input row.
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < kDim; j += 4) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sums[i] = fmaf(scratch[j + i], __ldg(p.encoder + static_cast<int64_t>(j + i) * kDim + d), sums[i]);
      }
    }
    feature = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    __syncthreads();
  }

  // Ties keep the lower coordinate, as the stable descending sort of the reference does.
  const float score = fabsf(feature) * p.selection[d];
  const uint64_t key = (static_cast<uint64_t>(__float_as_uint(score)) << 9) | static_cast<uint64_t>(kDim - 1 - d);
  const bool kept = among_largest(key, p.keep, sort);
  const int rank = compact_rank(kept, halves, p.bitmap + slot * kWords);

  const float energy = feature * feature;
  const float total = block_sum(energy, scratch);
  const float retained = block_sum(kept ? energy : 0.f, scratch);
  const float gain = sqrtf((total + kEnergyEps) / (retained + kEnergyEps));
  const float value = kept ? __bfloat162float(__float2bfloat16_rn(feature * gain)) : 0.f;

  scratch[d] = fabsf(value);
  __syncthreads();
  for (int step = 32; step > 0; step /= 2) {
    if ((d & 63) < step) scratch[d] = fmaxf(scratch[d], scratch[d + step]);
    __syncthreads();
  }
  const float scale = __fdiv_rn(fmaxf(scratch[d & ~63], 1.e-4f), 448.f);
  // ceil(log2(scale)); frexpf returns a mantissa in [0.5, 1).
  int exponent;
  const float mantissa = frexpf(scale, &exponent);
  exponent -= mantissa == .5f;
  if (!(d & 63)) p.scales[slot * kWords + d / 64] = static_cast<uint8_t>(exponent + 127);
  if (kept) p.values[slot * p.keep + rank] = __nv_fp8_e4m3(ldexpf(value, -exponent)).__x;
}

}  // namespace deepseek_v4::packed_store

/// \brief Write rotation-mask packed C4 rows into caller-owned planes.
///
/// A row keeps the `keep` coordinates with the largest |feature| * selection,
/// ties to the lower coordinate, scaled so the kept energy equals the row's.
/// \param rows float32 [rows, 512]: latents before RMSNorm when `encoder` is
///   given, else features.
/// \param encoder float32 [512, 512] or none; features = rmsnorm(row) @ encoder,
///   with the norm weight folded into its rows.
/// \param selection float32 [512], exp of the score bias.
/// \param eps RMSNorm epsilon; used only with `encoder`.
/// \param plan int32 [rows, 4] compressor plan words.
/// \param locations int32 or int64 [n] destination slots; negative skips a row.
/// \param decode Whether `plan` is a decode plan (one location per row).
/// \param values uint8 [pages, page_size, keep], keep in 64..448 step 64.
/// \param bitmap uint64 [pages, page_size, 8].
/// \param scales uint8 [pages, page_size, 8].
void store_rotation_rows(
    tvm::ffi::TensorView rows,
    tvm::ffi::Optional<tvm::ffi::TensorView> encoder,
    tvm::ffi::TensorView selection,
    double eps,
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

  TensorMatcher({N, store::kDim}).with_dtype<float>().with_device(device_).verify(rows);
  if (encoder.has_value()) {
    TensorMatcher({store::kDim, store::kDim}).with_dtype<float>().with_device(device_).verify(encoder.value());
  }
  TensorMatcher({store::kDim}).with_dtype<float>().with_device(device_).verify(selection);
  TensorMatcher({N, 4}).with_dtype<int32_t>().with_device(device_).verify(plan);
  TensorMatcher({L}).with_dtype<int32_t, int64_t>(location_dtype).with_device(device_).verify(locations);
  TensorMatcher({P, S, K}).with_dtype<uint8_t>().with_device(device_).verify(values);
  TensorMatcher({P, S, store::kWords}).with_dtype<uint64_t>().with_device(device_).verify(bitmap);
  TensorMatcher({P, S, store::kWords}).with_dtype<uint8_t>().with_device(device_).verify(scales);

  const int64_t keep = K.unwrap();
  RuntimeCheck(keep >= 64 && keep <= 448 && keep % 64 == 0, "keep must be a multiple of 64 in 64..448, got ", keep);
  RuntimeCheck(std::isfinite(eps) && eps > 0, "RMSNorm epsilon must be positive and finite");
  // A decode plan names one destination per row; a prefill plan indexes them.
  RuntimeCheck(
      decode ? L.unwrap() == N.unwrap() : L.unwrap() >= N.unwrap(),
      "decode needs exactly one location per row and prefill at least one, got ",
      L.unwrap(),
      " for ",
      N.unwrap(),
      " rows");

  const auto params = store::Params{
      .rows = static_cast<const float*>(rows.data_ptr()),
      .encoder = encoder.has_value() ? static_cast<const float*>(encoder.value().data_ptr()) : nullptr,
      .selection = static_cast<const float*>(selection.data_ptr()),
      .plan = static_cast<const int32_t*>(plan.data_ptr()),
      .locations = locations.data_ptr(),
      .values = static_cast<uint8_t*>(values.data_ptr()),
      .bitmap = static_cast<uint64_t*>(bitmap.data_ptr()),
      .scales = static_cast<uint8_t*>(scales.data_ptr()),
      .location_count = L.unwrap(),
      .slots = P.unwrap() * S.unwrap(),
      .eps = static_cast<float>(eps),
      .keep = static_cast<int32_t>(keep),
      .decode = decode,
  };
  if (N.unwrap() == 0) return;
  const auto blocks = static_cast<uint32_t>(N.unwrap());
  const auto device = device_.unwrap();
  if (location_dtype.is_type<int32_t>()) {
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int32_t>, params);
  } else {
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int64_t>, params);
  }
}

}  // namespace sglang
