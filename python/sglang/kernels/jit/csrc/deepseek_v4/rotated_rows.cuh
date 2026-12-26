// Author: Winston Cai.
// V4's ratio-4 rows under a trained rotation, on the pages of remnant_rows.cuh. A row's features are its
// normalized latent times an encoder; it keeps the largest `|feature| * selection`, scaled up to the full
// row's energy. Prefill computes the features with a GEMM first. A decode step does everything in one launch.
// V4.1's ratio-1 and ratio-2 rows arrive normalized and with RoPE applied, so they always take the GEMM.
#include <sgl_kernel/mbarrier.cuh>

#include <sgl_kernel/deepseek_v4/rotation_cluster.cuh>

#include "remnant_rows.cuh"
#include <cooperative_groups.h>

namespace sglang {

constexpr float kEnergyEps = 1e-12f;

__device__ __forceinline__ float energy_gain(float total, float retained) {
  return sqrtf((total + kEnergyEps) / (retained + kEnergyEps));
}

/// \brief Prune, rescale and store one row of features from its 256-thread block.
template <int kKeep, uint32_t kPageBits>
__device__ __forceinline__ void rotated_store_row(
    const float* __restrict__ x, const float* __restrict__ selection, uint8_t* __restrict__ cache, int64_t slot) {
  __shared__ uint64_t keys[512];
  __shared__ uint32_t masks[16];
  __shared__ float2 energies[8];
  __shared__ float amax[16];

  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  uint64_t key[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = tid + half * 256;
    // The lower coordinate wins a tie.
    key[half] = (uint64_t(__float_as_uint(fabsf(x[c]) * selection[c])) << 9) | (511 - c);
    keys[c] = key[half];
  }
  const uint64_t cutoff = remnant_cutoff<kKeep>(keys);
  const bool kept[2] = {key[0] >= cutoff, key[1] >= cutoff};

  float2 sum = {0.0f, 0.0f};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float energy = x[tid + half * 256] * x[tid + half * 256];
    sum.x += energy;
    if (kept[half]) sum.y += energy;
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    sum.x += __shfl_xor_sync(0xffffffffu, sum.x, step);
    sum.y += __shfl_xor_sync(0xffffffffu, sum.y, step);
  }
  if (lane == 0) energies[warp] = sum;
  __syncthreads();
  sum = {0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sum.x += energies[i].x;
    sum.y += energies[i].y;
  }
  const float gain = energy_gain(sum.x, sum.y);
  float v[2];
#pragma unroll
  for (int half = 0; half < 2; ++half)
    v[half] = kept[half] ? __bfloat162float(__float2bfloat16_rn(x[tid + half * 256] * gain)) : 0.0f;
  remnant_store_row<kKeep, kPageBits>(cache, slot, v, kept, masks, amax);
}

/// \brief V4 prefill: store the rows a GEMM has already encoded, one block per row.
template <int kKeep, uint32_t kPageBits>
__global__ void rotated_store_kernel(
    const float* __restrict__ features,
    const float* __restrict__ selection,
    const device::compress::CompressPlan* __restrict__ plans,
    const int64_t* __restrict__ out_loc,
    uint8_t* __restrict__ cache,
    int32_t* __restrict__ positions,
    const uint32_t compress_ratio) {
  const auto plan = plans[blockIdx.x];
  if (plan.is_invalid()) return;
  const int64_t slot = out_loc[plan.ragged_id];
  if (slot <= 0) return;
  if (threadIdx.x == 0) positions[slot] = plan.seq_len - compress_ratio;
  rotated_store_row<kKeep, kPageBits>(features + int64_t{blockIdx.x} * 512, selection, cache, slot);
}

/// \brief V4.1: store encoded rows at `slots`, one block per row.
template <int kKeep, uint32_t kPageBits>
__global__ void rotated_finished_kernel(
    const float* __restrict__ features,
    const float* __restrict__ selection,
    const int64_t* __restrict__ slots,
    uint8_t* __restrict__ cache) {
  // Slot 0 pads several rows of a batch at once, so no row may write it.
  const int64_t slot = slots[blockIdx.x];
  if (slot <= 0) return;
  rotated_store_row<kKeep, kPageBits>(features + int64_t{blockIdx.x} * 512, selection, cache, slot);
}

namespace rotated_decode {

namespace cluster = deepseek_v4::rotation_cluster;
constexpr int kDim = 512;
constexpr int kNope = cluster::kNope;

struct Params {
  const float* latents;    // [rows, 512] before RMSNorm
  const float* encoder;    // [512, 512]; features = normalized row @ encoder, diagonal past 448
  const float* selection;  // [512]
  const device::compress::DecodePlan* plans;
  const int64_t* out_loc;  // [rows]
  uint8_t* cache;
  int32_t* positions;
  int64_t rows;
  uint32_t compress_ratio;
  float eps;
};

/// \brief Whether this thread's score is among the block's `keep` largest; ties go to lower threads.
/// Finds the threshold a bit at a time and stops once exactly `keep` scores reach it.
__device__ __forceinline__ bool among_largest(uint32_t score, int keep, uint32_t* ties) {
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  uint32_t threshold = 0;
  for (int bit = 30; bit >= 0; --bit) {
    const uint32_t candidate = threshold | (1u << bit);
    const int count = __syncthreads_count(score >= candidate);
    if (count >= keep) threshold = candidate;
    if (count == keep) return score >= candidate;
  }
  const int need = keep - __syncthreads_count(score > threshold);
  const bool equal = score == threshold;
  const uint32_t equals = __ballot_sync(0xffffffffu, equal);
  if (lane == 0) ties[warp] = equals;
  __syncthreads();
  return score > threshold || (equal && remnant_rank(ties, tid) < need);
}

/// \brief A cluster of 16 blocks writes `kRows` rows. Block b multiplies encoder rows 28b..28b+27 into partial
/// features of every row and pushes row r's to block r, which sums them, then selects and packs the row.
template <int kRows, int kKeep, uint32_t kPageBits>
__global__ __launch_bounds__(kDim, 1) void encode_store_kernel(const __grid_constant__ Params p) {
  using Page = RemnantPage<kKeep, kPageBits>;
  extern __shared__ __align__(128) float slice[];  // [28, 448] encoder rows
  __shared__ float inputs[kRows][cluster::kSliceRows];
  __shared__ __align__(16) float inbox[cluster::kBlocks][kNope];  // Partials of this block's row.
  __shared__ __align__(8) uint64_t loaded, gathered;
  __shared__ float squares[16];
  __shared__ float2 energies[16];
  __shared__ float amax[16];
  __shared__ uint32_t masks[16];

  const int rank = static_cast<int>(cooperative_groups::this_cluster().block_rank());
  const int64_t first = int64_t{blockIdx.x / cluster::kBlocks} * kRows;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;

  if (tid == 0) {
    device::ptx::mbar_init(&loaded, 1);
    device::ptx::mbar_init(&gathered, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Peers push only after this arrival, once the barriers above are initialized.
  cluster::cluster_arrive();
  if (tid == 0 && rank < kRows) device::ptx::mbar_arrive_expect_tx(&gathered, sizeof(inbox));
  if (warp == 0) cluster::load_slice(slice, p.encoder, kDim, rank, &loaded);
  // Weights only until here: with PDL the previous kernel may still be writing the latents.
  const float selection = p.selection[tid];
  const float diagonal = tid >= kNope ? p.encoder[tid * (kDim + 1)] : 0.0f;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int64_t own = first + rank;
  const bool owns = rank < kRows && own < p.rows;
  const uint32_t seq_len = owns ? p.plans[own].seq_len : 0;
  const int64_t slot = owns && seq_len % p.compress_ratio == 0 ? p.out_loc[own] : 0;
  const float x = owns ? p.latents[own * kDim + tid] : 0.0f;
  if (tid < kRows * cluster::kSliceRows) {
    const int r = tid / cluster::kSliceRows, k = tid % cluster::kSliceRows;
    const int64_t row = first + r;
    inputs[r][k] = row < p.rows ? p.latents[row * kDim + rank * cluster::kSliceRows + k] : 0.0f;
  }
  float square = x * x;
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    square += __shfl_xor_sync(0xffffffffu, square, step);
  if (lane == 0) squares[warp] = square;
  __syncthreads();
  device::ptx::mbar_wait_parity(&loaded, 0);

  if (tid < kNope) {
    float4 sums[cluster::kPerThread<kRows>];
    cluster::slice_partials<kRows>(slice, inputs, sums);
    cluster::cluster_wait();
    cluster::push_partials<kRows>(sums, inbox, &gathered, rank);
  } else {
    cluster::cluster_wait();
  }
  // Every block stays until each row's block holds all of its partials.
  cluster::cluster_arrive();
  if (rank < kRows) device::ptx::mbar_wait_parity(&gathered, 0);

  // Slot 0 pads several rows of a batch at once, so no row may write it.
  if (slot > 0) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      total += squares[i];
    float feature = 0.0f;
    if (tid < kNope) {
#pragma unroll
      for (int b = 0; b < cluster::kBlocks; ++b)
        feature += inbox[b][tid];
    } else {
      feature = x * diagonal;
    }
    feature *= rsqrtf(total / kDim + p.eps);

    const bool kept = among_largest(__float_as_uint(fabsf(feature) * selection), kKeep, masks);
    const uint32_t bits = __ballot_sync(0xffffffffu, kept);
    float2 sum = {feature * feature, kept ? feature * feature : 0.0f};
    float peak = kept ? fabsf(feature) : 0.0f;
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
      sum.x += __shfl_xor_sync(0xffffffffu, sum.x, step);
      sum.y += __shfl_xor_sync(0xffffffffu, sum.y, step);
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    }
    __syncthreads();  // Every thread has counted its ties before `masks` is reused.
    if (lane == 0) {
      masks[warp] = bits;
      energies[warp] = sum;
      amax[warp] = peak;
    }
    __syncthreads();

    sum = {0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      sum.x += energies[i].x;
      sum.y += energies[i].y;
    }
    const float gain = energy_gain(sum.x, sum.y);
    const int tile = tid / 64;
    // Scaling and BF16 rounding are monotone, so this is the largest stored magnitude of the tile.
    peak = __bfloat162float(__float2bfloat16_rn(fmaxf(amax[2 * tile], amax[2 * tile + 1]) * gain));
    const int32_t exponent = deepseek_v4::fp8::cast_to_ue8m0(fmaxf(1e-4f, peak) / kFP8E4M3Max);
    uint8_t* row = p.cache + Page::row_offset(slot);
    if (tid == 0) p.positions[slot] = seq_len - p.compress_ratio;
    if (tid < 8) reinterpret_cast<uint64_t*>(row + kKeep)[tid] = remnant_bitmap_word(masks, tid);
    if (tid % 64 == 0) p.cache[Page::scale_offset(slot) + tile] = exponent;
    if (kept) {
      const float value = __bfloat162float(__float2bfloat16_rn(feature * gain));
      const float code = value * deepseek_v4::fp8::inv_scale_ue8m0(exponent);
      row[remnant_rank(masks, tid)] = __nv_fp8_e4m3(deepseek_v4::fp8::fp8_e4m3_clip(code)).__x;
    }
  }
  cluster::cluster_wait();
}

/// Rows a cluster writes: as few as keep every row's cluster on the GPU at once.
template <int kKeep, uint32_t kPageBits, int kRows = 1>
void launch(const Params& params, int clusters, DLDevice device) {
  if constexpr (kRows < cluster::kBlocks) {
    if (host::div_ceil(params.rows, int64_t{kRows}) > clusters)
      return launch<kKeep, kPageBits, kRows * 2>(params, clusters, device);
  }
  const auto blocks = static_cast<uint32_t>(host::div_ceil(params.rows, int64_t{kRows}) * cluster::kBlocks);
  host::LaunchKernel(blocks, kDim, device, cluster::kSliceBytes)
      .enable_cluster(dim3{cluster::kBlocks, 1, 1})
      .enable_pdl()(cluster::prepared<encode_store_kernel<kRows, kKeep, kPageBits>>(), params);
}

}  // namespace rotated_decode

template <int kKeep, uint32_t kPageSize>
struct RotatedRowsKernel {
  static_assert(std::has_single_bit(kPageSize) && kPageSize >= 2, "row data must start 16-byte aligned");
  static constexpr uint32_t kPageBits = std::countr_zero(kPageSize);
  static constexpr int64_t kPageBytes = RemnantPage<kKeep, kPageBits>::kPageBytes;

  /// Prune and quantize the encoded fp32 rows of a prefill chunk into `cache`.
  static void store(
      tvm::ffi::TensorView features,
      tvm::ffi::TensorView selection,
      tvm::ffi::TensorView plan,
      tvm::ffi::TensorView out_loc,
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView positions,
      uint32_t compress_ratio) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    match(features, selection, cache, N, device);
    match_positions(positions, cache, device);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(out_loc);
    const auto* plans = compress::verify_plan_c(plan, N, device);
    if (N.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>(N.unwrap()), 256, device.unwrap())(
        rotated_store_kernel<kKeep, kPageBits>,
        static_cast<const float*>(features.data_ptr()),
        static_cast<const float*>(selection.data_ptr()),
        plans,
        static_cast<const int64_t*>(out_loc.data_ptr()),
        static_cast<uint8_t*>(cache.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()),
        compress_ratio);
  }

  /// Prune and quantize encoded fp32 rows that carry their RoPE already, so no position is kept.
  static void store_finished(
      tvm::ffi::TensorView features,
      tvm::ffi::TensorView selection,
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView cache) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    match(features, selection, cache, N, device);
    TensorMatcher({N}).with_dtype<int64_t>().with_device(device).verify(slots);
    if (N.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>(N.unwrap()), 256, device.unwrap())(
        rotated_finished_kernel<kKeep, kPageBits>,
        static_cast<const float*>(features.data_ptr()),
        static_cast<const float*>(selection.data_ptr()),
        static_cast<const int64_t*>(slots.data_ptr()),
        static_cast<uint8_t*>(cache.data_ptr()));
  }

  /// Normalize, encode, prune and quantize the raw fp32 latents of a decode step into `cache`.
  static void encode_store(
      tvm::ffi::TensorView latents,
      tvm::ffi::TensorView encoder,
      float eps,
      tvm::ffi::TensorView selection,
      tvm::ffi::TensorView plan,
      tvm::ffi::TensorView out_loc,
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView positions,
      uint32_t compress_ratio) {
    using namespace host;
    namespace decode = rotated_decode;
    auto N = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    match(latents, selection, cache, N, device);
    match_positions(positions, cache, device);
    TensorMatcher({512, 512}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(encoder);
    TensorMatcher({N}).with_dtype<int64_t>().with_device(device).verify(out_loc);
    const auto params = decode::Params{
        .latents = static_cast<const float*>(latents.data_ptr()),
        .encoder = static_cast<const float*>(encoder.data_ptr()),
        .selection = static_cast<const float*>(selection.data_ptr()),
        .plans = compress::verify_plan_d(plan, N, device),
        .out_loc = static_cast<const int64_t*>(out_loc.data_ptr()),
        .cache = static_cast<uint8_t*>(cache.data_ptr()),
        .positions = static_cast<int32_t*>(positions.data_ptr()),
        .rows = N.unwrap(),
        .compress_ratio = compress_ratio,
        .eps = eps,
    };
    if (N.unwrap() == 0) return;
    constexpr int kMostRows = decode::cluster::kBlocks;
    const int clusters = decode::cluster::resident_clusters<decode::encode_store_kernel<kMostRows, kKeep, kPageBits>>();
    decode::launch<kKeep, kPageBits>(params, clusters, device.unwrap());
  }

 private:
  static void match(
      tvm::ffi::TensorView rows,
      tvm::ffi::TensorView selection,
      tvm::ffi::TensorView cache,
      host::SymbolicSize& N,
      host::SymbolicDevice& device) {
    using host::TensorMatcher;
    TensorMatcher({N, 512}).with_dtype<float>().with_device(device).verify(rows);
    TensorMatcher({512}).with_dtype<float>().with_device(device).verify(selection);
    TensorMatcher({-1, -1})
        .with_strides({kPageBytes, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(cache);
  }

  static void match_positions(
      tvm::ffi::TensorView positions, tvm::ffi::TensorView cache, host::SymbolicDevice& device) {
    using host::TensorMatcher;
    TensorMatcher({cache.size(0) * int64_t{kPageSize}}).with_dtype<int32_t>().with_device(device).verify(positions);
  }
};

}  // namespace sglang
