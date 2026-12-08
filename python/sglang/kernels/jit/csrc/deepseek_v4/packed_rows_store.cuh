// Author: Winston Cai.
// Rotation-mask writer of DeepSeek V4 packed C4 rows: the K largest biased
// features of a row, rescaled to the row's energy, as E4M3 with UE8M0 scales.
// A decode step computes, selects and packs in one cluster launch.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/rotation_tile.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cooperative_groups.h>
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
template <typename Location>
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

  // Ties keep the lower coordinate, as the stable descending sort of the reference does.
  const float score = fabsf(feature) * p.selection[d];
  const uint64_t key = (static_cast<uint64_t>(__float_as_uint(score)) << 9) | static_cast<uint64_t>(kDim - 1 - d);
  const bool kept = among_largest(key, p.keep);
  const int rank = compact_rank(kept, halves, p.bitmap + slot * kWords);

  const float energy = feature * feature;
  const float total = block_sum(energy, scratch);
  const float retained = block_sum(kept ? energy : 0.f, scratch);
  const float gain = sqrtf((total + kEnergyEps) / (retained + kEnergyEps));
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

// ===== Fused decode write: features, selection and packing in one launch =====

// A cluster's blocks split the 448 encoder rows; each reads one contiguous slice.
constexpr int kClusterBlocks = 16;
constexpr int kSliceRows = tile::kNope / kClusterBlocks;
constexpr int kSliceQuads = tile::kNope / 4;
constexpr int kRowGroups = 4;
constexpr uint32_t kSliceBytes = kSliceRows * tile::kNope * sizeof(float);
static_assert(kSliceRows * kClusterBlocks == tile::kNope && kSliceQuads * kRowGroups <= kDim);

struct FusedParams {
  const float* rows;       // [rows, 512] latents before RMSNorm
  const float* encoder;    // [512, 512] as in FeatureParams
  const float* selection;  // [512] exp(score bias)
  const int32_t* plan;     // [rows, 4] decode plan words
  const void* locations;   // [rows] int32 or int64 destination slots
  uint8_t* values;
  uint64_t* bitmap;
  uint8_t* scales;
  int64_t row_count, slots;
  int32_t keep;
  float eps;
};

struct SelectScratch {
  uint32_t histogram[2][256];
  uint32_t pick[2];  // The chosen digit and how many keys of it to keep.
  uint32_t ties[16];
};

// Whether this thread's score is among the `keep` largest, ties to the lower
// coordinate. Four 8-bit radix rounds; histogram[0] must be zero on entry.
__device__ __forceinline__ bool radix_among_largest(uint32_t score, int keep, SelectScratch& s) {
  const int d = threadIdx.x, lane = d & 31, warp = d / 32;
  uint32_t prefix = 0, need = keep;
#pragma unroll
  for (int round = 0; round < 4; ++round) {
    const int shift = 24 - 8 * round;
    uint32_t* histogram = s.histogram[round & 1];
    const bool active = round == 0 || (score >> (shift + 8)) == (prefix >> (shift + 8));
    const uint32_t digit = (score >> shift) & 255u;
    const uint32_t peers = __match_any_sync(0xffffffffu, active ? digit : 256u);
    if (active && lane == __ffs(peers) - 1) atomicAdd(histogram + digit, __popc(peers));
    // The other buffer was last read before the previous round's second barrier.
    if (d < 256) s.histogram[(round + 1) & 1][d] = 0;
    __syncthreads();
    if (warp == 0) {
      uint32_t counts[8], total = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        total += counts[j] = histogram[255 - 8 * lane - j];
      uint32_t above = total;
#pragma unroll
      for (int offset = 1; offset < 32; offset *= 2) {
        const uint32_t before = __shfl_up_sync(0xffffffffu, above, offset);
        if (lane >= offset) above += before;
      }
      above -= total;
      if (above < need && above + total >= need) {
        bool found = false;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (!found && above + counts[j] >= need) {
            s.pick[0] = 255 - 8 * lane - j, s.pick[1] = need - above, found = true;
          }
          above += counts[j];
        }
      }
    }
    __syncthreads();
    prefix |= s.pick[0] << shift;
    need = s.pick[1];
  }
  const bool equal = score == prefix;
  const uint32_t equals = __ballot_sync(0xffffffffu, equal);
  if (lane == 0) s.ties[warp] = __popc(equals);
  __syncthreads();
  uint32_t tie = __popc(equals & ((1u << lane) - 1u));
  for (int i = 0; i < warp; ++i)
    tie += s.ties[i];
  return score > prefix || (equal && tie < need);
}

// As among_largest over the 31 bits of a non-negative float score, then ties to the lower coordinate.
__device__ __forceinline__ bool score_among_largest(uint32_t score, int keep, uint32_t* ties) {
  const int d = threadIdx.x, lane = d & 31, warp = d / 32;
  uint32_t threshold = 0;
  for (int bit = 30; bit >= 0; --bit) {
    const uint32_t candidate = threshold | (1u << bit);
    if (__syncthreads_count(score >= candidate) >= keep) threshold = candidate;
  }
  const int need = keep - __syncthreads_count(score > threshold);
  const bool equal = score == threshold;
  const uint32_t equals = __ballot_sync(0xffffffffu, equal);
  if (lane == 0) ties[warp] = __popc(equals);
  __syncthreads();
  int tie = __popc(equals & ((1u << lane) - 1u));
  for (int i = 0; i < warp; ++i)
    tie += ties[i];
  return score > threshold || (equal && tie < need);
}

// Relaxed: a release here costs a full memory barrier, and nothing it would order is read across blocks.
__device__ __forceinline__ void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void bulk_load(void* destination, const void* source, uint32_t bytes, uint64_t* barrier) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          device::ptx::to_shared(destination)),
      "l"(source),
      "r"(bytes),
      "r"(device::ptx::to_shared(barrier))
      : "memory");
}

__device__ __forceinline__ uint32_t peer_address(const void* local, int rank) {
  uint32_t address;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(address) : "r"(device::ptx::to_shared(local)), "r"(rank));
  return address;
}

// Stores four floats into a peer's shared memory and credits the peer's barrier with their bytes.
__device__ __forceinline__ void push(uint32_t destination, float4 value, uint32_t barrier) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(destination),
      "f"(value.x),
      "f"(value.y),
      "f"(value.z),
      "f"(value.w),
      "r"(barrier)
      : "memory");
}

// A cluster of 16 blocks writes `Rows` decode rows. Block b multiplies encoder
// rows 28b..28b+27 into partial features of every row and pushes row r's to block
// r, which sums them and packs the row as store_rotation_rows_kernel does.
template <int Rows, typename Location>
__global__ __launch_bounds__(kDim, 1) void encode_store_rotation_rows_kernel(const __grid_constant__ FusedParams p) {
  extern __shared__ __align__(128) float slice[];  // [kSliceRows, 448] encoder rows
  __shared__ float inputs[Rows][kSliceRows];
  __shared__ __align__(16) float inbox[kClusterBlocks][tile::kNope];  // Partials of this block's row.
  __shared__ __align__(8) uint64_t loaded, gathered;
  __shared__ float squares[16];
  __shared__ SelectScratch select;
  __shared__ float2 energies[16];
  __shared__ uint32_t halves[16];
  __shared__ float maxima[16];

  const int rank = static_cast<int>(cooperative_groups::this_cluster().block_rank());
  const int64_t first = static_cast<int64_t>(blockIdx.x / kClusterBlocks) * Rows;
  const int d = threadIdx.x, lane = d & 31, warp = d / 32;
  const int base = rank * kSliceRows;

  if (d == 0) {
    device::ptx::mbar_init(&loaded, 1);
    device::ptx::mbar_init(&gathered, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Peers push only after this arrival, once the barriers above are initialized.
  cluster_arrive();
  if (d == 0) {
    device::ptx::mbar_arrive_expect_tx(&loaded, kSliceBytes);
    if (rank < Rows) device::ptx::mbar_arrive_expect_tx(&gathered, sizeof(inbox));
  }
  __syncwarp();
  if (d < kSliceRows) {
    bulk_load(slice + d * tile::kNope, p.encoder + static_cast<int64_t>(base + d) * kDim, tile::kNope * 4, &loaded);
  }
  // Weights only until here: with PDL the previous kernel may still be writing the rows.
  const float bias = p.selection[d];
  const float diagonal = d >= tile::kNope ? __ldg(p.encoder + static_cast<int64_t>(d) * kDim + d) : 0.f;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // The next write may start loading its own weights; it waits for this grid before reading rows.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int64_t own = first + rank;
  const bool owns = rank < Rows && own < p.row_count;
  const int seq = owns ? p.plan[own * 4] : -1;
  const int64_t slot = seq >= 0 && !(seq & 3) ? static_cast<int64_t>(static_cast<const Location*>(p.locations)[own]) : -1;
  const float x = owns ? p.rows[own * kDim + d] : 0.f;
  if (d < Rows * kSliceRows) {
    const int r = d / kSliceRows;
    const int64_t row = first + r;
    inputs[r][d % kSliceRows] = row < p.row_count ? p.rows[row * kDim + base + d % kSliceRows] : 0.f;
  }
  float square = x * x;
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    square += __shfl_xor_sync(0xffffffffu, square, offset);
  if (lane == 0) squares[warp] = square;
  if (d < 256) select.histogram[0][d] = 0;
  __syncthreads();
  device::ptx::mbar_wait_parity(&loaded, 0);

  if (d < kSliceQuads * kRowGroups) {
    constexpr int kPerThread = (Rows + kRowGroups - 1) / kRowGroups;
    const int quad = d % kSliceQuads, group = d / kSliceQuads;
    float4 sums[kPerThread];
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
      sums[i] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kSliceRows; ++k) {
      const float4 w = reinterpret_cast<const float4*>(slice)[k * kSliceQuads + quad];
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) {
        const int r = group + i * kRowGroups;
        if (r < Rows) {
          const float value = inputs[r][k];
          sums[i].x = fmaf(value, w.x, sums[i].x);
          sums[i].y = fmaf(value, w.y, sums[i].y);
          sums[i].z = fmaf(value, w.z, sums[i].z);
          sums[i].w = fmaf(value, w.w, sums[i].w);
        }
      }
    }
    cluster_wait();
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int r = group + i * kRowGroups;
      if (r < Rows) push(peer_address(&inbox[rank][4 * quad], r), sums[i], peer_address(&gathered, r));
    }
  } else {
    cluster_wait();
  }
  // Every block stays until each row's block holds all of its partials.
  cluster_arrive();

  if (rank < Rows) device::ptx::mbar_wait_parity(&gathered, 0);
  float feature = 0.f;
  if (owns) {
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      total += squares[i];
    const float scale = rsqrtf(total / kDim + p.eps);
    if (d < tile::kNope) {
      float sum = 0.f;
#pragma unroll
      for (int b = 0; b < kClusterBlocks; ++b)
        sum += inbox[b][d];
      feature = sum * scale;
    } else {
      feature = x * scale * diagonal;
    }
  }

  if (slot >= 0 && slot < p.slots) {
    const float score = fabsf(feature) * bias;
    const bool kept = score_among_largest(__float_as_uint(score), p.keep, select.ties);

    const uint32_t bits = __ballot_sync(0xffffffffu, kept);
    const float energy = feature * feature;
    float2 sums = {energy, kept ? energy : 0.f};
#pragma unroll
    for (int offset = 16; offset; offset /= 2) {
      sums.x += __shfl_down_sync(0xffffffffu, sums.x, offset);
      sums.y += __shfl_down_sync(0xffffffffu, sums.y, offset);
    }
    if (lane == 0) halves[warp] = __brev(bits), energies[warp] = sums;
    __syncthreads();
    if (d < kWords) p.bitmap[slot * kWords + d] = (static_cast<uint64_t>(halves[2 * d]) << 32) | halves[2 * d + 1];
    int rank_in_row = __popc(bits & ((1u << lane) - 1u));
    float total = 0.f, retained = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i < warp) rank_in_row += __popc(halves[i]);
      total += energies[i].x, retained += energies[i].y;
    }
    const float gain = sqrtf((total + kEnergyEps) / (retained + kEnergyEps));
    const float value = kept ? __bfloat162float(__float2bfloat16_rn(feature * gain)) : 0.f;

    float maximum = fabsf(value);
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    if (lane == 0) maxima[warp] = maximum;
    __syncthreads();
    maximum = fmaxf(maxima[d / 64 * 2], maxima[d / 64 * 2 + 1]);
    const float group_scale = __fdiv_rn(fmaxf(maximum, 1.e-4f), 448.f);
    int exponent;
    const float mantissa = frexpf(group_scale, &exponent);
    exponent -= mantissa == .5f;
    if (!(d & 63)) p.scales[slot * kWords + d / 64] = static_cast<uint8_t>(exponent + 127);
    if (kept) p.values[slot * p.keep + rank_in_row] = __nv_fp8_e4m3(ldexpf(value, -exponent)).__x;
  }
  cluster_wait();
}

template <int Rows, typename Location>
auto prepared_kernel() {
  const auto kernel = encode_store_rotation_rows_kernel<Rows, Location>;
  [[maybe_unused]] static const bool ready = [kernel] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSliceBytes));
    return true;
  }();
  return kernel;
}

// Clusters of 16 the GPU holds at once; fewer than SMs / 16 where a GPC is short of 16 SMs.
template <typename Location>
int resident_clusters() {
  static const int clusters = [] {
    cudaLaunchAttribute attribute = {};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {kClusterBlocks, 1, 1};
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3{kClusterBlocks, 1, 1};
    config.blockDim = dim3{kDim, 1, 1};
    config.dynamicSmemBytes = kSliceBytes;
    config.attrs = &attribute;
    config.numAttrs = 1;
    int count = 0;
    host::RuntimeDeviceCheck(cudaOccupancyMaxActiveClusters(&count, prepared_kernel<16, Location>(), &config));
    return std::max(count, 1);
  }();
  return clusters;
}

// Rows a cluster writes: as few as keep every row's cluster on the GPU at once.
template <typename Location, int Rows = 1>
void launch_encode_store(const FusedParams& params, int64_t rows, int clusters, DLDevice device) {
  if constexpr (Rows < 16) {
    if ((rows + Rows - 1) / Rows > clusters) return launch_encode_store<Location, Rows * 2>(params, rows, clusters, device);
  }
  const auto blocks = static_cast<uint32_t>((rows + Rows - 1) / Rows * kClusterBlocks);
  host::LaunchKernel(blocks, kDim, device, kSliceBytes)
      .enable_cluster(dim3{kClusterBlocks, 1, 1})
      .enable_pdl()(prepared_kernel<Rows, Location>(), params);
}

}  // namespace deepseek_v4::packed_store

/// \brief Write a decode step's rotation-mask packed C4 rows from their latents in one launch.
///
/// Computes the features of `encode_rotation_rows` and stores them as
/// `store_rotation_rows` does, with a cluster of 16 blocks per group of rows.
/// Arguments are as in those two functions, with one location per row.
void encode_store_rotation_rows(
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView encoder,
    double eps,
    tvm::ffi::TensorView selection,
    tvm::ffi::TensorView plan,
    tvm::ffi::TensorView locations,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView bitmap,
    tvm::ffi::TensorView scales) {
  using namespace host;
  namespace store = deepseek_v4::packed_store;

  auto N = SymbolicSize{"rows"};
  auto P = SymbolicSize{"pages"};
  auto S = SymbolicSize{"page_size"};
  auto K = SymbolicSize{"keep"};
  auto location_dtype = SymbolicDType{};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({N, store::kDim}).with_dtype<float>().with_device(device_).verify(rows);
  TensorMatcher({store::kDim, store::kDim})
      .with_dtype<float>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(encoder);
  TensorMatcher({store::kDim}).with_dtype<float>().with_device(device_).verify(selection);
  TensorMatcher({N, 4}).with_dtype<int32_t>().with_device(device_).verify(plan);
  TensorMatcher({N}).with_dtype<int32_t, int64_t>(location_dtype).with_device(device_).verify(locations);
  TensorMatcher({P, S, K}).with_dtype<uint8_t>().with_device(device_).verify(values);
  TensorMatcher({P, S, store::kWords}).with_dtype<uint64_t>().with_device(device_).verify(bitmap);
  TensorMatcher({P, S, store::kWords}).with_dtype<uint8_t>().with_device(device_).verify(scales);
  RuntimeCheck(std::isfinite(eps) && eps > 0, "RMSNorm epsilon must be positive and finite");
  const int64_t keep = K.unwrap();
  RuntimeCheck(keep >= 64 && keep <= 448 && keep % 64 == 0, "keep must be a multiple of 64 in 64..448, got ", keep);
  if (N.unwrap() == 0) return;

  const auto params = store::FusedParams{
      .rows = static_cast<const float*>(rows.data_ptr()),
      .encoder = static_cast<const float*>(encoder.data_ptr()),
      .selection = static_cast<const float*>(selection.data_ptr()),
      .plan = static_cast<const int32_t*>(plan.data_ptr()),
      .locations = locations.data_ptr(),
      .values = static_cast<uint8_t*>(values.data_ptr()),
      .bitmap = static_cast<uint64_t*>(bitmap.data_ptr()),
      .scales = static_cast<uint8_t*>(scales.data_ptr()),
      .row_count = N.unwrap(),
      .slots = P.unwrap() * S.unwrap(),
      .keep = static_cast<int32_t>(keep),
      .eps = static_cast<float>(eps),
  };
  const auto device = device_.unwrap();
  if (location_dtype.is_type<int32_t>()) {
    store::launch_encode_store<int32_t>(params, N.unwrap(), store::resident_clusters<int32_t>(), device);
  } else {
    store::launch_encode_store<int64_t>(params, N.unwrap(), store::resident_clusters<int64_t>(), device);
  }
}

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
    LaunchKernel(blocks, store::kDim, device)(store::store_rotation_rows_kernel<int64_t>, params);
  }
}

}  // namespace sglang
