// Author: Winston Cai.
// `values @ matrix` for a few rows at once by a cluster of 16 blocks, for the
// [448, 448] rotations of a DeepSeek V4 rotation-mask layer. Block b bulk-copies
// matrix rows 28b..28b+27 and multiplies them into partial sums of every output;
// the caller pushes those partials to the blocks that finish the rows.
#pragma once

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/deepseek_v4/rotation_tile.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang::deepseek_v4::rotation_cluster {

constexpr int kNope = rotation_tile::kNope;
constexpr int kThreads = rotation_tile::kThreads;
constexpr int kBlocks = 16;
constexpr int kSliceRows = kNope / kBlocks;
constexpr int kSliceQuads = kNope / 4;
// Threads 0..447 split a slice's 112 output quads four ways over the rows.
constexpr int kRowGroups = 4;
constexpr uint32_t kSliceBytes = kSliceRows * kNope * sizeof(float);
// The slice lands in chunks of 7 rows, each on its own barrier, so the multiply starts on the first.
constexpr int kChunks = 4;
constexpr int kChunkRows = kSliceRows / kChunks;
static_assert(kSliceRows * kBlocks == kNope && kSliceQuads * kRowGroups == kNope && kNope % 32 == 0);

// Relaxed: a release costs a full memory barrier, and the partials travel through mbarriers instead.
SGL_DEVICE void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE uint32_t peer_address(const void* local, int rank) {
  uint32_t address;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(address) : "r"(device::ptx::to_shared(local)), "r"(rank));
  return address;
}

// Stores four floats into a peer's shared memory and credits the peer's barrier with their bytes.
SGL_DEVICE void push(uint32_t destination, float4 value, uint32_t barrier) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(destination),
      "f"(value.x),
      "f"(value.y),
      "f"(value.z),
      "f"(value.w),
      "r"(barrier)
      : "memory");
}

/// \brief Starts the bulk copy of this block's slice: matrix rows `rank * 28` on, 448 floats each.
///
/// Warp 0 calls it after the `kChunks` barriers of `loaded` are initialized;
/// `loaded[c]` completes when slice rows 7c to 7c + 6 land.
SGL_DEVICE void load_slice(float* slice, const float* matrix, int64_t stride, int rank, uint64_t* loaded) {
  const int lane = threadIdx.x;
  if (lane < kChunks) device::ptx::mbar_arrive_expect_tx(&loaded[lane], kChunkRows * kNope * sizeof(float));
  __syncwarp();
  if (lane < kSliceRows) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
            device::ptx::to_shared(slice + lane * kNope)),
        "l"(matrix + static_cast<int64_t>(rank * kSliceRows + lane) * stride),
        "r"(static_cast<uint32_t>(kNope * sizeof(float))),
        "r"(device::ptx::to_shared(&loaded[lane / kChunkRows]))
        : "memory");
  }
}

template <int Rows>
constexpr int kPerThread = (Rows + kRowGroups - 1) / kRowGroups;

/// \brief This block's partial sums of outputs 4 * quad to 4 * quad + 3 of rows
/// `group + 4 * i`, for quad = t % 112 and group = t / 112 on threads t below 448.
/// \param inputs Shared [Rows, 28]: each row's values at this block's slice rows.
template <int Rows>
SGL_DEVICE void slice_partials(
    const float* slice, uint64_t* loaded, const float (*inputs)[kSliceRows], float4 (&sums)[kPerThread<Rows>]) {
  const int t = threadIdx.x;
  const int quad = t % kSliceQuads, group = t / kSliceQuads;
#pragma unroll
  for (int i = 0; i < kPerThread<Rows>; ++i)
    sums[i] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kSliceRows; ++k) {
    if (k % kChunkRows == 0) device::ptx::mbar_wait_parity(&loaded[k / kChunkRows], 0);
    const float4 w = reinterpret_cast<const float4*>(slice)[k * kSliceQuads + quad];
#pragma unroll
    for (int i = 0; i < kPerThread<Rows>; ++i) {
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
}

/// \brief Sends row r's partials to block r's `inbox[rank]` and credits its `gathered` barrier.
template <int Rows>
SGL_DEVICE void push_partials(const float4 (&sums)[kPerThread<Rows>], float (*inbox)[kNope], uint64_t* gathered, int rank) {
  const int t = threadIdx.x;
  const int quad = t % kSliceQuads, group = t / kSliceQuads;
#pragma unroll
  for (int i = 0; i < kPerThread<Rows>; ++i) {
    const int r = group + i * kRowGroups;
    if (r < Rows) push(peer_address(&inbox[rank][4 * quad], r), sums[i], peer_address(gathered, r));
  }
}

/// \brief Allows a cluster of 16 and the slice in dynamic shared memory, once per kernel.
template <auto Kernel>
auto prepared() {
  [[maybe_unused]] static const bool ready = [] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(Kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSliceBytes));
    return true;
  }();
  return Kernel;
}

/// \brief Clusters of 16 the GPU holds at once; fewer than SMs / 16 where a GPC has fewer than 16 SMs.
template <auto Kernel>
int resident_clusters() {
  static const int clusters = [] {
    cudaLaunchAttribute attribute = {};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {kBlocks, 1, 1};
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3{kBlocks, 1, 1};
    config.blockDim = dim3{kThreads, 1, 1};
    config.dynamicSmemBytes = kSliceBytes;
    config.attrs = &attribute;
    config.numAttrs = 1;
    int count = 0;
    host::RuntimeDeviceCheck(cudaOccupancyMaxActiveClusters(&count, prepared<Kernel>(), &config));
    return std::max(count, 1);
  }();
  return clusters;
}

}  // namespace sglang::deepseek_v4::rotation_cluster
