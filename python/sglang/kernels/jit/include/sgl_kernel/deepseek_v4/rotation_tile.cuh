// Author: Winston Cai.
// One 64-output tile of `values @ matrix` per 512-thread block, for the
// [448, 448] rotations of a DeepSeek V4 rotation-mask layer. A block reads
// 115 KB of the matrix, so a row's seven tiles spread over seven SMs.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <stdint.h>

namespace sglang::deepseek_v4::rotation_tile {

constexpr int kDim = 512;
constexpr int kNope = 448;  // Coordinates before the RoPE tail.
constexpr int kTile = 64;
constexpr int kTiles = kNope / kTile;
// A thread sums four adjacent outputs over one lane of 14 inputs.
constexpr int kQuads = kTile / 4;
constexpr int kLanes = 32;
constexpr int kLaneTerms = kNope / kLanes;
constexpr int kThreads = kQuads * kLanes;
static_assert(kThreads == kDim && kLaneTerms * kLanes == kNope);

/// \brief Outputs `tile * 64 + 4 * threadIdx.x` to `+ 3` of `values @ matrix`, on the first 16 threads.
///
/// Thread t is lane t / 16 of quad t % 16 and loads four adjacent floats of
/// each of its 14 matrix rows, so a warp reads two runs of 256 bytes per load.
/// \param matrix Row-major and 16-byte aligned, `stride` floats per row with
///   `stride` a multiple of 4; rows and columns 0..447 are read.
/// \param values Shared [448] inputs, already written by every thread.
/// \param partial Shared [512] scratch.
SGL_DEVICE float4 tile_outputs(const float* matrix, int64_t stride, int tile, const float* values, float4* partial) {
  const int t = threadIdx.x;
  const int first = (t / kQuads) * kLaneTerms;
  const float* weights = matrix + first * stride + tile * kTile + 4 * (t % kQuads);
  float4 sum = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kLaneTerms; ++i) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(weights + i * stride));
    const float value = values[first + i];
    sum.x = fmaf(value, w.x, sum.x);
    sum.y = fmaf(value, w.y, sum.y);
    sum.z = fmaf(value, w.z, sum.z);
    sum.w = fmaf(value, w.w, sum.w);
  }
  partial[t] = sum;
  __syncthreads();
  float4 outputs = {0.f, 0.f, 0.f, 0.f};
  if (t < kQuads) {
#pragma unroll
    for (int lane = 0; lane < kLanes; ++lane) {
      const float4 part = partial[t + lane * kQuads];
      outputs.x += part.x;
      outputs.y += part.y;
      outputs.z += part.z;
      outputs.w += part.w;
    }
  }
  return outputs;
}

}  // namespace sglang::deepseek_v4::rotation_tile
