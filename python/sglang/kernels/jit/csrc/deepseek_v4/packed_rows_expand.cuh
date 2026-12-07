// Author: Winston Cai.
// Packed C4 rows to the BF16 workspace that the stock sparse prefill reads.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/packed_rows.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>

namespace sglang {

constexpr int kExpandRowsPerBlock = 32;
constexpr int kExpandThreads = kExpandRowsPerBlock * 4;

struct PackedRowsExpandParams {
  const uint8_t* values;    // [slots, keep] E4M3 bytes
  const uint64_t* bitmap;   // [slots, 8]
  const uint8_t* scales;    // [slots, 8] UE8M0
  const int32_t* slot_ids;  // [rows] physical slot per output row
  const int32_t* raw_ids;   // [rows] compressed index; RoPE position is 4x
  const float* freqs;       // [frequency_rows, 32, 2] (cos, sin)
  uint8_t* out;             // BF16 rows of 512, out_stride bytes apart
  int64_t out_stride;
  int64_t rows, slots, frequency_rows;
};

// Thread (row, part) expands 128 coordinates; the four lanes of a row then
// share its 64 RoPE coordinates through shared memory.
template <int Keep>
__global__ __launch_bounds__(kExpandThreads) void expand_packed_rows_kernel(
    const __grid_constant__ PackedRowsExpandParams p) {
  using namespace deepseek_v4::packed_rows;
  constexpr int stage_bytes = Keep + kStageGuard;
  __shared__ __align__(16) uint8_t scratch[kExpandRowsPerBlock * stage_bytes];
  __shared__ __align__(16) uint8_t tails[kExpandRowsPerBlock * 128];

  const int row = threadIdx.x / 4, part = threadIdx.x % 4;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * kExpandRowsPerBlock + row;
  // No lane returns early: every lane takes part in the warp shuffles below.
  const bool live = index < p.rows;
  int64_t slot = -1, position = -1;
  if (live) {
    slot = p.slot_ids[index];
    position = static_cast<int64_t>(p.raw_ids[index]) * 4;
  }
  const bool valid = live && slot >= 0 && slot < p.slots && position >= 0 && position < p.frequency_rows;
  uint8_t* staged = scratch + row * stage_bytes;
  const RowPart quarter = stage_row_part<Keep>(p.values, p.bitmap, p.scales, slot, valid, staged, part);
  __syncwarp();
  ulonglong2* out = reinterpret_cast<ulonglong2*>(p.out + index * p.out_stride + part * 256);
  ulonglong2* tail = reinterpret_cast<ulonglong2*>(tails + row * 128);
  if (valid) {
#pragma unroll
    for (int fragment = 0; fragment < 8; ++fragment) {
      ulonglong2 first, second;
      expand_fragment<Keep>(staged, quarter, fragment, first, second);
      if (fragment >= 4 && part == 3) {
        tail[(fragment - 4) * 2] = first;
        tail[(fragment - 4) * 2 + 1] = second;
      } else {
        out[fragment * 2] = first;
        out[fragment * 2 + 1] = second;
      }
    }
  } else if (live) {
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = ulonglong2{0, 0};
  }
  __syncwarp();
  if (valid) {
    ulonglong2 first = tail[part * 2], second = tail[part * 2 + 1];
    const float4* f = reinterpret_cast<const float4*>(p.freqs + position * 64 + part * 16);
    first.x = rotate_bf16x4(first.x, __ldg(f));
    first.y = rotate_bf16x4(first.y, __ldg(f + 1));
    second.x = rotate_bf16x4(second.x, __ldg(f + 2));
    second.y = rotate_bf16x4(second.y, __ldg(f + 3));
    ulonglong2* rotated = reinterpret_cast<ulonglong2*>(p.out + index * p.out_stride + 896 + part * 32);
    rotated[0] = first;
    rotated[1] = second;
  }
}

template <int Keep>
void launch_expand_packed_rows(const PackedRowsExpandParams& params, DLDevice device) {
  const auto blocks = static_cast<uint32_t>(host::div_ceil(params.rows, kExpandRowsPerBlock));
  host::LaunchKernel(blocks, kExpandThreads, device)(expand_packed_rows_kernel<Keep>, params);
}

/// \brief Expand packed C4 rows into BF16 rows with RoPE applied to the tail.
/// \param out BF16 [rows, 1, 512], 16-byte aligned; invalid rows become zero.
/// \param values uint8 [pages, page_size, keep], keep in 64..448 step 64.
/// \param bitmap uint64 [pages, page_size, 8], MSB-first per word.
/// \param scales uint8 [pages, page_size, 8].
/// \param slot_ids int32 [rows] physical slots.
/// \param raw_ids int32 [rows] compressed indices; the RoPE position is 4x.
/// \param freqs float32 [positions, 32, 2].
void expand_packed_rows(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView bitmap,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView slot_ids,
    tvm::ffi::TensorView raw_ids,
    tvm::ffi::TensorView freqs) {
  using namespace host;

  auto N = SymbolicSize{"rows"};
  auto P = SymbolicSize{"pages"};
  auto S = SymbolicSize{"page_size"};
  auto K = SymbolicSize{"keep"};
  auto F = SymbolicSize{"positions"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({N, 1, 512})
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(out);
  TensorMatcher({P, S, K}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(values);
  TensorMatcher({P, S, 8}).with_dtype<uint64_t>().with_device(device_).ensure_alignment(16).verify(bitmap);
  TensorMatcher({P, S, 8}).with_dtype<uint8_t>().with_device(device_).verify(scales);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device_).verify(slot_ids);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device_).verify(raw_ids);
  TensorMatcher({F, 32, 2}).with_dtype<float>().with_device(device_).verify(freqs);
  // The kernel loads four (cos, sin) pairs per vector.
  RuntimeCheck(std::bit_cast<uintptr_t>(freqs.data_ptr()) % 16 == 0, "freqs must be 16-byte aligned");

  const auto params = PackedRowsExpandParams{
      .values = static_cast<const uint8_t*>(values.data_ptr()),
      .bitmap = static_cast<const uint64_t*>(bitmap.data_ptr()),
      .scales = static_cast<const uint8_t*>(scales.data_ptr()),
      .slot_ids = static_cast<const int32_t*>(slot_ids.data_ptr()),
      .raw_ids = static_cast<const int32_t*>(raw_ids.data_ptr()),
      .freqs = static_cast<const float*>(freqs.data_ptr()),
      .out = static_cast<uint8_t*>(out.data_ptr()),
      .out_stride = out.stride(0) * 2,
      .rows = N.unwrap(),
      .slots = P.unwrap() * S.unwrap(),
      .frequency_rows = F.unwrap(),
  };
  if (params.rows == 0) return;
  const auto device = device_.unwrap();
  switch (K.unwrap()) {
    case 64:
      return launch_expand_packed_rows<64>(params, device);
    case 128:
      return launch_expand_packed_rows<128>(params, device);
    case 192:
      return launch_expand_packed_rows<192>(params, device);
    case 256:
      return launch_expand_packed_rows<256>(params, device);
    case 320:
      return launch_expand_packed_rows<320>(params, device);
    case 384:
      return launch_expand_packed_rows<384>(params, device);
    case 448:
      return launch_expand_packed_rows<448>(params, device);
    default:
      RuntimeCheck(false, "keep must be a multiple of 64 in 64..448, got ", K.unwrap());
  }
}

}  // namespace sglang
