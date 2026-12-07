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

// Lane `part` of a row expands octets 4j + part, so each store instruction
// covers 64 contiguous bytes of the row and no 32-byte sector is written twice.
template <int Keep>
__global__ __launch_bounds__(kExpandThreads) void expand_packed_rows_kernel(
    const __grid_constant__ PackedRowsExpandParams p) {
  using namespace deepseek_v4::packed_rows;
  // Per row: Keep value bytes, the zero guard, then the eight bitmap words.
  constexpr int stage_bytes = Keep + kStageGuard + 64;
  __shared__ __align__(16) uint8_t scratch[kExpandRowsPerBlock * stage_bytes];

  const int row = threadIdx.x / 4, part = threadIdx.x % 4;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * kExpandRowsPerBlock + row;
  const bool live = index < p.rows;
  int64_t slot = -1, position = -1;
  if (live) {
    slot = p.slot_ids[index];
    position = static_cast<int64_t>(p.raw_ids[index]) * 4;
  }
  const bool valid = live && slot >= 0 && slot < p.slots && position >= 0 && position < p.frequency_rows;
  uint8_t* staged = scratch + row * stage_bytes;
  uint64_t scales = 0;
  if (valid) {
    const uint4* src = reinterpret_cast<const uint4*>(p.values + slot * Keep);
#pragma unroll
    for (int i = 0; i < Keep / 64; ++i) {
      reinterpret_cast<uint4*>(staged)[4 * i + part] = __ldg(src + 4 * i + part);
    }
    reinterpret_cast<ulonglong2*>(staged + Keep + kStageGuard)[part] =
        __ldg(reinterpret_cast<const ulonglong2*>(p.bitmap + slot * 8) + part);
    scales = __ldg(reinterpret_cast<const uint64_t*>(p.scales + slot * 8));
    if (part == 0) *reinterpret_cast<uint4*>(staged + Keep) = uint4{0, 0, 0, 0};
  }
  __syncwarp();
  ulonglong2* out = reinterpret_cast<ulonglong2*>(p.out + index * p.out_stride);
  if (valid) {
    const uint64_t* words = reinterpret_cast<const uint64_t*>(staged + Keep + kStageGuard);
    const float4* f = reinterpret_cast<const float4*>(p.freqs + position * 64 + part * 8);
    int before = 0;  // Retained coordinates in earlier words.
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint64_t word = words[w];
      const uint32_t scale = static_cast<uint32_t>(scales >> (8 * w)) & 0xff;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int octet = half * 4 + part;
        const int rank = before + __popcll(word & ~(~0ull >> (8 * octet)));
        const uint32_t mask = static_cast<uint32_t>(word >> (56 - 8 * octet)) & 0xff;
        ulonglong2 value = codes8_to_bf16(glm_expand8<true, Keep>(staged, rank, mask), scale);
        if (w == 7) {
          // Coordinates 448..511 are stored before RoPE; an octet is four pairs.
          value.x = rotate_bf16x4(value.x, __ldg(f + half * 8));
          value.y = rotate_bf16x4(value.y, __ldg(f + half * 8 + 1));
        }
        out[w * 8 + octet] = value;
      }
      before += __popcll(word);
    }
  } else if (live) {
#pragma unroll
    for (int j = 0; j < 16; ++j) out[4 * j + part] = ulonglong2{0, 0};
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
/// \param scales uint8 [pages, page_size, 8], 8-byte aligned.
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
  TensorMatcher({P, S, 8}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(8).verify(scales);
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
