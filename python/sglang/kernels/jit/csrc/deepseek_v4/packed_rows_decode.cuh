// Author: Winston Cai.
// DeepSeek V4 decode attention that reads packed C4 rows, on SM90 tensor cores.
// One block owns a (query, split): it expands 64 KV rows at a time into a
// swizzled BF16 tile, then scores and accumulates them with WGMMA.
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/bfloat16.h>

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/packed_rows.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>
#include <math_constants.h>

namespace sglang {

namespace deepseek_v4::packed_decode {

using namespace cute;
using bf16 = cutlass::bfloat16_t;

constexpr int kDim = 512;
constexpr int kTile = 64;      // KV rows per tile; the stock SM90 decode uses the same tile.
constexpr int kHeads = 16;     // WGMMA N extent; fewer heads are zero padded.
constexpr int kThreads = 256;  // Thread (row, part): 64 rows by four 128-coordinate parts.
constexpr int kMaxSplits = 32;
constexpr int kPartial = kDim + 2;  // Per head: 512 numerators, maximum, sum.
constexpr int kWindowRow = 576;     // 448 E4M3 bytes then 64 BF16; scales follow all rows of a page.
constexpr float kLog2e = 1.4426950408889634f;

struct Params {
  const uint8_t* q;       // BF16 [queries, heads, 512]
  const uint8_t* window;  // 584-byte SWA pages
  int64_t window_page_stride, window_pages, window_page_size;
  const int32_t* window_ids;      // [queries, window_width]
  const int32_t* window_lengths;  // [queries]
  int64_t window_width;
  const uint8_t* values;    // [slots, keep] E4M3 bytes
  const uint64_t* bitmap;   // [slots, 8]
  const uint8_t* scales;    // [slots, 8] UE8M0
  const int32_t* slot_ids;  // [queries, width] physical slots
  const int32_t* raw_ids;   // [queries, width] compressed indices; RoPE position is 4x
  const int32_t* lengths;   // [queries]
  int64_t width, slots;
  const float* freqs;  // [frequency_rows, 32, 2] (cos, sin)
  int64_t frequency_rows;
  const float* sink;  // [heads] or null
  float scale_log2e;
  float* partials;  // [queries, splits, heads, kPartial]; null when splits == 1
  uint16_t* out;    // BF16 [queries, heads, 512]
  float* lse;       // [queries, heads]
  int32_t heads, splits;
};

__host__ __device__ __forceinline__ int64_t tile_count(int64_t length) {
  return (length + kTile - 1) / kTile;
}

// Contiguous partitions; the first remainder partitions own one more tile.
__device__ __forceinline__ int64_t split_begin(int64_t tiles, int split, int splits) {
  const int64_t remainder = tiles % splits;
  return (tiles / splits) * split + (split < remainder ? split : remainder);
}

__device__ __forceinline__ int64_t clamp_length(int64_t requested, int64_t width) {
  return requested < 0 ? 0 : (requested < width ? requested : width);
}

// Normalizer of one head once every partition is merged; also writes its LSE.
__device__ __forceinline__ float finish_head(const Params& p, int64_t query, int head, float maximum, float sum) {
  p.lse[query * p.heads + head] = sum ? maximum / kLog2e + logf(sum) : CUDART_INF_F;
  if (!sum) return 0.f;
  const float sink_weight = p.sink ? exp2f(p.sink[head] * kLog2e - maximum) : 0.f;
  return 1.f / (sum + sink_weight);
}

template <int Keep>
struct Decode {
  // K-major SW128 tiles: 64 coordinates (128 bytes) of one row are contiguous.
  using KLayout =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kTile>, Int<kDim>>{}, Step<_1, _2>{}));
  using QLayout =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kHeads>, Int<kDim>>{}, Step<_1, _2>{}));
  using PLayout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kHeads>, Int<kTile>>{}));
  // The same bytes as KLayout with coordinates as M, for the value product.
  using VLayout =
      decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<bf16>{}, Shape<Int<kDim>, Int<kTile>>{}, Step<_2, _1>{}));

  // scores[row, head] = K[row, :] . Q[head, :]
  using ScoreMma = decltype(make_tiled_mma(SM90_64x16x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>{}));
  // numerators[coordinate, head] += V[coordinate, row] * P[head, row]
  using ValueMma = decltype(make_tiled_mma(SM90_64x16x16_F32BF16BF16_SS<GMMA::Major::MN, GMMA::Major::K>{}));

  static constexpr int kStageBytes = Keep + packed_rows::kStageGuard;

  struct SharedStorage {
    array_aligned<bf16, cosize_v<KLayout>, 128> k;
    array_aligned<bf16, cosize_v<QLayout>, 128> q;
    array_aligned<bf16, cosize_v<PLayout>, 128> p;
    array_aligned<uint8_t, kTile * kStageBytes, 16> staged;
    float exchange[4][kHeads];  // Per-warp tile maxima, then per-warp sums.
    uint8_t valid[kTile];
  };

  template <typename TK>
  static __device__ __forceinline__ void store16(TK& sK, int row, int col, ulonglong2 first, ulonglong2 second) {
    *reinterpret_cast<ulonglong2*>(&sK(row, col)) = first;
    *reinterpret_cast<ulonglong2*>(&sK(row, col + 8)) = second;
  }

  template <typename TQ>
  static __device__ __forceinline__ void load_query(const Params& p, TQ& sQ, int64_t query) {
    const uint4* q = reinterpret_cast<const uint4*>(p.q + query * p.heads * kDim * 2);
#pragma unroll
    for (int pass = 0; pass < kHeads * kDim / 8 / kThreads; ++pass) {
      const int chunk = threadIdx.x + pass * kThreads;
      const int head = chunk / 64;
      const uint4 value = head < p.heads ? __ldg(q + chunk) : uint4{0, 0, 0, 0};
      *reinterpret_cast<uint4*>(&sQ(head, (chunk % 64) * 8)) = value;
    }
  }

  // A row's slot and, for a C4 row, its RoPE position; -1 past the length.
  struct RowRef {
    int64_t slot, position;
  };

  // Thread (row, part) of a tile. Unsigned, as threadIdx.x is, so row and part stay a shift and a mask.
  static __device__ __forceinline__ RowRef
  window_ref(const Params& p, int64_t query, int64_t first_row, int64_t length, uint32_t thread) {
    const int64_t index = first_row + thread / 4;
    return {index < length ? p.window_ids[query * p.window_width + index] : -1, -1};
  }

  static __device__ __forceinline__ RowRef
  packed_ref(const Params& p, int64_t query, int64_t first_row, int64_t length, uint32_t thread) {
    const int64_t index = first_row + thread / 4;
    if (index >= length) return {-1, -1};
    return {p.slot_ids[query * p.width + index], static_cast<int64_t>(p.raw_ids[query * p.width + index]) * 4};
  }

  static __device__ __forceinline__ bool window_valid(const Params& p, RowRef ref) {
    return ref.slot >= 0 && ref.slot / p.window_page_size < p.window_pages;
  }

  static __device__ __forceinline__ bool packed_valid(const Params& p, RowRef ref) {
    return ref.slot >= 0 && ref.slot < p.slots && ref.position >= 0 && ref.position < p.frequency_rows;
  }

  static __device__ __forceinline__ void prefetch_l2(const void* address) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
  }

  // Pull this thread's part of a row toward L2 ahead of its expansion.
  static __device__ __forceinline__ void prefetch_row(const Params& p, RowRef ref, bool window, uint32_t part) {
    if (window) {
      if (!window_valid(p, ref)) return;
      const uint8_t* page = p.window + (ref.slot / p.window_page_size) * p.window_page_stride;
      const int64_t page_row = ref.slot % p.window_page_size;
      prefetch_l2(page + page_row * kWindowRow + part * 128);
      if (part == 0) prefetch_l2(page + page_row * kWindowRow + 512);
      if (part == 1) prefetch_l2(page + p.window_page_size * kWindowRow + page_row * 8);
      return;
    }
    if (!packed_valid(p, ref)) return;
    if (part * 128 < Keep) prefetch_l2(p.values + ref.slot * Keep + part * 128);
    if (part == 0) prefetch_l2(p.bitmap + ref.slot * 8);
    if (part == 1) prefetch_l2(p.scales + ref.slot * 8);
    prefetch_l2(p.freqs + ref.position * 64 + part * 16);
  }

  // SWA rows: 448 E4M3 coordinates with a scale per 64, then 64 BF16 with RoPE applied.
  template <typename TK>
  static __device__ __forceinline__ void
  expand_window_tile(const Params& p, TK& sK, uint8_t* valid_rows, RowRef ref, uint32_t thread) {
    const int row = thread / 4, part = thread % 4;
    const int64_t slot = ref.slot;
    const bool valid = window_valid(p, ref);
    if (part == 0) valid_rows[row] = valid;
    if (!valid) {
#pragma unroll
      for (int fragment = 0; fragment < 8; ++fragment) {
        store16(sK, row, part * 128 + fragment * 16, ulonglong2{0, 0}, ulonglong2{0, 0});
      }
      return;
    }
    const uint8_t* page = p.window + (slot / p.window_page_size) * p.window_page_stride;
    const int64_t page_row = slot % p.window_page_size;
    const uint8_t* data = page + page_row * kWindowRow;
    const uint64_t scales =
        __ldg(reinterpret_cast<const uint64_t*>(page + p.window_page_size * kWindowRow + page_row * 8));
#pragma unroll
    for (int fragment = 0; fragment < 8; ++fragment) {
      const int d = part * 128 + fragment * 16;
      ulonglong2 first, second;
      if (d < 448) {
        const uint4 codes = __ldg(reinterpret_cast<const uint4*>(data + d));
        const uint32_t scale = static_cast<uint32_t>(scales >> (8 * (d / 64))) & 0xff;
        packed_rows::codes16_to_bf16(codes.x, codes.y, codes.z, codes.w, scale, first, second);
      } else {
        const ulonglong2* tail = reinterpret_cast<const ulonglong2*>(data + 448 + (d - 448) * 2);
        first = __ldg(tail);
        second = __ldg(tail + 1);
      }
      store16(sK, row, d, first, second);
    }
  }

  // Packed C4 rows; the four lanes of a row then rotate its last 64 coordinates in place.
  template <typename TK>
  static __device__ __forceinline__ void expand_packed_tile(
      const Params& p, TK& sK, uint8_t* staged_rows, uint8_t* valid_rows, RowRef ref, uint32_t thread) {
    using namespace packed_rows;
    const int row = thread / 4, part = thread % 4;
    const int64_t slot = ref.slot, position = ref.position;
    const bool valid = packed_valid(p, ref);
    if (part == 0) valid_rows[row] = valid;
    uint8_t* staged = staged_rows + row * kStageBytes;
    // Every lane takes part in the shuffles of stage_row_part, valid or not.
    const RowPart quarter = stage_row_part<Keep>(p.values, p.bitmap, p.scales, slot, valid, staged, part);
    __syncwarp();
#pragma unroll
    for (int fragment = 0; fragment < 8; ++fragment) {
      ulonglong2 first{0, 0}, second{0, 0};
      if (valid) expand_fragment<Keep>(staged, quarter, fragment, first, second);
      store16(sK, row, part * 128 + fragment * 16, first, second);
    }
    __syncwarp();
    if (valid) {
      ulonglong2* low = reinterpret_cast<ulonglong2*>(&sK(row, 448 + part * 16));
      ulonglong2* high = reinterpret_cast<ulonglong2*>(&sK(row, 448 + part * 16 + 8));
      ulonglong2 first = *low, second = *high;
      const float4* f = reinterpret_cast<const float4*>(p.freqs + position * 64 + part * 16);
      first.x = rotate_bf16x4(first.x, __ldg(f));
      first.y = rotate_bf16x4(first.y, __ldg(f + 1));
      second.x = rotate_bf16x4(second.x, __ldg(f + 2));
      second.y = rotate_bf16x4(second.y, __ldg(f + 3));
      *low = first;
      *high = second;
    }
  }

  // One in-order chain of k=16 steps; `first` clears the accumulator.
  template <typename Mma, typename TA, typename TB, typename TC>
  static __device__ __forceinline__ void
  multiply(Mma& mma, const TA& a, const TB& b, TC& acc, GMMA::ScaleOut first) {
    ThrMMA thr = mma.get_slice(threadIdx.x);
    Tensor fa = thr.partition_fragment_A(a);
    Tensor fb = thr.partition_fragment_B(b);
    static_assert(size<2>(fa) == size<2>(fb));
    warpgroup_fence_operand(acc);
    warpgroup_arrive();
    mma.accumulate_ = first;
    CUTE_UNROLL
    for (int k = 0; k < size<2>(fa); ++k) {
      cute::gemm(mma, fa(_, _, k), fb(_, _, k), acc);
      mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    warpgroup_fence_operand(acc);
  }

  static __device__ __forceinline__ void run(const Params& p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    const int64_t query = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Warps 0..3 are the WGMMA warpgroup; the rest only expand rows.
    const bool matrix = tid < 128;
    // WGMMA m64n16 accumulator: this thread holds rows row0 and row0 + 8,
    // heads head0 + 8j + c at index 4j + 2 * (row - row0) / 8 + c.
    const int row0 = warp * 16 + lane / 4, head0 = (lane % 4) * 2;

    extern __shared__ char smem_raw[];
    SharedStorage& ss = *reinterpret_cast<SharedStorage*>(smem_raw);
    Tensor sK = make_tensor(make_smem_ptr(ss.k.data()), KLayout{});
    Tensor sV = make_tensor(make_smem_ptr(ss.k.data()), VLayout{});
    Tensor sQ = make_tensor(make_smem_ptr(ss.q.data()), QLayout{});
    Tensor sP = make_tensor(make_smem_ptr(ss.p.data()), PLayout{});

    load_query(p, sQ, query);
    const int64_t window = clamp_length(p.window_lengths[query], p.window_width);
    const int64_t history = clamp_length(p.lengths[query], p.width);
    // History starts on a fresh tile, as the stock decode does after its last SWA tile.
    const int64_t window_tiles = tile_count(window);
    const int64_t tiles = window_tiles + tile_count(history);
    const int64_t begin = split_begin(tiles, split, p.splits);
    const int64_t end = split_begin(tiles, split + 1, p.splits);

    ScoreMma score_mma;
    ValueMma value_mma;
    Tensor scores = partition_fragment_C(score_mma, Shape<Int<kTile>, Int<kHeads>>{});
    Tensor numerators = partition_fragment_C(value_mma, Shape<Int<kDim>, Int<kHeads>>{});
    clear(numerators);
    // Same finite initial maximum as the stock SM90 decode.
    float maximum[4] = {-1.e30f, -1.e30f, -1.e30f, -1.e30f};
    float sum[4] = {0.f, 0.f, 0.f, 0.f};

    for (int64_t tile = begin; tile < end; ++tile) {
      if (tile < window_tiles) {
        expand_window_tile(p, sK, ss.valid, window_ref(p, query, tile * kTile, window, threadIdx.x), threadIdx.x);
      } else {
        const RowRef ref = packed_ref(p, query, (tile - window_tiles) * kTile, history, threadIdx.x);
        expand_packed_tile(p, sK, ss.staged.data(), ss.valid, ref, threadIdx.x);
      }
      // WGMMA reads shared memory through the async proxy; fence the plain stores.
      cutlass::arch::fence_view_async_shared();
      __syncthreads();
      if (matrix) {
        multiply(score_mma, sK, sQ, scores, GMMA::ScaleOut::Zero);
        const bool valid0 = ss.valid[row0], valid1 = ss.valid[row0 + 8];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const int at = (h / 2) * 4 + (h % 2);
          const float s0 = valid0 ? scores(at) * p.scale_log2e : -CUDART_INF_F;
          const float s1 = valid1 ? scores(at + 2) * p.scale_log2e : -CUDART_INF_F;
          scores(at) = s0;
          scores(at + 2) = s1;
          float best = fmaxf(s0, s1);
          // Lanes with the same lane % 4 hold the same heads.
#pragma unroll
          for (int delta = 4; delta < 32; delta *= 2) {
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, delta));
          }
          if (lane < 4) ss.exchange[warp][head0 + (h / 2) * 8 + (h % 2)] = best;
        }
      }
      __syncthreads();
      if (matrix) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const int at = (h / 2) * 4 + (h % 2), head = head0 + (h / 2) * 8 + (h % 2);
          const float tile_maximum = fmaxf(
              fmaxf(ss.exchange[0][head], ss.exchange[1][head]), fmaxf(ss.exchange[2][head], ss.exchange[3][head]));
          const float next = fmaxf(maximum[h], tile_maximum);
          const float rescale = exp2f(maximum[h] - next);
          // exp2f(-inf) is zero, so a masked row weighs nothing.
          const float p0 = exp2f(scores(at) - next), p1 = exp2f(scores(at + 2) - next);
          sum[h] = fmaf(sum[h], rescale, p0 + p1);
          maximum[h] = next;
          // The value product uses the BF16-rounded weight; the normalizer the exact one.
          *reinterpret_cast<uint16_t*>(&sP(head, row0)) = __bfloat16_as_ushort(__float2bfloat16_rn(p0));
          *reinterpret_cast<uint16_t*>(&sP(head, row0 + 8)) = __bfloat16_as_ushort(__float2bfloat16_rn(p1));
#pragma unroll
          for (int panel = 0; panel < kDim / 64; ++panel) {
            numerators(at, panel, 0) *= rescale;
            numerators(at + 2, panel, 0) *= rescale;
          }
        }
        cutlass::arch::fence_view_async_shared();
      }
      __syncthreads();
      if (matrix) multiply(value_mma, sV, sP, numerators, GMMA::ScaleOut::One);
      // The next tile overwrites the operands of this warpgroup's products.
      __syncthreads();
    }

    if (matrix) {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float total = sum[h];
#pragma unroll
        for (int delta = 4; delta < 32; delta *= 2) {
          total += __shfl_xor_sync(0xffffffffu, total, delta);
        }
        if (lane < 4) ss.exchange[warp][head0 + (h / 2) * 8 + (h % 2)] = total;
      }
    }
    __syncthreads();
    if (!matrix) return;
    float* partial_rows =
        p.partials ? p.partials + ((query * p.splits + split) * p.heads) * kPartial : nullptr;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int at = (h / 2) * 4 + (h % 2), head = head0 + (h / 2) * 8 + (h % 2);
      if (head >= p.heads) continue;
      const float total = ss.exchange[0][head] + ss.exchange[1][head] + ss.exchange[2][head] + ss.exchange[3][head];
      if (partial_rows) {
        float* partial = partial_rows + head * kPartial;
        if (tid < 4) {
          partial[kDim] = total ? maximum[h] : -CUDART_INF_F;
          partial[kDim + 1] = total;
        }
#pragma unroll
        for (int panel = 0; panel < kDim / 64; ++panel) {
          partial[panel * 64 + row0] = numerators(at, panel, 0);
          partial[panel * 64 + row0 + 8] = numerators(at + 2, panel, 0);
        }
      } else {
        // Every thread recomputes the normalizer; only one of them writes the LSE.
        float inverse = 0.f;
        if (tid < 4) {
          inverse = finish_head(p, query, head, maximum[h], total);
        } else if (total) {
          const float sink_weight = p.sink ? exp2f(p.sink[head] * kLog2e - maximum[h]) : 0.f;
          inverse = 1.f / (total + sink_weight);
        }
        uint16_t* out = p.out + (query * p.heads + head) * kDim;
#pragma unroll
        for (int panel = 0; panel < kDim / 64; ++panel) {
          out[panel * 64 + row0] = __bfloat16_as_ushort(__float2bfloat16_rn(numerators(at, panel, 0) * inverse));
          out[panel * 64 + row0 + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(numerators(at + 2, panel, 0) * inverse));
        }
      }
    }
#else
    if (cute::thread0()) {
      CUTE_INVALID_CONTROL_PATH("packed_rows_decode only supports sm90");
    }
#endif
  }
};

constexpr int kWideHeads = 64;  // WGMMA N of the value product; fewer heads are zero padded.
constexpr int kHalfHeads = kWideHeads / 2;
constexpr int kHalfDim = kDim / 2;
constexpr int kWideThreads = 512;  // Two consumer warpgroups, then two producer warpgroups.
constexpr int kConsumers = 256;
constexpr int kProducers = kWideThreads - kConsumers;
// Two K tiles, the 64-head query and the staged rows must fit an H100's 227 KB of shared memory.
constexpr int kWideMaxKeep = 256;
// Registers per thread after the split; 256 * 64 + 256 * 192 fills the 64K file.
constexpr int kProducerRegisters = 64, kConsumerRegisters = 192;
// Named barriers; 0 is __syncthreads.
constexpr int kBarrierFull = 1, kBarrierEmpty = 3, kBarrierConsumers = 5;

__device__ __forceinline__ void named_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void named_arrive(int id, int count) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(count) : "memory");
}

// Up to 64 heads. Two producer warpgroups expand each row tile once into one of two
// buffers while two consumer warpgroups use the other: each scores and normalizes
// 32 heads, then accumulates all heads over its 256 value coordinates.
template <int Keep>
struct DecodeWide {
  using Base = Decode<Keep>;
  using KLayout = typename Base::KLayout;
  using VLayout = typename Base::VLayout;
  using QLayout =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kWideHeads>, Int<kDim>>{}, Step<_1, _2>{}));
  using PLayout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kWideHeads>, Int<kTile>>{}));

  // scores[row, head] = K[row, :] . Q[head, :] for one warpgroup's 32 heads
  using ScoreMma = decltype(make_tiled_mma(SM90_64x32x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>{}));
  // numerators[coordinate, head] += V[coordinate, row] * P[head, row] over 256 coordinates
  using ValueMma = decltype(make_tiled_mma(SM90_64x64x16_F32BF16BF16_SS<GMMA::Major::MN, GMMA::Major::K>{}));

  struct SharedStorage {
    array_aligned<bf16, cosize_v<KLayout>, 128> k[2];
    array_aligned<bf16, cosize_v<QLayout>, 128> q;
    array_aligned<bf16, cosize_v<PLayout>, 128> p;
    array_aligned<uint8_t, kTile * Base::kStageBytes, 16> staged;
    float exchange[8][kWideHeads];  // Per-warp tile maxima, then per-warp sums.
    float rescale[kWideHeads];      // This tile's rescale per head, for the other warpgroup.
    float inverse[kWideHeads];
    uint8_t valid[2][kTile];
  };

  template <typename TQ>
  static __device__ __forceinline__ void load_query(const Params& p, TQ& sQ, int64_t query) {
    const uint4* q = reinterpret_cast<const uint4*>(p.q + query * p.heads * kDim * 2);
    for (int chunk = threadIdx.x; chunk < kWideHeads * kDim / 8; chunk += kWideThreads) {
      const int head = chunk / 64;
      const uint4 value = head < p.heads ? __ldg(q + chunk) : uint4{0, 0, 0, 0};
      *reinterpret_cast<uint4*>(&sQ(head, (chunk % 64) * 8)) = value;
    }
  }

  // One in-order chain of k=16 steps by the warpgroup of `thread`; `first` clears the accumulator.
  template <typename Mma, typename TA, typename TB, typename TC>
  static __device__ __forceinline__ void
  multiply(Mma& mma, int thread, const TA& a, const TB& b, TC& acc, GMMA::ScaleOut first) {
    ThrMMA thr = mma.get_slice(thread);
    Tensor fa = thr.partition_fragment_A(a);
    Tensor fb = thr.partition_fragment_B(b);
    static_assert(size<2>(fa) == size<2>(fb));
    warpgroup_fence_operand(acc);
    warpgroup_arrive();
    mma.accumulate_ = first;
    CUTE_UNROLL
    for (int k = 0; k < size<2>(fa); ++k) {
      cute::gemm(mma, fa(_, _, k), fb(_, _, k), acc);
      mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    warpgroup_fence_operand(acc);
  }

  // Tile i goes to buffer i % 2; the producer refills a buffer once the consumers release it.
  static __device__ __forceinline__ void
  produce(const Params& p, SharedStorage& ss, int64_t query, int64_t begin, int64_t end, int64_t window_tiles,
          int64_t window, int64_t history) {
    static_assert(kProducers == kTile * 4, "one producer thread per (row, part) of a tile");
    const uint32_t thread = threadIdx.x - kConsumers;
    auto ref = [&](int64_t tile) {
      if (tile >= end) return typename Base::RowRef{-1, -1};
      if (tile < window_tiles) return Base::window_ref(p, query, tile * kTile, window, thread);
      return Base::packed_ref(p, query, (tile - window_tiles) * kTile, history, thread);
    };
    // Indices two tiles ahead and rows one tile ahead load while this tile expands.
    typename Base::RowRef current = ref(begin), next = ref(begin + 1);
    for (int64_t tile = begin; tile < end; ++tile) {
      const int64_t i = tile - begin;
      const int b = i & 1;
      const typename Base::RowRef after = ref(tile + 2);
      Base::prefetch_row(p, next, tile + 1 < window_tiles, thread % 4);
      if (i >= 2) named_sync(kBarrierEmpty + b, kWideThreads);
      Tensor sK = make_tensor(make_smem_ptr(ss.k[b].data()), KLayout{});
      if (tile < window_tiles) {
        Base::expand_window_tile(p, sK, ss.valid[b], current, thread);
      } else {
        Base::expand_packed_tile(p, sK, ss.staged.data(), ss.valid[b], current, thread);
      }
      current = next;
      next = after;
      // WGMMA reads shared memory through the async proxy; fence the plain stores.
      cutlass::arch::fence_view_async_shared();
      named_arrive(kBarrierFull + b, kWideThreads);
    }
  }

  static __device__ __forceinline__ void run(const Params& p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    const int64_t query = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    extern __shared__ char smem_raw[];
    SharedStorage& ss = *reinterpret_cast<SharedStorage*>(smem_raw);
    Tensor sQ = make_tensor(make_smem_ptr(ss.q.data()), QLayout{});

    load_query(p, sQ, query);
    const int64_t window = clamp_length(p.window_lengths[query], p.window_width);
    const int64_t history = clamp_length(p.lengths[query], p.width);
    const int64_t window_tiles = tile_count(window);
    const int64_t tiles = window_tiles + tile_count(history);
    const int64_t begin = split_begin(tiles, split, p.splits);
    const int64_t end = split_begin(tiles, split + 1, p.splits);
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    if (tid >= kConsumers) {
      cutlass::arch::warpgroup_reg_dealloc<kProducerRegisters>();
      produce(p, ss, query, begin, end, window_tiles, window, history);
      return;
    }

    cutlass::arch::warpgroup_reg_alloc<kConsumerRegisters>();
    const int group = tid / 128, thread = tid % 128;
    // WGMMA m64nN accumulator: this thread holds rows row0 and row0 + 8 of each
    // m-tile, columns col0 + 8j + c at index 4j + 2 * (row - row0) / 8 + c.
    const int row0 = (warp % 4) * 16 + lane / 4, col0 = (lane % 4) * 2;
    const int own = group * kHalfHeads;  // First head this warpgroup scores.
    Tensor sP = make_tensor(make_smem_ptr(ss.p.data()), PLayout{});
    Tensor sQHalf = local_tile(sQ, Shape<Int<kHalfHeads>, Int<kDim>>{}, make_coord(group, 0));

    ScoreMma score_mma;
    ValueMma value_mma;
    Tensor scores = partition_fragment_C(score_mma, Shape<Int<kTile>, Int<kHalfHeads>>{});
    Tensor numerators = partition_fragment_C(value_mma, Shape<Int<kHalfDim>, Int<kWideHeads>>{});
    clear(numerators);
    // Per owned head h = own + col0 + 8 * (h / 2) + h % 2; same finite start as the stock decode.
    float maximum[8], sum[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) maximum[h] = -1.e30f, sum[h] = 0.f;

    for (int64_t tile = begin; tile < end; ++tile) {
      const int64_t i = tile - begin;
      const int b = i & 1;
      named_sync(kBarrierFull + b, kWideThreads);
      Tensor sK = make_tensor(make_smem_ptr(ss.k[b].data()), KLayout{});
      Tensor sV = make_tensor(make_smem_ptr(ss.k[b].data()), VLayout{});
      Tensor sVHalf = local_tile(sV, Shape<Int<kHalfDim>, Int<kTile>>{}, make_coord(group, 0));
      multiply(score_mma, thread, sK, sQHalf, scores, GMMA::ScaleOut::Zero);
      const bool valid0 = ss.valid[b][row0], valid1 = ss.valid[b][row0 + 8];
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int at = (h / 2) * 4 + (h % 2);
        const float s0 = valid0 ? scores(at) * p.scale_log2e : -CUDART_INF_F;
        const float s1 = valid1 ? scores(at + 2) * p.scale_log2e : -CUDART_INF_F;
        scores(at) = s0;
        scores(at + 2) = s1;
        float best = fmaxf(s0, s1);
        // Lanes with the same lane % 4 hold the same heads.
#pragma unroll
        for (int delta = 4; delta < 32; delta *= 2) {
          best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, delta));
        }
        if (lane < 4) ss.exchange[warp][own + col0 + (h / 2) * 8 + (h % 2)] = best;
      }
      // Also orders the other warpgroup's reads of sP and rescale from the last tile before the writes below.
      named_sync(kBarrierConsumers, kConsumers);
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int at = (h / 2) * 4 + (h % 2), head = own + col0 + (h / 2) * 8 + (h % 2);
        const int w = group * 4;
        const float tile_maximum = fmaxf(
            fmaxf(ss.exchange[w][head], ss.exchange[w + 1][head]),
            fmaxf(ss.exchange[w + 2][head], ss.exchange[w + 3][head]));
        const float next = fmaxf(maximum[h], tile_maximum);
        const float rescale = exp2f(maximum[h] - next);
        // exp2f(-inf) is zero, so a masked row weighs nothing.
        const float p0 = exp2f(scores(at) - next), p1 = exp2f(scores(at + 2) - next);
        sum[h] = fmaf(sum[h], rescale, p0 + p1);
        maximum[h] = next;
        if (thread < 4) ss.rescale[head] = rescale;
        // The value product uses the BF16-rounded weight; the normalizer the exact one.
        *reinterpret_cast<uint16_t*>(&sP(head, row0)) = __bfloat16_as_ushort(__float2bfloat16_rn(p0));
        *reinterpret_cast<uint16_t*>(&sP(head, row0 + 8)) = __bfloat16_as_ushort(__float2bfloat16_rn(p1));
      }
      cutlass::arch::fence_view_async_shared();
      named_sync(kBarrierConsumers, kConsumers);
#pragma unroll
      for (int j = 0; j < kWideHeads / 8; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float rescale = ss.rescale[col0 + 8 * j + c];
#pragma unroll
          for (int panel = 0; panel < kHalfDim / 64; ++panel) {
            numerators(4 * j + c, panel, 0) *= rescale;
            numerators(4 * j + 2 + c, panel, 0) *= rescale;
          }
        }
      }
      multiply(value_mma, thread, sVHalf, sP, numerators, GMMA::ScaleOut::One);
      // The producer waits on a buffer only for a tile it will still expand.
      if (i + 2 < end - begin) named_arrive(kBarrierEmpty + b, kWideThreads);
    }
    finish(p, ss, numerators, maximum, sum, query, split);
#else
    if (cute::thread0()) {
      CUTE_INVALID_CONTROL_PATH("packed_rows_decode only supports sm90");
    }
#endif
  }

  // The consumers publish their heads' maxima and sums, then each warpgroup writes its 256 coordinates of every head.
  template <typename TN>
  static __device__ __forceinline__ void
  finish(const Params& p, SharedStorage& ss, TN& numerators, const float (&maximum)[8], const float (&sum)[8],
         int64_t query, int split) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = tid / 128;
    const int row0 = (warp % 4) * 16 + lane / 4, col0 = (lane % 4) * 2, own = group * kHalfHeads;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      float total = sum[h];
#pragma unroll
      for (int delta = 4; delta < 32; delta *= 2) {
        total += __shfl_xor_sync(0xffffffffu, total, delta);
      }
      if (lane < 4) ss.exchange[warp][own + col0 + (h / 2) * 8 + (h % 2)] = total;
    }
    named_sync(kBarrierConsumers, kConsumers);
    float* partial_rows = p.partials ? p.partials + ((query * p.splits + split) * p.heads) * kPartial : nullptr;
    if (tid % 128 < 4) {
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int head = own + col0 + (h / 2) * 8 + (h % 2), w = group * 4;
        const float total =
            ss.exchange[w][head] + ss.exchange[w + 1][head] + ss.exchange[w + 2][head] + ss.exchange[w + 3][head];
        ss.inverse[head] = 0.f;
        if (head >= p.heads) continue;
        if (partial_rows) {
          partial_rows[head * kPartial + kDim] = total ? maximum[h] : -CUDART_INF_F;
          partial_rows[head * kPartial + kDim + 1] = total;
        } else {
          ss.inverse[head] = finish_head(p, query, head, maximum[h], total);
        }
      }
    }
    named_sync(kBarrierConsumers, kConsumers);
    const int base = group * kHalfDim;
#pragma unroll
    for (int j = 0; j < kWideHeads / 8; ++j) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int head = col0 + 8 * j + c;
        if (head >= p.heads) continue;
        const float scale = ss.inverse[head];
#pragma unroll
        for (int panel = 0; panel < kHalfDim / 64; ++panel) {
          const int d = base + panel * 64 + row0;
          const float v0 = numerators(4 * j + c, panel, 0), v1 = numerators(4 * j + 2 + c, panel, 0);
          if (partial_rows) {
            partial_rows[head * kPartial + d] = v0;
            partial_rows[head * kPartial + d + 8] = v1;
          } else {
            uint16_t* out = p.out + (query * p.heads + head) * kDim;
            out[d] = __bfloat16_as_ushort(__float2bfloat16_rn(v0 * scale));
            out[d + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(v1 * scale));
          }
        }
      }
    }
  }
};

template <int Keep>
__global__ __launch_bounds__(kThreads, 2) void packed_decode_kernel(const __grid_constant__ Params p) {
  Decode<Keep>::run(p);
}

template <int Keep>
__global__ __launch_bounds__(kWideThreads, 1) void packed_decode_wide_kernel(const __grid_constant__ Params p) {
  DecodeWide<Keep>::run(p);
}

constexpr int kCombineHeads = 8;  // One warp per head; arbitrary, as in the stock combine.

// Merge the partitions of eight heads of one query: one warp per head, one lane per partition.
__global__ __launch_bounds__(kCombineHeads * 32) void packed_decode_combine_kernel(const __grid_constant__ Params p) {
  const int64_t query = blockIdx.x;
  const int lane = threadIdx.x % 32;
  const int head = blockIdx.y * kCombineHeads + threadIdx.x / 32;
  if (head >= p.heads) return;
  const int64_t stride = static_cast<int64_t>(p.heads) * kPartial;
  const float* partials = p.partials + (query * p.splits * p.heads + head) * kPartial;
  const float own = lane < p.splits ? partials[lane * stride + kDim] : -CUDART_INF_F;
  float maximum = own;
#pragma unroll
  for (int delta = 16; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  // An empty partition has a maximum of -inf and weighs exactly zero.
  const float weight = own == -CUDART_INF_F ? 0.f : exp2f(own - maximum);
  float sum = lane < p.splits ? weight * partials[lane * stride + kDim + 1] : 0.f;
#pragma unroll
  for (int delta = 16; delta > 0; delta /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, delta);
  }
  float inverse = lane == 0 ? finish_head(p, query, head, maximum, sum) : 0.f;
  inverse = __shfl_sync(0xffffffffu, inverse, 0);
  // A head's row starts 8-byte aligned (kPartial is even), so lanes read float2 pairs.
  constexpr int kPairs = kDim / 2 / 32;
  float2 result[kPairs] = {};
  for (int split = 0; split < p.splits; ++split) {
    const float w = __shfl_sync(0xffffffffu, weight, split);
    const float2* row = reinterpret_cast<const float2*>(partials + split * stride);
#pragma unroll
    for (int j = 0; j < kPairs; ++j) {
      const float2 value = __ldg(row + lane + 32 * j);
      result[j].x = fmaf(w, value.x, result[j].x);
      result[j].y = fmaf(w, value.y, result[j].y);
    }
  }
  uint32_t* out = reinterpret_cast<uint32_t*>(p.out + (query * p.heads + head) * kDim);
#pragma unroll
  for (int j = 0; j < kPairs; ++j) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(result[j].x * inverse, result[j].y * inverse);
    out[lane + 32 * j] = *reinterpret_cast<const uint32_t*>(&pair);
  }
}

template <typename Storage, int Threads, typename Kernel>
void launch_reader(Kernel kernel, const Params& params, int64_t queries, DLDevice device) {
  constexpr std::size_t smem_bytes = sizeof(Storage);
  host::RuntimeDeviceCheck(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  const dim3 grid(static_cast<uint32_t>(queries), static_cast<uint32_t>(params.splits));
  host::LaunchKernel(grid, Threads, device, smem_bytes)(kernel, params);
}

template <int Keep>
void launch(const Params& params, int64_t queries, DLDevice device) {
  if (params.heads <= kHeads) {
    launch_reader<typename Decode<Keep>::SharedStorage, kThreads>(packed_decode_kernel<Keep>, params, queries, device);
  } else if constexpr (Keep <= kWideMaxKeep) {
    launch_reader<typename DecodeWide<Keep>::SharedStorage, kWideThreads>(
        packed_decode_wide_kernel<Keep>, params, queries, device);
  } else {
    host::RuntimeCheck(false, "past 16 heads the reader keeps at most ", kWideMaxKeep, " coordinates, got ", Keep);
  }
  if (params.splits > 1) {
    const dim3 heads(static_cast<uint32_t>(queries), static_cast<uint32_t>((params.heads + kCombineHeads - 1) / kCombineHeads));
    host::LaunchKernel(heads, kCombineHeads * 32, device)(packed_decode_combine_kernel, params);
  }
}

}  // namespace deepseek_v4::packed_decode

/// \brief Decode attention over SWA rows and packed C4 rows.
/// \param out BF16 [queries, 1, heads, 512].
/// \param lse float32 [queries, heads, 1], natural log.
/// \param partials float32 [queries, splits, heads, 514] scratch, or none for one
///        partition per query; splits is at most 32.
/// \param q BF16 [queries, 1, heads, 512], heads at most 64; past 16 a wider block runs,
///        which takes keep at most 256.
/// \param window uint8 [pages, page_size, 1, 584] SWA pages.
/// \param window_ids int32 [queries, 1, window_width] SWA slots.
/// \param window_lengths int32 [queries].
/// \param values uint8 [pages, page_size, keep], keep in 64..448 step 64.
/// \param bitmap uint64 [pages, page_size, 8], MSB-first per word.
/// \param scales uint8 [pages, page_size, 8].
/// \param slot_ids int32 [queries, 1, width] physical slots.
/// \param raw_ids int32 [queries, 1, width] compressed indices; the RoPE position is 4x.
/// \param lengths int32 [queries].
/// \param freqs float32 [positions, 32, 2].
/// \param sink float32 [heads] attention sink logits, or none.
/// \param scale Softmax scale.
void packed_rows_decode(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView lse,
    tvm::ffi::Optional<tvm::ffi::TensorView> partials,
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView window,
    tvm::ffi::TensorView window_ids,
    tvm::ffi::TensorView window_lengths,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView bitmap,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView slot_ids,
    tvm::ffi::TensorView raw_ids,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView freqs,
    tvm::ffi::Optional<tvm::ffi::TensorView> sink,
    double scale) {
  using namespace host;
  namespace decode = deepseek_v4::packed_decode;

  auto B = SymbolicSize{"queries"};
  auto H = SymbolicSize{"heads"};
  auto W = SymbolicSize{"window_width"};
  auto T = SymbolicSize{"width"};
  auto WP = SymbolicSize{"window_pages"};
  auto WS = SymbolicSize{"window_page_size"};
  auto P = SymbolicSize{"pages"};
  auto S = SymbolicSize{"page_size"};
  auto K = SymbolicSize{"keep"};
  auto F = SymbolicSize{"positions"};
  auto N = SymbolicSize{"splits"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();

  TensorMatcher({B, 1, H, 512}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(q);
  TensorMatcher({B, 1, H, 512}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({B, H, 1}).with_dtype<float>().with_device(device_).verify(lse);
  TensorMatcher({WP, WS, 1, 584})
      .with_strides({-1, 584, -1, 1})
      .with_dtype<uint8_t>()
      .with_device(device_)
      .verify(window);
  TensorMatcher({B, 1, W}).with_dtype<int32_t>().with_device(device_).verify(window_ids);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(window_lengths);
  TensorMatcher({P, S, K}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(values);
  TensorMatcher({P, S, 8}).with_dtype<uint64_t>().with_device(device_).ensure_alignment(16).verify(bitmap);
  TensorMatcher({P, S, 8}).with_dtype<uint8_t>().with_device(device_).verify(scales);
  TensorMatcher({B, 1, T}).with_dtype<int32_t>().with_device(device_).verify(slot_ids);
  TensorMatcher({B, 1, T}).with_dtype<int32_t>().with_device(device_).verify(raw_ids);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(lengths);
  TensorMatcher({F, 32, 2}).with_dtype<float>().with_device(device_).verify(freqs);
  if (partials.has_value()) {
    TensorMatcher({B, N, H, decode::kPartial}).with_dtype<float>().with_device(device_).verify(partials.value());
  }
  if (sink.has_value()) TensorMatcher({H}).with_dtype<float>().with_device(device_).verify(sink.value());

  const int64_t splits = partials.has_value() ? N.unwrap() : 1;
  RuntimeCheck(H.unwrap() <= decode::kWideHeads, "at most 64 heads per call, got ", H.unwrap());
  RuntimeCheck(splits >= 1 && splits <= decode::kMaxSplits, "splits must be 1..32, got ", splits);
  // The kernel loads rows, scales and (cos, sin) pairs as 16-byte vectors.
  RuntimeCheck(std::bit_cast<uintptr_t>(freqs.data_ptr()) % 16 == 0, "freqs must be 16-byte aligned");
  RuntimeCheck(
      std::bit_cast<uintptr_t>(window.data_ptr()) % 16 == 0 && window.stride(0) % 16 == 0,
      "window pages must be 16-byte aligned");

  const auto params = decode::Params{
      .q = static_cast<const uint8_t*>(q.data_ptr()),
      .window = static_cast<const uint8_t*>(window.data_ptr()),
      .window_page_stride = window.stride(0),
      .window_pages = WP.unwrap(),
      .window_page_size = WS.unwrap(),
      .window_ids = static_cast<const int32_t*>(window_ids.data_ptr()),
      .window_lengths = static_cast<const int32_t*>(window_lengths.data_ptr()),
      .window_width = W.unwrap(),
      .values = static_cast<const uint8_t*>(values.data_ptr()),
      .bitmap = static_cast<const uint64_t*>(bitmap.data_ptr()),
      .scales = static_cast<const uint8_t*>(scales.data_ptr()),
      .slot_ids = static_cast<const int32_t*>(slot_ids.data_ptr()),
      .raw_ids = static_cast<const int32_t*>(raw_ids.data_ptr()),
      .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
      .width = T.unwrap(),
      .slots = P.unwrap() * S.unwrap(),
      .freqs = static_cast<const float*>(freqs.data_ptr()),
      .frequency_rows = F.unwrap(),
      .sink = sink.has_value() ? static_cast<const float*>(sink.value().data_ptr()) : nullptr,
      .scale_log2e = static_cast<float>(scale) * decode::kLog2e,
      .partials = partials.has_value() && splits > 1 ? static_cast<float*>(partials.value().data_ptr()) : nullptr,
      .out = static_cast<uint16_t*>(out.data_ptr()),
      .lse = static_cast<float*>(lse.data_ptr()),
      .heads = static_cast<int32_t>(H.unwrap()),
      .splits = static_cast<int32_t>(splits),
  };
  const int64_t queries = B.unwrap();
  if (queries == 0) return;
  const auto device = device_.unwrap();
  switch (K.unwrap()) {
    case 64:
      return decode::launch<64>(params, queries, device);
    case 128:
      return decode::launch<128>(params, queries, device);
    case 192:
      return decode::launch<192>(params, queries, device);
    case 256:
      return decode::launch<256>(params, queries, device);
    case 320:
      return decode::launch<320>(params, queries, device);
    case 384:
      return decode::launch<384>(params, queries, device);
    case 448:
      return decode::launch<448>(params, queries, device);
    default:
      RuntimeCheck(false, "keep must be a multiple of 64 in 64..448, got ", K.unwrap());
  }
}

}  // namespace sglang
