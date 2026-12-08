import torch
from torch.utils.cpp_extension import load_inline

SOURCE = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ uint32_t smem(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

template <int Mode>
__global__ __launch_bounds__(512, 1) void probe(const float* matrix, float* out) {
  extern __shared__ __align__(128) float slice[];
  __shared__ __align__(8) uint64_t loaded;
  if (Mode == 0) { if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 1.f; return; }
  if (Mode >= 5) {
    if (threadIdx.x < 448) {
      const float4 w = __ldg(reinterpret_cast<const float4*>(matrix + threadIdx.x * 448 + 4 * (blockIdx.x % 112)));
      reinterpret_cast<float4*>(slice)[threadIdx.x] = w;
    }
    __syncthreads();
    if (Mode == 6) {
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    if (threadIdx.x == 0 && slice[blockIdx.x] == 12345.f) out[0] = slice[1];
    return;
  }
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(&loaded)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (Mode >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (Mode >= 3) {
    const int rank = blockIdx.x % 16;
    if (threadIdx.x == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem(&loaded)), "r"(28 * 448 * 4) : "memory");
    __syncwarp();
    if (threadIdx.x < 28)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(smem(slice + threadIdx.x * 448)), "l"(matrix + (rank * 28 + threadIdx.x) * 448), "r"(448 * 4), "r"(smem(&loaded)) : "memory");
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W; }" :: "r"(smem(&loaded)) : "memory");
    if (threadIdx.x == 0 && slice[blockIdx.x] == 12345.f) out[0] = slice[1];
  }
  if (Mode >= 2) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (Mode >= 4) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

template <int Mode>
void launch(const float* matrix, float* out, int blocks, int cluster, cudaStream_t stream) {
  auto kernel = probe<Mode>;
  static bool ready = [&] {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 28 * 448 * 4);
    return true;
  }();
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim = {static_cast<unsigned>(cluster), 1, 1};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(512);
  config.dynamicSmemBytes = Mode == 0 ? 0 : 28 * 448 * 4;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = cluster > 1 ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&config, kernel, matrix, out) == cudaSuccess);
}

void run(torch::Tensor matrix, torch::Tensor out, int64_t mode, int64_t blocks, int64_t cluster, int64_t repeats) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  for (int i = 0; i < repeats; ++i) {
    const float* m = matrix.data_ptr<float>() + (i % (matrix.size(0) / (448 * 448))) * 448 * 448;
    switch (mode) {
      case 0: launch<0>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
      case 1: launch<1>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
      case 2: launch<2>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
      case 3: launch<3>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
      case 4: launch<4>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
      case 5: launch<5>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
      case 6: launch<6>(m, out.data_ptr<float>(), blocks, cluster, stream); break;
    }
  }
}
"""
CPP = "void run(torch::Tensor matrix, torch::Tensor out, int64_t mode, int64_t blocks, int64_t cluster, int64_t repeats);"


def test_cluster_floor():
    module = load_inline("cluster_floor", cpp_sources=CPP, cuda_sources=SOURCE.replace("#include <torch/extension.h>", "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>"),
                         functions=["run"], extra_cuda_cflags=["-arch=sm_90a", "-O3"])
    out = torch.zeros(4, device="cuda")
    lines = []
    for copies, label in ((1, "hot"), (200, "cold")):
        matrix = torch.randn(copies * 448 * 448, device="cuda")
        for mode, blocks, cluster in ((0, 1, 1), (0, 112, 1), (3, 64, 16), (5, 112, 1), (6, 112, 8), (6, 112, 16), (6, 56, 8)):
            repeats = 200
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                module.run(matrix, out, mode, blocks, cluster, 3)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    module.run(matrix, out, mode, blocks, cluster, repeats)
            times = []
            for _ in range(7):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(); graph.replay(); end.record(); torch.cuda.synchronize()
                times.append(start.elapsed_time(end) * 1000 / repeats)
            times.sort()
            lines.append(f"{label} mode={mode} blocks={blocks} cluster={cluster}: {times[3]:.3f} us")
    raise AssertionError("FLOOR\n" + "\n".join(lines))
