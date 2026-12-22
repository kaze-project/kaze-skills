// Non-roofline microarchitectural floor microbenchmark:
//   1. Standalone empty launch and CUDA Graph per-node overhead (us)
//   2. Indirect gather MIO/LSU issue ceiling (L2-warm) and VRAM-cold gather ceiling
//   3. Optional sustained compute burn (--burn-ms) for TDP clock sampling
// Zero hardcoded SM assumptions; adapts table sizing safely for consumer/UMA GPUs.
//
// Build: nvcc -O3 -arch=sm_XX microarch_bench.cu -o microarch_bench

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
              cudaGetErrorString(err__));                                     \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

__global__ void k_empty() {}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__global__ void k_fill_incompressible_u4(uint4* __restrict__ dst, size_t n,
                                         uint64_t seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint64_t a = splitmix64(seed ^ ((uint64_t)i * 2ULL));
    uint64_t b = splitmix64(seed ^ ((uint64_t)i * 2ULL + 1ULL));
    dst[i] = make_uint4((uint32_t)a, (uint32_t)(a >> 32), (uint32_t)b,
                        (uint32_t)(b >> 32));
  }
}

__device__ __forceinline__ uint32_t warp_xor_reduce(uint32_t v) {
  for (int off = 16; off > 0; off >>= 1) {
    v ^= __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Streaming L2-allocating read (__ldcg) over pre-initialized d_flush (>= 8x L2)
// so prior dirty L2 lines flush before ev_start and L2 starts 100% clean.
__global__ void k_flush_l2(const uint4* __restrict__ buf, size_t n,
                           uint4* __restrict__ sink) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  for (size_t i = idx; i < n; i += stride) {
    uint4 v = __ldcg(buf + i);
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
  uint32_t reduced = warp_xor_reduce(acc.x ^ acc.y ^ acc.z ^ acc.w);
  if (reduced == 0xdeadbeefu && (threadIdx.x & 31) == 0) {
    sink[0].x = reduced;
  }
}

// Each thread issues `iters` indirect scalar 32-bit gathers using a linear-congruential
// index progression masked to `mask` (power-of-two table size - 1).
__global__ void k_gather(const uint32_t* __restrict__ table, uint32_t mask,
                         int iters, uint32_t* __restrict__ sink) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t idx = (tid * 2654435761u) & mask;
  uint32_t acc = 0;
#pragma unroll 4
  for (int i = 0; i < iters; ++i) {
    uint32_t v = __ldg(table + idx);
    acc ^= v;
    idx = (idx * 1664525u + 1013904223u) & mask;
  }
  uint32_t reduced = warp_xor_reduce(acc);
  if (reduced == 0xdeadbeefu && (threadIdx.x & 31) == 0) {
    sink[blockIdx.x] = reduced;
  }
}

// Heavy bounded FP32 FMA burn kernel to push GPU into sustained TDP clock state without +Inf overflow.
__global__ void k_tdp_burn(float* __restrict__ sink, int loops) {
  float a = 0.25f + (float)(threadIdx.x & 31) * 1e-3f;
  float b = -0.35f + (float)(blockIdx.x & 31) * 1e-3f;
  float c = 0.15f;
  float d = -0.20f;
  for (int i = 0; i < loops; ++i) {
    a = fmaf(a, -0.99997f, 0.50f);
    b = fmaf(b, -0.99993f, 0.25f);
    c = fmaf(c, -0.99991f, 0.125f);
    d = fmaf(d, -0.99989f, 0.0625f);
  }
  float sum = a + b + c + d;
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  if (sum == 123456.789f && (threadIdx.x & 31) == 0) {
    sink[blockIdx.x] = sum;
  }
}

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static size_t read_linux_mem_available_bytes() {
#ifdef __linux__
  FILE* f = fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t avail = 0;
  while (fgets(line, sizeof(line), f)) {
    unsigned long long kib = 0;
    if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
      avail = (size_t)kib * 1024ULL;
      break;
    }
  }
  fclose(f);
  return avail;
#else
  return 0;
#endif
}

static size_t effective_free_gpu_bytes(const cudaDeviceProp& prop, size_t free_mem, size_t total_mem) {
  if (!prop.integrated) return free_mem;
  size_t avail = read_linux_mem_available_bytes();
  if (avail == 0) return free_mem;
  size_t uma_safe = std::min(total_mem, (avail / 4) * 3);
  return std::max(free_mem, uma_safe);
}

int main(int argc, char** argv) {
  int device = 0;
  int burn_ms = 0;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) {
      device = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--burn-ms") == 0 && i + 1 < argc) {
      burn_ms = atoi(argv[++i]);
    }
  }

  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  // Optional standalone burn mode for external TDP clock sampling.
  if (burn_ms > 0) {
    float* d_sink = nullptr;
    int grid = prop.multiProcessorCount * 8;
    CUDA_CHECK(cudaMalloc(&d_sink, (size_t)grid * sizeof(float)));
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    float elapsed = 0.0f;
    while (elapsed < (float)burn_ms) {
      k_tdp_burn<<<grid, 256>>>(d_sink, 40000);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(t1));
      CUDA_CHECK(cudaEventSynchronize(t1));
      CUDA_CHECK(cudaEventElapsedTime(&elapsed, t0, t1));
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_sink));
    printf("{\"burn_elapsed_ms\": %.1f}\n", elapsed);
    return 0;
  }

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // 1. Standalone launch overhead (batch of 256 empty kernels).
  const int kBatch = 256;
  std::vector<double> launch_us;
  for (int rep = 0; rep < 25; ++rep) {
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int k = 0; k < kBatch; ++k) {
      k_empty<<<1, 1>>>();
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 5) launch_us.push_back((ms * 1000.0) / kBatch);
  }

  // 2. CUDA Graph per-node overhead (256 empty nodes captured into a graph).
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int k = 0; k < kBatch; ++k) {
    k_empty<<<1, 1, 0, stream>>>();
    CUDA_CHECK(cudaGetLastError());
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
#else
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif

  std::vector<double> graph_us;
  for (int rep = 0; rep < 25; ++rep) {
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 5) graph_us.push_back((ms * 1000.0) / kBatch);
  }
  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));

  // 3. Indirect gather: L2-resident (MIO/LSU bound) vs VRAM-cold.
  size_t l2_bytes = (prop.l2CacheSize > 0) ? (size_t)prop.l2CacheSize : (4ULL << 20);
  size_t warm_bytes = 512ULL << 10;  // 512 KiB fits comfortably inside even small L2 caches
  while (warm_bytes * 4 < l2_bytes && warm_bytes < (16ULL << 20)) {
    warm_bytes <<= 1;
  }
  size_t cold_bytes = 256ULL << 20;  // power-of-two size exceeding L2
  while (cold_bytes < l2_bytes * 4 && cold_bytes < (1024ULL << 20)) {
    cold_bytes <<= 1;
  }
  size_t free_mem = 0, total_mem = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
  size_t eff_free = effective_free_gpu_bytes(prop, free_mem, total_mem);
  size_t budget_base = prop.integrated ? std::min<size_t>(eff_free, 2ULL << 30) : eff_free;
  while (cold_bytes > budget_base / 4 && cold_bytes > (16ULL << 20)) {
    cold_bytes >>= 1;
  }
  if (warm_bytes > cold_bytes) warm_bytes = cold_bytes;

  uint32_t* d_table = nullptr;
  uint32_t* d_sink = nullptr;
  uint4* d_flush = nullptr;
  uint4* d_flush_sink = nullptr;
  size_t flush_bytes = std::min<size_t>(std::max<size_t>(128ULL << 20, l2_bytes * 8), budget_base / 4);
  flush_bytes = (flush_bytes / sizeof(uint4)) * sizeof(uint4);
  if (flush_bytes < sizeof(uint4)) {
    fprintf(stderr, "Insufficient free GPU memory for microarch_bench (eff_free=%zu B)\n", eff_free);
    return 1;
  }
  int grid = prop.multiProcessorCount * 16;
  int block = 256;
  int gather_iters = 512;

  CUDA_CHECK(cudaMalloc(&d_table, cold_bytes));
  CUDA_CHECK(cudaMalloc(&d_sink, (size_t)grid * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
  CUDA_CHECK(cudaMalloc(&d_flush_sink, sizeof(uint4)));
  size_t flush_elems = flush_bytes / sizeof(uint4);
  size_t table_u4_elems = cold_bytes / sizeof(uint4);
  k_fill_incompressible_u4<<<grid, 256>>>((uint4*)d_table, table_u4_elems, 0x1122334455667788ULL);
  CUDA_CHECK(cudaGetLastError());
  k_fill_incompressible_u4<<<grid, 256>>>(d_flush, flush_elems, 0x8877665544332211ULL);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemset(d_flush_sink, 0x00, sizeof(uint4)));
  CUDA_CHECK(cudaDeviceSynchronize());

  double total_gathers = (double)grid * block * gather_iters;
  uint32_t warm_mask = (uint32_t)((warm_bytes / sizeof(uint32_t)) - 1);
  uint32_t cold_mask = (uint32_t)((cold_bytes / sizeof(uint32_t)) - 1);

  std::vector<double> warm_ms;
  for (int rep = 0; rep < 15; ++rep) {
    CUDA_CHECK(cudaEventRecord(ev0));
    k_gather<<<grid, block>>>(d_table, warm_mask, gather_iters, d_sink);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 3) warm_ms.push_back((double)ms);
  }

  std::vector<double> cold_ms;
  for (int rep = 0; rep < 12; ++rep) {
    k_flush_l2<<<grid, 256>>>(d_flush, flush_elems, d_flush_sink);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev0));
    k_gather<<<grid, block>>>(d_table, cold_mask, gather_iters / 4, d_sink);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 2) cold_ms.push_back((double)ms);
  }

  double p50_warm_ms = median(warm_ms);
  double p50_cold_ms = median(cold_ms);
  double warm_gops = (p50_warm_ms > 0.0) ? ((total_gathers / (p50_warm_ms * 1e-3)) / 1e9) : 0.0;
  double cold_gops = (p50_cold_ms > 0.0) ? (((total_gathers / 4.0) / (p50_cold_ms * 1e-3)) / 1e9) : 0.0;

  printf("{\n");
  printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  printf("  \"launch_overhead_us\": %.3f,\n", median(launch_us));
  printf("  \"graph_node_overhead_us\": %.3f,\n", median(graph_us));
  printf("  \"gather_l2_gops\": %.2f,\n", warm_gops);
  printf("  \"gather_l2_table_mib\": %.1f,\n", (double)warm_bytes / (1024.0 * 1024.0));
  printf("  \"gather_vram_gops\": %.2f,\n", cold_gops);
  printf("  \"gather_vram_table_mib\": %.1f,\n", (double)cold_bytes / (1024.0 * 1024.0));
  printf("  \"gather_vram_effective_gbps\": %.2f\n", cold_gops * 4.0);
  printf("}\n");

  CUDA_CHECK(cudaFree(d_flush_sink));
  CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_table));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  return 0;
}
