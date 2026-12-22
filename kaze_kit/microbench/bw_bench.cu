// Practical GPU VRAM read/write/mixed bandwidth and working-set microbenchmark.
// Measures achievable GPU memory ceilings across R:W ratios with cold L2 flush
// and incompressible SplitMix64 payloads before every timed launch. Supports
// discrete GDDR/HBM GPUs and unified-memory (UMA / aarch64) devices with zero
// hardcoded SM assumptions. Emits JSON to stdout.
//
// Build: nvcc -O3 -arch=sm_XX bw_bench.cu -o bw_bench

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

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Deterministic incompressible buffer initializer defeating GPU L2/DRAM
// lossless compression (GComp/ILC).
__global__ void k_fill_incompressible(uint4* __restrict__ dst, size_t n,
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

// 100% read: streaming uint4 loads with warp reduction preventing non-lane-0 DCE.
// `reps > 1` uses __ldcg (bypass L1, cache in L2) with 256B-aligned per-rep shift to measure
// true L2 bandwidth without L1 residency, sector splits, or compiler hoisting.
__global__ void k_read_100(const uint4* __restrict__ src,
                           uint4* __restrict__ sink, size_t n, int reps) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint4 acc = make_uint4(0, 0, 0, 0);
  if (reps == 1) {
    for (size_t i = idx; i < n; i += stride) {
      uint4 v = __ldg(src + i);
      acc.x ^= v.x;
      acc.y ^= v.y;
      acc.z ^= v.z;
      acc.w ^= v.w;
    }
  } else {
    for (int r = 0; r < reps; ++r) {
      // Shift by multiples of 4096 uint4 (64 KiB, exact 256B sector multiple).
      size_t shift = (((size_t)r * 4096ULL) % n) & ~size_t(15);
      for (size_t i = idx; i < n; i += stride) {
        size_t p = i + shift;
        if (p >= n) p -= n;
        uint4 v = __ldcg(src + p);
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
      }
    }
  }
  uint32_t reduced = warp_xor_reduce(acc.x ^ acc.y ^ acc.z ^ acc.w);
  if (reduced == 0xdeadbeefu && (threadIdx.x & 31) == 0) {
    sink[blockIdx.x].x = reduced;
  }
}

// 0% read / 100% write: streaming cache-evict (__stcs) uint4 stores with incompressible payloads.
__global__ void k_write_100(uint4* __restrict__ dst, size_t n, uint32_t seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint64_t seed64 = ((uint64_t)seed << 32) | (uint64_t)(seed ^ 0x9e3779b9u);
  for (size_t i = idx; i < n; i += stride) {
    uint64_t a = splitmix64(seed64 ^ (uint64_t)i);
    uint64_t b = a ^ 0xa5a55a5a3c3cc3c3ULL;
    __stcs(dst + i, make_uint4((uint32_t)a, (uint32_t)(a >> 32), (uint32_t)b,
                               (uint32_t)(b >> 32)));
  }
}

// 50% read / 50% write: 1 read -> 1 write (copy).
__global__ void k_rw_50_50(const uint4* __restrict__ src,
                           uint4* __restrict__ dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    dst[i] = __ldg(src + i);
  }
}

// 67% read / 33% write: 2 reads -> 1 write (e.g., elementwise add / silu_mul).
__global__ void k_rw_67_33(const uint4* __restrict__ a,
                           const uint4* __restrict__ b,
                           uint4* __restrict__ dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint4 va = __ldg(a + i);
    uint4 vb = __ldg(b + i);
    dst[i] = make_uint4(va.x ^ vb.x, va.y ^ vb.y, va.z ^ vb.z, va.w ^ vb.w);
  }
}

// 80% read / 20% write: 4 reads -> 1 write (e.g., fused norm/quant or 4-input reduce).
__global__ void k_rw_80_20(const uint4* __restrict__ a,
                           const uint4* __restrict__ b,
                           const uint4* __restrict__ c,
                           const uint4* __restrict__ d,
                           uint4* __restrict__ dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint4 va = __ldg(a + i);
    uint4 vb = __ldg(b + i);
    uint4 vc = __ldg(c + i);
    uint4 vd = __ldg(d + i);
    dst[i] = make_uint4(va.x ^ vb.x ^ vc.x ^ vd.x, va.y ^ vb.y ^ vc.y ^ vd.y,
                        va.z ^ vb.z ^ vc.z ^ vd.z, va.w ^ vb.w ^ vc.w ^ vd.w);
  }
}

// 33% read / 67% write: 1 read -> 2 writes (e.g., FP8/INT4 -> BF16 dequant / unpack).
__global__ void k_rw_33_67(const uint4* __restrict__ src,
                           uint4* __restrict__ d0, uint4* __restrict__ d1,
                           size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint4 v = __ldg(src + i);
    d0[i] = v;
    d1[i] = make_uint4(v.x ^ 1u, v.y ^ 1u, v.z ^ 1u, v.w ^ 1u);
  }
}

struct Stats {
  double p10_gbps;
  double p50_gbps;
  double p90_gbps;
  double p50_ms;
};

static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double pos = p * (double)(v.size() - 1);
  size_t lo = (size_t)pos;
  size_t hi = std::min(lo + 1, v.size() - 1);
  double frac = pos - (double)lo;
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

template <typename Fn>
static Stats measure(Fn&& fn, const uint4* flush_buf, uint4* flush_sink,
                     size_t flush_elems, int flush_grid, double total_bytes,
                     int warmup, int iters, bool do_flush) {
  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));
  std::vector<double> ms_samples;
  ms_samples.reserve(iters);

  for (int i = 0; i < warmup + iters; ++i) {
    if (do_flush) {
      k_flush_l2<<<flush_grid, 256>>>(flush_buf, flush_elems, flush_sink);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(ev_start));
    fn();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    if (i >= warmup) {
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      ms_samples.push_back((double)ms);
    }
  }
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));

  std::vector<double> gbps;
  gbps.reserve(ms_samples.size());
  for (double ms : ms_samples) {
    gbps.push_back((ms > 0.0) ? ((total_bytes / (ms * 1e-3)) / 1e9) : 0.0);
  }
  Stats s;
  s.p10_gbps = percentile(gbps, 0.10);
  s.p50_gbps = percentile(gbps, 0.50);
  s.p90_gbps = percentile(gbps, 0.90);
  s.p50_ms = percentile(ms_samples, 0.50);
  return s;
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

static void print_json_escaped(const char* s) {
  putchar('"');
  for (const unsigned char* p = (const unsigned char*)s; p && *p; ++p) {
    unsigned char c = *p;
    switch (c) {
      case '"':  fputs("\\\"", stdout); break;
      case '\\': fputs("\\\\", stdout); break;
      case '\b': fputs("\\b", stdout); break;
      case '\f': fputs("\\f", stdout); break;
      case '\n': fputs("\\n", stdout); break;
      case '\r': fputs("\\r", stdout); break;
      case '\t': fputs("\\t", stdout); break;
      default:
        if (c < 0x20) {
          printf("\\u%04x", (unsigned int)c);
        } else {
          putchar((int)c);
        }
        break;
    }
  }
  putchar('"');
}

int main(int argc, char** argv) {
  int device = 0;
  int warmup = 5;
  int iters = 20;
  size_t target_mib = 512;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) {
      device = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--mib") == 0 && i + 1 < argc) {
      target_mib = (size_t)atoll(argv[++i]);
    }
  }
  iters = std::max(1, iters);
  warmup = std::max(0, warmup);

  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  size_t free_mem = 0, total_mem = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
  size_t eff_free = effective_free_gpu_bytes(prop, free_mem, total_mem);

  int clock_khz = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device) != cudaSuccess) {
    clock_khz = 0;
    cudaGetLastError();
  }

  size_t l2_bytes = (prop.l2CacheSize > 0) ? (size_t)prop.l2CacheSize : (4ULL << 20);
  size_t flush_bytes = std::max<size_t>(128ULL << 20, l2_bytes * 8);
  size_t total_bytes = std::max<size_t>(target_mib << 20, l2_bytes * 24);
  // Keep working set + flush safely inside free VRAM (<= 50% of effective free; capped at 2 GiB on UMA).
  size_t max_budget = eff_free / 2;
  if (prop.integrated) {
    max_budget = std::min<size_t>(max_budget, 2ULL << 30);
  }
  if (flush_bytes + total_bytes > max_budget) {
    flush_bytes = std::min(flush_bytes, max_budget / 3);
    total_bytes = max_budget - flush_bytes;
  }
  // Align total_bytes down to lcm(1,2,3,5) * 256 = 7680 bytes so every R/W slice
  // (n_all, n_2, n_3, n_5) starts on an exact 256-byte L2 sector boundary.
  size_t unit = 30 * 256;
  total_bytes = (total_bytes / unit) * unit;
  flush_bytes = (flush_bytes / 256) * 256;
  if (total_bytes < unit || flush_bytes < sizeof(uint4)) {
    fprintf(stderr,
            "Insufficient free GPU memory for bw_bench (eff_free=%zu B, total_bytes=%zu B, flush_bytes=%zu B)\n",
            eff_free, total_bytes, flush_bytes);
    return 1;
  }
  bool l2_flush_valid = (flush_bytes >= l2_bytes * 2);

  uint4* d_buf = nullptr;
  uint4* d_flush = nullptr;
  uint4* d_flush_sink = nullptr;
  uint4* d_sink = nullptr;
  int grid = prop.multiProcessorCount * 32;
  int flush_grid = prop.multiProcessorCount * 16;

  CUDA_CHECK(cudaMalloc(&d_buf, total_bytes));
  CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
  CUDA_CHECK(cudaMalloc(&d_flush_sink, sizeof(uint4)));
  CUDA_CHECK(cudaMalloc(&d_sink, (size_t)grid * sizeof(uint4)));

  size_t flush_elems = flush_bytes / sizeof(uint4);
  size_t n_all = total_bytes / sizeof(uint4);
  size_t n_2 = total_bytes / (2 * sizeof(uint4));
  size_t n_3 = total_bytes / (3 * sizeof(uint4));
  size_t n_5 = total_bytes / (5 * sizeof(uint4));

  k_fill_incompressible<<<grid, 256>>>(d_buf, n_all, 0x123456789abcdef0ULL);
  CUDA_CHECK(cudaGetLastError());
  k_fill_incompressible<<<flush_grid, 256>>>(d_flush, flush_elems, 0xfedcba9876543210ULL);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemset(d_flush_sink, 0x00, sizeof(uint4)));
  CUDA_CHECK(cudaDeviceSynchronize());

  Stats s_r100 = measure(
      [&]() { k_read_100<<<grid, 256>>>(d_buf, d_sink, n_all, 1); }, d_flush,
      d_flush_sink, flush_elems, flush_grid, (double)(n_all * sizeof(uint4)),
      warmup, iters, true);
  Stats s_w100 = measure(
      [&]() { k_write_100<<<grid, 256>>>(d_buf, n_all, 0x12345678u); },
      d_flush, d_flush_sink, flush_elems, flush_grid,
      (double)(n_all * sizeof(uint4)), warmup, iters, true);
  // Restore distinct incompressible payloads before mixed R/W kernels (never let memset poison them).
  k_fill_incompressible<<<grid, 256>>>(d_buf, n_all, 0x2468ace013579bdfULL);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  Stats s_50_50 = measure(
      [&]() { k_rw_50_50<<<grid, 256>>>(d_buf, d_buf + n_2, n_2); }, d_flush,
      d_flush_sink, flush_elems, flush_grid,
      (double)(2 * n_2 * sizeof(uint4)), warmup, iters, true);
  Stats s_67_33 = measure(
      [&]() {
        k_rw_67_33<<<grid, 256>>>(d_buf, d_buf + n_3, d_buf + 2 * n_3, n_3);
      },
      d_flush, d_flush_sink, flush_elems, flush_grid,
      (double)(3 * n_3 * sizeof(uint4)), warmup, iters, true);
  Stats s_80_20 = measure(
      [&]() {
        k_rw_80_20<<<grid, 256>>>(d_buf, d_buf + n_5, d_buf + 2 * n_5,
                                  d_buf + 3 * n_5, d_buf + 4 * n_5, n_5);
      },
      d_flush, d_flush_sink, flush_elems, flush_grid,
      (double)(5 * n_5 * sizeof(uint4)), warmup, iters, true);
  Stats s_33_67 = measure(
      [&]() {
        k_rw_33_67<<<grid, 256>>>(d_buf, d_buf + n_3, d_buf + 2 * n_3, n_3);
      },
      d_flush, d_flush_sink, flush_elems, flush_grid,
      (double)(3 * n_3 * sizeof(uint4)), warmup, iters, true);
  // Measure memset separately as a detail diagnostic, then refill incompressible data for WS sweep.
  Stats s_memset = measure(
      [&]() { CUDA_CHECK(cudaMemsetAsync(d_buf, 0x77, total_bytes)); },
      d_flush, d_flush_sink, flush_elems, flush_grid, (double)total_bytes,
      warmup, iters, true);
  k_fill_incompressible<<<grid, 256>>>(d_buf, n_all, 0x369cf258be147ad0ULL);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // Working-set sweep (warm L2 vs cold VRAM) on read-only and 50/50 copy.
  const size_t ws_mibs[] = {1, 4, 16, 64, 256, 512, 1024};
  printf("{\n");
  printf("  \"device\": ");
  print_json_escaped(prop.name);
  printf(",\n");
  printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  printf("  \"compute_cap\": \"%d.%d\",\n", prop.major, prop.minor);
  printf("  \"integrated\": %s,\n", prop.integrated ? "true" : "false");
  printf("  \"clock_rate_mhz\": %.1f,\n", (clock_khz > 0) ? ((double)clock_khz / 1000.0) : 0.0);
  printf("  \"memory_bus_width_bits\": %d,\n", prop.memoryBusWidth);
  printf("  \"total_vram_bytes\": %zu,\n", total_mem);
  printf("  \"l2_bytes\": %zu,\n", l2_bytes);
  printf("  \"flush_bytes\": %zu,\n", flush_bytes);
  printf("  \"l2_flush_valid\": %s,\n", l2_flush_valid ? "true" : "false");
  printf("  \"working_bytes\": %zu,\n", total_bytes);
  printf("  \"vram_bw_by_rw\": [\n");
  printf("    {\"name\": \"0R_100W_store\", \"read_frac\": 0.00, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f},\n",
         s_w100.p10_gbps, s_w100.p50_gbps, s_w100.p90_gbps, s_w100.p50_ms);
  printf("    {\"name\": \"0R_100W_memset\", \"read_frac\": 0.00, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f},\n",
         s_memset.p10_gbps, s_memset.p50_gbps, s_memset.p90_gbps, s_memset.p50_ms);
  printf("    {\"name\": \"33R_67W\", \"read_frac\": 0.333, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f},\n",
         s_33_67.p10_gbps, s_33_67.p50_gbps, s_33_67.p90_gbps, s_33_67.p50_ms);
  printf("    {\"name\": \"50R_50W\", \"read_frac\": 0.500, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f},\n",
         s_50_50.p10_gbps, s_50_50.p50_gbps, s_50_50.p90_gbps, s_50_50.p50_ms);
  printf("    {\"name\": \"67R_33W\", \"read_frac\": 0.667, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f},\n",
         s_67_33.p10_gbps, s_67_33.p50_gbps, s_67_33.p90_gbps, s_67_33.p50_ms);
  printf("    {\"name\": \"80R_20W\", \"read_frac\": 0.800, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f},\n",
         s_80_20.p10_gbps, s_80_20.p50_gbps, s_80_20.p90_gbps, s_80_20.p50_ms);
  printf("    {\"name\": \"100R_0W\", \"read_frac\": 1.000, \"p10_gbps\": %.2f, \"p50_gbps\": %.2f, \"p90_gbps\": %.2f, \"p50_ms\": %.4f}\n",
         s_r100.p10_gbps, s_r100.p50_gbps, s_r100.p90_gbps, s_r100.p50_ms);
  printf("  ],\n");

  printf("  \"working_set_sweep\": [\n");
  bool first = true;
  for (size_t mib : ws_mibs) {
    size_t req_bytes = mib << 20;
    if (req_bytes > total_bytes + unit) continue;
    size_t bytes = std::min(req_bytes, total_bytes);
    size_t ne = bytes / sizeof(uint4);
    size_t nh = bytes / (2 * sizeof(uint4));
    if (ne == 0 || nh == 0) continue;
    int ws_grid = std::min(grid, std::max(prop.multiProcessorCount * 2, (int)((ne + 255) / 256)));
    int warm_reps = (int)std::max<size_t>(1, (256ULL << 20) / bytes);
    Stats wr_warm = measure(
        [&]() { k_read_100<<<ws_grid, 256>>>(d_buf, d_sink, ne, warm_reps); },
        d_flush, d_flush_sink, flush_elems, flush_grid,
        (double)(ne * sizeof(uint4)) * warm_reps, warmup, iters, false);
    Stats wr_cold = measure(
        [&]() { k_read_100<<<ws_grid, 256>>>(d_buf, d_sink, ne, 1); }, d_flush,
        d_flush_sink, flush_elems, flush_grid, (double)(ne * sizeof(uint4)),
        warmup, iters, true);
    Stats wc_cold = measure(
        [&]() { k_rw_50_50<<<ws_grid, 256>>>(d_buf, d_buf + nh, nh); }, d_flush,
        d_flush_sink, flush_elems, flush_grid,
        (double)(2 * nh * sizeof(uint4)), warmup, iters, true);
    if (!first) printf(",\n");
    first = false;
    printf("    {\"mib\": %zu, \"read_warm_gbps\": %.2f, \"read_cold_gbps\": %.2f, \"copy_cold_gbps\": %.2f}",
           mib, wr_warm.p50_gbps, wr_cold.p50_gbps, wc_cold.p50_gbps);
  }
  printf("\n  ]\n}\n");

  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_flush_sink));
  CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_buf));
  return 0;
}
