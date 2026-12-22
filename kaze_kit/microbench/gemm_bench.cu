// Practical Tensor Core GEMM ceiling microbenchmark via cuBLASLt.
// Measures achievable TFLOPS/TOPS across M shapes (e.g., M=16..8192) for BF16,
// FP16, INT8 (IMMA), (on SM89+) FP8 E4M3, and (on SM100+ / CUDA 12.8+) native
// NVFP4 (E2M1 + VEC16_UE4M3) with cold L2 flush before every timed launch.
// Adapts buffer sizing safely for consumer/workstation GPUs and aarch64 UMA
// SoCs, degrading gracefully per-dtype if any format is unsupported at runtime.
// Also provides --burn-ms for sustained Tensor Core TDP clock.
//
// Build: nvcc -O3 -arch=sm_XX gemm_bench.cu -lcublasLt -o gemm_bench

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cctype>
#include <string>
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

#define LT_CHECK(call)                                                        \
  do {                                                                        \
    cublasStatus_t st__ = (call);                                             \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                      \
      fprintf(stderr, "cuBLASLt error at %s:%d: %d\n", __FILE__, __LINE__,    \
              (int)st__);                                                     \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t warp_xor_reduce(uint32_t v) {
  for (int off = 16; off > 0; off >>= 1) {
    v ^= __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Non-constant finite incompressible byte filler defeating DRAM lossless compression
// and ensuring realistic Tensor Core bit-toggle TDP power across BF16/FP16/FP8/INT8.
__global__ void k_fill_finite_random_u4(uint4* __restrict__ dst, size_t n, uint64_t seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint64_t a = splitmix64(seed ^ ((uint64_t)i * 2ULL));
    uint64_t b = splitmix64(seed ^ ((uint64_t)i * 2ULL + 1ULL));
    // Restrict every byte into [0x20..0x3f] (small finite positive values in BF16/FP16/FP8/INT8,
    // high mantissa entropy, zero NaN/Inf/denorm hazards across all 4 dtypes).
    uint64_t mask = 0x1f1f1f1f1f1f1f1fULL;
    uint64_t bias = 0x2020202020202020ULL;
    a = (a & mask) | bias;
    b = (b & mask) | bias;
    dst[i] = make_uint4((uint32_t)a, (uint32_t)(a >> 32), (uint32_t)b, (uint32_t)(b >> 32));
  }
}

// Streaming L2-allocating read (__ldcg) over pre-initialized dFlush (>= 8x L2)
// so prior dirty L2 lines flush before ev0 and L2 starts 100% clean.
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

#if defined(CUBLAS_VER_MAJOR) && \
    (CUBLAS_VER_MAJOR >= 13 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#define KAZE_HAS_NVFP4_CUBLASLT 1
#else
#define KAZE_HAS_NVFP4_CUBLASLT 0
#endif

struct GemmSpec {
  const char* name;
  cudaDataType_t ta;
  cudaDataType_t tb;
  cudaDataType_t tc;
  cudaDataType_t scale_type;
  cublasComputeType_t compute;
  size_t elem_a;
  size_t elem_b;
  size_t elem_c;
  bool needs_fp8_scales;
  bool fast_accum;
  bool is_nvfp4;
  int min_cc;  // major * 10 + minor
};

struct GemmResult {
  int m;
  int n;
  int k;
  double tflops;
  double p50_ms;
  bool ok;
};

static GemmResult run_gemm_shape(cublasLtHandle_t lt, const GemmSpec& sp,
                                 int m, int n, int k, void* dA, void* dB,
                                 void* dC, void* dWs, size_t ws_bytes,
                                 float* dScale, void* dSfA, void* dSfB,
                                 const uint4* dFlush, uint4* dFlushSink,
                                 size_t flush_elems, int flush_grid,
                                 int warmup, int iters, int burn_ms) {
  GemmResult res{m, n, k, 0.0, 0.0, false};
  if (sp.is_nvfp4 && ((m % 16) != 0 || (n % 16) != 0 || (k % 32) != 0)) {
    return res;
  }

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  auto cleanup = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (desc) cublasLtMatmulDescDestroy(desc);
  };

  if (cublasLtMatmulDescCreate(&desc, sp.compute, sp.scale_type) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return res;
  }

  // Compute C_col(N, M) = B_col(N, K) * A_col(K, M) => TN layout (standard FP8/BF16/NVFP4 fast path).
  cublasOperation_t op_t = CUBLAS_OP_T;
  cublasOperation_t op_n = CUBLAS_OP_N;
  if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return res;
  }
  if (sp.needs_fp8_scales) {
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScale, sizeof(dScale)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScale, sizeof(dScale)) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return res;
    }
  }
#if KAZE_HAS_NVFP4_CUBLASLT
  if (sp.is_nvfp4) {
    if (!dSfA || !dSfB) {
      cleanup();
      return res;
    }
    cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    // Note: cuBLASLt operand A is B_col(K, N) and operand B is A_col(K, M).
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSfB, sizeof(dSfB)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSfA, sizeof(dSfA)) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return res;
    }
  }
#else
  (void)dSfA;
  (void)dSfB;
#endif
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
  if (sp.fast_accum) {
    int8_t fast_accum = 1;
    (void)cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
  }
#endif

  // A_lt is (K, N) col-major transposed -> (N, K); B_lt is (K, M) col-major -> (K, M); C_lt is (N, M) col-major.
  if (cublasLtMatrixLayoutCreate(&layA, sp.tb, k, n, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&layB, sp.ta, k, m, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&layC, sp.tc, n, m, n) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return res;
  }
  if (sp.is_nvfp4) {
    cublasLtOrder_t order_col = CUBLASLT_ORDER_COL;
    (void)cublasLtMatrixLayoutSetAttribute(layA, CUBLASLT_MATRIX_LAYOUT_ORDER, &order_col, sizeof(order_col));
    (void)cublasLtMatrixLayoutSetAttribute(layB, CUBLASLT_MATRIX_LAYOUT_ORDER, &order_col, sizeof(order_col));
    (void)cublasLtMatrixLayoutSetAttribute(layC, CUBLASLT_MATRIX_LAYOUT_ORDER, &order_col, sizeof(order_col));
  }

  const int kMaxAlgos = 8;
  cublasLtMatmulHeuristicResult_t algos[kMaxAlgos];
  int found = 0;
  cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
      lt, desc, layA, layB, layC, layC, pref, kMaxAlgos, algos, &found);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
  if ((hs != CUBLAS_STATUS_SUCCESS || found == 0) && sp.fast_accum) {
    int8_t fast_accum = 0;
    (void)cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    found = 0;
    hs = cublasLtMatmulAlgoGetHeuristic(
        lt, desc, layA, layB, layC, layC, pref, kMaxAlgos, algos, &found);
  }
#endif
  if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
    cleanup();
    return res;
  }

  float alpha_f = 1.0f, beta_f = 0.0f;
  int32_t alpha_i = 1, beta_i = 0;
  const void* alpha_ptr = (sp.scale_type == CUDA_R_32I) ? (const void*)&alpha_i : (const void*)&alpha_f;
  const void* beta_ptr = (sp.scale_type == CUDA_R_32I) ? (const void*)&beta_i : (const void*)&beta_f;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
    cudaGetLastError();
    if (ev0) (void)cudaEventDestroy(ev0);
    if (ev1) (void)cudaEventDestroy(ev1);
    cleanup();
    return res;
  }

  // Pick fastest heuristic algo under cold-L2 conditions (2 timed runs, strictly non-fatal).
  auto pick_best_algo = [&]() -> int {
    int best_idx = -1;
    float best_ms = 1e30f;
    for (int a = 0; a < found; ++a) {
      cublasStatus_t st = cublasLtMatmul(
          lt, desc, alpha_ptr, dB, layA, dA, layB, beta_ptr, dC, layC, dC, layC,
          &algos[a].algo, dWs, ws_bytes, 0);
      if (st != CUBLAS_STATUS_SUCCESS) {
        (void)cudaGetLastError();
        continue;
      }
      if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        continue;
      }
      bool algo_ok = true;
      float total_ms = 0.0f;
      for (int r = 0; r < 2; ++r) {
        k_flush_l2<<<flush_grid, 256>>>(dFlush, flush_elems, dFlushSink);
        if (cudaGetLastError() != cudaSuccess || cudaEventRecord(ev0) != cudaSuccess) {
          (void)cudaGetLastError();
          algo_ok = false;
          break;
        }
        cublasStatus_t st_r = cublasLtMatmul(
            lt, desc, alpha_ptr, dB, layA, dA, layB, beta_ptr, dC, layC, dC, layC,
            &algos[a].algo, dWs, ws_bytes, 0);
        if (st_r != CUBLAS_STATUS_SUCCESS) {
          (void)cudaGetLastError();
          algo_ok = false;
          break;
        }
        if (cudaEventRecord(ev1) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) {
          (void)cudaGetLastError();
          algo_ok = false;
          break;
        }
        float rep_ms = 0.0f;
        if (cudaEventElapsedTime(&rep_ms, ev0, ev1) != cudaSuccess) {
          (void)cudaGetLastError();
          algo_ok = false;
          break;
        }
        total_ms += rep_ms;
      }
      if (algo_ok && total_ms < best_ms) {
        best_ms = total_ms;
        best_idx = a;
      }
    }
    return best_idx;
  };

  int best_idx = pick_best_algo();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
  if (best_idx < 0 && sp.fast_accum) {
    int8_t fast_accum = 0;
    (void)cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(
            lt, desc, layA, layB, layC, layC, pref, kMaxAlgos, algos, &found) == CUBLAS_STATUS_SUCCESS &&
        found > 0) {
      best_idx = pick_best_algo();
    }
  }
#endif

  if (best_idx >= 0) {
    if (burn_ms > 0) {
      // Launch 12 back-to-back GEMMs per event sync so host bubbles never under-heat TDP.
      const int kBurnBatch = 12;
      bool burn_ok = (cudaEventRecord(ev0) == cudaSuccess);
      if (!burn_ok) (void)cudaGetLastError();
      float elapsed = 0.0f;
      while (burn_ok && elapsed < (float)burn_ms) {
        for (int b = 0; b < kBurnBatch; ++b) {
          cublasStatus_t st_b = cublasLtMatmul(
              lt, desc, alpha_ptr, dB, layA, dA, layB, beta_ptr, dC, layC, dC, layC,
              &algos[best_idx].algo, dWs, ws_bytes, 0);
          if (st_b != CUBLAS_STATUS_SUCCESS) {
            (void)cudaGetLastError();
            burn_ok = false;
            break;
          }
        }
        if (!burn_ok) break;
        if (cudaEventRecord(ev1) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess ||
            cudaEventElapsedTime(&elapsed, ev0, ev1) != cudaSuccess) {
          (void)cudaGetLastError();
          burn_ok = false;
          break;
        }
      }
      if (burn_ok) {
        res.p50_ms = (double)elapsed;
        res.ok = true;
      }
    } else {
      std::vector<double> samples;
      samples.reserve(iters);
      bool sweep_ok = true;
      for (int i = 0; i < warmup + iters; ++i) {
        k_flush_l2<<<flush_grid, 256>>>(dFlush, flush_elems, dFlushSink);
        if (cudaGetLastError() != cudaSuccess || cudaEventRecord(ev0) != cudaSuccess) {
          (void)cudaGetLastError();
          sweep_ok = false;
          break;
        }
        cublasStatus_t st_s = cublasLtMatmul(
            lt, desc, alpha_ptr, dB, layA, dA, layB, beta_ptr, dC, layC, dC, layC,
            &algos[best_idx].algo, dWs, ws_bytes, 0);
        if (st_s != CUBLAS_STATUS_SUCCESS) {
          (void)cudaGetLastError();
          sweep_ok = false;
          break;
        }
        if (cudaEventRecord(ev1) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) {
          (void)cudaGetLastError();
          sweep_ok = false;
          break;
        }
        if (i >= warmup) {
          float ms = 0.0f;
          if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
            (void)cudaGetLastError();
            sweep_ok = false;
            break;
          }
          samples.push_back((double)ms);
        }
      }
      if (sweep_ok && !samples.empty()) {
        double p50 = median(samples);
        double flops = 2.0 * (double)m * (double)n * (double)k;
        res.p50_ms = p50;
        res.tflops = (p50 > 0.0) ? ((flops / (p50 * 1e-3)) / 1e12) : 0.0;
        res.ok = true;
      }
    }
  }

  (void)cudaEventDestroy(ev0);
  (void)cudaEventDestroy(ev1);
  cleanup();
  return res;
}

static std::vector<int> parse_ints(const char* s) {
  std::vector<int> out;
  const char* p = s;
  while (*p) {
    char* end = nullptr;
    long v = strtol(p, &end, 10);
    if (end == p) break;
    if (v > 0) out.push_back((int)v);
    p = (*end == ',') ? end + 1 : end;
  }
  return out;
}

static std::vector<std::string> parse_csv_lower(const char* s) {
  std::vector<std::string> out;
  std::string cur;
  for (const char* p = s; ; ++p) {
    if (*p == ',' || *p == '\0') {
      size_t start = 0;
      while (start < cur.size() && std::isspace((unsigned char)cur[start])) ++start;
      size_t end = cur.size();
      while (end > start && std::isspace((unsigned char)cur[end - 1])) --end;
      if (end > start) {
        std::string tok;
        for (size_t i = start; i < end; ++i) {
          tok.push_back((char)std::tolower((unsigned char)cur[i]));
        }
        out.push_back(tok);
      }
      cur.clear();
      if (*p == '\0') break;
    } else {
      cur.push_back(*p);
    }
  }
  return out;
}

static bool dtype_allowed(const std::vector<std::string>& filter, const char* name) {
  if (filter.empty()) return true;
  for (const auto& f : filter) {
    if (f == name) return true;
  }
  return false;
}

int main(int argc, char** argv) {
  int device = 0;
  int n = 4096, k = 4096;
  int warmup = 4, iters = 12;
  int burn_ms = 0;
  std::vector<int> m_list = {16, 32, 64, 128, 256, 512, 2048, 8192};
  std::vector<std::string> dtype_filter;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) device = atoi(argv[++i]);
    else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
    else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    else if (strcmp(argv[i], "--burn-ms") == 0 && i + 1 < argc) burn_ms = atoi(argv[++i]);
    else if (strcmp(argv[i], "--m-list") == 0 && i + 1 < argc) m_list = parse_ints(argv[++i]);
    else if (strcmp(argv[i], "--dtypes") == 0 && i + 1 < argc) dtype_filter = parse_csv_lower(argv[++i]);
  }
  iters = std::max(1, iters);
  warmup = std::max(0, warmup);

  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int cc = prop.major * 10 + prop.minor;

  size_t l2_bytes = (prop.l2CacheSize > 0) ? (size_t)prop.l2CacheSize : (4ULL << 20);
  size_t free_mem = 0, total_mem = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
  size_t eff_free = effective_free_gpu_bytes(prop, free_mem, total_mem);
  size_t budget_base = prop.integrated ? std::min<size_t>(eff_free, 3ULL << 30) : eff_free;

  size_t flush_bytes = std::min<size_t>(std::max<size_t>(128ULL << 20, l2_bytes * 8), budget_base / 5);
  flush_bytes = (flush_bytes / sizeof(uint4)) * sizeof(uint4);
  size_t ws_bytes = std::min<size_t>(32ULL << 20, budget_base / 16);

  auto sf_bytes = [](int rows, int k_dim) -> size_t {
    size_t r = (((size_t)rows + 127) / 128) * 128;
    size_t c = ((((size_t)k_dim + 15) / 16) + 3) / 4 * 4;
    return std::max<size_t>(512, r * c);
  };
  auto mem_need = [&](int m) -> size_t {
    return (size_t)m * (size_t)k * 2 + (size_t)m * (size_t)n * 4 + (size_t)n * (size_t)k * 2 +
           sf_bytes(m, k) + sf_bytes(n, k) + flush_bytes + ws_bytes + sizeof(float) + sizeof(uint4);
  };

  // Filter m_list / cap max_m safely for small-VRAM GPUs and UMA SoCs (C may be int32).
  size_t max_budget = (budget_base * 2) / 3;
  int max_m = 0;
  if (burn_ms > 0) {
    // Burn mode caps max_m <= 4096 (do not allocate for sweep m_list's 8192).
    max_m = 4096;
    while (max_m > 16 && mem_need(max_m) > max_budget) {
      max_m /= 2;
    }
  } else {
    std::vector<int> safe_m;
    for (int m : m_list) {
      if (mem_need(m) <= max_budget) safe_m.push_back(m);
    }
    if (safe_m.empty()) {
      int fallback_m = 128;
      while (fallback_m > 16 && mem_need(fallback_m) > max_budget) {
        fallback_m /= 2;
      }
      safe_m.push_back(fallback_m);
    }
    m_list = safe_m;
    for (int m : m_list) max_m = std::max(max_m, m);
    while (max_m > 16 && mem_need(max_m) > max_budget) {
      max_m /= 2;
    }
  }

  size_t final_need = mem_need(max_m);
  if (final_need > eff_free || flush_bytes < sizeof(uint4)) {
    fprintf(stderr, "Insufficient free GPU memory: need %zu bytes (M=%d, N=%d, K=%d), eff_free %zu bytes\n",
            final_need, max_m, n, k, eff_free);
    return 1;
  }

  auto align16 = [](size_t bytes) -> size_t { return ((bytes + 15) / 16) * 16; };
  size_t max_a = align16((size_t)max_m * (size_t)k * 2);
  size_t max_b = align16((size_t)n * (size_t)k * 2);
  size_t max_c = align16((size_t)max_m * (size_t)n * 4);
  size_t sf_a_bytes = align16(sf_bytes(max_m, k));
  size_t sf_b_bytes = align16(sf_bytes(n, k));

  void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dWs = nullptr;
  void *dSfA = nullptr, *dSfB = nullptr;
  uint4* dFlush = nullptr;
  uint4* dFlushSink = nullptr;
  float* dScale = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, max_a));
  CUDA_CHECK(cudaMalloc(&dB, max_b));
  CUDA_CHECK(cudaMalloc(&dC, max_c));
  CUDA_CHECK(cudaMalloc(&dWs, ws_bytes));
  CUDA_CHECK(cudaMalloc(&dSfA, sf_a_bytes));
  CUDA_CHECK(cudaMalloc(&dSfB, sf_b_bytes));
  CUDA_CHECK(cudaMalloc(&dFlush, flush_bytes));
  CUDA_CHECK(cudaMalloc(&dFlushSink, sizeof(uint4)));
  CUDA_CHECK(cudaMalloc(&dScale, sizeof(float)));
  int flush_grid = prop.multiProcessorCount * 16;
  size_t flush_elems = flush_bytes / sizeof(uint4);
  // Bounded finite incompressible init defeating DRAM lossless compression and giving realistic TDP power.
  k_fill_finite_random_u4<<<flush_grid, 256>>>((uint4*)dA, max_a / sizeof(uint4), 0x1111222233334444ULL);
  CUDA_CHECK(cudaGetLastError());
  k_fill_finite_random_u4<<<flush_grid, 256>>>((uint4*)dB, max_b / sizeof(uint4), 0x5555666677778888ULL);
  CUDA_CHECK(cudaGetLastError());
  k_fill_finite_random_u4<<<flush_grid, 256>>>(dFlush, flush_elems, 0x9999aaaabbbbccccULL);
  CUDA_CHECK(cudaGetLastError());
  // 0x38 = 1.0 in UE4M3 (exp=7, bias=7, mant=0) for block-scaled NVFP4 factors.
  CUDA_CHECK(cudaMemset(dSfA, 0x38, sf_a_bytes));
  CUDA_CHECK(cudaMemset(dSfB, 0x38, sf_b_bytes));
  CUDA_CHECK(cudaMemset(dC, 0x00, max_c));
  CUDA_CHECK(cudaMemset(dFlushSink, 0x00, sizeof(uint4)));
  float one = 1.0f;
  CUDA_CHECK(cudaMemcpy(dScale, &one, sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());

  cublasLtHandle_t lt = nullptr;
  LT_CHECK(cublasLtCreate(&lt));

  std::vector<GemmSpec> specs = {
      {"bf16", CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, 2, 2, 2, false, false, false, 80},
      {"fp16", CUDA_R_16F,  CUDA_R_16F,  CUDA_R_16F,  CUDA_R_32F, CUBLAS_COMPUTE_32F, 2, 2, 2, false, false, false, 70},
      {"int8", CUDA_R_8I,   CUDA_R_8I,   CUDA_R_32I,  CUDA_R_32I, CUBLAS_COMPUTE_32I, 1, 1, 4, false, false, false, 75},
  };
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
  specs.push_back(
      {"fp8", CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1, 1, 2, true, true, false, 89});
#endif
#if KAZE_HAS_NVFP4_CUBLASLT
  specs.push_back(
      {"nvfp4", CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1, 1, 2, false, false, true, 100});
#endif

  int exit_code = 0;
  // Tensor Core TDP burn mode: explicit priority fp8 (>=89) -> bf16 (>=80) -> fp16 (>=70).
  if (burn_ms > 0) {
    const char* burn_prio[] = {"fp8", "bf16", "fp16"};
    int burn_m = std::min(max_m, 4096);
    bool succeeded = false;
    const GemmSpec* used_sp = nullptr;
    GemmResult last_res{burn_m, n, k, 0.0, 0.0, false};
    for (const char* target : burn_prio) {
      const GemmSpec* sp_ptr = nullptr;
      for (const auto& sp : specs) {
        if (strcmp(sp.name, target) == 0 && cc >= sp.min_cc) {
          sp_ptr = &sp;
          break;
        }
      }
      if (!sp_ptr) continue;
      used_sp = sp_ptr;
      last_res = run_gemm_shape(lt, *sp_ptr, burn_m, n, k, dA, dB, dC, dWs, ws_bytes,
                                dScale, dSfA, dSfB, dFlush, dFlushSink, flush_elems, flush_grid,
                                0, 0, burn_ms);
      if (last_res.ok) {
        succeeded = true;
        break;
      }
      fprintf(stderr, "warn: TDP burn dtype '%s' failed on sm_%d; trying next priority dtype\n",
              sp_ptr->name, cc);
    }
    printf("{\"burn_dtype\": \"%s\", \"burn_elapsed_ms\": %.1f, \"ok\": %s}\n",
           used_sp ? used_sp->name : "none", last_res.p50_ms, succeeded ? "true" : "false");
    if (!succeeded) {
      fprintf(stderr, "error: all Tensor Core TDP burn dtypes (fp8/bf16/fp16) failed on sm_%d\n", cc);
      exit_code = 1;
    }
  } else {
    // Buffer completed per-dtype results before printing so any late dtype failure (e.g.
    // unsupported/sticky nvfp4 on a specific driver) never truncates stdout JSON.
    std::vector<std::pair<std::string, std::vector<GemmResult>>> completed;
    for (const auto& sp : specs) {
      if (cc < sp.min_cc) continue;
      if (!dtype_allowed(dtype_filter, sp.name)) continue;
      std::vector<GemmResult> ok_rows;
      for (int m : m_list) {
        if (m > max_m) continue;
        GemmResult r = run_gemm_shape(lt, sp, m, n, k, dA, dB, dC, dWs, ws_bytes,
                                      dScale, dSfA, dSfB, dFlush, dFlushSink, flush_elems, flush_grid,
                                      warmup, iters, 0);
        if (r.ok) ok_rows.push_back(r);
      }
      if (!ok_rows.empty()) {
        completed.push_back({sp.name, std::move(ok_rows)});
      }
    }
    printf("{\n  \"source\": \"cublasLt\",\n  \"gemm_sol_tflops\": {\n");
    for (size_t di = 0; di < completed.size(); ++di) {
      const auto& dt_name = completed[di].first;
      const auto& ok_rows = completed[di].second;
      if (di > 0) printf(",\n");
      printf("    \"%s\": {\n      \"gemm\": [\n", dt_name.c_str());
      for (size_t i = 0; i < ok_rows.size(); ++i) {
        const auto& r = ok_rows[i];
        printf("        {\"m\": %d, \"n\": %d, \"k\": %d, \"tflops\": %.2f, \"p50_ms\": %.4f, \"source\": \"cublasLt\", \"l2_flush\": \"cold\"}%s\n",
               r.m, r.n, r.k, r.tflops, r.p50_ms, (i + 1 < ok_rows.size()) ? "," : "");
      }
      printf("      ]\n    }");
    }
    printf("\n  }\n}\n");
    fflush(stdout);
  }

  (void)cublasLtDestroy(lt);
  (void)cudaFree(dScale);
  (void)cudaFree(dFlushSink);
  (void)cudaFree(dFlush);
  (void)cudaFree(dSfB);
  (void)cudaFree(dSfA);
  (void)cudaFree(dWs);
  (void)cudaFree(dC);
  (void)cudaFree(dB);
  (void)cudaFree(dA);
  return exit_code;
}
