#include <minisgl/tensor.h>
#include <minisgl/utils.cuh>
#include <minisgl/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

// ============================================================================
// Custom Flash Decoding for bs=1 with paged KV cache
//
// Replaces FlashInfer's BatchDecode + MergeStates with two smaller kernels:
//   1. flash_decode_partial: each block handles one chunk of KV positions
//      for one KV head group (GQA_RATIO Q heads)
//   2. flash_decode_reduce: merges partial results across chunks
//
// Optimized for: bs=1, H100, Qwen3-0.6B (head_dim=128, GQA=2)
// ============================================================================

static constexpr uint32_t WARP_SIZE = 32;

struct FlashDecodeParams {
  const __nv_bfloat16 *__restrict__ q; // [num_qo_heads, head_dim]
  const void *__restrict__ k_cache;    // paged KV cache for K
  const void *__restrict__ v_cache;    // paged KV cache for V
  const int32_t *__restrict__ indices; // [max_seq_len] page indices
  const int32_t *__restrict__ cu_seqlens_k; // [bs+1], cu_seqlens_k[1] = seq_len
  float *__restrict__ workspace;       // [max_splits, num_qo_heads, head_dim+2]
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t kv_stride_page;  // bytes between pages in KV cache
  uint32_t kv_stride_head;  // bytes between heads within a page
  float sm_scale;            // 1/sqrt(head_dim)
};

// Partial attention kernel
// Grid: (max_splits, num_kv_heads)
// Block: NUM_WARPS * 32 threads
// Each block: one chunk of positions × one KV head group (GQA_RATIO Q heads)
template <uint32_t HEAD_DIM, uint32_t GQA_RATIO, uint32_t CHUNK_SIZE,
          uint32_t NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 1) void flash_decode_partial_kernel(
    const __grid_constant__ FlashDecodeParams params) {

  constexpr uint32_t ELEMS_PER_THREAD = HEAD_DIM / WARP_SIZE; // 128/32=4

  const uint32_t split_idx = blockIdx.x;
  const uint32_t kv_head = blockIdx.y;
  const uint32_t warp_id = threadIdx.x / WARP_SIZE;
  const uint32_t lane_id = threadIdx.x % WARP_SIZE;

  const uint32_t seq_len = static_cast<uint32_t>(params.cu_seqlens_k[1]);
  const uint32_t chunk_start = split_idx * CHUNK_SIZE;

  // Shared memory for cross-warp reduction
  // Layout: [NUM_WARPS][GQA_RATIO][HEAD_DIM] for output
  //       + [NUM_WARPS][GQA_RATIO] for max_score
  //       + [NUM_WARPS][GQA_RATIO] for exp_sum
  extern __shared__ char smem_raw[];
  float *smem_out =
      reinterpret_cast<float *>(smem_raw); // [NUM_WARPS][GQA_RATIO][HEAD_DIM]
  float *smem_max =
      smem_out +
      NUM_WARPS * GQA_RATIO * HEAD_DIM; // [NUM_WARPS][GQA_RATIO]
  float *smem_exp =
      smem_max + NUM_WARPS * GQA_RATIO; // [NUM_WARPS][GQA_RATIO]

  // Early exit for chunks beyond seq_len
  if (chunk_start >= seq_len) {
    if (threadIdx.x == 0) {
#pragma unroll
      for (uint32_t q = 0; q < GQA_RATIO; q++) {
        uint32_t qo_head = kv_head * GQA_RATIO + q;
        float *ws = params.workspace +
                    (split_idx * params.num_qo_heads + qo_head) *
                        (HEAD_DIM + 2);
        ws[HEAD_DIM] = -INFINITY;
        ws[HEAD_DIM + 1] = 0.0f;
      }
    }
    return;
  }

  const uint32_t chunk_end = min(chunk_start + CHUNK_SIZE, seq_len);
  const uint32_t chunk_len = chunk_end - chunk_start;

  // Load Q vectors into registers
  float q_vals[GQA_RATIO][ELEMS_PER_THREAD];
#pragma unroll
  for (uint32_t q = 0; q < GQA_RATIO; q++) {
    uint32_t qo_head = kv_head * GQA_RATIO + q;
    const __nv_bfloat16 *q_ptr = params.q + qo_head * HEAD_DIM;
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      q_vals[q][e] =
          __bfloat162float(q_ptr[lane_id * ELEMS_PER_THREAD + e]);
    }
  }

  // Initialize online softmax state per warp
  float max_score[GQA_RATIO];
  float exp_sum_local[GQA_RATIO];
  float out_accum[GQA_RATIO][ELEMS_PER_THREAD];

#pragma unroll
  for (uint32_t q = 0; q < GQA_RATIO; q++) {
    max_score[q] = -INFINITY;
    exp_sum_local[q] = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      out_accum[q][e] = 0.0f;
    }
  }

  // Process positions: each warp handles different positions
  for (uint32_t pos_offset = warp_id; pos_offset < chunk_len;
       pos_offset += NUM_WARPS) {
    uint32_t global_pos = chunk_start + pos_offset;
    int32_t page_idx = params.indices[global_pos];

    // Load K vector
    const __nv_bfloat16 *k_ptr = reinterpret_cast<const __nv_bfloat16 *>(
        static_cast<const char *>(params.k_cache) +
        static_cast<int64_t>(page_idx) * params.kv_stride_page +
        static_cast<int64_t>(kv_head) * params.kv_stride_head);

    float k_vals[ELEMS_PER_THREAD];
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      k_vals[e] =
          __bfloat162float(k_ptr[lane_id * ELEMS_PER_THREAD + e]);
    }

    // Compute QK dot products for each Q head
#pragma unroll
    for (uint32_t q = 0; q < GQA_RATIO; q++) {
      float partial = 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
        partial += q_vals[q][e] * k_vals[e];
      }
      // Warp butterfly reduction
#pragma unroll
      for (uint32_t offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        partial += __shfl_xor_sync(0xffffffff, partial, offset);
      }
      float score = partial * params.sm_scale;

      // Load V vector (same location as K but from v_cache)
      // Note: V is loaded once and used for all Q heads
      // We load V inside the Q loop only for the first Q head
      // Actually we need V for accumulation, load outside Q loop

      // Online softmax update
      float old_max = max_score[q];
      float new_max = fmaxf(old_max, score);
      float exp_old = __expf(old_max - new_max);
      float exp_new = __expf(score - new_max);

#pragma unroll
      for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
        out_accum[q][e] = out_accum[q][e] * exp_old;
      }
      exp_sum_local[q] = exp_sum_local[q] * exp_old + exp_new;
      max_score[q] = new_max;
    }

    // Load V vector (once per position, shared across Q heads)
    const __nv_bfloat16 *v_ptr = reinterpret_cast<const __nv_bfloat16 *>(
        static_cast<const char *>(params.v_cache) +
        static_cast<int64_t>(page_idx) * params.kv_stride_page +
        static_cast<int64_t>(kv_head) * params.kv_stride_head);

    float v_vals[ELEMS_PER_THREAD];
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      v_vals[e] =
          __bfloat162float(v_ptr[lane_id * ELEMS_PER_THREAD + e]);
    }

    // Accumulate weighted V
#pragma unroll
    for (uint32_t q = 0; q < GQA_RATIO; q++) {
      // exp_new was computed above; need to recompute since we're outside the
      // Q loop However score is the same for all lanes (broadcast by
      // __shfl_xor) We need the exp_new for this Q head: exp(score -
      // max_score[q]) Since max_score[q] was just updated to new_max, and score
      // = new_max for the just-processed position: exp_new = exp(score -
      // max_score[q])

      // Actually, let's restructure to avoid recomputation
      // The issue is V is loaded after the Q loop
      // Let me restructure: load V first, then process all Q heads
    }
  }

  // RESTRUCTURED: The above has a bug - V accumulation needs exp_new
  // Let me rewrite the main loop properly

  // Reset state
#pragma unroll
  for (uint32_t q = 0; q < GQA_RATIO; q++) {
    max_score[q] = -INFINITY;
    exp_sum_local[q] = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      out_accum[q][e] = 0.0f;
    }
  }

  // Main loop (corrected): load K and V together, then process Q heads
  for (uint32_t pos_offset = warp_id; pos_offset < chunk_len;
       pos_offset += NUM_WARPS) {
    uint32_t global_pos = chunk_start + pos_offset;
    int32_t page_idx = params.indices[global_pos];

    const char *page_base_k = static_cast<const char *>(params.k_cache) +
                              static_cast<int64_t>(page_idx) * params.kv_stride_page +
                              static_cast<int64_t>(kv_head) * params.kv_stride_head;
    const char *page_base_v = static_cast<const char *>(params.v_cache) +
                              static_cast<int64_t>(page_idx) * params.kv_stride_page +
                              static_cast<int64_t>(kv_head) * params.kv_stride_head;

    const __nv_bfloat16 *k_ptr =
        reinterpret_cast<const __nv_bfloat16 *>(page_base_k);
    const __nv_bfloat16 *v_ptr =
        reinterpret_cast<const __nv_bfloat16 *>(page_base_v);

    // Load K
    float k_vals[ELEMS_PER_THREAD];
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      k_vals[e] =
          __bfloat162float(k_ptr[lane_id * ELEMS_PER_THREAD + e]);
    }

    // Load V
    float v_vals[ELEMS_PER_THREAD];
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      v_vals[e] =
          __bfloat162float(v_ptr[lane_id * ELEMS_PER_THREAD + e]);
    }

    // Process each Q head
#pragma unroll
    for (uint32_t q = 0; q < GQA_RATIO; q++) {
      // Compute QK dot product
      float partial = 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
        partial += q_vals[q][e] * k_vals[e];
      }
#pragma unroll
      for (uint32_t offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        partial += __shfl_xor_sync(0xffffffff, partial, offset);
      }
      float score = partial * params.sm_scale;

      // Online softmax update
      float old_max = max_score[q];
      float new_max = fmaxf(old_max, score);
      float exp_old = __expf(old_max - new_max);
      float exp_new = __expf(score - new_max);

      // Rescale previous accumulation and add new contribution
#pragma unroll
      for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
        out_accum[q][e] = out_accum[q][e] * exp_old + v_vals[e] * exp_new;
      }
      exp_sum_local[q] = exp_sum_local[q] * exp_old + exp_new;
      max_score[q] = new_max;
    }
  }

  // Write warp state to shared memory
#pragma unroll
  for (uint32_t q = 0; q < GQA_RATIO; q++) {
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      smem_out[(warp_id * GQA_RATIO + q) * HEAD_DIM +
               lane_id * ELEMS_PER_THREAD + e] = out_accum[q][e];
    }
    if (lane_id == 0) {
      smem_max[warp_id * GQA_RATIO + q] = max_score[q];
      smem_exp[warp_id * GQA_RATIO + q] = exp_sum_local[q];
    }
  }

  __syncthreads();

  // Warp 0 merges results from all warps and writes to workspace
  if (warp_id == 0) {
#pragma unroll
    for (uint32_t q = 0; q < GQA_RATIO; q++) {
      // Find global max across warps
      float gmax = -INFINITY;
#pragma unroll
      for (uint32_t w = 0; w < NUM_WARPS; w++) {
        gmax = fmaxf(gmax, smem_max[w * GQA_RATIO + q]);
      }

      // Merge exp_sum and output across warps
      float merged_exp = 0.0f;
      float merged_out[ELEMS_PER_THREAD] = {};
#pragma unroll
      for (uint32_t w = 0; w < NUM_WARPS; w++) {
        float scale = __expf(smem_max[w * GQA_RATIO + q] - gmax);
        merged_exp += smem_exp[w * GQA_RATIO + q] * scale;
#pragma unroll
        for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
          merged_out[e] +=
              smem_out[(w * GQA_RATIO + q) * HEAD_DIM +
                       lane_id * ELEMS_PER_THREAD + e] *
              scale;
        }
      }

      // Write to workspace
      uint32_t qo_head = kv_head * GQA_RATIO + q;
      float *ws = params.workspace +
                  (split_idx * params.num_qo_heads + qo_head) *
                      (HEAD_DIM + 2);
#pragma unroll
      for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
        ws[lane_id * ELEMS_PER_THREAD + e] = merged_out[e];
      }
      if (lane_id == 0) {
        ws[HEAD_DIM] = gmax;
        ws[HEAD_DIM + 1] = merged_exp;
      }
    }
  }
}

// Reduce kernel: merge partial results across splits
// Grid: (num_qo_heads,)
// Block: 32 threads (1 warp)
struct FlashDecodeReduceParams {
  const float *__restrict__ workspace; // [max_splits, num_qo_heads, head_dim+2]
  __nv_bfloat16 *__restrict__ output;  // [1, num_qo_heads, head_dim]
  const int32_t *__restrict__ cu_seqlens_k;
  uint32_t num_qo_heads;
  uint32_t max_splits;
  uint32_t chunk_size;
};

template <uint32_t HEAD_DIM>
__global__ __launch_bounds__(32, 1) void flash_decode_reduce_kernel(
    const __grid_constant__ FlashDecodeReduceParams params) {

  constexpr uint32_t ELEMS_PER_THREAD = HEAD_DIM / WARP_SIZE;
  const uint32_t qo_head = blockIdx.x;
  const uint32_t lane_id = threadIdx.x;

  const uint32_t seq_len = static_cast<uint32_t>(params.cu_seqlens_k[1]);
  const uint32_t num_active = (seq_len + params.chunk_size - 1) / params.chunk_size;

  // First pass: find global max
  float gmax = -INFINITY;
  for (uint32_t s = 0; s < num_active; s++) {
    const float *ws = params.workspace +
                      (s * params.num_qo_heads + qo_head) * (HEAD_DIM + 2);
    // All lanes read the same max value
    float m = ws[HEAD_DIM];
    gmax = fmaxf(gmax, m);
  }

  // Second pass: accumulate with rescaling
  float merged_exp = 0.0f;
  float merged_out[ELEMS_PER_THREAD] = {};

  for (uint32_t s = 0; s < num_active; s++) {
    const float *ws = params.workspace +
                      (s * params.num_qo_heads + qo_head) * (HEAD_DIM + 2);
    float m = ws[HEAD_DIM];
    float d = ws[HEAD_DIM + 1];
    float scale = __expf(m - gmax);
    merged_exp += d * scale;
#pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
      merged_out[e] += ws[lane_id * ELEMS_PER_THREAD + e] * scale;
    }
  }

  // Normalize and write bf16 output
  float rcp = 1.0f / merged_exp;
  __nv_bfloat16 *out_ptr = params.output + qo_head * HEAD_DIM;
#pragma unroll
  for (uint32_t e = 0; e < ELEMS_PER_THREAD; e++) {
    out_ptr[lane_id * ELEMS_PER_THREAD + e] =
        __float2bfloat16(merged_out[e] * rcp);
  }
}

// ============================================================================
// Host wrapper
// ============================================================================

template <uint32_t HEAD_DIM, uint32_t GQA_RATIO, uint32_t CHUNK_SIZE,
          uint32_t NUM_WARPS>
struct FlashDecodePaged {
  static void run(const tvm::ffi::TensorView q,         // [1, num_qo_heads, head_dim]
                  const tvm::ffi::TensorView k_cache,    // paged K cache
                  const tvm::ffi::TensorView v_cache,    // paged V cache
                  const tvm::ffi::TensorView indices,    // [max_seq_len]
                  const tvm::ffi::TensorView cu_seqlens_k, // [bs+1]
                  const tvm::ffi::TensorView workspace,  // [max_splits, num_qo_heads, head_dim+2]
                  const tvm::ffi::TensorView output,     // [1, num_qo_heads, head_dim]
                  int64_t num_qo_heads_val,
                  int64_t num_kv_heads_val,
                  int64_t max_splits_val) {
    using namespace host;

    auto device_ = SymbolicDevice{};
    TensorMatcher({1, -1, -1})
        .with_device<kDLCUDA>(device_)
        .verify(q);

    auto num_qo_heads = static_cast<uint32_t>(num_qo_heads_val);
    auto num_kv_heads = static_cast<uint32_t>(num_kv_heads_val);
    auto max_splits = static_cast<uint32_t>(max_splits_val);

    // KV cache strides
    auto kv_stride_page = static_cast<uint32_t>(k_cache.stride(0) * 2); // bytes
    // KV cache layout: [max_pages, 1, num_kv_heads, head_dim] after flatten
    // stride between heads = head_dim * sizeof(bf16)
    auto kv_stride_head = static_cast<uint32_t>(HEAD_DIM * 2); // bytes

    float sm_scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    auto params = FlashDecodeParams{
        .q = static_cast<const __nv_bfloat16 *>(q.data_ptr()) + 0, // skip batch dim
        .k_cache = k_cache.data_ptr(),
        .v_cache = v_cache.data_ptr(),
        .indices = static_cast<const int32_t *>(indices.data_ptr()),
        .cu_seqlens_k = static_cast<const int32_t *>(cu_seqlens_k.data_ptr()),
        .workspace = static_cast<float *>(workspace.data_ptr()),
        .num_qo_heads = num_qo_heads,
        .num_kv_heads = num_kv_heads,
        .kv_stride_page = kv_stride_page,
        .kv_stride_head = kv_stride_head,
        .sm_scale = sm_scale,
    };

    // Shared memory for cross-warp reduction
    uint32_t smem_size =
        (NUM_WARPS * GQA_RATIO * HEAD_DIM + NUM_WARPS * GQA_RATIO * 2) *
        sizeof(float);

    auto device = device_.unwrap();
    auto partial_kernel =
        flash_decode_partial_kernel<HEAD_DIM, GQA_RATIO, CHUNK_SIZE, NUM_WARPS>;

    // Launch partial kernel
    dim3 grid_partial(max_splits, num_kv_heads);
    dim3 block_partial(NUM_WARPS * 32);
    LaunchKernel(grid_partial, block_partial, device, smem_size)
        .with_attr(false)(partial_kernel, params);

    // Launch reduce kernel
    auto reduce_params = FlashDecodeReduceParams{
        .workspace = static_cast<const float *>(workspace.data_ptr()),
        .output = static_cast<__nv_bfloat16 *>(output.data_ptr()),
        .cu_seqlens_k = static_cast<const int32_t *>(cu_seqlens_k.data_ptr()),
        .num_qo_heads = num_qo_heads,
        .max_splits = max_splits,
        .chunk_size = CHUNK_SIZE,
    };

    dim3 grid_reduce(num_qo_heads);
    dim3 block_reduce(32);
    LaunchKernel(grid_reduce, block_reduce, device)
        .with_attr(false)(flash_decode_reduce_kernel<HEAD_DIM>, reduce_params);
  }
};

} // namespace
