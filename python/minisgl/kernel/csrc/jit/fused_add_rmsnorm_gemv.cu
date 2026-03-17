#include <minisgl/tensor.h>
#include <minisgl/utils.cuh>
#include <minisgl/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

// ============================================================================
// Fused FusedAddRMSNorm + GEMV kernel
//
// Computes:
//   residual = input + residual  (in-place)
//   normed = RMSNorm(residual, weight_norm, eps)  (written to input buffer)
//   output = normed @ weight_gemv.T               (GEMV for M=1)
//
// The RMSNorm matches FlashInfer's EXACT accumulation pattern.
// The GEMV uses coalesced access + shared memory input caching.
// ============================================================================

struct FusedNormGemvParams {
  __nv_bfloat16 *__restrict__ input;
  __nv_bfloat16 *__restrict__ residual;
  const __nv_bfloat16 *__restrict__ norm_weight;
  const __nv_bfloat16 *__restrict__ gemv_weight;  // [out_size, hidden_size] row-major
  __nv_bfloat16 *__restrict__ output;
  volatile int *__restrict__ flag;
  uint32_t hidden_size;
  uint32_t out_size;
  uint32_t input_stride;
  uint32_t residual_stride;
  float eps;
};

// Optimized GEMV: each block processes ROWS_PER_BLOCK output elements
// All threads in the block collaborate on each output element
// Uses coalesced access: consecutive threads read consecutive elements
template <uint32_t HIDDEN_SIZE, uint32_t NORM_WARPS>
__global__ __launch_bounds__(128, 1) void
fused_add_rmsnorm_gemv_kernel(
    const __grid_constant__ FusedNormGemvParams params) {
  using namespace device;

  constexpr uint32_t WARP_SIZE = 32;
  constexpr uint32_t BLOCK_THREADS = 128;  // 4 warps
  constexpr uint32_t NUM_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr uint32_t VEC_SIZE = 8;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / WARP_SIZE;
  const uint32_t lane_id = tid % WARP_SIZE;

  // Shared memory layout:
  // [0..3] warp reduction for norm
  // [4..4+HIDDEN_SIZE-1] cached x values (float32) / input vector (bf16 for GEMV)
  extern __shared__ float smem[];
  const uint32_t smem_warp_offset = ((NORM_WARPS + 3) / 4) * 4;
  float *smem_x = smem + smem_warp_offset;

  PDL::wait<false>();

  if (blockIdx.x == 0) {
    // ==== Block 0: Compute FusedAddRMSNorm (matching FlashInfer exactly) ====
    constexpr uint32_t NORM_THREADS = NORM_WARPS * WARP_SIZE;
    const uint32_t norm_tid = tid;
    const uint32_t rounds = (HIDDEN_SIZE + VEC_SIZE * NORM_THREADS - 1) / (VEC_SIZE * NORM_THREADS);

    float sum_sq = 0.f;

    if (tid < NORM_THREADS) {
      for (uint32_t i = 0; i < rounds; i++) {
        const uint32_t base = (i * NORM_THREADS + norm_tid) * VEC_SIZE;
        if (base < HIDDEN_SIZE) {
#pragma unroll
          for (uint32_t j = 0; j < VEC_SIZE; j++) {
            float inp = __bfloat162float(params.input[base + j]);
            float res = __bfloat162float(params.residual[base + j]);
            float x = inp + res;
            sum_sq += x * x;
            params.residual[base + j] = __float2bfloat16(x);
            smem_x[base + j] = x;
          }
        }
      }

      // Warp butterfly reduction
#pragma unroll
      for (uint32_t offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
      }
      smem[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
      sum_sq = (lane_id < NORM_WARPS) ? smem[lane_id] : 0.f;
#pragma unroll
      for (uint32_t offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
      }
      smem[0] = sum_sq;
    }
    __syncthreads();

    float rms_rcp = rsqrtf(smem[0] / float(HIDDEN_SIZE) + params.eps);

    if (tid < NORM_THREADS) {
      for (uint32_t i = 0; i < rounds; i++) {
        const uint32_t base = (i * NORM_THREADS + norm_tid) * VEC_SIZE;
        if (base < HIDDEN_SIZE) {
#pragma unroll
          for (uint32_t j = 0; j < VEC_SIZE; j++) {
            float w = __bfloat162float(params.norm_weight[base + j]);
            float x = smem_x[base + j];
            float normed = x * rms_rcp * (0.f + w);
            params.input[base + j] = __float2bfloat16(normed);
          }
        }
      }
    }

    __threadfence();
    __syncthreads();

    if (tid == 0) {
      atomicExch(const_cast<int *>(params.flag), 1);
    }
  } else {
    // ==== Other blocks: Wait for norm ====
    if (tid == 0) {
      while (atomicAdd(const_cast<int *>(params.flag), 0) == 0) {
        __nanosleep(32);
      }
    }
    __syncthreads();
    __threadfence();
  }

  // ==== All blocks: GEMV with shared memory input caching ====
  // Load the normed input vector into shared memory (reusing smem_x as bf16)
  __nv_bfloat16 *smem_input = reinterpret_cast<__nv_bfloat16 *>(smem);
  for (uint32_t i = tid; i < HIDDEN_SIZE; i += BLOCK_THREADS) {
    smem_input[i] = params.input[i];
  }
  __syncthreads();

  // Each warp processes one output element with coalesced weight access
  // Block b processes output elements starting at b * NUM_WARPS
  const uint32_t out_base = blockIdx.x * NUM_WARPS;

  for (uint32_t w = warp_id; w < NUM_WARPS; w += NUM_WARPS) {
    const uint32_t out_idx = out_base + w;
    if (out_idx >= params.out_size) break;

    const __nv_bfloat16 *weight_row = params.gemv_weight + (uint64_t)out_idx * HIDDEN_SIZE;

    // Coalesced GEMV: consecutive lanes read consecutive elements
    float sum = 0.f;
    for (uint32_t k = lane_id; k < HIDDEN_SIZE; k += WARP_SIZE) {
      float wt = __bfloat162float(weight_row[k]);
      float x = __bfloat162float(smem_input[k]);
      sum += wt * x;
    }

    // Warp butterfly reduction
#pragma unroll
    for (uint32_t offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }

    if (lane_id == 0) {
      params.output[out_idx] = __float2bfloat16(sum);
    }
  }

  PDL::launch<false>();
}

// ============================================================================
// Host-side wrapper
// ============================================================================

template <uint32_t hidden_size, uint32_t norm_warps>
struct FusedAddRMSNormGemv {
  static void run(const tvm::ffi::TensorView input,
                  const tvm::ffi::TensorView residual,
                  const tvm::ffi::TensorView norm_weight,
                  const tvm::ffi::TensorView gemv_weight,
                  const tvm::ffi::TensorView output,
                  const tvm::ffi::TensorView flag,
                  double eps_val) {
    using namespace host;

    auto device_ = SymbolicDevice{};
    TensorMatcher({-1, -1})
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(device_)
        .verify(input);

    auto out_size = static_cast<uint32_t>(gemv_weight.size(0));
    float eps = static_cast<float>(eps_val);
    auto input_stride = static_cast<uint32_t>(input.stride(0));
    auto residual_stride = static_cast<uint32_t>(residual.stride(0));

    // 4 warps per block, 1 output element per warp
    constexpr uint32_t WARPS_PER_BLOCK = 4;
    constexpr uint32_t THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
    uint32_t num_blocks = div_ceil(out_size, WARPS_PER_BLOCK);

    auto params = FusedNormGemvParams{
        .input = static_cast<__nv_bfloat16 *>(input.data_ptr()),
        .residual = static_cast<__nv_bfloat16 *>(residual.data_ptr()),
        .norm_weight = static_cast<const __nv_bfloat16 *>(norm_weight.data_ptr()),
        .gemv_weight = static_cast<const __nv_bfloat16 *>(gemv_weight.data_ptr()),
        .output = static_cast<__nv_bfloat16 *>(output.data_ptr()),
        .flag = static_cast<volatile int *>(flag.data_ptr()),
        .hidden_size = hidden_size,
        .out_size = out_size,
        .input_stride = input_stride,
        .residual_stride = residual_stride,
        .eps = eps,
    };

    // Shared memory: max of norm needs (4112B) and input cache (2048B for bf16)
    uint32_t smem_norm = (((norm_warps + 3) / 4) * 4 + hidden_size) * sizeof(float);
    uint32_t smem_input = hidden_size * sizeof(__nv_bfloat16);
    uint32_t smem_size = smem_norm > smem_input ? smem_norm : smem_input;

    auto device = device_.unwrap();
    auto kernel = fused_add_rmsnorm_gemv_kernel<hidden_size, norm_warps>;

    cudaFuncSetAttribute(kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

    LaunchKernel(num_blocks, THREADS_PER_BLOCK, device, smem_size)
        .with_attr(false)(kernel, params);
  }
};

} // namespace
