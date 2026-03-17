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
// Fused SiLU_and_mul + GEMV kernel
//
// Computes: output = (SiLU(gate) * up) @ weight.T
// Where gate_up = [gate, up] is the concatenated gate_up_proj output
//
// This fuses the SiLU+mul activation with the down_proj GEMV.
// The activation is computed on-the-fly during the dot product.
// ============================================================================

struct FusedSiluGemvParams {
  const __nv_bfloat16 *__restrict__ gate_up;  // [bs, 2*intermediate_size] bf16
  const __nv_bfloat16 *__restrict__ weight;   // [out_size, intermediate_size] bf16
  __nv_bfloat16 *__restrict__ output;         // [bs, out_size] bf16
  uint32_t intermediate_size;  // K for the GEMV (= intermediate_size)
  uint32_t out_size;           // N for the GEMV
};

__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + expf(-x));
}

template <uint32_t INTERMEDIATE_SIZE>
__global__ __launch_bounds__(128, 1) void
fused_silu_gemv_kernel(
    const __grid_constant__ FusedSiluGemvParams params) {
  using namespace device;

  constexpr uint32_t WARP_SIZE = 32;
  constexpr uint32_t NUM_WARPS = 4;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / WARP_SIZE;
  const uint32_t lane_id = tid % WARP_SIZE;

  // Shared memory to cache the activated values
  extern __shared__ __nv_bfloat16 smem_act[];

  PDL::wait<false>();

  // Phase 1: Compute SiLU+mul and cache in shared memory
  // All threads cooperate to compute activated values
  const __nv_bfloat16 *gate = params.gate_up;  // First half
  const __nv_bfloat16 *up = params.gate_up + INTERMEDIATE_SIZE;  // Second half

  for (uint32_t i = tid; i < INTERMEDIATE_SIZE; i += blockDim.x) {
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    smem_act[i] = __float2bfloat16(silu(g) * u);
  }
  __syncthreads();

  // Phase 2: GEMV with coalesced access
  // Each warp handles one output element
  const uint32_t out_base = blockIdx.x * NUM_WARPS;

  for (uint32_t w = warp_id; w < NUM_WARPS; w += NUM_WARPS) {
    const uint32_t out_idx = out_base + w;
    if (out_idx >= params.out_size) break;

    const __nv_bfloat16 *weight_row = params.weight + (uint64_t)out_idx * INTERMEDIATE_SIZE;

    float sum = 0.f;
    for (uint32_t k = lane_id; k < INTERMEDIATE_SIZE; k += WARP_SIZE) {
      float wt = __bfloat162float(weight_row[k]);
      float x = __bfloat162float(smem_act[k]);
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

template <uint32_t intermediate_size>
struct FusedSiluGemv {
  static void run(const tvm::ffi::TensorView gate_up,
                  const tvm::ffi::TensorView weight,
                  const tvm::ffi::TensorView output) {
    using namespace host;

    auto device_ = SymbolicDevice{};
    TensorMatcher({-1, -1})
        .with_device<kDLCUDA>(device_)
        .verify(gate_up);

    auto out_size = static_cast<uint32_t>(weight.size(0));

    constexpr uint32_t WARPS_PER_BLOCK = 4;
    constexpr uint32_t THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
    uint32_t num_blocks = div_ceil(out_size, WARPS_PER_BLOCK);

    auto params = FusedSiluGemvParams{
        .gate_up = static_cast<const __nv_bfloat16 *>(gate_up.data_ptr()),
        .weight = static_cast<const __nv_bfloat16 *>(weight.data_ptr()),
        .output = static_cast<__nv_bfloat16 *>(output.data_ptr()),
        .intermediate_size = intermediate_size,
        .out_size = out_size,
    };

    // Shared memory for activated values
    uint32_t smem_size = intermediate_size * sizeof(__nv_bfloat16);

    auto device = device_.unwrap();
    auto kernel = fused_silu_gemv_kernel<intermediate_size>;

    cudaFuncSetAttribute(kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

    LaunchKernel(num_blocks, THREADS_PER_BLOCK, device, smem_size)
        .with_attr(false)(kernel, params);
  }
};

} // namespace
