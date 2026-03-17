/*
 * Custom GEMV kernel for M=1, optimized for H100.
 * Computes y = x @ W^T where x is [K], W is [N, K], y is [N].
 * Uses vectorized loads and warp-level reduction for maximum HBM utilization.
 *
 * Template parameters:
 *   K_SIZE: input dimension (e.g., 2048 for o_proj)
 *   N_SIZE: output dimension (e.g., 1024 for o_proj)
 *   NUM_THREADS: threads per block
 */

#include <minisgl/tensor.h>
#include <minisgl/utils.cuh>
#include <minisgl/utils.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace {

// Vector type for bf16 loads (128-bit = 8 bf16 values)
using bf16_8 = uint4;

constexpr int VEC_SIZE = 8;  // bf16 values per vectorized load
constexpr int WARP_SIZE = 32;

template <int K_SIZE, int N_BLOCK>
__global__ __launch_bounds__(256, 1)
void custom_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,      // [K_SIZE]
    const __nv_bfloat16* __restrict__ weight,  // [N_SIZE, K_SIZE]
    __nv_bfloat16* __restrict__ output,        // [N_SIZE]
    int N_SIZE
) {
    // Each block handles N_BLOCK output elements
    const int block_n_start = blockIdx.x * N_BLOCK;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    // K elements per thread
    constexpr int K_PER_THREAD = K_SIZE / 256;  // 256 threads
    constexpr int K_VEC_PER_THREAD = K_PER_THREAD / VEC_SIZE;

    // Shared memory for input vector
    __shared__ __nv_bfloat16 x_shared[K_SIZE];

    // Load x into shared memory (vectorized)
    constexpr int X_LOADS = K_SIZE / (256 * VEC_SIZE);
    #pragma unroll
    for (int i = 0; i < X_LOADS; i++) {
        int idx = (tid + i * 256) * VEC_SIZE;
        if (idx < K_SIZE) {
            *reinterpret_cast<bf16_8*>(&x_shared[idx]) =
                *reinterpret_cast<const bf16_8*>(&x[idx]);
        }
    }
    __syncthreads();

    // Each thread computes partial products for its assigned output element(s)
    // With 256 threads and N_BLOCK output elements, each output element gets
    // 256/N_BLOCK threads
    const int threads_per_output = 256 / N_BLOCK;
    const int output_idx = tid / threads_per_output;
    const int thread_in_output = tid % threads_per_output;

    if (block_n_start + output_idx >= N_SIZE) return;

    const __nv_bfloat16* w_row = weight + (block_n_start + output_idx) * K_SIZE;

    // Each thread accumulates K_SIZE / threads_per_output elements
    const int k_per_thread = K_SIZE / threads_per_output;
    const int k_start = thread_in_output * k_per_thread;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < k_per_thread; k += VEC_SIZE) {
        int kidx = k_start + k;
        bf16_8 x_vec = *reinterpret_cast<const bf16_8*>(&x_shared[kidx]);
        bf16_8 w_vec = *reinterpret_cast<const bf16_8*>(&w_row[kidx]);

        const __nv_bfloat16* x_arr = reinterpret_cast<const __nv_bfloat16*>(&x_vec);
        const __nv_bfloat16* w_arr = reinterpret_cast<const __nv_bfloat16*>(&w_vec);

        #pragma unroll
        for (int v = 0; v < VEC_SIZE; v++) {
            acc += __bfloat162float(x_arr[v]) * __bfloat162float(w_arr[v]);
        }
    }

    // Warp-level reduction for threads within the same output element
    // threads_per_output threads need to reduce their partial sums
    // Use shuffle if threads_per_output <= 32 (within a warp)
    if (threads_per_output <= 32) {
        // All threads for one output are in the same warp
        for (int offset = threads_per_output / 2; offset > 0; offset /= 2) {
            acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
        }
        if (thread_in_output == 0) {
            output[block_n_start + output_idx] = __float2bfloat16(acc);
        }
    } else {
        // Cross-warp reduction via shared memory
        __shared__ float reduce_buf[256];
        reduce_buf[tid] = acc;
        __syncthreads();

        // Tree reduction within threads_per_output
        for (int offset = threads_per_output / 2; offset > 0; offset /= 2) {
            if (thread_in_output < offset) {
                reduce_buf[tid] += reduce_buf[tid + offset];
            }
            __syncthreads();
        }
        if (thread_in_output == 0) {
            output[block_n_start + output_idx] = __float2bfloat16(reduce_buf[tid]);
        }
    }
}

}  // namespace

template <uint32_t K_SIZE, uint32_t N_BLOCK>
struct CustomGEMV {
    static void run(
        const tvm::ffi::TensorView x,
        const tvm::ffi::TensorView weight,
        const tvm::ffi::TensorView output
    ) {
        using namespace host;
        auto K = SymbolicSize{"K"};
        auto N = SymbolicSize{"N"};
        auto device_ = SymbolicDevice{};

        TensorMatcher({K})
            .with_device<kDLCUDA>(device_)
            .verify(x);
        TensorMatcher({N, K})
            .with_device<kDLCUDA>(device_)
            .verify(weight);
        TensorMatcher({N})
            .with_device<kDLCUDA>(device_)
            .verify(output);

        RuntimeCheck(K.unwrap() == K_SIZE, "K must match template parameter");

        int N_val = N.unwrap();
        int num_blocks = (N_val + N_BLOCK - 1) / N_BLOCK;

        custom_gemv_kernel<K_SIZE, N_BLOCK><<<num_blocks, 256>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
            N_val
        );
    }
};
