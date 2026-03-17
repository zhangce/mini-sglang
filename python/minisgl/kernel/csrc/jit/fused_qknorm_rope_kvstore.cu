/*
 * Fused QK RMSNorm + RoPE + KV Store kernel.
 * Extends fused_qknorm_rope.cu to also store k,v to KV cache.
 * Replaces 4 kernel calls per layer (q_norm, k_norm, RoPE, kv_store) with 1.
 */

#include <minisgl/tensor.h>
#include <minisgl/utils.cuh>
#include <minisgl/utils.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace {

__global__ void fused_qknorm_rope_kvstore_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_k,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ out_loc,
    int num_qo_heads,
    int num_kv_heads,
    int cos_sin_stride,
    int kv_cache_stride,
    float eps
) {
    constexpr int HEAD_DIM = 128;
    constexpr int HALF_DIM = 64;
    constexpr int VEC_SIZE = 8;
    constexpr int WARP_SIZE = 32;
    constexpr int HALF_THREADS = HALF_DIM / VEC_SIZE;  // 8

    const int head_idx = blockIdx.x;
    const int tx = threadIdx.x;

    const bool is_q = head_idx < num_qo_heads;
    const int kv_head = head_idx - num_qo_heads;

    __nv_bfloat16* data_ptr = is_q ? (q + head_idx * HEAD_DIM)
                                    : (k + kv_head * HEAD_DIM);
    const __nv_bfloat16* weight_ptr = is_q ? w_q : w_k;

    // ============ Phase 1: RMSNorm ============
    int base = tx * VEC_SIZE;
    float sum_sq = 0.0f;
    float raw[VEC_SIZE];
    float wt[VEC_SIZE];

    if (base < HEAD_DIM) {
        #pragma unroll
        for (int j = 0; j < VEC_SIZE; j++) {
            raw[j] = __bfloat162float(data_ptr[base + j]);
            wt[j] = __bfloat162float(weight_ptr[base + j]);
            sum_sq += raw[j] * raw[j];
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }

    float rms_rcp = rsqrtf(sum_sq / float(HEAD_DIM) + eps);

    float normed[VEC_SIZE];
    if (base < HEAD_DIM) {
        #pragma unroll
        for (int j = 0; j < VEC_SIZE; j++) {
            float val = raw[j] * rms_rcp * wt[j];
            normed[j] = __bfloat162float(__float2bfloat16(val));
        }
    }

    // ============ Phase 2: RoPE via warp shuffle ============
    int partner_lane = (tx < HALF_THREADS) ? (tx + HALF_THREADS) : (tx - HALF_THREADS);

    float partner[VEC_SIZE];
    #pragma unroll
    for (int j = 0; j < VEC_SIZE; j++) {
        partner[j] = __shfl_sync(0xffffffff, normed[j], partner_lane);
    }

    if (base < HEAD_DIM) {
        int pos = positions[0];
        bool is_first_half = (base < HALF_DIM);
        int cs_base = is_first_half ? base : (base - HALF_DIM);
        const float* cos_ptr = cos_sin_cache + pos * cos_sin_stride + cs_base;
        const float* sin_ptr = cos_sin_cache + pos * cos_sin_stride + HALF_DIM + cs_base;

        #pragma unroll
        for (int j = 0; j < VEC_SIZE; j++) {
            float c = cos_ptr[j];
            float s = sin_ptr[j];
            float result;
            if (is_first_half) {
                result = normed[j] * c - partner[j] * s;
            } else {
                result = normed[j] * c + partner[j] * s;
            }
            __nv_bfloat16 result_bf16 = __float2bfloat16(result);
            data_ptr[base + j] = result_bf16;

            // K heads: also write to k_cache
            if (!is_q) {
                int cache_pos = out_loc[0];
                k_cache[cache_pos * kv_cache_stride + kv_head * HEAD_DIM + base + j] = result_bf16;
            }
        }
    }

    // ============ Phase 3: V copy (K-head blocks only, threads 16-31) ============
    if (!is_q && tx >= 16) {
        int v_tx = tx - 16;
        int v_base = v_tx * VEC_SIZE;
        if (v_base < HEAD_DIM) {
            int cache_pos = out_loc[0];
            int v_src_offset = kv_head * HEAD_DIM + v_base;
            int v_dst_offset = cache_pos * kv_cache_stride + kv_head * HEAD_DIM + v_base;
            #pragma unroll
            for (int j = 0; j < VEC_SIZE; j++) {
                v_cache[v_dst_offset + j] = v[v_src_offset + j];
            }
        }
    }
}

template <std::size_t num_threads = 32, std::size_t max_occupancy = 1, bool use_pdl = false>
struct FusedQKNormRoPEKVStore {
    static void run(
        const tvm::ffi::TensorView q,
        const tvm::ffi::TensorView k,
        const tvm::ffi::TensorView w_q,
        const tvm::ffi::TensorView w_k,
        const tvm::ffi::TensorView cos_sin,
        const tvm::ffi::TensorView pos,
        const tvm::ffi::TensorView v,
        const tvm::ffi::TensorView k_cache,
        const tvm::ffi::TensorView v_cache,
        const tvm::ffi::TensorView out_loc,
        double eps
    ) {
        const int num_qo_heads = static_cast<int>(q.size(0));
        const int num_kv_heads = static_cast<int>(k.size(0));
        const int cos_sin_stride = static_cast<int>(cos_sin.size(1));
        const int total_heads = num_qo_heads + num_kv_heads;
        const int kv_cache_stride = num_kv_heads * 128;

        host::LaunchKernel(dim3(total_heads), dim3(num_threads), q.device())
            (fused_qknorm_rope_kvstore_kernel,
             reinterpret_cast<__nv_bfloat16*>(q.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(k.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(w_q.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(w_k.data_ptr()),
             reinterpret_cast<const float*>(cos_sin.data_ptr()),
             reinterpret_cast<const int32_t*>(pos.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr()),
             reinterpret_cast<const int32_t*>(out_loc.data_ptr()),
             num_qo_heads, num_kv_heads, cos_sin_stride, kv_cache_stride, (float)eps);
    }
};

} // namespace
