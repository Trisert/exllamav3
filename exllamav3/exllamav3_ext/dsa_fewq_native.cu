#include "dsa_fewq_native.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <c10/util/Exception.h>
#include "util.h"
#include "util.cuh"

namespace {

template <bool MULTIROW, bool SCORE_FP32>
__global__ __launch_bounds__(256)
void dsa_fewq_qwen4_kernel
(
    const half* __restrict__ q_idx,
    const half* __restrict__ w,
    const half* __restrict__ k_idx,
    void* __restrict__ scores_ptr,
    uintptr_t T_arg,
    int R,
    uintptr_t q_pos0_arg,
    uintptr_t bound_max_arg,
    const int32_t* __restrict__ block_table,
    int num_pages_per_row,
    // Trailing constants (TritonKernel extra args)
    int S_stride,
    int compress_rate,
    float scale,
    int seq,
    int epp,
    // Triton's hidden scratch params (null)
    void* scratch0,
    void* scratch1
)
{
    const int r = (int) blockIdx.x;
    const int pid_n = (int) blockIdx.y;
    if (r >= R) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int job = 0;
    int loc = r;
    int T = 0;
    int q_pos0 = 0;
    int bound_max = 0;
    const int32_t* bt = block_table;

    if constexpr (MULTIROW)
    {
        job = r / seq;
        loc = r - job * seq;
        T = (int) __ldg(((const int32_t*) T_arg) + job);
        q_pos0 = (int) __ldg(((const int32_t*) q_pos0_arg) + job);
        bound_max = (int) __ldg(((const int32_t*) bound_max_arg) + job);
        bt = block_table + (int64_t) job * num_pages_per_row;
    }
    else
    {
        T = (int) (uint32_t) T_arg;
        q_pos0 = (int) (uint32_t) q_pos0_arg;
        bound_max = (int) (uint32_t) bound_max_arg;
    }

    const int base_n = pid_n * 64;
    if (base_n >= T) return;

    const int raw_bound = (q_pos0 + loc + 1) / compress_rate;
    const int bound = raw_bound < bound_max ? raw_bound : bound_max;
    const int64_t r_stride = (int64_t) r * S_stride;

    if (base_n >= bound)
    {
        if (tid < 64)
        {
            const int n = base_n + tid;
            if (n < T)
            {
                if constexpr (SCORE_FP32)
                    ((float*) scores_ptr)[r_stride + n] = -INFINITY;
                else
                    ((half*) scores_ptr)[r_stride + n] = __ushort_as_half((unsigned short) 0xfc00u);
            }
        }
        return;
    }

    __shared__ float s_scores[64];
    __shared__ int32_t s_phys;

    if (tid == 0 && epp == 64)
        s_phys = __ldg(&bt[pid_n]);
    __syncthreads();

    if (base_n + warp * 8 >= bound)
    {
        if (lane < 8)
            s_scores[warp * 8 + lane] = -INFINITY;
    }
    else
    {
        // Each lane holds 4 consecutive fp16 values (2x half2) of D_i = 128 for each of the 4 heads
        const int64_t q_off = ((int64_t) r * 4 * 128) + lane * 4;
        const uint2 qw0 = __ldg((const uint2*) (q_idx + q_off + 0 * 128));
        const uint2 qw1 = __ldg((const uint2*) (q_idx + q_off + 1 * 128));
        const uint2 qw2 = __ldg((const uint2*) (q_idx + q_off + 2 * 128));
        const uint2 qw3 = __ldg((const uint2*) (q_idx + q_off + 3 * 128));

        const half2 q0_0 = *reinterpret_cast<const half2*>(&qw0.x);
        const half2 q1_0 = *reinterpret_cast<const half2*>(&qw0.y);
        const half2 q0_1 = *reinterpret_cast<const half2*>(&qw1.x);
        const half2 q1_1 = *reinterpret_cast<const half2*>(&qw1.y);
        const half2 q0_2 = *reinterpret_cast<const half2*>(&qw2.x);
        const half2 q1_2 = *reinterpret_cast<const half2*>(&qw2.y);
        const half2 q0_3 = *reinterpret_cast<const half2*>(&qw3.x);
        const half2 q1_3 = *reinterpret_cast<const half2*>(&qw3.y);

        float w_mine = 0.0f;
        if (lane < 4)
            w_mine = __half2float(__ldg(w + (int64_t) r * 4 + lane));

        const int64_t k_page_base = (epp == 64) ? ((int64_t) s_phys * 64) : 0;

        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const int k_cta = warp * 8 + i;
            const int n = base_n + k_cta;
            if (n >= bound)
            {
                if (lane == 0)
                    s_scores[k_cta] = -INFINITY;
                continue;
            }

            int64_t k_row;
            if (epp == 64)
            {
                k_row = k_page_base + k_cta;
            }
            else if (epp > 0)
            {
                const int32_t phys = __ldg(&bt[n / epp]);
                k_row = (int64_t) phys * epp + (n % epp);
            }
            else
            {
                k_row = (int64_t) n;
            }

            const uint2 kw = __ldg((const uint2*) (k_idx + k_row * 128 + lane * 4));
            const half2 k0 = *reinterpret_cast<const half2*>(&kw.x);
            const half2 k1 = *reinterpret_cast<const half2*>(&kw.y);

            float v0, v1, v2, v3;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 530
            half2 p0 = __hfma2(q1_0, k1, __hmul2(q0_0, k0));
            half2 p1 = __hfma2(q1_1, k1, __hmul2(q0_1, k0));
            half2 p2 = __hfma2(q1_2, k1, __hmul2(q0_2, k0));
            half2 p3 = __hfma2(q1_3, k1, __hmul2(q0_3, k0));
            float2 f0 = __half22float2(p0);
            float2 f1 = __half22float2(p1);
            float2 f2 = __half22float2(p2);
            float2 f3 = __half22float2(p3);
            v0 = f0.x + f0.y;
            v1 = f1.x + f1.y;
            v2 = f2.x + f2.y;
            v3 = f3.x + f3.y;
#else
            float2 fk0 = __half22float2(k0), fk1 = __half22float2(k1);
            float2 fq00 = __half22float2(q0_0), fq10 = __half22float2(q1_0);
            float2 fq01 = __half22float2(q0_1), fq11 = __half22float2(q1_1);
            float2 fq02 = __half22float2(q0_2), fq12 = __half22float2(q1_2);
            float2 fq03 = __half22float2(q0_3), fq13 = __half22float2(q1_3);
            v0 = fq00.x * fk0.x + fq00.y * fk0.y + fq10.x * fk1.x + fq10.y * fk1.y;
            v1 = fq01.x * fk0.x + fq01.y * fk0.y + fq11.x * fk1.x + fq11.y * fk1.y;
            v2 = fq02.x * fk0.x + fq02.y * fk0.y + fq12.x * fk1.x + fq12.y * fk1.y;
            v3 = fq03.x * fk0.x + fq03.y * fk0.y + fq13.x * fk1.x + fq13.y * fk1.y;
#endif

            // Fold across 32 -> 4 lanes in 12 shuffles, then transpose-merge across lanes 0..3 -> 14 total
            v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 16);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 16);

            v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

            v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 4);

            const float p01 = __shfl_xor_sync(0xffffffffu, (lane & 1) ? v0 : v1, 1);
            const float p23 = __shfl_xor_sync(0xffffffffu, (lane & 1) ? v2 : v3, 1);
            const float a = ((lane & 1) ? v1 : v0) + p01;
            const float b = ((lane & 1) ? v3 : v2) + p23;
            const float peer = __shfl_xor_sync(0xffffffffu, (lane & 2) ? a : b, 2);
            const float dot_h = ((lane & 2) ? b : a) + peer;

            float acc = fmaxf(dot_h, 0.0f) * w_mine;
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);

            if (lane == 0)
                s_scores[k_cta] = acc * scale;
        }
    }

    __syncthreads();

    if (tid < 64)
    {
        const int n = base_n + tid;
        if (n < T)
        {
            const float out_val = s_scores[tid];
            if constexpr (SCORE_FP32)
                ((float*) scores_ptr)[r_stride + n] = out_val;
            else
                ((half*) scores_ptr)[r_stride + n] = __float2half(out_val);
        }
    }
}

} // namespace

std::shared_ptr<TritonKernel> make_dsa_fewq_native
(
    int H_i,
    int D_i,
    int S_stride,
    int compress_rate,
    float scale,
    int block_n,
    int seq,
    bool multirow,
    int epp,
    bool score_fp32
)
{
    TORCH_CHECK(H_i == 4 && D_i == 128 && block_n == 64,
                "make_dsa_fewq_native: requires H_i=4, D_i=128, block_n=64");
    TORCH_CHECK(compress_rate > 0 && seq >= 1, "make_dsa_fewq_native: invalid compress_rate or seq");

    void* fptr = nullptr;
    if (multirow)
        fptr = score_fp32 ? (void*) dsa_fewq_qwen4_kernel<true, true> : (void*) dsa_fewq_qwen4_kernel<true, false>;
    else
        fptr = score_fp32 ? (void*) dsa_fewq_qwen4_kernel<false, true> : (void*) dsa_fewq_qwen4_kernel<false, false>;

    cudaFunction_t fn;
    cuda_check(cudaGetFuncBySymbol(&fn, fptr));

    uint32_t sbits;
    std::memcpy(&sbits, &scale, 4);
    std::vector<void*> extra =
    {
        (void*) (intptr_t) S_stride,
        (void*) (intptr_t) compress_rate,
        (void*) (uintptr_t) sbits,
        (void*) (intptr_t) seq,
        (void*) (intptr_t) epp,
    };
    return std::make_shared<TritonKernel>((CUfunction) fn, fptr, "dsa_fewq_native", 8, 0, extra);
}
