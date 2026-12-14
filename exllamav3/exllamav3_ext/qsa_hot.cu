#include "qsa_hot.cuh"
#include "graph.cuh"
#include "util.h"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

__device__ __forceinline__ void qsa_hot_entries_device
(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ pool_idx,
    int num_pages_per_seq,
    int sparse,
    int seq,
    int R,
    int KP,
    int blk,
    int bpp,
    int& b_out,
    int& jc_out,
    bool& valid_out,
    bool& fresh_out,
    int32_t& pb_out
)
{
    int p0 = (int) blockIdx.x;
    int lanes = (int) blockIdx.y * 256 + (int) threadIdx.x;
    int b = 0;
    int j = 0;
    bool valid = false;

    if (sparse)
    {
        if (p0 < R)
        {
            b = p0 / seq;
            if (lanes < KP)
            {
                j = pool_idx[(int64_t) p0 * KP + lanes];
                valid = (j >= 0);
            }
        }
        else
        {
            b = p0 - R;
            int sw = cache_seqlens[b];
            j = sw / blk + lanes;
            valid = (j <= (sw + seq - 1) / blk);
        }
    }
    else
    {
        b = p0;
        int sd = cache_seqlens[b];
        j = lanes;
        valid = (j < (sd + seq + blk - 1) / blk);
    }

    int s = cache_seqlens[b];
    bool fresh = valid && (j >= s / blk) && (j <= (s + seq - 1) / blk);
    int jc = valid ? j : 0;
    int32_t pb = 0;
    if (valid)
    {
        int32_t page = block_table[(int64_t) b * num_pages_per_seq + jc / bpp];
        pb = page * bpp + (jc % bpp);
    }

    b_out = b;
    jc_out = jc;
    valid_out = valid;
    fresh_out = fresh;
    pb_out = pb;
}

__device__ __forceinline__ void copy_plane_words
(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int32_t pb,
    int32_t c,
    int W
)
{
    if (W <= 0) return;
    const int32_t* sp = src + (int64_t) pb * W;
    int32_t* dp = dst + (int64_t) c * W;
    if (((W & 3) == 0) && ((((uintptr_t) sp | (uintptr_t) dp) & 15) == 0))
    {
        const int4* sp4 = (const int4*) sp;
        int4* dp4 = (int4*) dp;
        int W4 = W >> 2;
        for (int k = (int) threadIdx.x; k < W4; k += (int) blockDim.x)
            dp4[k] = sp4[k];
    }
    else
    {
        for (int k = (int) threadIdx.x; k < W; k += (int) blockDim.x)
            dp[k] = sp[k];
    }
}

__global__ void qsa_hot_claim_kernel
(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ pool_idx,
    int32_t* __restrict__ slot_of,
    const int32_t* __restrict__ owner,
    int32_t* __restrict__ stamp,
    int32_t* __restrict__ claim,
    int32_t* __restrict__ state,
    int32_t* __restrict__ misses,
    int num_pages_per_seq,
    int sparse,
    int seq,
    int R,
    int KP,
    int blk,
    int bpp
)
{
    int b, jc;
    bool valid, fresh;
    int32_t pb;
    qsa_hot_entries_device(
        block_table, cache_seqlens, pool_idx, num_pages_per_seq,
        sparse, seq, R, KP, blk, bpp,
        b, jc, valid, fresh, pb
    );

    int tid = (int) threadIdx.x;
    int32_t epoch = state[0];
    int32_t s = (valid && !fresh) ? slot_of[pb] : -1;
    int32_t own = (s >= 0) ? owner[s] : -1;
    bool hit = (s >= 0) && (own == pb);
    if (hit)
        stamp[s] = epoch;

    bool need = valid && !hit;
    int new_miss = 0;
    if (need)
    {
        int32_t old = atomicExch(&claim[pb], epoch);
        if (old != epoch)
            new_miss = 1;
    }

    __shared__ int s_miss[256];
    __shared__ int s_valid[256];
    __shared__ int32_t s_base;

    s_miss[tid] = new_miss;
    s_valid[tid] = valid ? 1 : 0;
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1)
    {
        int mv = (tid >= offset) ? s_miss[tid - offset] : 0;
        int vv = (tid >= offset) ? s_valid[tid - offset] : 0;
        __syncthreads();
        s_miss[tid] += mv;
        s_valid[tid] += vv;
        __syncthreads();
    }

    if (tid == 0)
    {
        int n_new = s_miss[255];
        int n_val = s_valid[255];
        s_base = 0;
        if (n_new > 0)
        {
            s_base = atomicAdd(&state[2], n_new);
            atomicAdd(&state[3], n_new);
        }
        if (n_val > 0)
            atomicAdd(&state[4], n_val);
    }
    __syncthreads();

    if (new_miss)
        misses[s_base + s_miss[tid] - 1] = pb;
}

__global__ void qsa_hot_fill_kernel
(
    const int32_t* __restrict__ src0, int32_t* __restrict__ dst0,
    const int32_t* __restrict__ src1, int32_t* __restrict__ dst1,
    const int32_t* __restrict__ src2, int32_t* __restrict__ dst2,
    const int32_t* __restrict__ src3, int32_t* __restrict__ dst3,
    int32_t* __restrict__ slot_of,
    int32_t* __restrict__ owner,
    int32_t* __restrict__ stamp,
    int32_t* __restrict__ state,
    const int32_t* __restrict__ misses,
    int S,
    int W0, int W1, int W2, int W3
)
{
    __shared__ int32_t c_shared;

    int i = (int) blockIdx.x;
    if (i >= state[2]) return;

    int32_t epoch = state[0];
    int32_t pb = misses[i];

    if (threadIdx.x == 0)
    {
        int32_t c = -1;
        int probes = 0;
        while (c < 0 && probes < 2 * S)
        {
            int32_t cand = (int32_t) (((uint32_t) atomicAdd(&state[1], 1)) % (uint32_t) S);
            int32_t taken = atomicExch(&stamp[cand], epoch);
            if (taken != epoch)
                c = cand;
            probes++;
        }
        if (c >= 0)
        {
            int32_t q = owner[c];
            if (q >= 0)
                atomicCAS(&slot_of[q], c, -1);
            owner[c] = pb;
        }
        c_shared = c;
    }
    __syncthreads();

    int32_t c = c_shared;
    if (c >= 0)
    {
        copy_plane_words(src0, dst0, pb, c, W0);
        copy_plane_words(src1, dst1, pb, c, W1);
        copy_plane_words(src2, dst2, pb, c, W2);
        copy_plane_words(src3, dst3, pb, c, W3);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            atomicExch(&slot_of[pb], c);
    }
    else
    {
        if (threadIdx.x == 0)
            atomicAdd(&state[5], 1);
    }
}

__global__ void qsa_hot_map_kernel
(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ pool_idx,
    const int32_t* __restrict__ slot_of,
    int32_t* __restrict__ state,
    int32_t* __restrict__ vbt,
    int num_pages_per_seq,
    int vbt_stride,
    int S,
    int sparse,
    int seq,
    int R,
    int KP,
    int blk,
    int bpp
)
{
    int b, jc;
    bool valid, fresh;
    int32_t pb;
    qsa_hot_entries_device(
        block_table, cache_seqlens, pool_idx, num_pages_per_seq,
        sparse, seq, R, KP, blk, bpp,
        b, jc, valid, fresh, pb
    );

    if (valid)
        vbt[(int64_t) b * vbt_stride + jc] = slot_of[pb];

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
    {
        state[0] = state[0] + 1;
        state[2] = 0;
        state[1] = (int32_t) (((uint32_t) state[1]) % (uint32_t) S);
    }
}

} // namespace

void qsa_hot_stages_native
(
    const at::Tensor& cache_k, const at::Tensor& hot_k,
    const at::Tensor& cache_v, const at::Tensor& hot_v,
    const c10::optional<at::Tensor>& cache_k_scales, const c10::optional<at::Tensor>& hot_k_scales,
    const c10::optional<at::Tensor>& cache_v_scales, const c10::optional<at::Tensor>& hot_v_scales,
    const at::Tensor& hot_slot_of,
    const at::Tensor& hot_owner,
    const at::Tensor& hot_stamp,
    const at::Tensor& hot_claim,
    const at::Tensor& hot_state,
    const at::Tensor& hot_misses,
    const at::Tensor& hot_vbt,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    void* pool_idx,
    int gx, int gy, int fill_programs,
    int sparse, int seq, int R, int KP, int blk, int bpp,
    int vbt_stride, int num_slots,
    int w0, int w1, int w2, int w3,
    bool quant_cache,
    cudaStream_t stream,
    Graph* graph
)
{
    const int32_t* bt_ptr = (const int32_t*) block_table.data_ptr();
    const int32_t* cs_ptr = (const int32_t*) cache_seqlens.data_ptr();
    const int32_t* pi_ptr = (const int32_t*) pool_idx;
    int32_t* slot_of_ptr = (int32_t*) hot_slot_of.data_ptr();
    int32_t* owner_ptr = (int32_t*) hot_owner.data_ptr();
    int32_t* stamp_ptr = (int32_t*) hot_stamp.data_ptr();
    int32_t* claim_ptr = (int32_t*) hot_claim.data_ptr();
    int32_t* state_ptr = (int32_t*) hot_state.data_ptr();
    int32_t* misses_ptr = (int32_t*) hot_misses.data_ptr();
    int32_t* vbt_ptr = (int32_t*) hot_vbt.data_ptr();
    int num_pages_per_seq = (int) block_table.size(1);

    dim3 grid_e(gx, gy, 1);
    dim3 block_e(256, 1, 1);

    qsa_hot_claim_kernel<<<grid_e, block_e, 0, stream>>>(
        bt_ptr, cs_ptr, pi_ptr,
        slot_of_ptr, owner_ptr, stamp_ptr, claim_ptr, state_ptr, misses_ptr,
        num_pages_per_seq, sparse, seq, R, KP, blk, bpp
    );
    if (graph)
    {
        graph->record_param((void*) &qsa_hot_claim_kernel, GP_attn_block_table, 0);
        graph->record_param((void*) &qsa_hot_claim_kernel, GP_attn_seqlens, 1);
        graph->record_param((void*) &qsa_hot_claim_kernel, GP_attn_num_pages, 9, 4);
        graph->record_param((void*) &qsa_hot_claim_kernel, GP_end, 0);
    }

    if (fill_programs > 0)
    {
        int32_t* dead = state_ptr;
        const int32_t* src0 = (const int32_t*) cache_k.data_ptr();
        int32_t*       dst0 = (int32_t*)       hot_k.data_ptr();
        const int32_t* src1 = (const int32_t*) cache_v.data_ptr();
        int32_t*       dst1 = (int32_t*)       hot_v.data_ptr();
        const int32_t* src2 = quant_cache ? (const int32_t*) cache_k_scales.value().data_ptr() : dead;
        int32_t*       dst2 = quant_cache ? (int32_t*)       hot_k_scales.value().data_ptr()   : dead;
        const int32_t* src3 = quant_cache ? (const int32_t*) cache_v_scales.value().data_ptr() : dead;
        int32_t*       dst3 = quant_cache ? (int32_t*)       hot_v_scales.value().data_ptr()   : dead;

        dim3 grid_f(fill_programs, 1, 1);
        dim3 block_f(128, 1, 1);
        qsa_hot_fill_kernel<<<grid_f, block_f, 0, stream>>>(
            src0, dst0, src1, dst1, src2, dst2, src3, dst3,
            slot_of_ptr, owner_ptr, stamp_ptr, state_ptr, misses_ptr,
            num_slots, w0, w1, w2, w3
        );
    }

    qsa_hot_map_kernel<<<grid_e, block_e, 0, stream>>>(
        bt_ptr, cs_ptr, pi_ptr, slot_of_ptr, state_ptr, vbt_ptr,
        num_pages_per_seq, vbt_stride, num_slots, sparse, seq, R, KP, blk, bpp
    );
    if (graph)
    {
        graph->record_param((void*) &qsa_hot_map_kernel, GP_attn_block_table, 0);
        graph->record_param((void*) &qsa_hot_map_kernel, GP_attn_seqlens, 1);
        graph->record_param((void*) &qsa_hot_map_kernel, GP_attn_num_pages, 6, 4);
        graph->record_param((void*) &qsa_hot_map_kernel, GP_end, 0);
    }
}

void qsa_hot_step
(
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& pool_idx,
    const at::Tensor& slot_of,
    const at::Tensor& owner,
    const at::Tensor& stamp,
    const at::Tensor& claim,
    const at::Tensor& state,
    const at::Tensor& misses,
    const at::Tensor& vbt,
    const std::vector<at::Tensor>& host_planes,
    const std::vector<at::Tensor>& hot_planes,
    int gx, int gy, int fill_programs,
    int sparse, int seq, int R, int KP, int blk, int bpp,
    int vbt_stride, int num_slots,
    int w0, int w1, int w2, int w3
)
{
    TORCH_CHECK(host_planes.size() >= 2 && hot_planes.size() == host_planes.size(), "qsa_hot_step: invalid planes");
    const c10::cuda::OptionalCUDAGuard device_guard(slot_of.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    bool has_s = host_planes.size() >= 4;
    c10::optional<at::Tensor> ck_s = has_s ? c10::make_optional(host_planes[2]) : c10::nullopt;
    c10::optional<at::Tensor> hk_s = has_s ? c10::make_optional(hot_planes[2])  : c10::nullopt;
    c10::optional<at::Tensor> cv_s = has_s ? c10::make_optional(host_planes[3]) : c10::nullopt;
    c10::optional<at::Tensor> hv_s = has_s ? c10::make_optional(hot_planes[3])  : c10::nullopt;

    qsa_hot_stages_native(
        host_planes[0], hot_planes[0],
        host_planes[1], hot_planes[1],
        ck_s, hk_s, cv_s, hv_s,
        slot_of, owner, stamp, claim, state, misses, vbt,
        cache_seqlens, block_table, pool_idx.data_ptr(),
        gx, gy, fill_programs,
        sparse, seq, R, KP, blk, bpp,
        vbt_stride, num_slots,
        w0, w1, w2, w3,
        has_s, stream, nullptr
    );
}
