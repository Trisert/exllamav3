#pragma once

#include <cstdint>
#include <vector>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>

class Graph;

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
);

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
);
