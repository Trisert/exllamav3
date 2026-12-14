#pragma once

#include <memory>
#include "triton_kernel.h"

// Native CUDA lightning-indexer few-query scoring kernel for Pascal sm_60 (replaces Triton
// _dsa_indexer_fewq_kernel in BC_Attention / eager decode for H_i == 4, D_i == 128, BLOCK_N == 64).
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
);
