#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include "graph.cuh"

void hgemm_gr
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c,
    Graph* graph
);

void hgemm
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c
);
void hgemm_batched
(
    at::Tensor a,
    at::Tensor w,
    at::Tensor c
);

// fp16-accumulator tensor-core GEMM with fp32 accumulation across K (hgemm_f16acc.cu): full
// rate on GeForce, where the fp32-accumulator MMA runs at half rate. hgemm_f16acc_try runs it
// when the device gains (rate probe, EXL3_HGEMM_F16ACC=0/1 overrides) and the shape is covered
// (K % 64, N % 128, aligned packed input rows and nonoverlapping output rows/batches).
// Shape/batch heuristics decide whether it pays; hgemm_recon adds the cuBLAS fallback.
// k64: 64-element fp16 partials on the sm_60 HFMA2 kernel (per model, see hgemm_f16acc.cu)
bool hgemm_f16acc_try(const at::Tensor& a, const at::Tensor& b, at::Tensor& c, bool k64 = false);
void hgemm_f16acc(at::Tensor a, at::Tensor b, at::Tensor c);
int hgemm_f16acc_status(int device);
void hgemm_recon(at::Tensor a, at::Tensor b, at::Tensor c, bool k64 = false);

// Ragged batch: entry e multiplies its counts[e] rows of a (rows, k), the entries back to back, by b[e]
// (entries, k, n) into the same rows of c (rows, n), fp16 or fp32. One launch of the fp16-accumulator kernel
// where the device runs it (K % 64, N % 128), else a cuBLAS product per entry. CUDA builds only (hgemm_f16acc.cu)
void hgemm_ragged(at::Tensor a, at::Tensor b, at::Tensor c, const std::vector<int64_t>& counts);

// Row-major INT8 Tensor-Core / WMMA GEMM: a [M, K] int8 @ b [N, K]^T int8 -> c [M, N] int32.
void igemm_recon(at::Tensor a, at::Tensor b, at::Tensor c);

// Custom INT8 Tensor-Core / WMMA GEMM with fused output 128-point Hadamard + dequant + svh -> fp16/fp32.
// Zero int32 scratch buffer; y may be column-sliced (stride(0) >= N, stride(1) == 1).
void igemm_had_dequant
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor y,
    at::Tensor row_scales,
    const c10::optional<at::Tensor>& svh,
    float w_scale
);

// Pascal sm_60 counterpart (hgemm_f16acc.cu): HFMA2 with 32-term fp16 partials added into fp32, tried first by
// hgemm_f16acc_try on sm_60 (EXL3_HGEMM_HFMA2=0 keeps cuBLAS). K % 32, N % 128, packed aligned rows
bool hgemm_hfma2_try(const at::Tensor& a, const at::Tensor& b, at::Tensor& c, bool k64 = false);
void hgemm_hfma2(at::Tensor a, at::Tensor b, at::Tensor c, int64_t bm);
