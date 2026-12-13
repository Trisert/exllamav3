#pragma once

// Small-m GEMV path for the EXL3 GEMM, QTIP-style structure (see Cornell-RelaxML/qtip,
// qtip-kernels/src/inference.cu) on the unmodified EXL3 format:
//
// - warps split k and never synchronize during the main loop: no block-wide pipeline barriers;
//   B streams straight to registers with ld.global.cs (evict-first; B is single-use) behind a
//   register prefetch ring
// - the two-word bit windows of the trellis stream are resolved in-warp: with SMEM_STAGE = false
//   via lane shuffles (the extraction helpers in exl3_dq.cuh read exactly two words per lane, at
//   lane-computable indices), with SMEM_STAGE = true by staging the tile words through
//   warp-private shared memory and calling the standard dq_dispatch
// - one m16n8k16 MMA pair per 16x16 weight tile with fp16 accumulation, folded to fp32 on a fixed
//   cadence; per-block cross-warp reduction over the k splits through shared memory
//
// Same launch signature as exl3_gemm_kernel so kernel args and graph parameter patching are
// interchangeable. Cooperative launch: one grid.sync after the input Hadamard stage and one before
// the output stage, no other cross-block coordination. 2, 3 and 4 bpw.
//
// CFG 0 ("narrow", 512 threads, 2 n-tiles/warp, 16 k-splits) wins at attention-projection sizes;
// CFG 1 ("wide", 256 threads, 4 n-tiles/warp, 8 k-splits) wins at large-n FFN sizes. MMODE 0 is
// the m == 1 fast path, MMODE 1 covers 2 <= m <= 8 with row-guarded fragment loads, MMODE 5 covers
// 9 <= m <= 16: the m16n8k16 A/C fragments already span 16 rows (A rows lane/4 and lane/4 + 8 are
// a01[1] / a23[1], C rows lane/4 + 8 is the second half of FragC_h), so the second row group only
// needs its A loads, one more fold accumulator and one more smem row per store.

#include <cooperative_groups.h>
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#include "exl3_devctx.cuh"

#define EXL3_GEMV_MAX_M 8        // MMODE 1 (m = 2..8)
#define EXL3_GEMV_MAX_M16 16     // MMODE 5 (m = 9..16)

#ifndef EXL3_GEMV_BAL_DBG
#define EXL3_GEMV_BAL_DBG 0
#endif
#if (EXL3_GEMV_BAL_DBG) & 128
__device__ unsigned long long g_bal_probe[4096 * 8];
#else
static __device__ unsigned long long g_bal_probe[1];
#endif
// & 256: per-warp %globaltimer (ns, device-wide) at kernel entry (& 512: the SM id instead), after the input stage, at
// the end of the main loop and after the output-stage grid.sync, at [warp * 4 + i] (warp = block * warps per block +
// warp in block); read by doc/lfm8_opt/gemv_probe.cu
#if (EXL3_GEMV_BAL_DBG) & 256
__device__ unsigned long long g_bal_wt[8192 * 4];
#else
static __device__ unsigned long long g_bal_wt[1];
#endif
__device__ __forceinline__ unsigned long long exl3_globaltimer()
{
    unsigned long long t;
    asm volatile ("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

namespace exl3_gemv_ns {

// mma.m16n8k16 with the A operand supplied as two FragB halves, fp16 accumulate.
// On Turing this splits into the two k=8 halves it is already expressed as (a01 pairs with
// b[0], a23 with b[1]), accumulating through the same c. Same operands and products; one
// extra rounding at the k=8 boundary. See the longer note in ptx.cuh.
__device__ __forceinline__ void mma_ab_h(const FragB& a01, const FragB& a23, const FragB& b, FragC_h& c)
{
#if defined(USE_ROCM) || EXL3_SM60
    FragA a;
    a.elems[0] = a01.elems[0];
    a.elems[1] = a01.elems[1];
    a.elems[2] = a23.elems[0];
    a.elems[3] = a23.elems[1];
    ptx_mma_m16n8k16(a, b, c);
#else
    const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&a01);
    const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&a23);
    const uint32_t* bb = reinterpret_cast<const uint32_t*>(&b);
    uint32_t* cc = reinterpret_cast<uint32_t*>(&c);
#if EXL3_SM75
    asm
    (
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(cc[0]), "+r"(cc[1])
        :  "r"(a0[0]), "r"(a0[1]),
           "r"(bb[0])
    );
    asm
    (
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(cc[0]), "+r"(cc[1])
        :  "r"(a1[0]), "r"(a1[1]),
           "r"(bb[1])
    );
#else
    asm
    (
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(cc[0]), "+r"(cc[1])
        :  "r"(a0[0]), "r"(a0[1]), "r"(a1[0]), "r"(a1[1]),
           "r"(bb[0]), "r"(bb[1])
    );
#endif
#endif
}

// mul1 codebook pair decode via dp4a byte sum (bit-identical to the vabsdiff4 form)
__device__ __forceinline__ half2 decode_pair_cb2_dp4a_(uint32_t x0, uint32_t x1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610 && !defined(USE_ROCM)
    return decode_3inst_2<2>(x0, x1);   // no dp4a: vabsdiff4 byte sum (codebook.cuh), same result
#else
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));
    half_uint16 h0((uint16_t) sum0);
    half_uint16 h1((uint16_t) sum1);
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), k_inv_h2, k_bias_h2);
#endif
}
template <int cb>
__device__ __forceinline__ void decode8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7, FragB& f0, FragB& f1)
{
    f0[0] = decode_3inst_2<cb>(w0, w1);
    f0[1] = decode_3inst_2<cb>(w2, w3);
    f1[0] = decode_3inst_2<cb>(w4, w5);
    f1[1] = decode_3inst_2<cb>(w6, w7);
}

// Window extraction from two already-loaded words, same order as dq8_aligned_4bits
template <int cb>
__device__ __forceinline__ void dq8_regs_4bits(uint32_t a, uint32_t b, FragB& f0, FragB& f1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610 && !defined(USE_ROCM)
    if constexpr (cb == 2)
    {
        // sm_60, mul1: the eight windows (bit offsets 0, 4, .., 28 of the 64-bit a:b) are the low and high halves of
        // b and of the funnel shifts by 4, 8 and 12, and the products read their index from the half register
        // (mul1_product_h16): three half-rate SHF instead of SHF + 6 BFE + 2 AND. Bit-identical to the form below
        const uint32_t f4 = __funnelshift_r(b, a, 4);
        const uint32_t f8 = __funnelshift_r(b, a, 8);
        const uint32_t f12 = __funnelshift_r(b, a, 12);
        f0[0] = decode_mul1_product_2(mul1_product_h16<true>(f12), mul1_product_h16<true>(f8));    // w0, w1
        f0[1] = decode_mul1_product_2(mul1_product_h16<true>(f4), mul1_product_h16<true>(b));      // w2, w3
        f1[0] = decode_mul1_product_2(mul1_product_h16<false>(f12), mul1_product_h16<false>(f8));  // w4, w5
        f1[1] = decode_mul1_product_2(mul1_product_h16<false>(f4), mul1_product_h16<false>(b));    // w6, w7
        return;
    }
#endif
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

// sm_60, 8 bpw mul1, staged tile (64 words): dq_dispatch<8> (two dq4) for lane l reads words 2l + 63, 2l + 64 and
// 2l + 64, 2l + 65 (mod 64), and its shift s2 works out to 0 for every lane, so the 16-bit windows sit at the fixed
// offsets 24, 16, 8, 0 of each word pair. Three LDS instead of four, one immediate funnel shift per four weights
// instead of three variable 64-bit ones, the offset-16 window is the high half the HI product reads directly.
// Bit-identical to dq_dispatch<8, 2>. -DEXL3_GEMV_K8_STAGED_SM60=0 restores dq_dispatch (A/B builds)
#ifndef EXL3_GEMV_K8_STAGED_SM60
#define EXL3_GEMV_K8_STAGED_SM60 1
#endif
__device__ __forceinline__ void dq8_staged_8bits_mul1_sm60(const uint32_t* tp, int lane, FragB& f0, FragB& f1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610 && !defined(USE_ROCM)
    const uint32_t wm = tp[(2 * lane + 63) & 63];
    const uint32_t wc = tp[(2 * lane + 64) & 63];
    const uint32_t wn = tp[(2 * lane + 65) & 63];
    f0[0] = decode_mul1_product_2(mul1_product_h16<false>(__funnelshift_r(wc, wm, 24)), mul1_product_h16<true>(wc));
    f0[1] = decode_mul1_product_2(mul1_product_h16<false>(wc >> 8), mul1_product_h16<false>(wc));
    f1[0] = decode_mul1_product_2(mul1_product_h16<false>(__funnelshift_r(wn, wc, 24)), mul1_product_h16<true>(wn));
    f1[1] = decode_mul1_product_2(mul1_product_h16<false>(wn >> 8), mul1_product_h16<false>(wn));
#else
    // The caller's EXL3_SM60 gate also covers native sm_61 / sm_62 builds, where mul1_product_h16 is not available:
    // the generic staged decode there (same result)
    dq_dispatch<8, 2>(tp, lane << 3, f0, f1);
#endif
}

// Register form of dq8_aligned_2bits: the two words and the funnel shift are lane-dependent
template <int cb>
__device__ __forceinline__ void dq8_regs_2bits(uint32_t a, uint32_t b, int t_offset, FragB& f0, FragB& f1)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    b = __funnelshift_r(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);
    BFE16_IMM(w5, b, 4);
    BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);
    BFE16_IMM(w2, b, 10);
    BFE16_IMM(w1, b, 12);
    BFE16_IMM(w0, b, 14);
    decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

// Register form of dq8<3, cb, 4> with the per-lane funnel alignment precomputed
template <int cb>
__device__ __forceinline__ void dq8_regs_3bits(uint32_t a, uint32_t b, int s2, FragB& f0, FragB& f1)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = __funnelshift_r(b, a, s2);
    w6 = w7 >> 3;
    w5 = w6 >> 3;
    w4 = w5 >> 3;
    w3 = fshift(b, a, s2 + 12);
    w2 = w3 >> 3;
    w1 = w2 >> 3;
    w0 = w1 >> 3;
    decode8<cb>(w0 & 0xffff, w1 & 0xffff, w2 & 0xffff, w3 & 0xffff,
                w4 & 0xffff, w5 & 0xffff, w6 & 0xffff, w7 & 0xffff, f0, f1);
}

// Register form of dq8_half<KA, cb> (exl3_dq.cuh): the two window groups' word pairs and funnel alignments are
// lane constants, so the caller resolves the four words by shuffle or from the staged tile
template <int KA, int cb>
__device__ __forceinline__ void dq8_regs_half(uint32_t a7, uint32_t b7, int s7, uint32_t a3, uint32_t b3, int s3,
                                              FragB& f0, FragB& f1)
{
    uint32_t t7 = __funnelshift_r(b7, a7, s7);
    uint32_t w7 = t7 & 0xffffu;
    uint32_t w6 = bfe16_const<KA + 1>(t7);
    uint32_t w5 = bfe16_const<2 * KA + 1>(t7);
    uint32_t w4 = bfe16_const<3 * KA + 2>(t7);
    uint32_t t3 = __funnelshift_r(b3, a3, s3);
    uint32_t w3 = t3 & 0xffffu;
    uint32_t w2 = bfe16_const<KA + 1>(t3);
    uint32_t w1 = bfe16_const<2 * KA + 1>(t3);
    uint32_t w0 = bfe16_const<3 * KA + 2>(t3);
    decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

#if EXL3_SM60
// MMODE 5: the emulated MMA's two row groups. a01[1] / a23[1] are A row g + 8 (lane 4g + i holds k = 2i, 2i + 1
// in a01[0] for row g and in a01[1] for row g + 8), so filling a_rows[1] costs the same 8 shuffles
// exl3_gather_a_row0 spends on a_rows[0]. Bit-identical to the MMODE 1 result for the same row.
__device__ __forceinline__ void gather_a_rows16(const FragB& a01, const FragB& a23, half2 (&a_rows)[2][8])
{
    const int g = (threadIdx.x & 31) >> 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        a_rows[0][i]     = exl3_shfl_h2(a01.elems[0], 4 * g + i);
        a_rows[0][4 + i] = exl3_shfl_h2(a23.elems[0], 4 * g + i);
        a_rows[1][i]     = exl3_shfl_h2(a01.elems[1], 4 * g + i);
        a_rows[1][4 + i] = exl3_shfl_h2(a23.elems[1], 4 * g + i);
    }
}
#endif

// Balanced split (BAL), shared by the kernel and the host (capacity check, heuristic).
// MINL: smallest per-warp cell count worth a warp (below it the active warp count is reduced).
#ifndef EXL3_GEMV_BAL_MINL
#define EXL3_GEMV_BAL_MINL 8
#endif
#ifndef EXL3_GEMV_BAL_DBG
#define EXL3_GEMV_BAL_DBG 0
#endif
// Largest cell count the float-based division below handles exactly (float mantissa)
#define EXL3_GEMV_BAL_MAX_CELLS (1 << 23)

// Integer division of a, b >= 0 (a < 2^24) through the float reciprocal on the device (the integer division is a ~70
// instruction routine on sm_60 and sat on the epilogue's critical path), exact: the quotient is off by at most one
__host__ __device__ __forceinline__ int bal_div(int a, int b)
{
#ifdef __CUDA_ARCH__
    int q = __float2int_rz(__fdividef(__int2float_rn(a), __int2float_rn(b)));
    const int r = a - q * b;
    q += (r >= b) ? 1 : 0;
    q -= (r < 0) ? 1 : 0;
    return q;
#else
    return a / b;
#endif
}

// The G x ks (column group, k-slice) cells, group-major, are divided over twa active warps: warp w owns the Lq + 1
// (w < Lr) or Lq contiguous cells starting at w * Lq + min(w, Lr). A group is one work unit; its k range is cut at
// the warp boundaries, each (warp, group) segment writes its fp32 partial row to slot (w - warp owning the group's
// first cell), and the output stage sums the slots of a group in ascending order
struct BalPlan { int G, ks, twa, Lq, Lr; };

__host__ __device__ __forceinline__ BalPlan bal_plan(int G, int ks, int tw)
{
    BalPlan p;
    p.G = G; p.ks = ks;
    const int cells = G * ks;
    p.twa = max(1, min(tw, bal_div(cells, EXL3_GEMV_BAL_MINL)));
    p.Lq = bal_div(cells, p.twa);
    p.Lr = cells - p.Lq * p.twa;
    return p;
}

// Warp owning cell c
__host__ __device__ __forceinline__ int bal_owner(const BalPlan& p, int c)
{
    const int big = p.Lr * (p.Lq + 1);
    return c < big ? bal_div(c, p.Lq + 1) : p.Lr + bal_div(c - big, p.Lq);
}

// First cell of warp w
__host__ __device__ __forceinline__ int bal_start(const BalPlan& p, int w)
{
    return w * p.Lq + min(w, p.Lr);
}

// Warps (hence slots) group g spans, at most
__host__ __device__ __forceinline__ int bal_max_slots(const BalPlan& p)
{
    return bal_div(p.ks + p.Lq - 1, p.Lq) + 1;
}

// Output stage on register input: half rounding of the summed row (as the unbalanced path stores it to C), 128-point
// Hadamard, svh. Same arithmetic as had_hf_r_128_inner<false, true> / had_ff_r_128_inner<false, true>
__device__ __forceinline__ void had_hf_post_regs(float4 s, half* __restrict__ output_ptr, const half* __restrict__ scale, const float r_scale)
{
    const int t = threadIdx.x & 31;
    half4 v;
    v.x = __floats2half2_rn(s.x, s.y);
    v.y = __floats2half2_rn(s.z, s.w);
    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    half4 scales = ((const half4*) scale)[t];
    v.x = __hmul2(v.x, scales.x);
    v.y = __hmul2(v.y, scales.y);
    ((half4*) output_ptr)[t] = v;
}

__device__ __forceinline__ void had_ff_post_regs(float4 v, float* __restrict__ output_ptr, const half* __restrict__ scale, const float r_scale)
{
    const int t = threadIdx.x & 31;
    float v0 = v.x;
    float v1 = v.y;
    float v2 = v.z;
    float v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;
    shuffle_had_f2x32(v.x, v.y, t);
    shuffle_had_f2x32(v.z, v.w, t);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;
    half4 scales = ((const half4*) scale)[t];
    v.x *= __low2float(scales.x);
    v.y *= __high2float(scales.x);
    v.z *= __low2float(scales.y);
    v.w *= __high2float(scales.y);
    ((float4*) output_ptr)[t] = v;
}

}  // namespace exl3_gemv_ns

// HALF: bitrate is bits + 0.5 (bits = 1, 2, 3; mul1 codebook): 12 / 20 / 28 uint32 per tile. 1.5 bpw packs two tiles
// per 24-word warp load like 2 bpw does per 32-word load; 2.5 and 3.5 bpw load one tile per warp load with the
// trailing lanes idle like 3 bpw
// The half-integer instances carry six lane constants for window extraction; without a minimum-blocks bound
// ptxas spends 81-85 registers on them on sm_86/sm_89 (one 512-thread block per SM instead of two, measured
// 18-28% slower at attention-projection shapes on the 3090). They are packed into one register (see x_pack) and
// the bound keeps the compiler at 64. The integer narrow instances share this body and, unbounded, get 71-80
// registers too (CUDA 12.8 and 13.1, sm_89), so they exist in both forms: BOUND (two blocks per SM) for grids larger
// than one unbounded wave, unbounded for grids that fit in one, where the extra registers are a little faster.
// The integer wide instances take a two-block minimum in their only form: unbounded, 3 bpw with the mcg codebook
// goes past the register count that lets two 256-thread blocks share an SM, and a wide grid is always larger
// than one block per SM. The other wide instances already fit two blocks and compile the same either way
namespace exl3_gemv_ns {

// Multi-matrix view (exl3_mgemv_kernel, MULTI): num_slices column slices of width size_n that share the input rows,
// scheduled as one virtual matrix of num_slices * size_n columns, so a launch covers e.g. gate + up or Q / K / V. The
// tables are exl3_mgemm's: slice j reads trellis B_list[j] and svh_list[j] (pre-offset to the slice's first column in
// sliced mode), its input is transformed with suh_list[src], src = had_src_list[j] (or j), into the A_had slab src
// (m x k at src * m * k), its trellis and output row stride is n_stride_list[j] columns (or size_n), and it writes
// C_list[j] (or C + j * m * size_n, row stride size_n)
struct MultiView
{
    int num_slices;
    int num_src;
    const uint16_t* const* B_list;
    const half* const* suh_list;
    const half* const* svh_list;
    void* C;
    void* const* C_list;
    const int* n_stride_list;
    const int* had_src_list;
};

// Output of slice sl, row r: its C_list entry, else slot sl of C (rows of size_n)
template <bool c_fp32>
__device__ __forceinline__ void* multi_out(const MultiView& mv, int sl, int r, int size_m, int size_n)
{
    size_t off;
    char* base;
    if (mv.C_list)
    {
        base = (char*) mv.C_list[sl];
        off = (size_t) r * (mv.n_stride_list ? mv.n_stride_list[sl] : size_n);
    }
    else
    {
        base = (char*) mv.C;
        off = ((size_t) sl * size_m + r) * size_n;
    }
    return base + off * (c_fp32 ? sizeof(float) : sizeof(half));
}

}  // namespace exl3_gemv_ns

// GATED (m = 1, single matrix): A holds the gate row and the up row follows it (A + size_k); the input stage feeds
// silu(gate) * up into the Hadamard transform (had_hf_r_128_gated), so the SwiGLU product needs no launch of its own
template <int bits, bool c_fp32, int cb, int MMODE, int CFG, bool SMEM_STAGE, bool HALF, bool BAL, bool MULTI,
          bool GATED = false>
__device__ __forceinline__
void exl3_gemv_body(EXL3_GEMM_ARGS, const exl3_gemv_ns::MultiView& mv)
{
    static_assert(!GATED || (MMODE == 0 && !MULTI && !HALF), "gated input: m == 1, single matrix");
    static_assert(!BAL || MMODE == 0, "balanced work split: m == 1 only");
    static_assert(!MULTI || !HALF, "multi-matrix view: integer rates only");
    static_assert(HALF ? (bits >= 1 && bits <= 3 && cb == 2) : (bits >= 2 && bits <= 8),
                  "exl3_gemv_kernel supports 2..8 bpw, and 1.5, 2.5 and 3.5 bpw with mul1");
    static_assert(bits < 5 || (SMEM_STAGE && !HALF), "5..8 bpw run through the staged tile words only");
    constexpr int WK   = CFG == 0 ? 16 : 8;     // k-split (warps per block)
    constexpr int WNT  = CFG == 0 ? 2 : 4;      // adjacent n-tiles per warp
#ifndef EXL3_GEMV_BAL_PF0
#define EXL3_GEMV_BAL_PF0 4
#endif
#ifndef EXL3_GEMV_BAL_PF1
#define EXL3_GEMV_BAL_PF1 2
#endif
    constexpr int PF   = BAL ? (CFG == 0 ? EXL3_GEMV_BAL_PF0 : EXL3_GEMV_BAL_PF1) : (CFG == 0 ? 4 : 2);      // prefetch ring depth
    constexpr int FOLD = CFG == 0 ? 4 : 2;      // fp16->fp32 fold cadence (divides PF)
    constexpr int THREADS = WK * 32;
    // MMODE 0: m = 1, MMODE 1: 2 <= m <= 8 (MMA path), MMODE 2: m = 2 and MMODE 3: m = 3..4 on sm_60 (direct dot
    // products, 2 / 4 rows)
    // MMODE 4: m = 3..4 on sm_60, the same arithmetic as the emulated MMA of MMODE 1 (bit-identical) with one output
    // (column lane / 4, row lane % 4) per lane and fragment: 8 shuffles + 8 HFMA2 per fragment instead of 16 + 32
    // MMODE 5: m = 9..16, MMODE 1's MMA path with both row groups of the fragment live (16 smem rows)
    constexpr int ROWS = MMODE == 0 ? 1 : (MMODE == 2 ? 2 : (MMODE == 3 || MMODE == 4 ? 4 :
                         (MMODE == 5 ? EXL3_GEMV_MAX_M16 : EXL3_GEMV_MAX_M)));
    constexpr int COLS = WNT * 16;
    constexpr bool TRANS = MMODE == 4;
    // sm_60 has no tensor cores and the shuffle-emulated MMA wastes 15 of 16 A rows at m = 1: take the dot product
    // directly instead (see the A fragment loads and the quad reduction below)
    constexpr bool DIRECT = (EXL3_SM60 != 0) && (MMODE == 0 || MMODE == 2 || MMODE == 3);
    constexpr int NR = MMODE == 2 ? 2 : (MMODE == 3 ? 4 : 1);   // rows handled by the direct path

    constexpr int TWORDS = HALF ? 4 * (2 * bits + 1) : 8 * bits;              // uint32 per 16x16 tile
    constexpr bool TWO_PER_LOAD = HALF ? bits == 1 : bits == 2;               // two tiles per warp load
    // 5 / 6 bpw: a tile is 40 / 48 words, more than a warp load. The WNT tiles of a k-slice are contiguous, so the
    // slice is loaded as CEIL(WNT * TWORDS / 32) full-width warp loads (the last one partial for 5 bpw at WNT = 2)
    // and staged in shared memory
    constexpr int LOADS = bits >= 5 ? CEIL_DIVIDE(WNT * TWORDS, 32) : (TWO_PER_LOAD ? WNT / 2 : WNT);   // warp loads per k-slice
    constexpr int LSTRIDE = TWO_PER_LOAD ? 2 * TWORDS : (TWORDS < 32 || bits >= 5 ? (bits >= 5 ? 32 : TWORDS) : 32);   // uint32 per load (lanes < LSTRIDE load)
    static_assert(!TWO_PER_LOAD || WNT % 2 == 0, "two tiles per warp load needs an even tile count per warp");

    auto grid = cooperative_groups::this_grid();
    [[maybe_unused]] long long pr[5];
    if constexpr (EXL3_GEMV_BAL_DBG & 128) pr[0] = clock64();
    [[maybe_unused]] const int wt_i = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    if constexpr (EXL3_GEMV_BAL_DBG & 256) if (threadIdx.x % 32 == 0)
    {
        unsigned int smid;
        asm volatile ("mov.u32 %0, %%smid;" : "=r"(smid));
        g_bal_wt[wt_i + 0] = (EXL3_GEMV_BAL_DBG & 512) ? (unsigned long long) smid : exl3_globaltimer();
    }

    // Input scales and Hadamard transform, same as exl3_gemm_kernel
    {
        int total_warps = size_m * size_k / 128;
        if constexpr (MULTI) total_warps *= mv.num_src;   // one transformed m x k slab per source
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

        for(; this_warp < total_warps; this_warp += warps_grid)
        {
            if constexpr (MULTI)
            {
                const int kw = size_m * size_k / 128;
                const int src = this_warp / kw;
                const int o = (this_warp - src * kw) * 128;
                had_hf_r_128_inner<true, false>
                (
                    A + o,
                    A_had + (size_t) src * size_m * size_k + o,
                    mv.suh_list[src] + o % size_k,
                    0.088388347648f  // 1/sqrt(128)
                );
            }
            else if constexpr (GATED)
                had_hf_r_128_gated
                (
                    A + this_warp * 128,
                    A + size_k + this_warp * 128,
                    A_had + this_warp * 128,
                    suh + this_warp * 128,
                    0.088388347648f  // 1/sqrt(128)
                );
            else
                had_hf_r_128_inner<true, false>
                (
                    A + this_warp * 128,
                    A_had + this_warp * 128,
                    suh + (this_warp * 128) % size_k,
                    0.088388347648f  // 1/sqrt(128)
                );
        }

        grid.sync();
        A = A_had;
        if constexpr (EXL3_GEMV_BAL_DBG & 128) pr[1] = clock64();
        if constexpr (EXL3_GEMV_BAL_DBG & 256) if (threadIdx.x % 32 == 0) g_bal_wt[wt_i + 1] = exl3_globaltimer();
    }

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int ntiles = size_n / 16;
    const int kslices = size_k / 16;
    const int num_groups = (MULTI ? mv.num_slices : 1) * (size_n / COLS);   // MULTI: over the virtual matrix

    const int chunk = CEIL_DIVIDE(kslices, WK);

    // Balanced split (BAL, see bal_plan): the warp walks its contiguous cell range as segments inside one group,
    // writes each segment's fp32 partial row to its workspace slot, and the output stage sums the slots of a group in
    // ascending slot order before the Hadamard transform. No block-level reduction, no atomics
    [[maybe_unused]] int bal_c = 0, bal_slot = 0;
    [[maybe_unused]] float* bal_ws = reinterpret_cast<float*>(locks + EXL3_GEMV_WS_OFFSET);
    if constexpr (BAL)
    {
        const exl3_gemv_ns::BalPlan pl = exl3_gemv_ns::bal_plan(num_groups, kslices, gridDim.x * WK);
        bal_c = exl3_gemv_ns::bal_start(pl, blockIdx.x * WK + warp);
    }
    const uint32_t* B32 = (const uint32_t*) B;
    size_t slice_stride = (size_t) ntiles * TWORDS;   // uint32 per k-slice row (MULTI: of the group's slice)
    const half2* A2 = (const half2*) A;
    // MULTI: the group's slice output and its first column there
    [[maybe_unused]] void* mc = nullptr;
    [[maybe_unused]] int mcol0 = 0, mrs = 0;
    const half2 hzero = __half2half2(__ushort_as_half(0));

    // A fragment row indices for this lane
    const int r0 = lane >> 2;
    const size_t a_row0 = (size_t) r0 * (size_k / 2);
    const bool r0_ok = MMODE == 0 ? lane < 4 : r0 < size_m;

    // Per-lane extraction constants (see dq8_aligned_2bits / dq8<3, cb, 4> / dq8_half in exl3_dq.cuh)
    [[maybe_unused]] int x_src_a = 0, x_src_b = 0, x_s2 = 0;
    // Half-integer rates: word indices (< TWORDS <= 28) and funnel shifts (< 32) of both window groups, six 5-bit
    // fields in one register, extracted per use (bfe)
    [[maybe_unused]] uint32_t x_pack = 0;
    if constexpr (HALF)
    {
        constexpr int bits2 = 2 * bits + 1;
        constexpr int gspan = 18 + 3 * bits;
        const int t_offset = lane << 3;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        const uint32_t hi7 = ((e7 - 1) / 32) % TWORDS, lo7 = ((e7 - gspan) / 32) % TWORDS, s7 = ((e7 - 1) / 32 + 1) * 32 - e7;
        const uint32_t hi3 = ((e3 - 1) / 32) % TWORDS, lo3 = ((e3 - gspan) / 32) % TWORDS, s3 = ((e3 - 1) / 32 + 1) * 32 - e3;
        x_pack = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
    }
    #define XP(i) ((x_pack >> (5 * (i))) & 31u)   // 0: lo7, 1: hi7, 2: s7, 3: lo3, 4: hi3, 5: s3
    else if constexpr (bits == 2)
    {
        int i1 = lane >> 1;
        x_src_b = i1;
        x_src_a = (i1 + 15) & 15;
    }
    else if constexpr (bits == 3)
    {
        int t_offset = lane << 3;
        int b1 = (t_offset + 257) * 3;
        int b2 = b1 + 21;
        int i0 = (b1 - 16) / 32;
        int i2 = (b2 - 1) / 32;
        x_s2 = (i2 + 1) * 32 - b2;
        x_src_a = i0 % 24;
        x_src_b = i2 % 24;
    }

    __shared__ float sh_red[BAL ? 1 : WK][ROWS][COLS];
    [[maybe_unused]] __shared__ uint32_t sh_stage[SMEM_STAGE ? WK : 1][SMEM_STAGE ? LOADS * LSTRIDE : 1];

    for (int seg = 0; ; ++seg)
    {
        int group, ks0, myn;
        if constexpr (BAL)
        {
            const int gw = blockIdx.x * WK + warp;
            const exl3_gemv_ns::BalPlan pl = exl3_gemv_ns::bal_plan(num_groups, kslices, gridDim.x * WK);
            const int c1 = gw < pl.twa ? exl3_gemv_ns::bal_start(pl, gw + 1) : 0;
            if (bal_c >= c1) break;
            group = exl3_gemv_ns::bal_div(bal_c, kslices);
            ks0 = bal_c - group * kslices;
            myn = min(c1 - bal_c, kslices - ks0);
            // Workspace layout: the S slots of a group are contiguous (slot rows of COLS floats), so the output stage
            // reads one contiguous run per group
            bal_slot = ((group * exl3_gemv_ns::bal_max_slots(pl) + gw - exl3_gemv_ns::bal_owner(pl, group * kslices))) * COLS;
            bal_c += myn;
            if constexpr (EXL3_GEMV_BAL_DBG & 1) myn = 0;
        }
        else
        {
            group = blockIdx.x + seg * gridDim.x;
            if (group >= num_groups) break;
            ks0 = warp * chunk;
            myn = max(0, min(chunk, kslices - ks0));
            if constexpr (EXL3_GEMV_BAL_DBG & 1) myn = 0;
        }
        const uint32_t* bp;
        if constexpr (MULTI)
        {
            const int gps = size_n / COLS;
            const int sl = group / gps;
            const int lg = group - sl * gps;
            slice_stride = (size_t) ((mv.n_stride_list ? mv.n_stride_list[sl] : size_n) / 16) * TWORDS;
            A2 = (const half2*) (A_had + (size_t) (mv.had_src_list ? mv.had_src_list[sl] : sl) * size_m * size_k);
            bp = (const uint32_t*) mv.B_list[sl] + (size_t) ks0 * slice_stride + lg * WNT * TWORDS + lane;
            mc = exl3_gemv_ns::multi_out<c_fp32>(mv, sl, 0, size_m, size_n);
            mrs = mv.C_list && mv.n_stride_list ? mv.n_stride_list[sl] : size_n;
            mcol0 = lg * COLS;
        }
        else
            bp = B32 + (size_t) ks0 * slice_stride + group * WNT * TWORDS + lane;

        // Prefetch ring (indices must be compile-time or pf lands in local memory)
        // off: uint32 offset of the k-slice from bp
        auto ld_b_off = [&] (size_t off, int l) -> uint32_t
        {
            if constexpr (bits >= 5)
                return l * 32 + lane < WNT * TWORDS ? __ldcs(bp + off + l * 32) : 0;
            else if constexpr (LSTRIDE < 32)
                return lane < LSTRIDE ? __ldcs(bp + off + l * LSTRIDE) : 0;
            else
                return __ldcs(bp + off + l * LSTRIDE);
        };
        auto ld_b = [&] (int i, int l) -> uint32_t { return ld_b_off((size_t) i * slice_stride, l); };
        // sm_60: offset of the next prefetch slice, advanced by one slice per step. Without it ptxas rebuilds the
        // 64-bit (i + PF) * slice_stride product from XMADs at every step (no wide IMAD before Volta)
        [[maybe_unused]] size_t pf_off = (size_t) PF * slice_stride;

        uint32_t pf[PF][LOADS];
        #pragma unroll
        for (int d = 0; d < PF; ++d)
            if (d < myn)
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(d, l);

        FragC_h ch[WNT][2] = {};
        float2 acc0[WNT][2] = {};
        // MMODE 5: fp32 fold of the second row group (C rows lane/4 + 8, FragC_h's high half)
        [[maybe_unused]] float2 acc1[WNT][2] = {};
        // MMODE 4: fp16 run sum and fp32 accumulator of this lane's single output per tile and fragment
        [[maybe_unused]] half th[WNT][2];
        [[maybe_unused]] float ta[WNT][2];
        if constexpr (TRANS)
        {
            #pragma unroll
            for (int t = 0; t < WNT; ++t)
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                {
                    th[t][f] = __ushort_as_half(0);
                    ta[t][f] = 0.0f;
                }
        }
        // Direct path: one half2 partial sum (even / odd k) per tile, fragment and row
        [[maybe_unused]] half2 dh[WNT][2][NR];
        [[maybe_unused]] float2 da[WNT][2][NR];
        if constexpr (DIRECT)
        {
            #pragma unroll
            for (int t = 0; t < WNT; ++t)
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                    #pragma unroll
                    for (int r = 0; r < NR; ++r)
                    {
                        dh[t][f][r] = hzero;
                        da[t][f][r] = make_float2(0.0f, 0.0f);
                    }
        }

        for (int ib = 0; ib < myn; ib += PF)
        {
        #pragma unroll
        for (int d = 0; d < PF; ++d)
        {
            const int i = ib + d;
            if (i >= myn) break;

            // Staged words go to smem straight from the ring slot, which is refilled after the store: no register copy
            // of the slot is live across the refill (the copy cost ~24 MOVs per 64 weights on sm_60)
            uint32_t bw[LOADS];
            if constexpr (SMEM_STAGE)
            {
                __syncwarp();
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    if (LSTRIDE == 32 || lane < LSTRIDE)
                        sh_stage[warp][l * LSTRIDE + lane] = pf[d][l];
                __syncwarp();
            }
            else
            {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    bw[l] = pf[d][l];
            }

            if (i + PF < myn)
            {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = EXL3_SM60 ? ld_b_off(pf_off, l) : ld_b(i + PF, l);
            }
            if constexpr (EXL3_SM60) pf_off += slice_stride;

            // A fragment: lane covers row lane/4, k pairs (2(lane%4), +1) and (+8, +9)
            const size_t a_col = (size_t) (ks0 + i) * 8 + (lane & 3);
            [[maybe_unused]] half2 x01[NR], x23[NR];
            [[maybe_unused]] FragB a01, a23;
            [[maybe_unused]] half2 a_rows[2][8];
            [[maybe_unused]] half2 at[8];
            if constexpr (TRANS)
            {
                // Row lane % 4, k pairs 0..7 of the slice: the a_rows[0] of MMODE 1 for that row, loaded directly
                const int r = lane & 3;
                if (r < size_m)
                {
                    const uint4* ap = (const uint4*) (A2 + (size_t) r * (size_k / 2) + (size_t) (ks0 + i) * 8);
                    const uint4 u0 = ap[0];
                    const uint4 u1 = ap[1];
                    const uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) at[j] = *reinterpret_cast<const half2*>(&uw[j]);
                }
                else
                {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) at[j] = hzero;
                }
            }
            else if constexpr (DIRECT)
            {
                // Lane (g, t) holds B column g at k = 2t, 2t + 1 and 2t + 8, 2t + 9, so it pairs with the same k of
                // the single A row directly: no gather, every lane loads row 0 (four distinct addresses per warp)
                #pragma unroll
                for (int r = 0; r < NR; ++r)
                {
                    const bool ok = NR == 1 || r < size_m;
                    x01[r] = ok ? A2[(size_t) r * (size_k / 2) + a_col] : hzero;
                    x23[r] = ok ? A2[(size_t) r * (size_k / 2) + a_col + 4] : hzero;
                }
            }
            else
            {
                a01[0] = r0_ok ? A2[a_row0 + a_col] : hzero;
                a23[0] = r0_ok ? A2[a_row0 + a_col + 4] : hzero;
                if constexpr (MMODE == 5)
                {
                    // Second row group (rows 8..15): same fragment slots, A row r0 + 8
                    const bool r8_ok = (r0 + 8) < size_m;
                    const size_t a_row8 = (size_t) (r0 + 8) * (size_k / 2);
                    a01[1] = r8_ok ? A2[a_row8 + a_col] : hzero;
                    a23[1] = r8_ok ? A2[a_row8 + a_col + 4] : hzero;
                }
                else
                {
                    a01[1] = hzero;
                    a23[1] = hzero;
                }
#if EXL3_SM60
                if constexpr (MMODE == 5)
                    exl3_gemv_ns::gather_a_rows16(a01, a23, a_rows);
                else
                    exl3_gather_a_row0(a01, a23, a_rows);
#endif
            }

            #pragma unroll
            for (int t = 0; t < WNT; ++t)
            {
                FragB f0, f1;
                if constexpr (SMEM_STAGE)
                {
                    const uint32_t* tp = &sh_stage[warp][t * TWORDS];
                    if constexpr (HALF)
                        exl3_gemv_ns::dq8_regs_half<bits, cb>(tp[XP(0)], tp[XP(1)], XP(2), tp[XP(3)], tp[XP(4)], XP(5), f0, f1);
                    else if constexpr (bits == 8 && cb == 2 && EXL3_SM60 && EXL3_GEMV_K8_STAGED_SM60)
                        exl3_gemv_ns::dq8_staged_8bits_mul1_sm60(tp, lane, f0, f1);
                    else if constexpr (bits >= 5)
                        dq_dispatch<bits, cb>(tp, lane << 3, f0, f1);
                    else if constexpr (bits == 4)
                        exl3_gemv_ns::dq8_regs_4bits<cb>(tp[(lane + 31) & 31], tp[lane], f0, f1);
                    else if constexpr (bits == 2)
                        exl3_gemv_ns::dq8_regs_2bits<cb>(tp[x_src_a], tp[x_src_b], lane << 3, f0, f1);
                    else
                        exl3_gemv_ns::dq8_regs_3bits<cb>(tp[x_src_a], tp[x_src_b], x_s2, f0, f1);
                }
                else if constexpr (HALF)
                {
                    // 1.5 bpw: tile t lives in lanes (t & 1) * 12 .. +11 of load t / 2; 2.5 / 3.5 bpw: one tile per load
                    const uint32_t w = TWO_PER_LOAD ? bw[t >> 1] : bw[t];
                    const int base = TWO_PER_LOAD ? (t & 1) * TWORDS : 0;
                    uint32_t a7 = __shfl_sync(0xffffffffu, w, base + XP(0));
                    uint32_t b7 = __shfl_sync(0xffffffffu, w, base + XP(1));
                    uint32_t a3 = __shfl_sync(0xffffffffu, w, base + XP(3));
                    uint32_t b3 = __shfl_sync(0xffffffffu, w, base + XP(4));
                    exl3_gemv_ns::dq8_regs_half<bits, cb>(a7, b7, XP(2), a3, b3, XP(5), f0, f1);
                }
                else if constexpr (bits == 4)
                {
                    uint32_t aw = __shfl_sync(0xffffffffu, bw[t], (lane + 31) & 31);
                    exl3_gemv_ns::dq8_regs_4bits<cb>(aw, bw[t], f0, f1);
                }
                else if constexpr (bits == 2)
                {
                    // Two tiles per loaded word group: tile t lives in lanes (t&1)*16 .. +15
                    const uint32_t w = bw[t >> 1];
                    const int base = (t & 1) << 4;
                    uint32_t bwv = __shfl_sync(0xffffffffu, w, base + x_src_b);
                    uint32_t awv = __shfl_sync(0xffffffffu, w, base + x_src_a);
                    exl3_gemv_ns::dq8_regs_2bits<cb>(awv, bwv, lane << 3, f0, f1);
                }
                else  // bits == 3
                {
                    uint32_t awv = __shfl_sync(0xffffffffu, bw[t], x_src_a);
                    uint32_t bwv = __shfl_sync(0xffffffffu, bw[t], x_src_b);
                    exl3_gemv_ns::dq8_regs_3bits<cb>(awv, bwv, x_s2, f0, f1);
                }

                if constexpr (TRANS)
                {
                    // Column lane / 4 of each n8 fragment lives in this lane's quad (lane 4n + j: k = 2j, 2j + 1 in
                    // [0], 2j + 8, 2j + 9 in [1]); same HFMA2 chain order, pair sum and fp16 add as
                    // exl3_mma_m16n8k16_f16_pregathered
                    const int qb = lane & ~3;
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        const FragB& fr = f ? f1 : f0;
                        const uint32_t e0 = *reinterpret_cast<const uint32_t*>(&fr.elems[0]);
                        const uint32_t e1 = *reinterpret_cast<const uint32_t*>(&fr.elems[1]);
                        half2 dd = hzero;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const uint32_t u = __shfl_sync(0xffffffffu, e0, qb + j);
                            dd = __hfma2(at[j], *reinterpret_cast<const half2*>(&u), dd);
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const uint32_t u = __shfl_sync(0xffffffffu, e1, qb + j);
                            dd = __hfma2(at[4 + j], *reinterpret_cast<const half2*>(&u), dd);
                        }
                        th[t][f] = __hadd(th[t][f], __hadd(__low2half(dd), __high2half(dd)));
                    }
                }
                else if constexpr (DIRECT)
                {
                    // Even / odd k partial sums of column g stay in the low / high half until the final quad reduction
                    #pragma unroll
                    for (int r = 0; r < NR; ++r)
                    {
                        dh[t][0][r] = __hfma2(x23[r], f0[1], __hfma2(x01[r], f0[0], dh[t][0][r]));
                        dh[t][1][r] = __hfma2(x23[r], f1[1], __hfma2(x01[r], f1[0], dh[t][1][r]));
                    }
                }
                else
                {
#if EXL3_SM60
                    exl3_mma_m16n8k16_f16_with_a(a_rows, f0, ch[t][0]);
                    exl3_mma_m16n8k16_f16_with_a(a_rows, f1, ch[t][1]);
#else
                    exl3_gemv_ns::mma_ab_h(a01, a23, f0, ch[t][0]);
                    exl3_gemv_ns::mma_ab_h(a01, a23, f1, ch[t][1]);
#endif
                }
            }

            if ((d + 1) % FOLD == 0 || i + 1 == myn)
            {
                if constexpr (TRANS)
                {
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t)
                        #pragma unroll
                        for (int f = 0; f < 2; ++f)
                        {
                            ta[t][f] += __half2float(th[t][f]);
                            th[t][f] = __ushort_as_half(0);
                        }
                }
                else if constexpr (DIRECT)
                {
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t)
                        #pragma unroll
                        for (int f = 0; f < 2; ++f)
                            #pragma unroll
                            for (int r = 0; r < NR; ++r)
                            {
                                da[t][f][r].x += __low2float(dh[t][f][r]);
                                da[t][f][r].y += __high2float(dh[t][f][r]);
                                dh[t][f][r] = hzero;
                            }
                }
                else
                {
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t)
                        #pragma unroll
                        for (int f = 0; f < 2; ++f)
                        {
                            acc0[t][f].x += __low2float(ch[t][f][0]);
                            acc0[t][f].y += __high2float(ch[t][f][0]);
                            if constexpr (MMODE == 5)
                            {
                                acc1[t][f].x += __low2float(ch[t][f][1]);
                                acc1[t][f].y += __high2float(ch[t][f][1]);
                                ch[t][f][1] = hzero;
                            }
                            ch[t][f][0] = hzero;
                        }
                }
            }
        }
        }

        // Cross-warp reduction over the k splits. Lane l holds row l/4, cols
        // tile*16 + frag*8 + 2*(l%4) (+1)
        if constexpr (BAL)
        {
            // The partial row of this (warp, group) segment goes to the workspace; no block-level reduction
            float* wp = bal_ws + (size_t) bal_slot;
            if constexpr (DIRECT)
            {
                #pragma unroll
                for (int t = 0; t < WNT; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        float s = da[t][f][0].x + da[t][f][0].y;
                        s += __shfl_xor_sync(0xffffffffu, s, 1);
                        s += __shfl_xor_sync(0xffffffffu, s, 2);
                        if ((lane & 3) == 0) wp[t * 16 + f * 8 + (lane >> 2)] = s;
                    }
            }
            else if (lane < 4)
            {
                #pragma unroll
                for (int t = 0; t < WNT; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                        *reinterpret_cast<float2*>(wp + t * 16 + f * 8 + 2 * lane) = acc0[t][f];
            }
            continue;
        }
        if constexpr (TRANS)
        {
            const int r = lane & 3;
            if (r < size_m)
            {
                #pragma unroll
                for (int t = 0; t < WNT; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                        sh_red[warp][r][t * 16 + f * 8 + (lane >> 2)] = ta[t][f];
            }
        }
        else if constexpr (DIRECT)
        {
            // Every lane of a quad holds partial sums of the same column g: reduce over t, one lane stores
            #pragma unroll
            for (int t = 0; t < WNT; ++t)
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                    #pragma unroll
                    for (int r = 0; r < NR; ++r)
                    {
                        float s = da[t][f][r].x + da[t][f][r].y;
                        s += __shfl_xor_sync(0xffffffffu, s, 1);
                        s += __shfl_xor_sync(0xffffffffu, s, 2);
                        if ((lane & 3) == 0)
                            sh_red[warp][r][t * 16 + f * 8 + (lane >> 2)] = s;
                    }
        }
        else
        {
            const int c0 = 2 * (lane & 3);
            const bool store0 = MMODE == 0 ? lane < 4 : r0 < ROWS;
            const int sr0 = MMODE == 0 ? 0 : r0;
            if (store0)
            {
                #pragma unroll
                for (int t = 0; t < WNT; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        const int col = t * 16 + f * 8 + c0;
                        sh_red[warp][sr0][col + 0] = acc0[t][f].x;
                        sh_red[warp][sr0][col + 1] = acc0[t][f].y;
                        if constexpr (MMODE == 5)
                        {
                            // C rows lane/4 + 8 live in the same fragment; the rows past size_m are dropped by
                            // rows_out (their smem slots are written with the zero A row's result)
                            sh_red[warp][sr0 + 8][col + 0] = acc1[t][f].x;
                            sh_red[warp][sr0 + 8][col + 1] = acc1[t][f].y;
                        }
                    }
            }
        }
        __syncthreads();

        const int rows_out = MMODE == 0 ? 1 : min(size_m, ROWS);
        for (int idx = threadIdx.x; idx < COLS * rows_out; idx += THREADS)
        {
            const int r = idx / COLS;
            const int c = idx % COLS;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < WK; ++j)
                sum += sh_red[j][r][c];
            if constexpr (MULTI)
            {
                if constexpr (c_fp32) ((float*) mc)[(size_t) r * mrs + mcol0 + c] = sum;
                else                  ((half*)  mc)[(size_t) r * mrs + mcol0 + c] = __float2half_rn(sum);
            }
            else
            {
                const int col = group * COLS + c;
                if constexpr (c_fp32) ((float*) C)[(size_t) r * size_n + col] = sum;
                else                  ((half*)  C)[(size_t) r * size_n + col] = __float2half_rn(sum);
            }
        }
        __syncthreads();
    }

    #undef XP
    if constexpr (EXL3_GEMV_BAL_DBG & 128) pr[2] = clock64();
    if constexpr (EXL3_GEMV_BAL_DBG & 256) if (threadIdx.x % 32 == 0) g_bal_wt[wt_i + 2] = exl3_globaltimer();

    // Output scales and Hadamard transform, same semantics as the inner GEMM epilogue
    {
        grid.sync();
        if constexpr (EXL3_GEMV_BAL_DBG & 128) pr[3] = clock64();
        if constexpr (EXL3_GEMV_BAL_DBG & 256) if (threadIdx.x % 32 == 0) g_bal_wt[wt_i + 3] = exl3_globaltimer();

        int total_warps = size_m * size_n / 128;
        if constexpr (MULTI) total_warps *= mv.num_slices;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

        for(; this_warp < total_warps; this_warp += warps_grid)
        {
            // This warp's 128 output columns and their svh: in place in C, or in its slice's output (MULTI)
            void* oc;
            const half* osv;
            if constexpr (MULTI)
            {
                // Warps of a slice: its rows in order, size_n / 128 per row
                const int per_row = size_n / 128;
                const int sl = this_warp / (size_m * per_row);
                const int rem = this_warp - sl * size_m * per_row;
                const int r = rem / per_row;
                const int loc = (rem - r * per_row) * 128;
                void* sc = exl3_gemv_ns::multi_out<c_fp32>(mv, sl, r, size_m, size_n);
                oc = c_fp32 ? (void*) ((float*) sc + loc) : (void*) ((half*) sc + loc);
                osv = mv.svh_list[sl] + loc;
            }
            else
            {
                oc = c_fp32 ? (void*) (((float*) C) + this_warp * 128) : (void*) (((half*) C) + this_warp * 128);
                osv = svh + (this_warp * 128) % size_n;
            }
            if constexpr (BAL)
            {
                const exl3_gemv_ns::BalPlan pl = exl3_gemv_ns::bal_plan(num_groups, size_k / 16, gridDim.x * WK);
                const int col0 = this_warp * 128 + 4 * lane;
                const int g = col0 / COLS;
                const float* rp = bal_ws + (size_t) g * exl3_gemv_ns::bal_max_slots(pl) * COLS + (col0 & (COLS - 1));
                const int u0 = g * pl.ks;
                int m = exl3_gemv_ns::bal_owner(pl, u0 + pl.ks - 1) - exl3_gemv_ns::bal_owner(pl, u0) + 1;
                if constexpr (EXL3_GEMV_BAL_DBG & 2) m = 1;
                if constexpr (EXL3_GEMV_BAL_DBG & 4) m = 16;
                // Slots 0 .. m - 1 in ascending order; the next batch of eight loads is issued before the current one is summed
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u)
                    if (u < m) v[u] = __ldcg(reinterpret_cast<const float4*>(rp + (size_t) u * COLS));
                for (int j = 0; j < m; j += 8)
                {
                    float4 w[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u)
                        if (j + 8 + u < m) w[u] = __ldcg(reinterpret_cast<const float4*>(rp + (size_t) (j + 8 + u) * COLS));
                    #pragma unroll
                    for (int u = 0; u < 8; ++u)
                        if (j + u < m) { sum.x += v[u].x; sum.y += v[u].y; sum.z += v[u].z; sum.w += v[u].w; }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u)
                        v[u] = w[u];
                }
                if constexpr (c_fp32)
                    exl3_gemv_ns::had_ff_post_regs(sum, (float*) oc, osv, 0.088388347648f);
                else
                    exl3_gemv_ns::had_hf_post_regs(sum, (half*) oc, osv, 0.088388347648f);
            }
            else if constexpr (c_fp32)
                had_ff_r_128_inner<false, true>
                (
                    (const float*) oc,
                    (float*) oc,
                    osv,
                    0.088388347648f  // 1/sqrt(128)
                );
            else
                had_hf_r_128_inner<false, true>
                (
                    (const half*) oc,
                    (half*) oc,
                    osv,
                    0.088388347648f  // 1/sqrt(128)
                );
        }
    }
    if constexpr (EXL3_GEMV_BAL_DBG & 128)
    {
        __syncthreads();
        if (threadIdx.x == 0)
        {
            pr[4] = clock64();
            for (int i = 0; i < 4; ++i) g_bal_probe[blockIdx.x * 8 + i] = pr[i + 1] - pr[i];
            g_bal_probe[blockIdx.x * 8 + 4] = pr[4] - pr[0];
        }
    }
}

template <int bits, bool c_fp32, int cb, int MMODE, int CFG, bool SMEM_STAGE, bool HALF = false, bool BOUND = HALF, bool BAL = false>
__global__ __launch_bounds__(CFG == 0 ? 512 : 256, CFG == 0 ? ((BOUND || BAL) ? 2 : 1) : (BAL ? 2 : (HALF ? 1 : 2)))
void exl3_gemv_kernel(EXL3_GEMM_ARGS)
{
    exl3_gemv_body<bits, c_fp32, cb, MMODE, CFG, SMEM_STAGE, HALF, BAL, false>
        (A, B, C, size_m, size_k, size_n, locks, suh, A_had, svh, exl3_gemv_ns::MultiView {});
}

// m = 1 GEMV over a gated input (SwiGLU down projection): A = [gate row | up row] (see GATED), mul1, staged words
template <int bits, bool c_fp32, int CFG, bool BAL>
__global__ __launch_bounds__(CFG == 0 ? 512 : 256, BAL ? 2 : 1)
void exl3_gemv_gated_kernel(EXL3_GEMM_ARGS)
{
    exl3_gemv_body<bits, c_fp32, 2, 0, CFG, true, false, BAL, false, true>
        (A, B, C, size_m, size_k, size_n, locks, suh, A_had, svh, exl3_gemv_ns::MultiView {});
}

// Small-m multi-matrix GEMV (mul1, staged tile words) under exl3_mgemm's launch signature, so the same graph sites (A, C,
// indices, weights) patch it. Uniform mode (bszm_out matrices of width size_n, outputs C[j]) or sliced mode (equal-width
// slices, per-source input transform); indices, weights and per-slot inputs are declined by the host. MMODE as in
// exl3_gemv_kernel; the balanced split is m = 1 only
template <int bits, bool c_fp32, int MMODE, int CFG, bool BAL>
__global__ __launch_bounds__(CFG == 0 ? 512 : 256, BAL ? 2 : 1)
void exl3_mgemv_kernel(EXL3_MGEMM_ARGS)
{
    const exl3_gemv_ns::MultiView mv
    {
        bszm_out, had_src_list ? num_had_src : bszm_out,
        B_list, suh_list, svh_list, C, C_list, n_stride_list, had_src_list
    };
    exl3_gemv_body<bits, c_fp32, 2, MMODE, CFG, true, false, BAL, true>
        (A, nullptr, nullptr, size_m, size_k, size_n, locks, nullptr, A_had, nullptr, mv);
}
