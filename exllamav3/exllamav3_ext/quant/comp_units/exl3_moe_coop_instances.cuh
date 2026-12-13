#pragma once

// Per-K compilation units of the fused decode MoE kernels (exl3_moe_coop_kernel.cuh): each
// exl3_moe_coop_inst_k{K}.cu instantiates the gate/up (A) and down (B) kernels for the three
// codebooks. Returns the kernel pointer for cudaLaunchKernel and the dynamic shared memory size
// (A: for the given Hi; B: fixed)

struct MoeCoopKernel
{
    void* kernel;
    int smem;
    int threads;
};

#define EXL3_MOE_COOP_INST_DECL(K) \
    MoeCoopKernel exl3_moe_coop_kernel_a_k##K(int cb, int Hi, bool wide, bool a_global); \
    MoeCoopKernel exl3_moe_coop_kernel_b_k##K(int cb, bool wide); \
    MoeCoopKernel exl3_moe_coop_kernel_f_k##K(int cb, int Hi);

EXL3_MOE_COOP_INST_DECL(1)
EXL3_MOE_COOP_INST_DECL(2)
EXL3_MOE_COOP_INST_DECL(3)
EXL3_MOE_COOP_INST_DECL(4)
EXL3_MOE_COOP_INST_DECL(5)
EXL3_MOE_COOP_INST_DECL(6)
EXL3_MOE_COOP_INST_DECL(7)
EXL3_MOE_COOP_INST_DECL(8)

#undef EXL3_MOE_COOP_INST_DECL

// Half-integer rates K + 0.5 (exl3_moe_coop_inst_h{K}.cu), mul1 codebook only
#define EXL3_MOE_COOP_INST_DECL_H(K) \
    MoeCoopKernel exl3_moe_coop_kernel_a_h##K(int Hi, bool wide, bool a_global); \
    MoeCoopKernel exl3_moe_coop_kernel_b_h##K(bool wide); \
    MoeCoopKernel exl3_moe_coop_kernel_f_h##K(int Hi);

EXL3_MOE_COOP_INST_DECL_H(1)
EXL3_MOE_COOP_INST_DECL_H(2)
EXL3_MOE_COOP_INST_DECL_H(3)

#undef EXL3_MOE_COOP_INST_DECL_H

#define EXL3_MOE_COOP_INST_DEF_H(K) \
    MoeCoopKernel exl3_moe_coop_kernel_a_h##K(int Hi, bool wide, bool a_global) \
    { \
        using namespace exl3_moe_coop_ns; \
        const int smem = smem_a_bytes<K, true>(a_global ? 0 : Hi); \
        if (wide) return { (void*) exl3_moe_coop_a_kernel<K, 2, true, true>, smem, tile_threads<true>() }; \
        return { (void*) exl3_moe_coop_a_kernel<K, 2, false, true>, smem, tile_threads<false>() }; \
    } \
    MoeCoopKernel exl3_moe_coop_kernel_b_h##K(bool wide) \
    { \
        using namespace exl3_moe_coop_ns; \
        const int smem = smem_b_bytes<K, true>(); \
        if (wide) return { (void*) exl3_moe_coop_b_kernel<K, 2, true, true>, smem, tile_threads<true>() }; \
        return { (void*) exl3_moe_coop_b_kernel<K, 2, false, true>, smem, tile_threads<false>() }; \
    } \
    MoeCoopKernel exl3_moe_coop_kernel_f_h##K(int Hi) \
    { \
        using namespace exl3_moe_coop_ns; \
        const int smem = smem_a_bytes<K, true>(Hi) > smem_b_bytes<K, true>() ? smem_a_bytes<K, true>(Hi) : smem_b_bytes<K, true>(); \
        return { (void*) exl3_moe_coop_f_kernel<K, 2, true>, smem, tile_threads<true>() }; \
    }

// Body of an instance file
#define EXL3_MOE_COOP_INST_DEF(K) \
    MoeCoopKernel exl3_moe_coop_kernel_a_k##K(int cb, int Hi, bool wide, bool a_global) \
    { \
        using namespace exl3_moe_coop_ns; \
        const int smem = smem_a_bytes<K>(a_global ? 0 : Hi); \
        if (wide) switch (cb) \
        { \
            case 0: return { (void*) exl3_moe_coop_a_kernel<K, 0, true>, smem, tile_threads<true>() }; \
            case 1: return { (void*) exl3_moe_coop_a_kernel<K, 1, true>, smem, tile_threads<true>() }; \
            default: return { (void*) exl3_moe_coop_a_kernel<K, 2, true>, smem, tile_threads<true>() }; \
        } \
        switch (cb) \
        { \
            case 0: return { (void*) exl3_moe_coop_a_kernel<K, 0, false>, smem, tile_threads<false>() }; \
            case 1: return { (void*) exl3_moe_coop_a_kernel<K, 1, false>, smem, tile_threads<false>() }; \
            default: return { (void*) exl3_moe_coop_a_kernel<K, 2, false>, smem, tile_threads<false>() }; \
        } \
    } \
    MoeCoopKernel exl3_moe_coop_kernel_b_k##K(int cb, bool wide) \
    { \
        using namespace exl3_moe_coop_ns; \
        const int smem = smem_b_bytes<K>(); \
        if (wide) switch (cb) \
        { \
            case 0: return { (void*) exl3_moe_coop_b_kernel<K, 0, true>, smem, tile_threads<true>() }; \
            case 1: return { (void*) exl3_moe_coop_b_kernel<K, 1, true>, smem, tile_threads<true>() }; \
            default: return { (void*) exl3_moe_coop_b_kernel<K, 2, true>, smem, tile_threads<true>() }; \
        } \
        switch (cb) \
        { \
            case 0: return { (void*) exl3_moe_coop_b_kernel<K, 0, false>, smem, tile_threads<false>() }; \
            case 1: return { (void*) exl3_moe_coop_b_kernel<K, 1, false>, smem, tile_threads<false>() }; \
            default: return { (void*) exl3_moe_coop_b_kernel<K, 2, false>, smem, tile_threads<false>() }; \
        } \
    } \
    MoeCoopKernel exl3_moe_coop_kernel_f_k##K(int cb, int Hi) \
    { \
        using namespace exl3_moe_coop_ns; \
        const int smem = smem_a_bytes<K>(Hi) > smem_b_bytes<K>() ? smem_a_bytes<K>(Hi) : smem_b_bytes<K>(); \
        switch (cb) \
        { \
            case 0: return { (void*) exl3_moe_coop_f_kernel<K, 0>, smem, tile_threads<true>() }; \
            case 1: return { (void*) exl3_moe_coop_f_kernel<K, 1>, smem, tile_threads<true>() }; \
            default: return { (void*) exl3_moe_coop_f_kernel<K, 2>, smem, tile_threads<true>() }; \
        } \
    }

// Dual persistent kernel (shared + routed experts, exl3_moe_coop_d_kernel), one unit per routed
// width R (exl3_moe_coop_inst_d{R}.cu): shared widths R, R + 1, R + 2, codebooks mcg and mul1, integer
// rates. Returns a null kernel for other combinations (the launcher then keeps separate launches)
MoeCoopKernel exl3_moe_coop_kernel_d_r2(int bits_s, int cb, int Hi);
MoeCoopKernel exl3_moe_coop_kernel_d_r3(int bits_s, int cb, int Hi);
MoeCoopKernel exl3_moe_coop_kernel_d_r4(int bits_s, int cb, int Hi);

// Dual kernel with half-integer routed rates (K + 0.5, mul1 codebook only) and an integer-rate shared expert of
// 4..6 bits (exl3_moe_coop_inst_dh.cu); null for other combinations
MoeCoopKernel exl3_moe_coop_kernel_d_h(int bits_r, int bits_s, int cb, int Hi);

#define EXL3_MOE_COOP_D_SMEM(R, S) \
    max(max(smem_a_bytes<R>(Hi), smem_b_bytes<R>()), max(smem_a_bytes<S>(Hi), smem_b_bytes<S>()))

#define EXL3_MOE_COOP_INST_DEF_D(R) \
    MoeCoopKernel exl3_moe_coop_kernel_d_r##R(int bits_s, int cb, int Hi) \
    { \
        using namespace exl3_moe_coop_ns; \
        using std::max; \
        if (cb != 1 && cb != 2) return { nullptr, 0, 0 }; \
        if (bits_s == R) \
            return { cb == 1 ? (void*) exl3_moe_coop_d_kernel<R, R, 1> : (void*) exl3_moe_coop_d_kernel<R, R, 2>, EXL3_MOE_COOP_D_SMEM(R, R), tile_threads<true>() }; \
        if (bits_s == R + 1) \
            return { cb == 1 ? (void*) exl3_moe_coop_d_kernel<R, R + 1, 1> : (void*) exl3_moe_coop_d_kernel<R, R + 1, 2>, EXL3_MOE_COOP_D_SMEM(R, R + 1), tile_threads<true>() }; \
        if (bits_s == R + 2) \
            return { cb == 1 ? (void*) exl3_moe_coop_d_kernel<R, R + 2, 1> : (void*) exl3_moe_coop_d_kernel<R, R + 2, 2>, EXL3_MOE_COOP_D_SMEM(R, R + 2), tile_threads<true>() }; \
        return { nullptr, 0, 0 }; \
    }
