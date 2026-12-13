#include <cuda_fp16.h>
#include "exl3_gemv.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "../util.h"
#include "../util.cuh"
#include "exl3_gemv_kernel.cuh"
#include "exl3_devctx.cuh"
#include <map>

/*
QTIP-style small-m GEMV path, kernel in exl3_gemv_kernel.cuh. Dispatched from exl3_gemm via
exl3_gemv_try_launch when the shape heuristic applies, or forced through the exl3_gemv entry
point. Kernel arguments and graph parameter offsets are identical to exl3_gemm_kernel.

Env: EXL3_GEMV = 0 disables the path, 1/unset = heuristic (default), 2 = use wherever the hard
constraints allow (testing).

Heuristic envelope (measured, RTX 3090, 4 bpw, m <= 8, vs the tuned regular kernel): the narrow
config wins 15-60% at attention-projection sizes (n <= 4096), the wide config wins ~8% at
large-n/small-k FFN sizes. Big-k x big-n shapes lose slightly and fall through to the regular
kernel, as do other architectures (Ada/Blackwell are memory-bound here and keep the regular
kernel), bpw != 4, and m > 8.

m = 9..16 (MMODE 5, EXL3_GEMV_M16=0 disables): the m16n8k16 fragments already span 16 rows, so the
second row group costs one more A load per k-slice, one more fold accumulator and 16 instead of 8
smem rows. On sm_60 the emulated MMA pays 8 more shuffles per k-slice for that group. Instances
exist for 4 / 5 / 6 bpw mul1 only (the dense projections of the Flash-Next class) and the path is
taken on Pascal and Turing only; anything else at m > 8 keeps the tile GEMM, which on sm_60 is
several times off the roofline there.
*/

static int exl3_gemv_env_mode()
{
    const char* env = std::getenv("EXL3_GEMV");
    if (!env) return 1;
    return atoi(env);
}

// -1 = default per bits, 0 = force shuffle extraction, 1 = force smem staging (testing)
static int exl3_gemv_env_smem()
{
    const char* env = std::getenv("EXL3_GEMV_SMEM");
    if (!env) return -1;
    return atoi(env);
}

// m = 9..16 (MMODE 5): on by default, EXL3_GEMV_M16=0 disables it (A/B testing, read per call). Only
// consulted for size_m > EXL3_GEMV_MAX_M, so the m <= 8 paths do not pay the getenv
static bool exl3_gemv_env_m16()
{
    const char* env = std::getenv("EXL3_GEMV_M16");
    return !env || atoi(env) != 0;
}

// Turing sm_75 (RTX 2060): every eligible K <= 4 shape takes the GEMV unless EXL3_GEMV_SM75=0
static bool exl3_gemv_sm75(int device)
{
    static int is_sm75[MAX_DEVICES] = {};   // 0: not queried, 1: no, 2: yes
    if (!is_sm75[device])
    {
        int major = 0, minor = 0;
        cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        cuda_check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        const char* env = std::getenv("EXL3_GEMV_SM75");
        bool on = !env || atoi(env) != 0;
        is_sm75[device] = (major == 7 && minor == 5 && on) ? 2 : 1;
    }
    return is_sm75[device] == 2;
}

// Balanced split of the m = 1 GEMV (see exl3_gemv_kernel.cuh, BAL): EXL3_GEMV_BALANCE = 0 disables, 1 / unset = shape
// heuristic, 2 = every eligible call (testing). Read once
static int exl3_gemv_env_balance()
{
    static const int mode = [] { const char* env = std::getenv("EXL3_GEMV_BALANCE"); return env ? atoi(env) : 1; }();
    return mode;
}

// Heuristic: every warp of the full wave needs at least this many cells (measured: below ~8 the partial-sum stage and
// the prefetch fill outweigh the balance gain), and the unbalanced grid must fill less than this share of its rounds
#define EXL3_GEMV_BAL_MIN_CELLS_PER_WARP 8
#define EXL3_GEMV_BAL_UTIL_TENTHS 9

static bool exl3_gemv_env_sm75_wide()
{
    static const bool on = [] { const char* env = std::getenv("EXL3_GEMV_SM75_WIDE"); return !env || atoi(env) != 0; }();
    return on;
}

static bool exl3_gemv_env_sm75_k5()
{
    static const bool on = [] { const char* env = std::getenv("EXL3_GEMV_SM75_K5"); return !env || atoi(env) != 0; }();
    return on;
}

// 7 / 8 bpw GEMV on Pascal (staged tile words, as on sm_75): EXL3_GEMV_PASCAL_K8 = 0 restores the tile GEMM (A/B testing)
static bool exl3_gemv_env_pascal_k8()
{
    static const bool on = [] { const char* env = std::getenv("EXL3_GEMV_PASCAL_K8"); return !env || atoi(env) != 0; }();
    return on;
}

// -1: not eligible, 0: narrow config, 1: wide config. narrow_coresident = number of narrow-config
// blocks that fit on the device at once (its grid is one block per 32 output columns)
static int exl3_gemv_cfg(int cc, bool sm75, int size_m, int size_k, int size_n, int K, int cb, int mode, int narrow_coresident)
{
    if (mode == 0) return -1;
    if (K < 2 || K > 8) return -1;
    if (K != 4 && cb == 0) return -1;
    if (size_m > EXL3_GEMV_MAX_M16) return -1;
    if (size_k % 128 || size_n % 128) return -1;
    //if (cc != CC_AMPERE) return -1;  // measured win on Ampere; Ada/Blackwell are memory-bound here
    if (mode == 2) return size_n <= 8192 ? 0 : 1;
    if (mode == 3) return 0;   // testing: force narrow config
    if (mode == 4) return 1;   // testing: force wide config
    // Staged 5 / 6 bpw GEMV: measured on Pascal (b1e28727) and on the RTX 2060 (mul1, m = 1, k / n 2048..7680 and the
    // 2048 x 128000 lm_head). The gate was "only measured on Pascal", not a Turing defect: forced on the 2060 the
    // GEMV matches the tile GEMM within fp16 error. Wide beats narrow from n = 2048 up (6 bpw lm_head 672 vs 973 us,
    // tile GEMM 1038 us), narrow wins at n = 512 (9 vs 14 us). mcg / 3INST stay on Pascal
    // 7 / 8 bpw (same staged form) are enabled on sm_75 and Pascal, where they are measured
    if (K >= 7 && !sm75 && !(cc == CC_PASCAL && exl3_gemv_env_pascal_k8())) return -1;
    if (K >= 5 && cc != CC_PASCAL)
    {
        // m = 1 only (measured); EXL3_GEMV_SM75_K5=0 restores the tile GEMM for K >= 5 (A/B testing)
        if (!(sm75 && cb == 2 && size_m == 1 && exl3_gemv_env_sm75_k5())) return -1;
        return size_n >= 2048 ? 1 : 0;
    }

    // Pascal has no tensor cores and no cp.async: the block-pipelined tile kernel is 10-50x off the memory roofline
    // there at m <= 8 (a 5120 x 17408 K=3 projection takes ~4.8 ms against ~0.3 ms through this kernel), so every
    // eligible shape takes the GEMV
    // Narrow vs wide on the P100 (4 bpw mul1, m = 1 and 2, Qwen3.6-27B shapes): the wide config wins whenever
    // n > k (5120 x 6144: 86 -> 71 us, 5120 x 10240: 113 -> 104 us at m = 1), the narrow one for n <= k
    // (17408 x 5120: 212 vs 273 us, 6144 x 5120, 5120 x 1024)
    if (cc == CC_PASCAL) return size_n <= 8192 && size_n <= size_k ? 0 : 1;

    // Turing (measured on the RTX 2060, mul1, K = 2..4, m = 1..8, k / n from 512 to 17408): the GEMV beats the
    // autotuned tile kernel at every measured shape, 1.04-1.70x (K = 4: 1.18-1.68x). mcg / 3INST are unmeasured
    // The wide config wins where n > k and n >= 4096 (2048 x 7680: 43 -> 36 us, 2048 x 6144: 37 -> 34 us); narrow
    // stays ahead for n <= k and small n. EXL3_GEMV_SM75_WIDE=0 restores narrow for every n <= 8192
    if (sm75 && K <= 4 && cb == 2)
    {
        if (size_m == 1 && size_n > size_k && size_n >= 4096 && exl3_gemv_env_sm75_wide()) return 1;
        return size_n <= 8192 ? 0 : 1;
    }

    // The narrow config wins (up to ~30%) whenever its grid fits in a single co-resident wave;
    // in the 1..2-wave zone the trailing partial wave costs more than the kernel gains unless
    // per-group work is small (small k). The wide config covers a band of large-n shapes with
    // small-to-mid k. Everything else runs the regular block-pipelined kernel.
    // Per-bits envelopes: 2 bpw is decode-bound and won at every measured shape on both archs;
    // 3 bpw wins everywhere on Ada but only in the narrow envelope on Ampere
    if (K == 2) return size_n <= 8192 ? 0 : 1;
    if (K == 3 && cc == CC_ADA) return size_n <= 8192 ? 0 : 1;
    if (size_n / 32 <= narrow_coresident) return 0;
    if (size_k <= 2048 && size_n <= 8192) return 0;
    if (K == 3) return -1;
    if (size_n >= 8192 && size_k <= 4096) return 1;
    if (size_n >= 8192 && size_n <= 10240 && size_k <= 5120 && cc == CC_AMPERE) return 1;
    return -1;
}

// bound: the narrow config's two-blocks-per-SM instance (the wide config has one form)
static void* exl3_gemv_select_kernel(int bits, int cb, bool c_fp32, int mmode, int cfg, bool smem, bool bound)
{
    #define SEL(bits_, cb_, fp32_, mm_, cfg_, sm_) \
        if (bits == bits_ && cb == cb_ && c_fp32 == fp32_ && mmode == mm_ && cfg == cfg_ && smem == sm_) \
            return (cfg_ == 0 && bound) ? (void*) exl3_gemv_kernel<bits_, fp32_, cb_, mm_, cfg_, sm_, false, cfg_ == 0> \
                                        : (void*) exl3_gemv_kernel<bits_, fp32_, cb_, mm_, cfg_, sm_>;
    #define SEL_GRID(bits_, cb_, sm_) \
        SEL(bits_, cb_, false, 0, 0, sm_) SEL(bits_, cb_, false, 0, 1, sm_) \
        SEL(bits_, cb_, false, 1, 0, sm_) SEL(bits_, cb_, false, 1, 1, sm_) \
        SEL(bits_, cb_, true,  0, 0, sm_) SEL(bits_, cb_, true,  0, 1, sm_) \
        SEL(bits_, cb_, true,  1, 0, sm_) SEL(bits_, cb_, true,  1, 1, sm_) \
        SEL(bits_, cb_, false, 2, 0, sm_) SEL(bits_, cb_, false, 2, 1, sm_) \
        SEL(bits_, cb_, true,  2, 0, sm_) SEL(bits_, cb_, true,  2, 1, sm_) \
        SEL(bits_, cb_, false, 4, 0, sm_) SEL(bits_, cb_, false, 4, 1, sm_) \
        SEL(bits_, cb_, true,  4, 0, sm_) SEL(bits_, cb_, true,  4, 1, sm_)
    // MMODE 5 (m = 9..16) instances: the dense tensors of the Flash-Next class, 4 / 5 / 6 bpw mul1. Other
    // widths and codebooks keep the tile-GEMM fallback at m > 8 (unchanged behaviour)
    #define SEL_GRID_M5(bits_, cb_, sm_) \
        SEL(bits_, cb_, false, 5, 0, sm_) SEL(bits_, cb_, false, 5, 1, sm_) \
        SEL(bits_, cb_, true,  5, 0, sm_) SEL(bits_, cb_, true,  5, 1, sm_)
    SEL_GRID(4, 0, false) SEL_GRID(4, 1, false) SEL_GRID(4, 2, false)
    SEL_GRID_M5(4, 2, false)    // 4 bpw mul1, shuffle extraction: lm_head
    SEL_GRID_M5(5, 2, true)     // 5 bpw mul1, staged words: attention / GDN projections
    SEL_GRID_M5(6, 2, true)     // 6 bpw mul1, staged words: MTP fc_hidden / fc_embedding
    #undef SEL_GRID_M5
    SEL_GRID(2, 1, false) SEL_GRID(2, 2, false) SEL_GRID(2, 1, true) SEL_GRID(2, 2, true)
    SEL_GRID(3, 1, false) SEL_GRID(3, 2, false) SEL_GRID(3, 1, true) SEL_GRID(3, 2, true)
    SEL_GRID(5, 1, true) SEL_GRID(5, 2, true)
    SEL_GRID(6, 1, true) SEL_GRID(6, 2, true)
    SEL_GRID(7, 2, true) SEL_GRID(8, 2, true)
    #undef SEL_GRID
    #undef SEL
    return nullptr;
}

bool exl3_gemv_try_launch
(
    void** kernel_args,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    cudaStream_t stream,
    void** launched_kernel,
    bool force,
    bool gated,
    bool dry
)
{
    if (gated && (size_m != 1 || half_k || cb != 2)) return false;
    // Free integer checks first; the env read (~64 ns) and device queries only run for calls
    // that could actually take this path
    if (!has_su_sv) return false;
    if (half_k)
    {
        if (K < 1 || K > 3 || cb != 2) return false;
    }
    else
    {
        if (K < 2 || K > 8) return false;
        if (K != 4 && cb == 0) return false;
    }
    // m = 9..16 (MMODE 5) uses the second row group of the m16n8k16 fragments. Instantiated for the integer mul1
    // rates the dense projections of this class use and enabled where it is measured (Pascal, Turing); every other
    // width, codebook, half-integer rate and m > 16 keeps the tile-GEMM fallback it had
    const bool m16 = size_m > EXL3_GEMV_MAX_M;
    if (size_m > EXL3_GEMV_MAX_M16) return false;
    if (m16 && (half_k || cb != 2)) return false;
    if (size_k % 128 || size_n % 128) return false;

    int mode = force ? 2 : exl3_gemv_env_mode();
    if (mode == 0) return false;
    int cc = DevCtx::instance().get_cc(device);
    const bool sm75 = cc == CC_OLD && exl3_gemv_sm75(device);
    if (m16 && !(cc == CC_PASCAL || sm75)) return false;
    if (m16 && !exl3_gemv_env_m16()) return false;
    // if (cc != CC_AMPERE) return false;
    // Pascal, m = 2 (an MTP verify step): direct dot products with two rows (MMODE 2). m = 3..4: the emulated MMA's
    // arithmetic with one output per lane (MMODE 4, bit-identical to MMODE 1; EXL3_GEMV_M34=0 restores MMODE 1).
    // Every other m > 1 keeps the MMA path (MMODE 1); m = 9..16 takes the 16-row MMA path (MMODE 5)
    int mmode = size_m == 1 ? 0 : (m16 ? 5 : ((cc == CC_PASCAL && size_m == 2 && !half_k) ? 2 : 1));
    if (mmode == 1 && cc == CC_PASCAL && size_m <= 4 && !half_k)
    {
        const char* env = std::getenv("EXL3_GEMV_M34");
        if (!env || atoi(env) != 0) mmode = 4;
    }
    int num_sms = DevCtx::instance().get_num_sms(device);

    // Cooperative launch: grids are capped at full co-residency (cached per kernel), and the
    // narrow config's co-residency also feeds the shape heuristic
    static std::map<void*, int> occ_cache[MAX_DEVICES];
    auto& cache = occ_cache[device];
    auto occupancy = [&] (void* kernel, int block_dim) -> int
    {
        auto it = cache.find(kernel);
        if (it != cache.end()) return it->second;
        int blocks_per_sm;
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block_dim, 0));
        cache[kernel] = blocks_per_sm;
        return blocks_per_sm;
    };

    // Extraction style: shuffle by default, smem staging selectable per call for evaluation
    bool smem = exl3_gemv_env_smem() == 1 || (!half_k && K >= 5);   // 5 / 6 bpw tiles only exist in the staged form

    auto select = [&] (int cfg_, bool bound) -> void*
    {
        if (gated) return exl3_gemv_select_kernel_gated(K, c_fp32, cfg_, false);
        return half_k ? exl3_gemv_select_kernel_half(K, c_fp32, mmode, cfg_, smem)
                      : exl3_gemv_select_kernel(K, cb, c_fp32, mmode, cfg_, smem, bound);
    };
    void* narrow_kernel = select(0, true);
    if (!narrow_kernel) return false;
    int narrow_coresident = occupancy(narrow_kernel, 512) * num_sms;

    // Shape heuristic: a half-integer rate K + 0.5 is handled like the integer rate above it (its tile is
    // between the two in bytes; unmeasured, so it inherits the K + 1 envelope)
    int cfg = exl3_gemv_cfg(cc, sm75, size_m, size_k, size_n, half_k ? K + 1 : K, cb, mode, narrow_coresident);
    if (cfg < 0) return false;

    void* kernel = cfg == 0 ? narrow_kernel : select(cfg, false);
    if (!kernel) return false;

    // A narrow grid that fits in one wave without the bound runs the unbounded integer instance
    if (cfg == 0 && !half_k)
    {
        void* unbounded = select(0, false);
        if (unbounded && size_n / 32 <= occupancy(unbounded, 512) * num_sms) kernel = unbounded;
    }

    int block_dim = cfg == 0 ? 512 : 256;
    int cols = cfg == 0 ? 32 : 64;

    int max_blocks = occupancy(kernel, block_dim) * num_sms;
    int grid = MIN(size_n / cols, max_blocks);
    if (grid < 1) return false;

    // Balanced split (m = 1, mul1): the grid is the full co-resident wave and the (column group, k-slice) cells are
    // spread evenly over its warps instead of one column group per block per round. Taken when the one-group-per-block
    // path leaves the wave under-filled (rounds not full, or fewer groups than blocks) and every warp still gets enough
    // cells to hide the extra partial-sum stage (measured on the RTX 2060 and the P100, see doc/pascal_bandwidth_research.md)
    if (mmode == 0 && !half_k && cb == 2 && !(exl3_gemv_env_smem() == 1 && K < 5))
    {
        // The forced entry point (tests) takes the balanced split only when EXL3_GEMV_BALANCE = 2 asks for it explicitly
        const int bal_mode = force ? (exl3_gemv_env_balance() == 2 ? 2 : 0) : exl3_gemv_env_balance();
        if (bal_mode)
        {
            void* bal_kernel = gated ? exl3_gemv_select_kernel_gated(K, c_fp32, 1, true) : exl3_gemv_select_kernel_bal(K, c_fp32, 1);
            if (bal_kernel)
            {
                const int bal_blocks = occupancy(bal_kernel, 256) * num_sms;
                const int G = size_n / 64, ks = size_k / 16;
                const long long cells = (long long) G * ks;
                const int tw = bal_blocks * 8;
                if (bal_blocks > 0 && cells < EXL3_GEMV_BAL_MAX_CELLS && (bal_mode == 2 || cells / tw >= EXL3_GEMV_BAL_MIN_CELLS_PER_WARP))
                {
                    const int groups_old = size_n / cols;
                    const int rounds_old = (groups_old + max_blocks - 1) / max_blocks;
                    const bool underfilled = groups_old * 10 < rounds_old * max_blocks * EXL3_GEMV_BAL_UTIL_TENTHS;
                    const exl3_gemv_ns::BalPlan plan = exl3_gemv_ns::bal_plan(G, ks, tw);
                    const bool fits = (size_t) exl3_gemv_ns::bal_max_slots(plan) * size_n <= (size_t) EXL3_GEMV_WS_FLOATS;
                    if ((underfilled || bal_mode == 2) && fits)
                    {
                        kernel = bal_kernel;
                        block_dim = 256;
                        grid = bal_blocks;
                    }
                }
            }
        }
    }

    if (dry) return true;
    cuda_check(cudaLaunchCooperativeKernel
    (
        kernel,
        dim3(grid),
        dim3(block_dim),
        kernel_args,
        0,
        stream
    ));

    if (launched_kernel) *launched_kernel = kernel;
    return true;
}

// Multi-matrix small-m GEMV (exl3_mgemv_kernel): EXL3_MGEMV = 0 disables, 1 / unset = Pascal, 2 = every CUDA device
// (testing)
static int exl3_mgemv_env_mode()
{
    static const int mode = [] { const char* env = std::getenv("EXL3_MGEMV"); return env ? atoi(env) : 1; }();
    return mode;
}

bool exl3_mgemv_try_launch
(
    void** mgemm_args,
    int size_m,
    int size_k,
    int size_n,
    int num_slices,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    void** launched_kernel
)
{
    const int mmode_env = exl3_mgemv_env_mode();
    if (!mmode_env || exl3_gemv_env_mode() == 0) return false;
    if (size_m < 1 || size_m > EXL3_GEMV_MAX_M16 || half_k || cb != 2 || num_slices < 1) return false;
    if (size_k % 128 || size_n % 128) return false;
    const int cc = DevCtx::instance().get_cc(device);
    if (mmode_env != 2 && !(cc == CC_PASCAL && exl3_gemv_env_pascal_k8())) return false;
    const bool sm75 = cc == CC_OLD && exl3_gemv_sm75(device);
    // Row modes as the single-matrix GEMV picks them on Pascal (m = 9..16 only with EXL3_GEMV_M16)
    const bool m16 = size_m > EXL3_GEMV_MAX_M;
    if (m16 && !exl3_gemv_env_m16()) return false;
    int mmode = size_m == 1 ? 0 : (m16 ? 5 : (size_m == 2 ? 2 : 1));
    if (mmode == 1 && size_m <= 4)
    {
        const char* env = std::getenv("EXL3_GEMV_M34");
        if (!env || atoi(env) != 0) mmode = 4;
    }
    if (!exl3_mgemv_select_kernel(K, c_fp32, mmode, 0, false)) return false;
    const int num_sms = DevCtx::instance().get_num_sms(device);

    static std::map<void*, int> occ_cache[MAX_DEVICES];
    auto& cache = occ_cache[device];
    auto occupancy = [&] (void* kernel, int block_dim) -> int
    {
        auto it = cache.find(kernel);
        if (it != cache.end()) return it->second;
        int blocks_per_sm;
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block_dim, 0));
        cache[kernel] = blocks_per_sm;
        return blocks_per_sm;
    };

    // The slices run as one matrix of num_slices * size_n columns: the single-matrix shape heuristic and balanced-split
    // test apply to that virtual width
    const int size_nv = num_slices * size_n;
    void* narrow_kernel = exl3_mgemv_select_kernel(K, c_fp32, mmode, 0, false);
    const int narrow_coresident = occupancy(narrow_kernel, 512) * num_sms;
    const int cfg = exl3_gemv_cfg(cc, sm75, size_m, size_k, size_nv, K, cb, 1, narrow_coresident);
    if (cfg < 0) return false;
    void* kernel = exl3_mgemv_select_kernel(K, c_fp32, mmode, cfg, false);
    if (!kernel) return false;
    int block_dim = cfg == 0 ? 512 : 256;
    const int cols = cfg == 0 ? 32 : 64;
    if (size_n % cols) return false;
    const int max_blocks = occupancy(kernel, block_dim) * num_sms;
    int grid = MIN(size_nv / cols, max_blocks);
    if (grid < 1) return false;

    const int bal_mode = exl3_gemv_env_balance();
    void* bal_kernel = bal_mode && mmode == 0 ? exl3_mgemv_select_kernel(K, c_fp32, 0, 1, true) : nullptr;
    if (bal_kernel && size_n % 64 == 0)
    {
        const int bal_blocks = occupancy(bal_kernel, 256) * num_sms;
        const int G = size_nv / 64, ks = size_k / 16;
        const long long cells = (long long) G * ks;
        const int tw = bal_blocks * 8;
        if (bal_blocks > 0 && cells < EXL3_GEMV_BAL_MAX_CELLS && (bal_mode == 2 || cells / tw >= EXL3_GEMV_BAL_MIN_CELLS_PER_WARP))
        {
            const int groups_old = size_nv / cols;
            const int rounds_old = (groups_old + max_blocks - 1) / max_blocks;
            const bool underfilled = groups_old * 10 < rounds_old * max_blocks * EXL3_GEMV_BAL_UTIL_TENTHS;
            const exl3_gemv_ns::BalPlan plan = exl3_gemv_ns::bal_plan(G, ks, tw);
            const bool fits = (size_t) exl3_gemv_ns::bal_max_slots(plan) * size_nv <= (size_t) EXL3_GEMV_WS_FLOATS;
            if ((underfilled || bal_mode == 2) && fits)
            {
                kernel = bal_kernel;
                block_dim = 256;
                grid = bal_blocks;
            }
        }
    }

    cuda_check(cudaLaunchCooperativeKernel(kernel, dim3(grid), dim3(block_dim), mgemm_args, 0, stream));
    if (launched_kernel) *launched_kernel = kernel;
    return true;
}

void exl3_gemv
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(B, 3);
    TORCH_CHECK_SHAPES(A, -1, B, 0, 16);
    TORCH_CHECK_SHAPES(C, -1, B, 1, 16);
    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kShort);
    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1")

    const half* suh_ptr = (const half*) OPTPTR(suh);
    half* A_had_ptr = (half*) OPTPTR(A_had);
    const half* svh_ptr = (const half*) OPTPTR(svh);
    TORCH_CHECK(suh.has_value() && A_had.has_value() && svh.has_value(), "exl3_gemv requires suh, A_had and svh");

    int size_m = 1;
    int dim = A.dim();
    for (int d = 0; d < dim - 1; ++d) size_m *= A.size(d);
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;
    TORCH_CHECK(C.numel() >= (int64_t) size_m * size_n, "exl3_gemv: C must hold one output row per row of A");
    const int tile_u16 = B.size(2);
    const bool half_k = (tile_u16 % 16) != 0;
    int K = tile_u16 / 16;
    TORCH_CHECK(!half_k || (tile_u16 % 16 == 8 && mul1), "exl3_gemv: half-integer bitrates require the mul1 codebook");

    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;

    // No rows or no output columns: nothing to compute. Empty reduction (k = 0): the product is zero
    if (!size_m || !size_n) return;
    if (!size_k)
    {
        cuda_check(cudaMemsetAsync(C.data_ptr(), 0, (size_t) size_m * size_n * C.element_size(), stream));
        return;
    }

    int device;
    cudaGetDevice(&device);
    int* locks = DevCtx::instance().get_locks(device);

    const half* A_ptr = (const half*) A.data_ptr();
    const uint16_t* B_ptr = (const uint16_t*) B.data_ptr();
    void* C_ptr = (void*) C.data_ptr();

    void* kernel_args[] =
    {
        (void*)& A_ptr,
        (void*)& B_ptr,
        (void*)& C_ptr,
        (void*)& size_m,
        (void*)& size_k,
        (void*)& size_n,
        (void*)& locks,
        (void*)& suh_ptr,
        (void*)& A_had_ptr,
        (void*)& svh_ptr
    };

    bool ok = exl3_gemv_try_launch
    (
        kernel_args, size_m, size_k, size_n, K, half_k, cb, c_fp32,
        true, device, stream, nullptr, true
    );
    TORCH_CHECK(ok, "exl3_gemv: call is not eligible for the GEMV kernel");

    cuda_check(cudaPeekAtLastError());
}
