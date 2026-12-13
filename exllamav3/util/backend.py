"""
Backend facts and the per-backend defaults the modules consult.

The tuning defaults and kernel selections the Python side decides differently between the CUDA and ROCm
builds live here, so the choices are reviewable in one place; the modules import these names rather than
testing torch.version.hip themselves. Environment overrides keep their existing names (doc/env_vars.md).
"""

import os
import torch

# True for a ROCm torch (HIP runtime); the C++ extension's USE_ROCM
ROCM = bool(torch.version.hip)

_gfx_arch_cache = {}


def gfx_arch(device) -> str:
    """ROCm: the device's gfx target without feature flags (e.g. "gfx1100"), for per-architecture tunings
    measured on that target; "" on CUDA"""
    if not ROCM:
        return ""
    idx = device.index if isinstance(device, torch.device) else device
    if idx is None:
        idx = torch.cuda.current_device()
    arch = _gfx_arch_cache.get(idx)
    if arch is None:
        arch = _gfx_arch_cache[idx] = torch.cuda.get_device_properties(idx).gcnArchName.split(":")[0]
    return arch


def _env(name: str, cuda, rocm):
    """Environment override, else the backend's default (returned as a string, like the override)"""
    return os.environ.get(name, str(rocm if ROCM else cuda))


# --- Tuning defaults --------------------------------------------------------------------------------------

# Q/K/V(/G/index) and GDN QKV+Z projections as one sliced GEMM bundle (mgemm)
QKV_SLICE = _env("EXL3_QKV_SLICE", 1, 1) != "0"

# int8-activation GEMV for mul1 tensors at small m (exl3_gemv_int8.cu, which holds the same default): off on
# ROCm, where the RDNA fdot2 GEMVs are faster at these shapes
INT8_GEMV_MODE = int(_env("EXL3_INT8_GEMV", 2, 0))

# INT8 tensor-core / WMMA prefill for mul1 tensors (igemm_had.cu on CUDA sm_80+, rocm/igemm_had_rocm.cu on RDNA3/4)
INT8_PREFILL_MODE = int(_env("EXL3_INT8_PREFILL", 1, 1))

# Fused MoE prefill kernel: the RDNA kernel (rocm/quant/exl3_moe_inner_rdna.cuh) pipelines and tiles the
# rows itself, so it takes experts up to 512 rows and neither the batched reconstruct tier nor the 32 / 64-row
# tile instances apply to it
MOE_FUSED_ROWS = int(_env("EXL3_MOE_FUSED_ROWS", 128, 512))
MOE_BATCH_RECON = _env("EXL3_MOE_BATCH_RECON", 1, 0) != "0"
MOE_MTILE = _env("EXL3_MOE_MTILE", 1, 0) != "0"

# CPU MoE handoff (model/moe_cpu_host.py, cpu/moe_handoff.cu): stream memory operations for the flag waits and
# writes on CUDA. On ROCm, hipStreamWriteValue64 / hipStreamWaitValue64 do not reliably order the slot copies
# against the flags (the worker or the GPU can read data from before the handoff), so ROCm uses the flag
# kernels (system-scope release / acquire), which are exact there and no slower
MOE_MEMOPS = _env("EXL3_MOE_MEMOPS", 1, 0) != "0"

# Fused MoE prefill kernel on Pascal sm_60 (emulated MMA, 16-row tiles): one launch per layer instead of the
# per-expert graph loop (<= 32 rows per expert) and the batched reconstruct tier up to EXL3_MOE_FUSED_ROWS rows.
# Other pre-Volta parts keep the reconstruct paths
MOE_FUSED_SM60 = os.environ.get("EXL3_MOE_FUSED_SM60", "1") != "0"


def moe_fused_cc_ok(cc: tuple[int, int]) -> bool:
    """Compute capability check for the fused MoE prefill kernel: Volta and newer, plus sm_60 unless
    EXL3_MOE_FUSED_SM60=0. The caller passes (0, 0) on ROCm, which this leaves as it was (not allowed)"""
    return cc >= (7, 0) or (cc == (6, 0) and MOE_FUSED_SM60)

# mHC launch-count folds at decode row counts (hc_mix_fused, hc_fuse.cuh): apply_ deferred into the next
# site's mix, the following RMSNorm run inside its finalize. Bit-identical to the unfused launches; wins on
# CUDA for R <= 8 (+6-11% at R = 1, neutral/slower past R = 8 due to 1-block/row norm) and up to R <= 32 on
# ROCm where per-launch overhead dominates
HC_FOLD = _env("EXL3_HC_FOLD", 1, 1) != "0"
HC_FOLD_MAX_R = 32 if ROCM else 8

# Largest batch that takes the decode paths running a layer's attention, GDN, MLP or MoE as one C++ call. At
# most MAX_BSZ of BC_Attention and BC_GatedDeltaNetSplit and MAX_BSZN of mlp.h, which are the same on every
# backend. ROCm stops at 8, where its own multi-row decode kernels end
DECODE_MAX_BSZ = 8 if ROCM else 32

# Split-decode attention (triton_paged.py, bc_attn.py): AMD's Triton backend runs the split kernel at
# 8 warps / 1 stage without spilling to scratch, where 4 / 2 does. gfx1100 is measured separately: at
# head_dim <= 128 a 32-key tile at 2 warps / 2 stages beats the 8192 / head_dim tile across context
# lengths (more splits at short contexts, far fewer stalls at long ones); the QSA sparse split kernel
# keeps the pair below
ATTN_SPLIT_WARPS_STAGES = (8, 1) if ROCM else (4, 2)


def attn_decode_config(device, hd_pad: int) -> tuple[int, int, int]:
    """(block_n, num_warps, num_stages) for the paged decode attention split kernel; block_n is the
    kv tile, the top of the shared-memory ladder on devices that cannot hold it. EXL3_ATTN_DECODE_WS
    ("warps,stages", A/B testing) pins the launch shape of this kernel only, not the QSA sparse one"""
    block_n, warps, stages = _attn_decode_config(device, hd_pad)
    ws = os.environ.get("EXL3_ATTN_DECODE_WS")
    if ws:
        warps, stages = (int(x) for x in ws.split(","))
    return block_n, warps, stages


def _attn_decode_config(device, hd_pad: int) -> tuple[int, int, int]:
    env = os.environ.get("EXL3_ATTN_DECODE_BN")
    if hd_pad <= 128 and gfx_arch(device) == "gfx1100":
        return (int(env) if env else 32), 2, 2
    if env:
        return int(env), *ATTN_SPLIT_WARPS_STAGES
    if (attn_live_split(device) and not ROCM and hd_pad <= 128 and
            torch.cuda.get_device_capability(device) == (7, 5)):
        # sm_75, head_dim <= 128: 64-key tiles (LFM3-1.7B 8.0bpw, 4 kv heads, 8-bit cache, RTX 2060 decode:
        # 131.8 -> 130.8 t/s at depth 512, 118.5 -> 122.5 at 8k, 90.4 -> 101.2 at 32k). On sm_60 the same change cost
        # 7.5 % at depth 512 (gaining 3.8 % at 32k), and head_dim 256 was measured at 16 below, so both keep 16
        return 64, *ATTN_SPLIT_WARPS_STAGES
    if attn_live_split(device) and not ROCM and torch.cuda.get_device_capability(device) in ((6, 0), (7, 5)):
        # With the live split, 16-key tiles: sm_60 / sm_75 run tl.dot on scalar FMAs, and the smaller tile halves
        # the per-program latency at short contexts (microbenchmark, head_dim 256, q_len 2, 16 q / 2 kv heads,
        # 4-bit cache: P100 63 -> 30 us, RTX 2060 90 -> 29 us at 500 keys; 98 -> 62 / 127 -> 83 us at 3500)
        return 16, *ATTN_SPLIT_WARPS_STAGES
    return max(16, 8192 // hd_pad), *ATTN_SPLIT_WARPS_STAGES


def attn_decode_native(device) -> bool:
    """EXL3_ATTN_NATIVE: the CUDA-native decode split kernel (exllamav3_ext/attn_decode_native.cu) in place of the
    Triton one in the graphed decode, where the shape allows it (q_len 1, 8-bit cache, head_dim 128, full attention).
    0 = off, 1 / unset = sm_60 (Triton's scalar-FMA tl.dot there), 2 = any CUDA device (testing)"""
    mode = os.environ.get("EXL3_ATTN_NATIVE", "1")
    if mode == "0" or ROCM:
        return False
    return mode == "2" or compute_capability(device) == (6, 0)


def attn_live_split(device) -> bool:
    """EXL3_ATTN_LIVE_SPLIT (default on, 0 disables): the decode split kernel divides the live kv length (read from cache_seqlens on the
    device) over its splits instead of the block-table bound the host derives split_len from. The generator pads
    the table to 16 pages, so at short contexts most splits idled while a few walked several tiles each"""
    return os.environ.get("EXL3_ATTN_LIVE_SPLIT", "1") == "1"


# --- Turing (sm_75) prefill ---------------------------------------------------------------------------------
#
# Triton lowers tl.dot to scalar FMA on sm_75 (no tensor-core path for that target), so the paged prefill
# kernels run at a small fraction of the part's HMMA rate and prefill time grows linearly with context. On
# sm_75 a prefill chunk attends over a dense fp16 copy of its window instead: the quantized-cache staging
# pass (which dequantizes the referenced window anyway) or a gather of fp16 pages, then PyTorch's
# memory-efficient SDPA (cutlass FMHA, tensor cores), or the fa75 kernel (exllamav3_ext/turing) for head_dim
# 256 where the cutlass kernel is slow. Decode and draft verification stay on the Triton kernels, which read
# the packed cache directly. EXL3_SDPA_PREFILL / EXL3_FA75 force either path on or off on any CUDA device

_cc_cache = {}


def compute_capability(device) -> tuple[int, int]:
    """(major, minor) of a CUDA device; (0, 0) on ROCm, where the HIP major is a gfx generation"""
    if ROCM:
        return (0, 0)
    idx = device.index if isinstance(device, torch.device) else device
    if idx is None:
        idx = torch.cuda.current_device()
    cc = _cc_cache.get(idx)
    if cc is None:
        cc = _cc_cache[idx] = torch.cuda.get_device_capability(idx)
    return cc


def _sm75_switch(name: str, device) -> bool:
    env = os.environ.get(name)
    if env is not None:
        return env.strip().lower() not in ("0", "", "false", "off", "no")
    return compute_capability(device) == (7, 5)


def sdpa_prefill(device) -> bool:
    """Prefill chunks attend over a dense fp16 window with SDPA / fa75 (sm_75 and sm_60 default; EXL3_SDPA_PREFILL)"""
    env = os.environ.get("EXL3_SDPA_PREFILL")
    if env is not None:
        return env.strip().lower() not in ("0", "", "false", "off", "no")
    cc = compute_capability(device)
    return cc == (7, 5) or cc == (6, 0)


def fa75_prefill(device) -> bool:
    """The fa75 kernel for head_dim 256 on that path (sm_75 default; EXL3_FA75)"""
    return _sm75_switch("EXL3_FA75", device)


def fa60_prefill(device) -> bool:
    """The fa60 HFMA2 kernel for head_dim 256 on that path (sm_60 default; EXL3_FA60)"""
    env = os.environ.get("EXL3_FA60")
    if env is not None:
        return env.strip().lower() not in ("0", "", "false", "off", "no")
    return compute_capability(device) == (6, 0)


def qc_prefill_two_pass_min_q(device) -> int:
    """Query length from which quantized-cache prefill stages the window as fp16 (triton_paged.py):
    EXL3_QC_PF_TWO_PASS_MIN_Q, else 9 where the window path takes every prefill chunk, else 256"""
    env = os.environ.get("EXL3_QC_PF_TWO_PASS_MIN_Q")
    if env is not None:
        return int(env)
    return 9 if sdpa_prefill(device) else 256


# DSA decode (bc_dsa.py, bc_mla.py, dsa_triton.py): the MQA split kernel (dsa_mqa.py) where the shape allows
# it on ROCm, fewer key splits per row, and upstream's split kernel at 8 warps (spills far less to scratch on
# these parts) where it does not
DSA_MQA = ROCM
DSA_N_SPLITS = 8 if ROCM else 16
DSA_SPLIT_WARPS = 8 if ROCM else 4
