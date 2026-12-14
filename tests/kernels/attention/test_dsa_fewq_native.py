import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.attention_fn.bc_attn import _compile_kernel
from exllamav3.modules.attention_fn.dsa_triton import _dsa_indexer_fewq_kernel


@pytest.mark.parametrize("score_fp32", [True, False])
@pytest.mark.parametrize("epp", [64, 0])
@torch.inference_mode()
def test_dsa_fewq_native_matches_triton_single(device, score_fp32, epp):
    torch.manual_seed(17)
    H_i, D_i, cr = 4, 128, 4
    scale = (D_i ** -0.5) * (H_i ** -0.5)
    T, R, q_pos0 = 523, 3, 2092
    S_stride = 640
    dt = torch.float if score_fp32 else torch.half

    q_idx = (torch.randn(R, H_i, D_i, device = device, dtype = torch.half) * 0.5).contiguous()
    w = (torch.randn(R, H_i, device = device, dtype = torch.half) * 0.5).contiguous()
    if epp > 0:
        pages = 16
        k_idx = (torch.randn(pages, epp, D_i, device = device, dtype = torch.half) * 0.5).contiguous()
        bt = torch.randperm(pages, device = device, dtype = torch.int32).unsqueeze(0)
    else:
        k_idx = (torch.randn(T, D_i, device = device, dtype = torch.half) * 0.5).contiguous()
        bt = torch.zeros((1, 1), device = device, dtype = torch.int32)

    s_ref = torch.full((R, S_stride), -float("inf"), device = device, dtype = dt)
    s_nat = torch.full((R, S_stride), -float("inf"), device = device, dtype = dt)

    k_tr = _compile_kernel(
        device, _dsa_indexer_fewq_kernel,
        {"q_idx": "*fp16:16", "w": "*fp16:16", "k_idx": "*fp16:16",
         "scores": "*fp32:16" if score_fp32 else "*fp16:16",
         "T": "i32", "R": "i32", "q_pos0": "i32", "bound_max": "i32",
         "block_table": "*i32:16", "num_pages_per_row": "i32"}
        | {n: "constexpr" for n in (
            "H_i", "H_pad", "D_i", "S_stride", "compress_rate", "scale", "BLOCK_N",
            "SEQ", "MULTIROW", "EPP", "DEBUG_BOUNDS", "DEBUG_PAGES")},
        dict(H_i = H_i, H_pad = 16, D_i = D_i, S_stride = S_stride, compress_rate = cr,
             scale = scale, BLOCK_N = 64, SEQ = R, MULTIROW = 0, EPP = epp,
             DEBUG_BOUNDS = 0, DEBUG_PAGES = 0),
        8, 2,
    )
    with torch.cuda.device(device):
        k_nat = ext.make_dsa_fewq_native(H_i, D_i, S_stride, cr, scale, 64, R, False, epp, score_fp32)

    gy = (T + 63) // 64
    k_tr.launch(R, gy, 1, [q_idx, w, k_idx, s_ref, T, R, q_pos0, T, bt, 0])
    k_nat.launch(R, gy, 1, [q_idx, w, k_idx, s_nat, T, R, q_pos0, T, bt, 0])
    torch.cuda.synchronize(device)

    a, b = s_ref[:, :T].float(), s_nat[:, :T].float()
    assert torch.equal(torch.isfinite(a), torch.isfinite(b))
    fin = torch.isfinite(a)
    assert (a[fin] - b[fin]).abs().max().item() < (5e-3 if not score_fp32 else 1e-3)


@torch.inference_mode()
def test_dsa_fewq_native_matches_triton_multirow(device):
    torch.manual_seed(31)
    H_i, D_i, cr, epp, pages = 4, 128, 4, 64, 128
    scale = (D_i ** -0.5) * (H_i ** -0.5)
    bsz, seq, S_stride = 2, 3, 2048
    R = bsz * seq

    q_idx = (torch.randn(R, H_i, D_i, device = device, dtype = torch.half) * 0.5).contiguous()
    w = (torch.randn(R, H_i, device = device, dtype = torch.half) * 0.5).contiguous()
    k_idx = (torch.randn(pages, epp, D_i, device = device, dtype = torch.half) * 0.5).contiguous()
    bt = torch.randperm(pages, device = device, dtype = torch.int32).view(bsz, pages // bsz).contiguous()
    arr_pos = torch.tensor([4100, 2900], device = device, dtype = torch.int32)
    arr_bnd = torch.tensor([1025, 725], device = device, dtype = torch.int32)

    s_ref = torch.full((R, S_stride), -float("inf"), device = device, dtype = torch.float)
    s_nat = torch.full((R, S_stride), -float("inf"), device = device, dtype = torch.float)

    k_tr = _compile_kernel(
        device, _dsa_indexer_fewq_kernel,
        {"q_idx": "*fp16:16", "w": "*fp16:16", "k_idx": "*fp16:16", "scores": "*fp32:16",
         "T": "*i32:16", "R": "i32", "q_pos0": "*i32:16", "bound_max": "*i32:16",
         "block_table": "*i32:16", "num_pages_per_row": "i32"}
        | {n: "constexpr" for n in (
            "H_i", "H_pad", "D_i", "S_stride", "compress_rate", "scale", "BLOCK_N",
            "SEQ", "MULTIROW", "EPP", "DEBUG_BOUNDS", "DEBUG_PAGES")},
        dict(H_i = H_i, H_pad = 16, D_i = D_i, S_stride = S_stride, compress_rate = cr,
             scale = scale, BLOCK_N = 64, SEQ = seq, MULTIROW = 1, EPP = epp,
             DEBUG_BOUNDS = 0, DEBUG_PAGES = 0),
        8, 2,
    )
    with torch.cuda.device(device):
        k_nat = ext.make_dsa_fewq_native(H_i, D_i, S_stride, cr, scale, 64, seq, True, epp, True)

    gy = S_stride // 64
    k_tr.launch(R, gy, 1, [q_idx, w, k_idx, s_ref, arr_bnd, R, arr_pos, arr_bnd, bt, pages // bsz])
    k_nat.launch(R, gy, 1, [q_idx, w, k_idx, s_nat, arr_bnd, R, arr_pos, arr_bnd, bt, pages // bsz])
    torch.cuda.synchronize(device)

    assert torch.equal(torch.isfinite(s_ref), torch.isfinite(s_nat))
    fin = torch.isfinite(s_ref)
    assert (s_ref[fin] - s_nat[fin]).abs().max().item() < 1e-3
