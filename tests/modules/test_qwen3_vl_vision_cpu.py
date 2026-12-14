import json
import os
from safetensors.torch import save_file
import torch
import pytest

from exllamav3 import Config, Model, Tokenizer


def _write_tiny_qwen3vl_checkpoint(tmp_path):
    depth = 2
    hid = 32
    interm = 64
    num_heads = 2
    head_dim = 16
    merge = 2
    in_channels = 3
    t_patch, patch = 2, 4
    num_pos = 16  # 4x4 grid
    out_hid = 48
    in_size = hid * (merge ** 2)

    cfg = {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "model_type": "qwen3_vl",
        "vocab_size": 128,
        "hidden_size": out_hid,
        "vision_start_token_id": 10,
        "vision_end_token_id": 11,
        "vision_token_id": 12,
        "text_config": {
            "hidden_size": out_hid,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "vocab_size": 128,
            "rope_theta": 10000.0,
        },
        "vision_config": {
            "model_type": "qwen3_vl",
            "depth": depth,
            "hidden_size": hid,
            "intermediate_size": interm,
            "num_heads": num_heads,
            "in_channels": in_channels,
            "patch_size": patch,
            "temporal_patch_size": t_patch,
            "spatial_merge_size": merge,
            "num_position_embeddings": num_pos,
            "out_hidden_size": out_hid,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [0],
            "initializer_range": 0.02,
        },
    }

    torch.manual_seed(7)
    g = torch.Generator().manual_seed(7)
    def w(shape):
        return (torch.randn(shape, generator = g, dtype = torch.float32) * 0.1).half()

    tensors = {
        "model.visual.patch_embed.proj.weight": w((hid, in_channels, t_patch, patch, patch)),
        "model.visual.patch_embed.proj.bias": w((hid,)),
        "model.visual.pos_embed.weight": w((num_pos, hid)),
    }
    for i in range(depth):
        bp = f"model.visual.blocks.{i}"
        tensors[f"{bp}.norm1.weight"] = w((hid,)) + 1.0
        tensors[f"{bp}.norm1.bias"] = w((hid,))
        tensors[f"{bp}.attn.qkv.weight"] = w((3 * hid, hid))
        tensors[f"{bp}.attn.qkv.bias"] = w((3 * hid,))
        tensors[f"{bp}.attn.proj.weight"] = w((hid, hid))
        tensors[f"{bp}.attn.proj.bias"] = w((hid,))
        tensors[f"{bp}.norm2.weight"] = w((hid,)) + 1.0
        tensors[f"{bp}.norm2.bias"] = w((hid,))
        tensors[f"{bp}.mlp.linear_fc1.weight"] = w((interm, hid))
        tensors[f"{bp}.mlp.linear_fc1.bias"] = w((interm,))
        tensors[f"{bp}.mlp.linear_fc2.weight"] = w((hid, interm))
        tensors[f"{bp}.mlp.linear_fc2.bias"] = w((hid,))

    for mi in range(len(cfg["vision_config"]["deepstack_visual_indexes"])):
        dp = f"model.visual.deepstack_merger_list.{mi}"
        tensors[f"{dp}.norm.weight"] = w((in_size,)) + 1.0
        tensors[f"{dp}.norm.bias"] = w((in_size,))
        tensors[f"{dp}.linear_fc1.weight"] = w((in_size, in_size))
        tensors[f"{dp}.linear_fc1.bias"] = w((in_size,))
        tensors[f"{dp}.linear_fc2.weight"] = w((out_hid, in_size))
        tensors[f"{dp}.linear_fc2.bias"] = w((out_hid,))

    mp = "model.visual.merger"
    tensors[f"{mp}.norm.weight"] = w((hid,)) + 1.0
    tensors[f"{mp}.norm.bias"] = w((hid,))
    tensors[f"{mp}.linear_fc1.weight"] = w((in_size, in_size))
    tensors[f"{mp}.linear_fc1.bias"] = w((in_size,))
    tensors[f"{mp}.linear_fc2.weight"] = w((out_hid, in_size))
    tensors[f"{mp}.linear_fc2.bias"] = w((out_hid,))

    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": patch,
        "temporal_patch_size": t_patch,
        "merge_size": merge,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }))
    return tmp_path


def test_qwen3_vl_vision_cpu_parity(tmp_path, monkeypatch):
    from exllamav3.architecture.mm_processing.qwen2 import qwen2_position_embedding_grid_2d

    ckpt = _write_tiny_qwen3vl_checkpoint(tmp_path)
    grid_thw = (1, 4, 4)
    patches = torch.randn((1, 16, 3 * 2 * 4 * 4), dtype = torch.half)
    inv_freq = qwen2_position_embedding_grid_2d(grid_thw, 16, 2, 10000.0)

    # Pure CPU mode
    monkeypatch.setenv("EXL3_VISION_CPU", "1")
    cfg_cpu = Config.from_directory(str(ckpt))
    m_cpu = Model.from_config(cfg_cpu, component = "vision")
    m_cpu.load(reserve_per_device = [0.2])
    assert m_cpu._cpu_vision is True
    assert m_cpu.output_device == torch.device("cpu")
    params_cpu = {"causal": False, "grid_thw": torch.tensor([grid_thw], dtype = torch.int), "inv_freq": inv_freq}
    out_cpu = m_cpu.forward(patches, params = params_cpu)
    m_cpu.unload()

    assert out_cpu.device == torch.device("cpu")
    assert out_cpu.dtype == torch.float32
    assert out_cpu.shape == (1, 4, 48)
    assert torch.isfinite(out_cpu).all()
    assert len(params_cpu.get("deepstack", [])) == 1

    # Compare against GPU path if CUDA is available
    if torch.cuda.is_available():
        monkeypatch.setenv("EXL3_VISION_CPU", "0")
        cfg_gpu = Config.from_directory(str(ckpt))
        m_gpu = Model.from_config(cfg_gpu, component = "vision")
        m_gpu.load(device = "cuda:0")
        assert getattr(m_gpu, "_cpu_vision", False) is False
        params_gpu = {"causal": False, "grid_thw": torch.tensor([grid_thw], dtype = torch.int), "inv_freq": inv_freq}
        out_gpu = m_gpu.forward(patches.to("cuda:0"), params = params_gpu).cpu()
        m_gpu.unload()

        rfn = (out_cpu - out_gpu).norm() / max(out_gpu.norm(), 1e-6)
        ds_rfn = (params_cpu["deepstack"][0] - params_gpu["deepstack"][0]).norm() / max(params_gpu["deepstack"][0].norm(), 1e-6)
        assert rfn.item() < 0.01
        assert ds_rfn.item() < 0.01
