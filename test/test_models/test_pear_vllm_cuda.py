# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest


def test_pear_triton_kernels_torch_compile_and_cudagraph(monkeypatch) -> None:
    import sys
    import types

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        pytest.skip('CUDA required for Triton + CUDAGraph kernel test.')
    triton = pytest.importorskip('triton')
    import triton.language as tl

    import fluxvla.models.vlas.pear_vllm_kernels as pvk

    registered = {}

    class DummyCGMode:
        NONE = 0
        PIECEWISE = 1
        FULL = 2

    class DummyRegistry:

        @staticmethod
        def register_model(name, cls):
            registered[name] = cls

    class DummyRotary(nn.Module):

        def __init__(self, head_dim=64, rotary_dim=32, max_pos=512):
            super().__init__()
            self.head_dim = head_dim
            self.rotary_dim = rotary_dim
            self.mrope_section = [6, 5, 5]
            cache = self._compute_cos_sin_cache().to(torch.bfloat16)
            self.register_buffer('cos_sin_cache', cache, persistent=False)

        def _compute_cos_sin_cache(self):
            inv_freq = 1.0 / (10000.0**(torch.arange(
                0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
            t = torch.arange(512, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            return torch.cat([freqs.cos(), freqs.sin()], dim=-1)

    class DummyNorm(nn.Module):

        def __init__(self, dim):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(dim, dtype=torch.bfloat16) * 0.1)
            self.variance_epsilon = 1e-6

    class DummyLinear(nn.Module):

        def __init__(self, in_f, out_f):
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.lin(x), None

    class DummyQwen3NextAttention(nn.Module):

        def __init__(self):
            super().__init__()
            self.num_heads = 4
            self.num_kv_heads = 2
            self.head_dim = 64
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim
            self.attn_output_gate = True
            self.qkv_proj = DummyLinear(256,
                                        2 * self.q_size + 2 * self.kv_size)
            self.o_proj = DummyLinear(self.q_size, 256)
            self.q_norm = DummyNorm(self.head_dim)
            self.k_norm = DummyNorm(self.head_dim)
            self.rotary_emb = DummyRotary(self.head_dim, 32)
            self.attn = lambda q, k, v: q * 0.5

    class DummyQwen3NextMLP(nn.Module):

        def __init__(self):
            super().__init__()
            self.gate_up_proj = DummyLinear(256, 2 * 512)
            self.down_proj = DummyLinear(512, 256)

    class DummyVLM(nn.Module):

        def __init__(self, *, vllm_config=None, prefix=''):
            super().__init__()
            layer = nn.Module()
            layer.self_attn = DummyQwen3NextAttention()
            layer.mlp = DummyQwen3NextMLP()
            lm = nn.Module()
            lm.model = nn.Module()
            lm.model.layers = nn.ModuleList([layer])
            self.language_model = lm

    class DummyMTP(nn.Module):

        def __init__(self, *, vllm_config=None, prefix=''):
            super().__init__()
            layer = nn.Module()
            layer.self_attn = DummyQwen3NextAttention()
            layer.mlp = DummyQwen3NextMLP()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

        def load_weights(self, weights):
            return {k for k, _ in weights}

    vllm_triton = types.ModuleType('vllm.triton_utils')
    vllm_triton.triton = triton
    vllm_triton.tl = tl
    vllm_cfg_comp = types.ModuleType('vllm.config.compilation')
    vllm_cfg_comp.CUDAGraphMode = DummyCGMode
    vllm_models = types.ModuleType('vllm.model_executor.models')
    vllm_models.ModelRegistry = DummyRegistry
    vllm_qwen3_next = types.ModuleType('vllm.model_executor.models.qwen3_next')
    vllm_qwen3_next.Qwen3NextAttention = DummyQwen3NextAttention
    vllm_qwen3_next.Qwen3NextMLP = DummyQwen3NextMLP
    vllm_qwen3_5 = types.ModuleType('vllm.model_executor.models.qwen3_5')
    vllm_qwen3_5.Qwen3_5ForConditionalGeneration = DummyVLM
    vllm_qwen3_5_mtp = types.ModuleType(
        'vllm.model_executor.models.qwen3_5_mtp')
    vllm_qwen3_5_mtp.Qwen3_5MTP = DummyMTP
    vllm_eagle = types.ModuleType('vllm.v1.worker.gpu.spec_decode.eagle.utils')
    vllm_eagle.load_eagle_model = lambda target_model, cfg: None
    vllm_mtp_spec = types.ModuleType(
        'vllm.v1.worker.gpu.spec_decode.mtp.speculator')
    vllm_mtp_spec.MTPSpeculator = type('DummyBaseSpec', (), {})

    for name, mod in [
        ('vllm', types.ModuleType('vllm')),
        ('vllm.config', types.ModuleType('vllm.config')),
        ('vllm.config.compilation', vllm_cfg_comp),
        ('vllm.triton_utils', vllm_triton),
        ('vllm.model_executor', types.ModuleType('vllm.model_executor')),
        ('vllm.model_executor.models', vllm_models),
        ('vllm.model_executor.models.qwen3_next', vllm_qwen3_next),
        ('vllm.model_executor.models.qwen3_5', vllm_qwen3_5),
        ('vllm.model_executor.models.qwen3_5_mtp', vllm_qwen3_5_mtp),
        ('vllm.v1', types.ModuleType('vllm.v1')),
        ('vllm.v1.worker', types.ModuleType('vllm.v1.worker')),
        ('vllm.v1.worker.gpu', types.ModuleType('vllm.v1.worker.gpu')),
        ('vllm.v1.worker.gpu.spec_decode',
         types.ModuleType('vllm.v1.worker.gpu.spec_decode')),
        ('vllm.v1.worker.gpu.spec_decode.eagle',
         types.ModuleType('vllm.v1.worker.gpu.spec_decode.eagle')),
        ('vllm.v1.worker.gpu.spec_decode.eagle.utils', vllm_eagle),
        ('vllm.v1.worker.gpu.spec_decode.mtp',
         types.ModuleType('vllm.v1.worker.gpu.spec_decode.mtp')),
        ('vllm.v1.worker.gpu.spec_decode.mtp.speculator', vllm_mtp_spec),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(pvk, '_KERNELS_INSTALLED', False)

    pvk.install_pear_vllm_kernels()
    device = torch.device('cuda:0')
    vlm = registered['Qwen3_5ForConditionalGeneration'](
        vllm_config=None).to(device)
    layer = vlm.language_model.model.layers[0]
    assert layer.self_attn.rotary_emb.cos_sin_cache.dtype == torch.float32

    class Block(nn.Module):

        def __init__(self, lyr):
            super().__init__()
            self.attn = lyr.self_attn
            self.mlp = lyr.mlp

        def forward(self, pos, x):
            return self.mlp(self.attn(pos, x))

    block = Block(layer).eval()
    compiled_block = torch.compile(block, dynamic=True, fullgraph=True)

    with torch.inference_mode():
        for n_tok in (1, 4, 19):
            x_dyn = torch.randn(
                n_tok, 256, device=device, dtype=torch.bfloat16)
            p_dyn = torch.randint(
                0, 128, (3, n_tok), device=device, dtype=torch.int64)
            torch._dynamo.mark_dynamic(x_dyn, 0)
            torch._dynamo.mark_dynamic(p_dyn, 1)
            out_c = compiled_block(p_dyn, x_dyn)
            out_e = block(p_dyn, x_dyn)
            assert torch.equal(out_c, out_e)

            gu, _ = layer.mlp.gate_up_proj(x_dyn)
            g, u = gu.chunk(2, dim=-1)
            ref_act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            ref_mlp, _ = layer.mlp.down_proj(ref_act)
            assert torch.equal(layer.mlp(x_dyn), ref_mlp)

        static_x = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
        static_p = torch.randint(
            0, 128, (3, 4), device=device, dtype=torch.int64)
        _ = compiled_block(static_p, static_x)
        g_cuda = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cuda):
            cg_out = compiled_block(static_p, static_x)
        new_x = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
        new_p = torch.randint(0, 128, (3, 4), device=device, dtype=torch.int64)
        static_x.copy_(new_x)
        static_p.copy_(new_p)
        g_cuda.replay()
        assert torch.equal(cg_out, block(new_p, new_x))
