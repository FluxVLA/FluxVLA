"""CUDA checks for the accelerated GR00T N1.5 ``FlowMatchingInferenceHead``.

The head runs its denoising loop as a captured CUDA graph. These tests use a
tiny random-weight head and compare graph replay with the same computation run
eagerly, so a value that is frozen at capture time (for example cross-attention
K/V computed outside the graph) shows up as a mismatch on the next input.
"""

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason='Requires CUDA.')

NUM_VL_TOKENS = 48
VL_DIM = 128
STATE_DIM = 8
NUM_STEPS = 8
ORI_ACTION_DIM = 12


def _tiny_head():
    from fluxvla.models.heads.flow_matching_inference_head import \
        FlowMatchingInferenceHead
    torch.manual_seed(0)
    head = FlowMatchingInferenceHead(
        hidden_size=64,
        state_dim=STATE_DIM,
        input_embedding_dim=128,
        action_dim=16,
        num_inference_timesteps=4,
        max_num_embodiments=2,
        num_target_vision_tokens=4,
        backbone_embedding_dim=VL_DIM,
        vl_self_attention_cfg=dict(
            attention_head_dim=32,
            dropout=0.0,
            final_dropout=True,
            num_attention_heads=4,
            num_layers=2,
            positional_embeddings=None),
        max_seq_len=64,
        num_steps=NUM_STEPS,
        diffusion_model_cfg=dict(
            attention_head_dim=32,
            cross_attention_dim=VL_DIM,
            dropout=0.0,
            final_dropout=True,
            interleave_self_attention=True,
            norm_type='ada_norm',
            num_attention_heads=4,
            num_layers=4,
            output_dim=64,
            positional_embeddings=None),
        ori_action_dim=ORI_ACTION_DIM,
        max_input_seq_len=NUM_VL_TOKENS)
    return head.to(device='cuda', dtype=torch.bfloat16).eval()


def _inputs(seed):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    features = torch.randn(
        1, NUM_VL_TOKENS, VL_DIM, generator=gen,
        device='cuda').to(torch.bfloat16)
    states = torch.randn(
        1, STATE_DIM, generator=gen, device='cuda').to(torch.bfloat16)
    prev_actions = torch.randn(
        1, NUM_STEPS, ORI_ACTION_DIM, generator=gen,
        device='cuda').to(torch.bfloat16)
    embodiment_ids = torch.zeros(1, dtype=torch.long, device='cuda')
    return features, states, prev_actions, embodiment_ids


def _predict(head, seed, prefix_len):
    features, states, prev_actions, embodiment_ids = _inputs(seed)
    rtc = {}
    if prefix_len:
        rtc = dict(
            prev_actions=prev_actions,
            prefix_len=prefix_len,
            rtc_config=dict(method='prefix'))
    # Inference runners call the accelerated head under bf16 autocast.
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        actions = head.predict_action(
            features, states, None, embodiment_ids, seed=seed, **rtc)
    return actions.clone()


@pytest.mark.parametrize('prefix_len', [0, 3])
def test_graph_replay_matches_eager_for_changing_inputs(prefix_len):
    head = _tiny_head()
    # A, B, A through the captured graph.
    replayed = [_predict(head, seed, prefix_len) for seed in (1, 2, 1)]

    # The same calls with the graph replaced by an eager run of the
    # captured function.
    head.graph = types.SimpleNamespace(replay=head.record_run)
    eager = [_predict(head, seed, prefix_len) for seed in (1, 2)]

    assert replayed[0].shape == (1, NUM_STEPS, ORI_ACTION_DIM)
    assert torch.isfinite(replayed[0]).all()
    assert not torch.equal(replayed[0], replayed[1])
    assert torch.equal(replayed[0], eager[0])
    assert torch.equal(replayed[1], eager[1])
    assert torch.equal(replayed[2], replayed[0])


def test_cross_block_with_precomputed_kv_matches_dit_block_cross():
    from fluxvla.ops.atomic_ops import (cross_attn_kv, dit_block_cross,
                                        dit_block_cross_kv)
    gen = torch.Generator(device='cuda').manual_seed(0)

    def rand(*shape):
        return (0.1 * torch.randn(*shape, generator=gen, device='cuda')).to(
            torch.bfloat16)

    nh, hd = 4, 32
    dim, enc_dim, ff = nh * hd, 96, 4 * nh * hd
    enc = rand(1, NUM_VL_TOKENS, enc_dim)
    kv_w, kv_b = rand(2 * dim, enc_dim), rand(2 * dim)
    shared = dict(
        n1_w=rand(2 * dim, dim),
        n1_b=rand(2 * dim),
        q_w=rand(dim, dim),
        q_b=rand(dim),
        o_w=rand(dim, dim),
        o_b=rand(dim),
        ff_up_w_T=rand(dim, ff),
        ff_up_b=rand(ff),
        ff_dn_w=rand(dim, ff),
        ff_dn_b=rand(dim),
        nh=nh,
        hd=hd,
        dim=dim,
        ff_features=dim,
        ff_hidden=ff)

    k, v = cross_attn_kv(enc, kv_w, kv_b, nh, hd)
    # Reuse one K/V projection for several denoising steps.
    for _ in range(3):
        x, temb = rand(1, 13, dim), rand(1, dim)
        expected = dit_block_cross(
            x, enc, temb, kv_w=kv_w, kv_b=kv_b, **shared)
        actual = dit_block_cross_kv(x, k, v, temb, **shared)
        assert torch.equal(actual, expected)
