# Copyright 2026 Limx Dynamics
"""Real CPU action transformers: loss arithmetic, gradients and inference."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fluxvla.engines import build_head_from_cfg
from fluxvla.models.blocks.cross_attention_dit import DiT
from fluxvla.models.heads.groot_n17_action_head import GrootN17ActionHead
from fluxvla.models.vlas.groot_n17_vla import GrootN17VLA
from fluxvla.optimizers.lr_scheduler_policies import \
    ConstantCosineDecayScheduler


def _assert_gradients(module):
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    assert any(grad.abs().sum() > 0 for grad in gradients)


@pytest.mark.parametrize(('state_dim', 'add_pos_embed'), [(0, False),
                                                          (4, True)])
def test_tiny_dit4dit_head_loss_backward_and_predict(state_dim, add_pos_embed):
    config = dict(
        type='DiT4DiTActionHead',
        action_dim=4,
        ori_action_dim=3,
        hidden_size=16,
        state_dim=state_dim,
        action_horizon=3,
        num_inference_timesteps=2,
        add_pos_embed=add_pos_embed,
        max_seq_len=8,
        diffusion_model_cfg=dict(
            num_attention_heads=2,
            attention_head_dim=8,
            num_layers=2,
            cross_attention_dim=16,
            interleave_self_attention=True,
            output_dim=16,
            dropout=0.0,
            final_dropout=False))
    head = build_head_from_cfg(config).eval()
    assert isinstance(head.model, DiT)
    features = torch.linspace(-1, 1, 128).reshape(2, 4, 16).requires_grad_()
    states = (
        torch.linspace(-0.5, 0.5, 8).reshape(2, 4).requires_grad_()
        if state_dim else None)
    actions = torch.linspace(-0.5, 0.5, 24).reshape(2, 3, 4)
    mask = torch.ones_like(actions, dtype=torch.bool)
    mask[..., -1] = False
    mask[0, -1] = False

    # Reproduce only the RNG input, not the DiT or its predictions. A read-only
    # hook exposes the real decoder output for an independent loss reduction.
    with torch.random.fork_rng(devices=[]):
        noise = torch.randn(actions.shape)
    predictions = []

    def record_prediction(module, inputs, output):
        predictions.append(output)

    handle = head.action_decoder.register_forward_hook(record_prediction)
    try:
        loss = head(
            input_features=features,
            states=states,
            actions=actions,
            action_masks=mask)
    finally:
        handle.remove()
    expected = (predictions[0][:, -3:] -
                (noise - actions)).square()[mask].mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0
    for module in (head.model, head.action_encoder, head.action_decoder):
        _assert_gradients(module)
    if states is not None:
        assert torch.isfinite(
            states.grad).all() and states.grad.abs().sum() > 0

    restored = build_head_from_cfg(config).eval()
    restored.load_state_dict(head.state_dict(), strict=True)
    results = []
    for model in (head, restored):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            results.append(
                model.predict_action(
                    input_features=features.detach(),
                    states=None if states is None else states.detach()))
    assert results[0].shape == (2, 3, 3)
    assert torch.isfinite(results[0]).all()
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


@pytest.mark.parametrize('weighted', [False, True])
def test_tiny_llava_action_head_masked_loss_backward_and_predict(weighted):
    head = build_head_from_cfg(
        dict(
            type='LlavaActionHead',
            hidden_size=16,
            state_dim=4,
            num_layers=1,
            num_heads=2,
            traj_length=3,
            action_dim=3,
            act_decoder_dim=16,
            max_seq_len=8)).eval()
    features = torch.linspace(-1, 1, 128).reshape(2, 4, 16).requires_grad_()
    states = torch.linspace(-0.5, 0.5, 8).reshape(2, 4).requires_grad_()
    attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    actions = torch.linspace(-0.5, 0.5, 18).reshape(2, 3, 3)
    mask = torch.tensor([[True, False, False], [True, True, False]])
    weights = torch.tensor([0.5, 2.0]) if weighted else None
    result = head(
        input_features=features,
        states=states,
        attention_mask=attention_mask,
        actions=actions,
        action_masks=mask,
        sample_weight=weights)
    errors = (result['pred_actions'] - actions).square()
    valid = mask[..., None].expand_as(errors).float()
    if weights is not None:
        valid = valid * weights[:, None, None]
    expected = (errors * valid).sum() / valid.sum()
    torch.testing.assert_close(result['loss'], expected)
    result['loss'].backward()
    _assert_gradients(head.decode_action)
    _assert_gradients(head.state_encoder)
    assert features.grad.abs().sum() > 0 and torch.isfinite(
        features.grad).all()
    assert states.grad.abs().sum() > 0 and torch.isfinite(states.grad).all()
    with torch.no_grad():
        actual = head.predict_action(features, states, attention_mask)
        # Padded features must not become the last valid language token.
        changed = features.detach().clone()
        changed[0, 2:] = 1000
        padded = head.predict_action(changed, states, attention_mask)
    torch.testing.assert_close(actual, result['pred_actions'], rtol=0, atol=0)
    torch.testing.assert_close(padded, actual, rtol=0, atol=0)


@pytest.mark.parametrize('with_prefix', [False, True])
def test_tiny_flow_head_seeded_inference_and_prefix(with_prefix):
    head = build_head_from_cfg(
        dict(
            type='FlowMatchingHead',
            state_dim=4,
            hidden_size=16,
            input_embedding_dim=16,
            backbone_embedding_dim=16,
            num_inference_timesteps=2,
            num_steps=3,
            action_dim=4,
            ori_action_dim=3,
            max_num_embodiments=1,
            num_target_vision_tokens=2,
            max_seq_len=8,
            vl_self_attention_cfg=dict(
                attention_head_dim=8,
                num_attention_heads=2,
                num_layers=1,
                dropout=0.0,
                final_dropout=False),
            diffusion_model_cfg=dict(
                attention_head_dim=8,
                num_attention_heads=2,
                num_layers=2,
                cross_attention_dim=16,
                output_dim=16,
                dropout=0.0,
                final_dropout=False))).eval()
    assert isinstance(head.model, DiT)
    inputs = dict(
        input_features=torch.linspace(-1, 1, 128).reshape(2, 4, 16),
        states=torch.linspace(-0.5, 0.5, 8).reshape(2, 4),
        attention_mask=torch.ones(2, 4, dtype=torch.bool),
        embodiment_ids=torch.zeros(2, dtype=torch.long),
        seed=23)
    previous = torch.linspace(-0.5, 0.5, 18).reshape(2, 3, 3)
    if with_prefix:
        inputs.update(
            prev_actions=previous,
            prefix_len=1,
            rtc_config=dict(method='prefix'))
    rng = torch.random.get_rng_state().clone()
    with torch.no_grad():
        first = head.predict_action(**inputs)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        torch.rand(
            11)  # An unrelated random draw must not affect explicit seed.
        second = head.predict_action(**inputs)
    assert first.shape == (2, 3, 3) and torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    if with_prefix:
        torch.testing.assert_close(
            first[:, :1], previous[:, :1], rtol=0, atol=0)


def droid_tiny_head():
    cfg = copy.deepcopy(GrootN17VLA.DEFAULT_MODEL_CONFIG)
    cfg.update(
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=32,
        use_flash_attention=False,
        max_seq_len=64,
        load_bf16=False,
        state_dropout_prob=0.0,
        reproject_vision=False)
    cfg['diffusion_model_cfg'].update(
        cross_attention_dim=32,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=4,
        output_dim=32)
    cfg['vl_self_attention_cfg'].update(
        num_attention_heads=2, attention_head_dim=16, num_layers=1)
    weights = [1.] * 132
    for i in (2, 9, 11, 13):
        weights[i] = 2.
    shell = GrootN17VLA(
        model_config=cfg,
        model_path=None,
        load_metadata=False,
        vlm_backbone=dict(type='GrootN17Qwen3Backbone'),
        vla_head=dict(type='GrootN17ActionHead'))
    return GrootN17ActionHead(
        shell._native_n17_config(), action_loss_weights=weights)


def test_schedule_consumes_constant_then_cosine_and_restores():
    param = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([param], lr=3e-5)
    policy = ConstantCosineDecayScheduler(80000)
    scheduler = policy.build_scheduler(
        SimpleNamespace(num_training_steps=100000), optimizer)
    for step, expected in [(0, 3e-5), (80000, 3e-5), (90000, 1.5e-5),
                           (100000, 0)]:
        assert scheduler.lr_lambdas[0](step) * 3e-5 == pytest.approx(expected)
    scheduler.last_epoch = 90000
    saved = scheduler.state_dict()
    restored = policy.build_scheduler(
        SimpleNamespace(num_training_steps=100000), optimizer)
    restored.load_state_dict(saved)
    assert restored.state_dict() == scheduler.state_dict()


def test_constant_cosine_decay_supports_explicit_decay_steps():
    param = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([param], lr=3e-5)
    policy = ConstantCosineDecayScheduler(80000, decay_steps=100000)
    scheduler = policy.build_scheduler(
        SimpleNamespace(num_training_steps=70000), optimizer)
    for step, expected in [(0, 3e-5), (70000, 3e-5), (80000, 3e-5),
                           (90000, 1.5e-5), (100000, 0)]:
        assert scheduler.lr_lambdas[0](step) * 3e-5 == pytest.approx(expected)
    with pytest.raises(ValueError, match='decay_steps must be positive'):
        ConstantCosineDecayScheduler(0, decay_steps=0)
    with pytest.raises(ValueError, match='stable_steps must be in'):
        ConstantCosineDecayScheduler(
            80000, decay_steps=70000).build_scheduler(
                SimpleNamespace(num_training_steps=100000), optimizer)


def droid_head_batch():
    actions = torch.zeros(1, 40, 132)
    masks = torch.zeros_like(actions)
    masks[..., :17] = 1
    return dict(
        input_features=torch.randn(1, 4, 32),
        states=torch.randn(1, 1, 132),
        attention_mask=torch.ones(1, 4, dtype=torch.bool),
        image_mask=torch.tensor([[1, 1, 0, 0]], dtype=torch.bool),
        embodiment_ids=torch.tensor([24]),
        actions=actions,
        action_masks=masks)


def test_unit_error_weighted_loss_and_gradients_ignore_115_padding_dims(
        monkeypatch):
    head = droid_tiny_head().eval()

    class Decoder(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.ones(132))

        def forward(self, features, embodiment_ids):
            return self.value.expand(features.shape[0], features.shape[1], 132)

    head.action_decoder = Decoder()
    batch = droid_head_batch()
    monkeypatch.setattr(torch, 'randn',
                        lambda shape, **kw: torch.zeros(shape, **kw))
    result = head(**batch)
    assert result['loss'].item() == pytest.approx(21 / 17)
    result['loss'].backward()
    gradient = head.action_decoder.value.grad
    np.testing.assert_allclose(
        gradient[:17].numpy(),
        np.array([2 if i in (2, 9, 11, 13) else 1
                  for i in range(17)]) * 2 / 17)
    assert torch.count_nonzero(gradient[17:]) == 0


def test_real_droid_tiny_head_optimizer_save_and_restore_next_update(tmp_path):
    head = droid_tiny_head().train()
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=3e-5, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    batch = droid_head_batch()
    before = {key: p.detach().clone() for key, p in head.named_parameters()}
    loss = head(**batch)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    assert any(not torch.equal(before[key], p)
               for key, p in head.named_parameters())
    checkpoint = dict(
        model=head.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        rng=torch.get_rng_state())
    path = tmp_path / 'training.pt'
    torch.save(checkpoint, path)
    restored = droid_tiny_head().train()
    restored_optimizer = torch.optim.AdamW(
        restored.parameters(), lr=3e-5, weight_decay=1e-5)
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
        restored_optimizer, lambda step: 1.)
    state = torch.load(path, weights_only=True)
    restored.load_state_dict(state['model'], strict=True)
    restored_optimizer.load_state_dict(state['optimizer'])
    restored_scheduler.load_state_dict(state['scheduler'])
    values = []
    for model, opt, sched in ((head, optimizer, scheduler),
                              (restored, restored_optimizer,
                               restored_scheduler)):
        torch.set_rng_state(state['rng'])
        value = model(**batch)['loss']
        values.append(value.detach())
        value.backward()
        opt.step()
        sched.step()
        opt.zero_grad()
    torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
    for key, value in head.state_dict().items():
        torch.testing.assert_close(
            value, restored.state_dict()[key], rtol=0, atol=0)
    for original, copied in zip(optimizer.state.values(),
                                restored_optimizer.state.values()):
        for key, value in original.items():
            torch.testing.assert_close(value, copied[key], rtol=0, atol=0)
    assert scheduler.state_dict() == restored_scheduler.state_dict()
