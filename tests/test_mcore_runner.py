"""Single Megatron-Core entry: recipe registry, runner and dispatch."""

from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from mmengine import Config

ROOT = Path(__file__).parents[1]
CONFIG_NAMES = (
    'configs/pi05/pi05_paligemma_libero_10_mcore.py',
    'configs/lingbot_vla_v2/lingbot_vla_v2_mcore.py',
)


def test_recipe_registry_lists_and_validates_known_recipes():
    from fluxvla.mcore.recipes import (available_mcore_recipes,
                                       resolve_mcore_recipe)

    assert available_mcore_recipes() == ('lingbot-vla-v2', 'pi05')
    with pytest.raises(ValueError, match='Unknown MCore recipe'):
        resolve_mcore_recipe('missing-recipe')


def test_runner_rejects_unknown_options_before_megatron_import():
    from fluxvla.engines.runners import megatron_train_runner as module

    with pytest.raises(TypeError, match='unknown MegatronTrainRunner'):
        module.MegatronTrainRunner(mcore_recipe='pi05', mcore_arge=[])


def test_runner_validates_required_inputs_before_importing_megatron(
        tmp_path, monkeypatch):
    from fluxvla.engines.runners import megatron_train_runner as module

    monkeypatch.setattr(module, 'resolve_mcore_recipe',
                        lambda _recipe: SimpleNamespace(name='pi05'))
    with pytest.raises(ValueError, match='environment variables'):
        module.MegatronTrainRunner(
            mcore_recipe='pi05', mcore_required_env=['MCORE_TEST_MISSING_ENV'])
    missing = tmp_path / 'missing'
    with pytest.raises(ValueError, match='existing files'):
        module.MegatronTrainRunner(
            mcore_recipe='pi05', mcore_required_files=[str(missing)])
    with pytest.raises(ValueError, match='existing directories'):
        module.MegatronTrainRunner(
            mcore_recipe='pi05', mcore_required_dirs=[str(missing)])

    runner = module.MegatronTrainRunner(
        mcore_recipe='pi05',
        mcore_args=['--train-iters', '1'],
        mcore_save=True)
    assert runner.mcore_recipe == 'pi05'
    assert runner.mcore_args == ['--train-iters', '1']
    assert runner.mcore_save is True


def test_runner_forwards_recipe_args_to_run_mcore(monkeypatch):
    from fluxvla.engines.runners import megatron_train_runner as module

    spec = SimpleNamespace(name='pi05')
    captured = {}
    monkeypatch.setattr(module, 'resolve_mcore_recipe', lambda _recipe: spec)
    monkeypatch.setattr(
        module, 'run_mcore',
        lambda selected, argv: captured.update(spec=selected, argv=list(argv)))
    runner = module.MegatronTrainRunner(
        mcore_recipe='pi05', mcore_args=['--bf16'])
    runner.run_setup()
    assert runner.run() is None
    assert captured['spec'] is spec
    assert captured['argv'] == ['--bf16']


def _load_train_entry():
    spec = importlib.util.spec_from_file_location(
        'fluxvla_train_entry', ROOT / 'scripts' / 'train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _train_args(**overrides):
    values = dict(work_dir=None, resume_from=None, eval_after_train=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def _install_fake_runner(monkeypatch, train, *, save):
    captured = {}

    class FakeRunner:

        def __init__(self):
            self.mcore_args = ['--bf16']
            self.mcore_save = save
            self.mcore_recipe = 'pi05'

        def run_setup(self):
            captured['setup'] = True

        def run(self):
            captured['args'] = list(self.mcore_args)
            return 'done'

    def fail_dataset_build(_cfg):
        raise AssertionError('MCore runs must not build FluxVLA datasets')

    monkeypatch.setattr(train, 'build_runner_from_cfg',
                        lambda _cfg: FakeRunner())
    monkeypatch.setattr(train, 'build_dataset_from_cfg', fail_dataset_build)
    monkeypatch.setattr(train, '_save_resolved_config',
                        lambda _cfg, _work_dir: None)
    return captured


def test_train_entry_dispatches_only_mcore_runner_configs():
    train = _load_train_entry()
    assert train._is_mcore_runner(
        Config(dict(runner=dict(type='MegatronTrainRunner'))))
    assert not train._is_mcore_runner(
        Config(dict(runner=dict(type='DDPTrainRunner'))))
    assert not train._is_mcore_runner(Config(dict()))


def test_train_entry_records_argv_and_persists_when_requested(
        monkeypatch, tmp_path):
    train = _load_train_entry()
    captured = _install_fake_runner(monkeypatch, train, save=True)
    cfg = Config(dict(runner=dict(type='MegatronTrainRunner')))
    result = train.train(
        _train_args(work_dir=str(tmp_path)),
        cfg,
        extra_args=['--train-iters', '3'])
    assert result == 'done'
    assert captured['setup'] is True
    assert captured['args'] == [
        '--bf16', '--train-iters', '3', '--save',
        str(tmp_path)
    ]
    recorded = json.loads((tmp_path / 'mcore_argv.json').read_text())
    assert recorded == {'recipe': 'pi05', 'argv': captured['args']}


def test_train_entry_stays_read_only_without_mcore_save(monkeypatch, tmp_path):
    train = _load_train_entry()
    captured = _install_fake_runner(monkeypatch, train, save=False)
    cfg = Config(dict(runner=dict(type='MegatronTrainRunner')))
    train.train(_train_args(work_dir=str(tmp_path)), cfg)
    assert '--save' not in captured['args']


def test_train_entry_rejects_fluxvla_only_flags(monkeypatch, tmp_path):
    train = _load_train_entry()
    _install_fake_runner(monkeypatch, train, save=True)
    cfg = Config(dict(runner=dict(type='MegatronTrainRunner')))
    with pytest.raises(SystemExit, match='--resume-from'):
        train.train(
            _train_args(work_dir=str(tmp_path), resume_from='ckpt'), cfg)
    with pytest.raises(SystemExit, match='eval-after-train'):
        train.train(
            _train_args(work_dir=str(tmp_path), eval_after_train=True), cfg)


def test_mcore_configs_load_without_inputs(monkeypatch):
    for name in list(os.environ):
        if name.startswith('LINGBOT_'):
            monkeypatch.delenv(name, raising=False)
    for config_name in CONFIG_NAMES:
        cfg = Config.fromfile(str(ROOT / config_name), lazy_import=False)
        assert cfg.runner.type == 'MegatronTrainRunner'
        assert cfg.runner.mcore_save is True
        assert cfg.runner.mcore_args
