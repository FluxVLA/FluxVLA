from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_single_native_mcore_layout():
    assert (ROOT / 'fluxvla/mcore/pi05/model.py').exists()
    assert (ROOT / 'fluxvla/mcore/pi05/tensor_parallel.py').exists()
    assert (ROOT / 'fluxvla/mcore/pi05/checkpoint.py').exists()
    assert (ROOT / 'fluxvla/mcore/pi05/forward_step.py').exists()
    assert not (ROOT / 'fluxvla/mcore/checkpoint.py').exists()
    assert not (ROOT / 'fluxvla/mcore/schedule.py').exists()
    legacy_dir = ROOT / 'fluxvla/mcore_native'
    assert not any(legacy_dir.glob('*.py'))
    assert not any(legacy_dir.glob('**/*.py'))
    assert not (ROOT / 'fluxvla/mcore/pi05_provider.py').exists()


def test_single_native_entry_and_recipe_registry():
    runner = (ROOT /
              'fluxvla/engines/runners/megatron_train_runner.py').read_text()
    assert 'class MegatronTrainRunner' in runner
    assert 'run_mcore(self.spec' in runner
    assert 'DDPTrainRunner' not in runner
    assert not (ROOT / 'fluxvla/engines/runners/megatron_runtime.py').exists()
    assert not (ROOT / 'fluxvla/engines/runners/megatron_parallel.py').exists()
    assert not (ROOT / 'scripts/train_mcore_pi05.py').exists()
    assert not (ROOT / 'scripts/train_mcore_lingbot_vla_v2.py').exists()

    recipes = (ROOT / 'fluxvla/mcore/recipes.py').read_text()
    assert "'pi05'" in recipes
    assert "'lingbot-vla-v2'" in recipes

    for config_name in (
            'configs/pi05/pi05_paligemma_libero_10_mcore.py',
            'configs/lingbot_vla_v2/lingbot_vla_v2_mcore.py',
    ):
        config = (ROOT / config_name).read_text()
        assert "type='MegatronTrainRunner'" in config
        assert 'mcore_recipe=' in config
        assert 'mcore_save=True' in config


def test_mcore_root_does_not_bind_a_concrete_model():
    source = (ROOT / 'fluxvla/mcore/__init__.py').read_text()
    assert 'pi05.provider' not in source
    assert 'model_provider' not in source
