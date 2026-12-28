from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    assert 'RECIPE_MODULES' in recipes


def test_mcore_root_does_not_bind_a_concrete_model():
    source = (ROOT / 'fluxvla/mcore/__init__.py').read_text()
    assert 'pi05.provider' not in source
    assert 'model_provider' not in source
