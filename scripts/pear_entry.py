"""Run PEAR-only FluxVLA components in the pinned PEAR interpreter."""

import importlib
import sys
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path


def register_pear(command):
    """Avoid importing unrelated backbones and their CUDA initialization."""
    if 'fluxvla' in sys.modules:
        raise RuntimeError('Start the PEAR entry in a fresh interpreter')
    root = Path(__file__).resolve().parents[1]
    packages = ['fluxvla', 'fluxvla.engines', 'fluxvla.engines.runners']
    if command == 'serve':
        packages.extend(
            ['fluxvla.datasets', 'fluxvla.models', 'fluxvla.models.vlas'])
    for name in packages:
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [
            str(root.joinpath(*name.split('.')))
        ]
        package = module_from_spec(spec)
        sys.modules[name] = package
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(sys.modules[parent], child, package)

    utils = importlib.import_module('fluxvla.engines.utils')
    engines = sys.modules['fluxvla.engines']
    for name in ('DATASETS', 'VLAS', 'initialize_overwatch',
                 'build_dataset_from_cfg', 'build_transform_from_cfg',
                 'build_vla_from_cfg', 'build_runner_from_cfg'):
        setattr(engines, name, getattr(utils, name))
    if command == 'serve':
        importlib.import_module('fluxvla.datasets.tool_calling_dataset')
        importlib.import_module('fluxvla.models.vlas.pear_vla')
    else:
        importlib.import_module('fluxvla.engines.runners.pear_rl_train_runner')


if __name__ in ('__main__', '__mp_main__'):
    commands = {'serve': 'distributed_zmq_server', 'rl': 'pear_rl_train'}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit('Usage: python scripts/pear_entry.py {serve|rl} ...')
    register_pear(sys.argv[1])
    if __name__ == '__main__':
        entry = importlib.import_module(commands[sys.argv[1]])
        raise SystemExit(entry.main(sys.argv[2:]))
