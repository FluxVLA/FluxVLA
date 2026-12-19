"""Native Megatron-Core training launcher for FluxVLA configs.

The runner is deliberately thin: ``run_mcore`` hands the selected
``MCoreModelSpec`` to Megatron's ``pretrain`` lifecycle, which owns model
initialization, the training loop, the optimizer and checkpointing.  FluxVLA
still owns the config surface (recipe selection, work directory, seeds) and
each recipe keeps its own model, data and loss callbacks.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from fluxvla.mcore.launcher import run_mcore
from fluxvla.mcore.recipes import available_mcore_recipes, resolve_mcore_recipe
from ..utils.overwatch import initialize_overwatch
from ..utils.root import RUNNERS

overwatch = initialize_overwatch(__name__)


def _check_requirements(recipe: str, env_names, files, directories) -> None:
    """Fail a misconfigured MCore run before Megatron is imported."""
    missing = [name for name in (env_names or ()) if not os.getenv(name)]
    if missing:
        raise ValueError('MCore recipe '
                         f'{recipe!r} requires environment variables: '
                         f'{", ".join(missing)}')
    missing_files = [
        path for path in (files or ())
        if not Path(os.path.expanduser(str(path))).is_file()
    ]
    if missing_files:
        raise ValueError('MCore recipe '
                         f'{recipe!r} requires existing files: '
                         f'{", ".join(repr(path) for path in missing_files)}')
    missing_dirs = [
        path for path in (directories or ())
        if not Path(os.path.expanduser(str(path))).is_dir()
    ]
    if missing_dirs:
        raise ValueError('MCore recipe '
                         f'{recipe!r} requires existing directories: '
                         f'{", ".join(repr(path) for path in missing_dirs)}')


@RUNNERS.register_module()
class MegatronTrainRunner:
    """Run one MCore recipe through Megatron's native trainer.

    Args:
        mcore_recipe: Registered recipe name (``'pi05'``,
            ``'lingbot-vla-v2'``) or an already built ``MCoreModelSpec``.
        mcore_args: Arguments forwarded to Megatron's own parser. A config
            selects the recipe while launchers keep passing Megatron flags.
        mcore_required_env: Environment variables the recipe needs.
        mcore_required_files: Input files that must already exist.
        mcore_required_dirs: Input directories that must already exist.
        mcore_save: Ask the training entry to persist Megatron checkpoints
            under the run's work directory. Defaults to False so diagnostic
            parity runs stay read-only.
    """

    def __init__(self,
                 *,
                 mcore_recipe: Any,
                 mcore_args: Optional[Sequence[str]] = None,
                 mcore_required_env: Optional[Sequence[str]] = None,
                 mcore_required_files: Optional[Sequence[str]] = None,
                 mcore_required_dirs: Optional[Sequence[str]] = None,
                 mcore_save: bool = False,
                 **kwargs: Any) -> None:
        unexpected = sorted(set(kwargs) - {'cfg', 'args'})
        if unexpected:
            raise TypeError('unknown MegatronTrainRunner option(s): '
                            f'{unexpected}')
        recipe_name = (
            mcore_recipe.name if hasattr(mcore_recipe, 'name')
            and not isinstance(mcore_recipe, str) else str(mcore_recipe))
        # Validate first so misconfigured runs fail without a Megatron import.
        _check_requirements(recipe_name, mcore_required_env,
                            mcore_required_files, mcore_required_dirs)
        self.spec = resolve_mcore_recipe(mcore_recipe)
        self.mcore_recipe = self.spec.name
        self.mcore_args = [str(arg) for arg in (mcore_args or ())]
        self.mcore_save = bool(mcore_save)
        # FluxVLA injects the resolved config and CLI args for logging; the
        # Megatron lifecycle does not consume them.
        self.cfg = kwargs.get('cfg')
        self.args = kwargs.get('args')

    def run_setup(self, n_train_examples: int | None = None) -> None:
        """No-op: Megatron ``pretrain`` owns distributed/optimizer setup."""
        del n_train_examples

    def run(self, dataset=None, eval_dataset=None):
        """Start the Megatron lifecycle for the configured recipe."""
        del dataset, eval_dataset
        overwatch.info(
            'Starting native MCore training recipe %r (available: '
            '%s)', self.mcore_recipe, ', '.join(available_mcore_recipes()))
        run_mcore(self.spec, argv=self.mcore_args)
        return None
