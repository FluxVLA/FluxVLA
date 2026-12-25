"""Common Megatron pretrain launcher for Native MCore model recipes."""

from __future__ import annotations
import sys
from typing import Iterable, Optional

from .contracts import MCoreModelSpec


def run_mcore(spec: MCoreModelSpec,
              argv: Optional[Iterable[str]] = None) -> None:
    """Run a validated model spec through Megatron's native lifecycle.

    Args:
        spec: Model recipe with the Megatron callbacks.
        argv: Arguments forwarded to Megatron's own parser. When provided,
            ``sys.argv`` is temporarily replaced so ``pretrain`` sees exactly
            these arguments, and restored afterwards.
    """
    if not isinstance(spec, MCoreModelSpec):
        raise TypeError(f'expected MCoreModelSpec, got {type(spec).__name__}')

    from megatron.training import pretrain

    for hook in spec.setup_hooks:
        hook()

    def dataset_provider(num_samples):
        return spec.dataset_provider(num_samples)

    dataset_provider.is_distributed = True
    previous_argv = sys.argv
    if argv is not None:
        sys.argv = [previous_argv[0] if previous_argv else 'fluxvla-mcore']
        sys.argv.extend(str(arg) for arg in argv)
    try:
        pretrain(
            dataset_provider,
            spec.model_provider,
            spec.model_type,
            spec.forward_step,
            extra_args_provider=spec.args_provider,
            args_defaults=dict(spec.args_defaults),
        )
    finally:
        sys.argv = previous_argv
