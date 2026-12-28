"""Lazy registry of Native Megatron-Core model recipes.

Recipe modules import Megatron-Core at module scope, so they are resolved
lazily here: importing the FluxVLA runner package must stay cheap and must not
require a Megatron-LM checkout outside MCore runs.
"""

from __future__ import annotations
from importlib import import_module
from typing import Any, Mapping

RECIPE_MODULES: Mapping[str, tuple[str, str]] = {
    'pi05': ('fluxvla.mcore.pi05.recipe', 'PI05_SPEC'),
    'lingbot-vla-v2':
    ('fluxvla.mcore.lingbot_vla_v2.recipe', 'LINGBOT_VLA_V2_SPEC'),
}


def available_mcore_recipes() -> tuple[str, ...]:
    """Return the registered recipe names in a stable order."""
    return tuple(sorted(RECIPE_MODULES))


def resolve_mcore_recipe(recipe: Any) -> Any:
    """Resolve a recipe name, or pass an ``MCoreModelSpec`` through.

    Args:
        recipe: Registered recipe name (for example ``'pi05'``) or an already
            built ``MCoreModelSpec``.

    Returns:
        MCoreModelSpec: The model recipe selected by ``recipe``.

    Raises:
        ValueError: The recipe name is not registered.
    """
    from .contracts import MCoreModelSpec

    if isinstance(recipe, MCoreModelSpec):
        return recipe
    key = str(recipe)
    if key not in RECIPE_MODULES:
        available = ', '.join(available_mcore_recipes())
        raise ValueError(
            f'Unknown MCore recipe {key!r}; available recipes: {available}')
    module_name, attribute = RECIPE_MODULES[key]
    module = import_module(module_name)
    return getattr(module, attribute)
