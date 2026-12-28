"""Registry of method adapters (official code and checkpoints, see protocol section 6).

Each adapter module registers a factory with ``@register("<name>")`` and imports its
third-party code inside ``setup`` (the code is cloned at runtime on Colab), so importing
this package stays cheap. Adapter modules are imported at the bottom of this file.
"""

from __future__ import annotations

from collections.abc import Callable

from .base import FULL_REGION, Adapter, GridAdapter, Prediction, Region, normalized_region, to_logit

ADAPTERS: dict[str, Callable[..., Adapter]] = {}


def register(name: str) -> Callable[[Callable[..., Adapter]], Callable[..., Adapter]]:
    def decorator(factory: Callable[..., Adapter]) -> Callable[..., Adapter]:
        if name in ADAPTERS:
            raise ValueError(f"Adapter {name!r} is registered twice")
        ADAPTERS[name] = factory
        return factory

    return decorator


def build_adapter(name: str, options: dict | None = None) -> Adapter:
    """Build a registered adapter; ``options`` are passed to its factory as keyword arguments."""
    if name not in ADAPTERS:
        raise KeyError(f"No adapter named {name!r}; available: {sorted(ADAPTERS) or 'none yet'}")
    return ADAPTERS[name](**(options or {}))


from . import anomalyclip, visualad  # noqa: E402, F401  (register the adapters)

__all__ = ["ADAPTERS", "FULL_REGION", "Adapter", "GridAdapter", "Prediction", "Region", "build_adapter",
           "normalized_region", "register", "to_logit"]
