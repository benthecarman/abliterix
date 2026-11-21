"""Pure search-space decisions shared by optimiser tests and runtime."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def vector_scope_choices(
    config, steering_vectors: Iterable[Any], n_layers: int | None = None
) -> list[str]:
    """Return a stable vector-scope distribution for the whole study.

    Rank-k tensors have shape ``(directions, layers, hidden)``.  Global layer
    interpolation is not implemented for that layout, so a study containing
    any rank-k variant must use per-layer scope for every trial.  Resolving
    this once avoids an Optuna categorical distribution that changes between
    variants.

    Per-layer scope gives layer ``i`` the vector of state row ``i + 1``, so
    it needs one state per layer. A looped model's states are per layer
    *visit* (Inkling 2 Mini: 48 for 24 layers, see
    ``vllm_hidden_states.hidden_state_count``); with ``n_layers`` given and
    more states than layers, only the global scope is offered.
    """
    fixed = config.steering.fixed_vector_scope
    steering_vectors = list(steering_vectors)
    has_multi_direction = any(
        getattr(vectors, "ndim", None) == 3 for vectors in steering_vectors
    )
    per_visit = n_layers is not None and any(
        int(vectors.shape[-2]) != n_layers + 1 for vectors in steering_vectors
    )
    if per_visit:
        if has_multi_direction or fixed == "per layer":
            raise ValueError(
                f"the hidden states have a row per layer visit, not one per each of "
                f"the {n_layers} layers (a looped model): only a global direction "
                "(fixed_vector_scope = 'global', one direction) maps onto the layers"
            )
        return ["global"]
    if has_multi_direction:
        if fixed not in (None, "per layer"):
            raise ValueError(
                "fixed_vector_scope='global' is incompatible with "
                "multi-direction steering; use 'per layer'."
            )
        return ["per layer"]
    return [fixed] if fixed else ["global", "per layer"]
