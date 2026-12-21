"""Stable path conventions for ASV experiment artifacts."""

import math
import os
from pathlib import Path


def _numeric_name(value):
    """Render numerically equivalent values consistently (for example, 5 and 5.0)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite path parameter: {value}")
    return format(number, "g")


def asv_run_dir(model_name, dataset_name, component, str_layer, lam):
    """Return the canonical directory used for newly written ASV artifacts."""
    return os.path.join(
        f"SV_{model_name}_{dataset_name}",
        str(component),
        _numeric_name(str_layer),
        _numeric_name(lam),
    )


def resolve_asv_run_dir(model_name, dataset_name, component, str_layer, lam):
    """Resolve a canonical run directory, accepting one unambiguous legacy float name."""
    canonical = Path(asv_run_dir(model_name, dataset_name, component, str_layer, lam))
    if canonical.is_dir():
        return os.fspath(canonical)

    parent = canonical.parent
    if not parent.is_dir():
        return os.fspath(canonical)

    target = float(lam)
    matches = []
    for child in parent.iterdir():
        if not child.is_dir():
            continue
        try:
            if float(child.name) == target:
                matches.append(child)
        except ValueError:
            continue

    if len(matches) == 1:
        return os.fspath(matches[0])
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous ASV directories for lambda={lam}: {matches}")
    return os.fspath(canonical)
