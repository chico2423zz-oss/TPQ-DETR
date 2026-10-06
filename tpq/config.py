"""Small explicit YAML inheritance; dataset paths are relative to launch CWD."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import yaml


def _merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError(f"Circular config inheritance: {path}")
    seen.add(path)
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    base_path = value.pop("_base_", None)
    base = load_config(path.parent / base_path, seen) if base_path else {}
    return _merge(base, value)
