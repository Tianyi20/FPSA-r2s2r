"""YAML configuration loading for Newton demos and collectors."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_FRACTION = re.compile(rf"^\s*({_NUMBER})\s*/\s*({_NUMBER})\s*$")


def load_config(path):
    path = Path(path).expanduser()
    if not path.is_file() and not path.is_absolute():
        package_dir = Path(__file__).resolve().parents[1]
        repository_dir = package_dir.parent
        candidates = (repository_dir / path, package_dir / path.name)
        path = next((candidate for candidate in candidates if candidate.is_file()), path)
    if not path.is_file():
        raise FileNotFoundError(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def parse_number(value, field="value"):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and (match := _FRACTION.fullmatch(value)):
        numerator, denominator = map(float, match.groups())
        if denominator == 0.0:
            raise ValueError(f"{field} denominator cannot be zero")
        return numerator / denominator
    raise ValueError(f"{field} must be numeric or a simple fraction, got {value!r}")
