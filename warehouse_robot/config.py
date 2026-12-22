"""YAML configuration loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path = "config/robot.yaml") -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
