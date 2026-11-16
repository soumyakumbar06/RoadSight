"""Central configuration and class definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
CLASS_DESCRIPTIONS = {
    "D00": "Longitudinal cracks",
    "D10": "Transverse cracks",
    "D20": "Alligator cracks",
    "D40": "Potholes",
}


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration and validate the required class mapping."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    configured = {int(key): value for key, value in config.get("classes", {}).items()}
    if configured != CLASS_NAMES:
        raise ValueError(f"Expected classes {CLASS_NAMES}, got {configured}")
    return config
