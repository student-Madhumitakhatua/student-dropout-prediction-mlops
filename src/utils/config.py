"""Centralized configuration loader and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Project root is two levels above src/utils/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return PROJECT_ROOT


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration format in {path}")
    return config


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_path(config: dict[str, Any], key: str) -> Path:
    """Retrieve and resolve a configured path entry from config['paths']."""
    paths = config.get("paths", {})
    if key not in paths:
        raise KeyError(f"Path key '{key}' not found in config['paths'].")
    return resolve_path(paths[key])
