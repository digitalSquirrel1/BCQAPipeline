# -*- coding: utf-8 -*-
"""
Config Loader
=============
Loads running.yaml and resolves prompt file paths relative to the
bc_data_pipeline project root.
"""

import os
from pathlib import Path

import yaml

# bc_data_pipeline/ (project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_FILE = _PROJECT_ROOT / "config" / "running.yaml"
_CONFIG_ENV_VAR = "BC_PIPELINE_CONFIG_PATH"

_config_cache: dict[Path, dict] = {}


def get_project_root() -> Path:
    """Return the project root path (bc_data_pipeline/)."""
    return _PROJECT_ROOT


def get_config_path() -> Path:
    """Resolve the active config file path."""
    cfg_path = os.getenv(_CONFIG_ENV_VAR)
    if not cfg_path:
        return _DEFAULT_CONFIG_FILE
    path = Path(cfg_path)
    return path if path.is_absolute() else (_PROJECT_ROOT / path).resolve()


def reset_config_cache(config_path: str | Path | None = None) -> None:
    """Clear config cache for one file or all files."""
    global _config_cache
    if config_path is None:
        _config_cache = {}
        return
    path = Path(config_path)
    if not path.is_absolute():
        path = (_PROJECT_ROOT / path).resolve()
    _config_cache.pop(path, None)


def load_config() -> dict:
    """Load and cache running.yaml. Raises on error (no silent fallback)."""
    config_path = get_config_path()
    if config_path not in _config_cache:
        with open(config_path, encoding="utf-8") as f:
            _config_cache[config_path] = yaml.safe_load(f) or {}
    return _config_cache[config_path]


def get_prompt(prompt_rel_path: str) -> str:
    """Read a prompt file at path relative to the project root."""
    prompt_path = _PROJECT_ROOT / prompt_rel_path
    return prompt_path.read_text(encoding="utf-8")


def resolve_path(rel_path: str) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return (_PROJECT_ROOT / p).resolve()
