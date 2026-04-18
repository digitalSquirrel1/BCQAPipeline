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
            cfg = yaml.safe_load(f) or {}
        _validate_llm_endpoint_lists(cfg)
        _config_cache[config_path] = cfg
    return _config_cache[config_path]


def _validate_llm_endpoint_lists(cfg: dict) -> None:
    """LLM_API_KEY 和 LLM_BASE_URL 必须是等长、非空的 list。"""
    api_cfg = cfg.get("api_config", {}) or {}
    keys = api_cfg.get("LLM_API_KEY")
    urls = api_cfg.get("LLM_BASE_URL")
    assert isinstance(keys, list) and isinstance(urls, list), (
        f"LLM_API_KEY 和 LLM_BASE_URL 必须是 list，当前: "
        f"LLM_API_KEY={type(keys).__name__}, LLM_BASE_URL={type(urls).__name__}"
    )
    assert len(keys) == len(urls), (
        f"LLM_API_KEY 和 LLM_BASE_URL 长度必须相同："
        f"len(LLM_API_KEY)={len(keys)}, len(LLM_BASE_URL)={len(urls)}"
    )
    assert len(keys) > 0, "LLM_API_KEY / LLM_BASE_URL 不能为空 list"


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
