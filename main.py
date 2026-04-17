# -*- coding: utf-8 -*-
"""
bc_data_pipeline — BrowseComp Data Synthesis Pipeline
=====================================================
Entry point. Loads config, initializes LLM/WebTools, runs the pipeline.

Usage:
    python main.py
    python main.py --config config/running.yaml
    python main.py --max-entry-concurrency 3 --max-llm-concurrency 10
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure project root is on sys.path for imports
_PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))

from config.config_loader import load_config
from core.llm_client import LLMClient
from core.web_tools import WebTools
from pipeline.orchestrator import run_pipeline


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="BrowseComp Data Synthesis Pipeline",
    )
    p.add_argument("--config", type=str, default=None,
                   help="Path to YAML config file (default: config/running.yaml)")
    p.add_argument("--seed-csv", type=str, default=None,
                   help="Override SEED_CSV path")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Override OUTPUT_DIR path")
    p.add_argument("--max-entry-concurrency", type=int, default=None,
                   help="Override MAX_ENTRY_CONCURRENCY")
    p.add_argument("--max-llm-concurrency", type=int, default=None,
                   help="Override MAX_LLM_CONCURRENCY")
    p.add_argument("--max-search-concurrency", type=int, default=None,
                   help="Override MAX_SEARCH_CONCURRENCY")
    p.add_argument("--max-visit-concurrency", type=int, default=None,
                   help="Override MAX_VISIT_CONCURRENCY")
    return p


def _apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply CLI argument overrides to config. YAML values take priority
    over argparse defaults, but explicit CLI flags override YAML."""
    pc = config.setdefault("pipeline_config", {})

    if args.seed_csv is not None:
        pc["SEED_CSV"] = args.seed_csv
    if args.output_dir is not None:
        pc["OUTPUT_DIR"] = args.output_dir
    if args.max_entry_concurrency is not None:
        pc["MAX_ENTRY_CONCURRENCY"] = args.max_entry_concurrency
    if args.max_llm_concurrency is not None:
        pc["MAX_LLM_CONCURRENCY"] = args.max_llm_concurrency
    if args.max_search_concurrency is not None:
        pc["MAX_SEARCH_CONCURRENCY"] = args.max_search_concurrency
    if args.max_visit_concurrency is not None:
        pc["MAX_VISIT_CONCURRENCY"] = args.max_visit_concurrency

    return config


def main():
    # Windows UTF-8 support
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = _build_argparser()
    args = parser.parse_args()

    # Set config path via env if provided
    import os
    if args.config:
        os.environ["BC_PIPELINE_CONFIG_PATH"] = args.config

    config = load_config()
    config = _apply_overrides(config, args)

    # Initialize LLM client
    api_cfg = config.get("api_config", {})
    llm = LLMClient(
        api_key=api_cfg.get("LLM_API_KEY", ""),
        base_url=api_cfg.get("LLM_BASE_URL", ""),
        model=api_cfg.get("LLM_MODEL", "gpt-4o"),
        backend=api_cfg.get("LLM_BACKEND", "openai"),
        proxy=api_cfg.get("LLM_PROXY"),
    )

    # Initialize web tools
    web_cfg = config.get("web_tools_config", {})
    web_tools = WebTools(
        serper_key=web_cfg.get("SERPER_KEY", ""),
        jina_key=web_cfg.get("JINA_KEY", ""),
    )

    print(f"[Main] Model: {api_cfg.get('LLM_MODEL')}")
    print(f"[Main] Backend: {api_cfg.get('LLM_BACKEND')}")
    print(f"[Main] Base URL: {api_cfg.get('LLM_BASE_URL')}")

    # Run pipeline
    asyncio.run(run_pipeline(config, llm, web_tools))


if __name__ == "__main__":
    main()
