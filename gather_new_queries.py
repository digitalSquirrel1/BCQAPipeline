# -*- coding: utf-8 -*-
"""
Aggregate completed and verified QA pairs into OUTPUT_DIR/new_queries_gather.jsonl.

Rules:
1. Read OUTPUT_DIR from running.yaml (or --config override).
2. Only export QA pairs that have complete step2/step3/step4/step5 artifacts and pass step4 verification.
3. Overwrite the target JSONL from scratch on every run.
4. Show a terminal progress bar while scanning.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from config.config_loader import load_config, resolve_path


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gather completed verified QA pairs into one JSONL file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/running.yaml)",
    )
    return parser


def _iter_entry_dirs(output_dir: Path) -> list[Path]:
    if not output_dir.exists():
        return []
    return sorted(
        entry_dir
        for entry_dir in output_dir.iterdir()
        if entry_dir.is_dir() and not entry_dir.name.startswith("_")
    )


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _print_progress(current: int, total: int, written: int) -> None:
    width = 30
    ratio = (current / total) if total else 1.0
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(
        f"\r[Gather] [{bar}] {current}/{total} entries | written {written}"
    )
    sys.stdout.flush()


def _dedupe_urls(step2_result: dict, step4_result: dict) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    for condition in step2_result.get("conditions_found", []):
        url = condition.get("source")
        if isinstance(url, str) and url and url not in seen:
            seen.add(url)
            urls.append(url)

    for detail in step4_result.get("conditions_detail", []):
        for url in detail.get("evidence_urls", []):
            if isinstance(url, str) and url and url not in seen:
                seen.add(url)
                urls.append(url)

    return urls


def _build_record(
    verified_pair: dict,
    seed_data: dict,
    step2_result: dict,
    step3_result: dict,
    step4_result: dict,
    step5_result: dict,
    entry_dir: Path,
) -> dict:
    return {
        **verified_pair,
        "seed_pair": {
            "problem": seed_data.get("problem"),
            "answer": seed_data.get("answer"),
            "problem_topic": seed_data.get("problem_topic"),
            "index": seed_data.get("index"),
        },
        "condition_match_ratio": step2_result.get("match_ratio"),
        "step2_found_count": step2_result.get("found_count"),
        "step2_total_conditions": step2_result.get("total_conditions"),
        "step2_conditions_found": step2_result.get("conditions_found", []),
        "step2_conditions_missing": step2_result.get("conditions_missing", []),
        "reference_urls": _dedupe_urls(step2_result, step4_result),
        "entity": step2_result.get("entity") or step3_result.get("new_answer"),
        "original_answer": step3_result.get("original_answer"),
        "step4_verified_count": step4_result.get("verified_count"),
        "step4_total_conditions": step4_result.get("total_conditions"),
        "step4_conditions_detail": step4_result.get("conditions_detail", []),
        "entry_dir": entry_dir.name,
        "step2_timestamp": step2_result.get("timestamp"),
        "step3_timestamp": step3_result.get("timestamp"),
        "step4_timestamp": step4_result.get("timestamp"),
        "step5_timestamp": step5_result.get("timestamp"),
    }


def _gather_entry_records(entry_dir: Path) -> list[dict]:
    seed_data = _load_json(entry_dir / "seed.json")
    verified_pairs = _load_jsonl(entry_dir / "new_pairs_verified_paraphrased.jsonl")

    if not seed_data or not verified_pairs:
        return []

    gathered: list[dict] = []
    for pair in verified_pairs:
        entity_index = pair.get("entity_index")
        if not isinstance(entity_index, int):
            continue

        step2_result = _load_json(entry_dir / f"step2_{entity_index:02d}.json")
        step3_result = _load_json(entry_dir / f"step3_{entity_index:02d}.json")
        step4_result = _load_json(entry_dir / f"step4_{entity_index:02d}.json")
        step5_result = _load_json(entry_dir / f"step5_{entity_index:02d}.json")

        if not step2_result or not step3_result or not step4_result or not step5_result:
            continue
        if not step2_result.get("is_valid", False):
            continue
        if not step4_result.get("verified", False):
            continue

        # Keep only fully linked outputs for the same entity.
        if step3_result.get("entity_index") != entity_index:
            continue
        if step4_result.get("entity_index") != entity_index:
            continue
        if step5_result.get("entity_index") != entity_index:
            continue

        gathered.append(
            _build_record(
                verified_pair=pair,
                seed_data=seed_data,
                step2_result=step2_result,
                step3_result=step3_result,
                step4_result=step4_result,
                step5_result=step5_result,
                entry_dir=entry_dir,
            )
        )

    return gathered


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    args = _build_argparser().parse_args()
    if args.config:
        os.environ["BC_PIPELINE_CONFIG_PATH"] = args.config

    config = load_config()
    pipeline_cfg = config.get("pipeline_config", {})
    output_dir = resolve_path(pipeline_cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)

    target_path = output_dir / "new_queries_gather.jsonl"
    target_path.write_text("", encoding="utf-8")

    entry_dirs = _iter_entry_dirs(output_dir)
    total_entries = len(entry_dirs)
    written = 0
    skipped_dupes = 0
    seen_problems: set[str] = set()

    with open(target_path, "w", encoding="utf-8") as out_f:
        for idx, entry_dir in enumerate(entry_dirs, start=1):
            for record in _gather_entry_records(entry_dir):
                problem = record.get("problem")
                if isinstance(problem, str):
                    key = problem.strip()
                    if key:
                        if key in seen_problems:
                            skipped_dupes += 1
                            continue
                        seen_problems.add(key)
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            _print_progress(idx, total_entries, written)

    if total_entries == 0:
        _print_progress(0, 0, written)

    sys.stdout.write("\n")
    print(f"[Gather] Output: {target_path}")
    print(f"[Gather] Total records written: {written}")
    print(f"[Gather] Duplicate problems skipped: {skipped_dupes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
