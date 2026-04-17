# -*- coding: utf-8 -*-
"""
Checkpoint utilities for atomic save/load of step results.
"""

import json
import os
from pathlib import Path


def save_checkpoint(path: Path, data: dict) -> None:
    """Atomically write JSON checkpoint: write to .tmp then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_checkpoint(path: Path) -> dict | None:
    """Load a JSON checkpoint file. Returns None if file doesn't exist or is invalid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"  [Checkpoint] Warning: corrupted checkpoint {path}: {e}")
        return None


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON record as a line to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
