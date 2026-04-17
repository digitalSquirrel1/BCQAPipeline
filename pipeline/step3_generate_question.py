# -*- coding: utf-8 -*-
"""
Step 3: Generate New Question
==============================
Single LLM call (no agent loop). Given the original question structure,
new entity, and new conditions found in Step 2, compose a browsecomp-style
new question with the new entity as the answer.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

from config.config_loader import get_prompt
from core.json_utils import extract_and_parse, extract_json_block, parse_json_safe, JSON_START, JSON_END
from pipeline.checkpoint import save_checkpoint, load_checkpoint


def _checkpoint_file(entity_idx: int) -> str:
    return f"step3_{entity_idx:02d}.json"


async def run_step3(
    seed_entry: dict,
    entity_result: dict,
    entity_idx: int,
    task_dir: Path,
    llm,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
) -> dict | None:
    """Generate a new browsecomp-style question.

    Args:
        seed_entry: {"index": int, "problem": str, "answer": str, "problem_topic": str}
        entity_result: Step2 result dict with conditions_found, entity, etc.
        entity_idx: Index of this entity
        task_dir: Path to this entry's output subfolder
        llm: LLMClient instance
        semaphores: {"llm": Semaphore}
        config: Full config dict

    Returns:
        Dict with new_problem, new_answer, problem_topic, or None on failure.
    """
    checkpoint_path = task_dir / _checkpoint_file(entity_idx)
    existing = load_checkpoint(checkpoint_path)
    if existing is not None and "new_problem" in existing:
        print(f"    [Step3] Loaded checkpoint for entity {entity_idx}")
        return existing

    prompt_cfg = config.get("prompt_config", {})
    prompt_template = get_prompt(prompt_cfg["STEP3_GENERATE"])

    # Format conditions for the prompt
    conditions_text = json.dumps(entity_result.get("conditions_found", []),
                                 ensure_ascii=False, indent=2)

    prompt = prompt_template.format(
        original_problem=seed_entry["problem"],
        original_answer=seed_entry["answer"],
        problem_topic=seed_entry["problem_topic"],
        new_entity=entity_result["entity"],
        new_conditions=conditions_text,
        total_conditions=entity_result.get("total_conditions", 0),
        found_count=entity_result.get("found_count", 0),
    )

    # Single LLM call
    async with semaphores["llm"]:
        response = await asyncio.to_thread(
            llm.generate, prompt,
            system="你是一个专业的数据合成助手。请严格按照格式要求输出。",
            temperature=0.7,
            max_tokens=4096,
        )

    # Parse result — try markers first, then fallbacks
    result = None

    # Strategy 1: extract between <<<JSON_START>>> / <<<JSON_END>>> markers
    block = extract_json_block(response)
    if block is not None:
        try:
            result = parse_json_safe(block)
        except ValueError:
            pass

    # Strategy 2: try to find JSON anywhere in the response (no markers)
    if result is None:
        try:
            result = parse_json_safe(response)
        except ValueError:
            pass

    # Strategy 3: LLM output the question as plain text — wrap it
    if result is None or not isinstance(result, dict) or not result.get("new_problem"):
        text = response.strip()
        if len(text) > 50:
            print(f"    [Step3] No JSON markers found, using response text as new_problem")
            result = {
                "new_problem": text,
                "new_answer": entity_result["entity"],
                "problem_topic": seed_entry["problem_topic"],
            }
        else:
            raise ValueError(f"Step3: cannot parse response and text too short:\n{response[:500]}")

    new_problem = result.get("new_problem", "")
    new_answer = result.get("new_answer", entity_result["entity"])

    if not new_problem:
        raise ValueError("Step3 returned empty new_problem")

    checkpoint_data = {
        "seed_index": seed_entry["index"],
        "entity_index": entity_idx,
        "original_answer": seed_entry["answer"],
        "new_answer": new_answer,
        "new_problem": new_problem,
        "problem_topic": result.get("problem_topic", seed_entry["problem_topic"]),
        "timestamp": datetime.now().isoformat(),
    }
    save_checkpoint(checkpoint_path, checkpoint_data)
    print(f"    [Step3] Generated new question for entity {entity_idx} ({new_answer})")

    return checkpoint_data
