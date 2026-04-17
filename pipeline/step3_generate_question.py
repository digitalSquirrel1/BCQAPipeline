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
from core.parse_retry import parse_with_retry, make_messages_regenerate_fn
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

    pipeline_cfg = config.get("pipeline_config", {})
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

    # Track conversation so retries can be appended if parsing fails
    messages = [
        {"role": "system", "content": "你是一个专业的数据合成助手。请严格按照格式要求输出。"},
        {"role": "user", "content": prompt},
    ]

    max_tokens = pipeline_cfg.get("LLM_MAX_TOKENS", 16384)

    # Single LLM call
    async with semaphores["llm"]:
        response = await asyncio.to_thread(
            llm.chat, messages, 0.7, False, max_tokens,
        )
    messages.append({"role": "assistant", "content": response})
    print(f"    [Step3 #{seed_entry['index']}.{entity_idx:02d}] LLM 轮次 1/1 完成")

    def _parse_step3(text: str) -> dict:
        # Strategy 1: markers; Strategy 2: raw JSON anywhere
        block = extract_json_block(text)
        if block is not None:
            try:
                parsed = parse_json_safe(block)
            except ValueError:
                parsed = None
        else:
            parsed = None
        if parsed is None:
            parsed = parse_json_safe(text)  # raises ValueError on failure
        if not isinstance(parsed, dict):
            raise ValueError(f"Step3 expected dict, got {type(parsed)}")
        if not parsed.get("new_problem", ""):
            raise ValueError("Step3 returned empty new_problem")
        return parsed

    max_parse_retries = pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3)
    regenerate = make_messages_regenerate_fn(
        messages, llm, semaphores["llm"],
        temperature=0.3, max_tokens=max_tokens,
    )
    result = await parse_with_retry(
        response, _parse_step3, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step3 #{seed_entry['index']}.{entity_idx:02d}",
    )

    new_problem = result["new_problem"]
    new_answer = result.get("new_answer", entity_result["entity"])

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
