# -*- coding: utf-8 -*-
"""
Step 2: Find Corresponding Conditions
=======================================
For each candidate entity from Step 1, parse the original question's conditions
and search for corresponding conditions for the new entity.

If >= threshold (default 80%) conditions are found, the entity is valid.
"""

import asyncio
from datetime import datetime
from pathlib import Path

from config.config_loader import get_prompt
from core.agent_loop import run_agent_loop, make_search_tool, make_visit_tool, ToolDef
from core.json_utils import extract_and_parse
from core.parse_retry import parse_with_retry, make_messages_regenerate_fn
from pipeline.checkpoint import save_checkpoint, load_checkpoint


def _checkpoint_file(entity_idx: int) -> str:
    return f"step2_{entity_idx:02d}.json"


async def run_step2(
    seed_entry: dict,
    candidate_entity: dict,
    entity_idx: int,
    task_dir: Path,
    llm,
    web_tools,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
) -> dict | None:
    """Find corresponding conditions for a candidate entity.

    Args:
        seed_entry: {"index": int, "problem": str, "answer": str, "problem_topic": str}
        candidate_entity: {"entity": str, "similarity_reason": str, ...}
        entity_idx: Index of this entity in the candidates list
        task_dir: Path to this entry's output subfolder
        llm: LLMClient instance
        web_tools: WebTools instance
        semaphores: {"search": Semaphore, "visit": Semaphore, "llm": Semaphore}
        config: Full config dict

    Returns:
        Result dict with is_valid, conditions_found, etc. or None if entity is discarded.
    """
    checkpoint_path = task_dir / _checkpoint_file(entity_idx)
    existing = load_checkpoint(checkpoint_path)
    if existing is not None:
        status = "valid" if existing.get("is_valid") else "discarded"
        print(f"    [Step2] Loaded checkpoint for entity {entity_idx} ({candidate_entity['entity']}): {status}")
        return existing if existing.get("is_valid") else None

    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})

    # Load prompts
    system_prompt = get_prompt(prompt_cfg["STEP2_SYSTEM"])
    user_template = get_prompt(prompt_cfg["STEP2_USER"])
    visit_summarize_template = get_prompt(prompt_cfg["VISIT_SUMMARIZE"])
    final_turn_prompt = get_prompt(prompt_cfg["AGENT_FINAL_TURN"])

    threshold = pipeline_cfg.get("STEP2_CONDITION_THRESHOLD", 0.8)

    user_prompt = user_template.format(
        original_problem=seed_entry["problem"],
        original_answer=seed_entry["answer"],
        problem_topic=seed_entry["problem_topic"],
        new_entity=candidate_entity["entity"],
        similarity_reason=candidate_entity.get("similarity_reason", ""),
        condition_threshold=threshold,
    )

    max_turns = pipeline_cfg.get("STEP2_MAX_TURNS", 12)
    context_limit = pipeline_cfg.get("CONTEXT_TOKEN_LIMIT", 800_000)
    max_tokens = pipeline_cfg.get("LLM_MAX_TOKENS", 16384)

    # Build tools
    tools: list[ToolDef] = [
        make_search_tool(web_tools, semaphores["search"]),
        make_visit_tool(web_tools, llm, semaphores["visit"],
                        semaphores["llm"], visit_summarize_template,
                        max_tokens=max_tokens),
    ]

    # Run agent loop
    final_response, messages = await run_agent_loop(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=tools,
        llm=llm,
        llm_semaphore=semaphores["llm"],
        max_turns=max_turns,
        temperature=0.5,
        max_tokens=max_tokens,
        context_token_limit=context_limit,
        step_label=f"Step2 #{seed_entry['index']}.{entity_idx:02d}",
        final_turn_prompt=final_turn_prompt,
    )

    def _parse_step2(text: str) -> dict:
        parsed = extract_and_parse(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Step2 expected dict, got {type(parsed)}")
        return parsed

    max_parse_retries = pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3)
    regenerate = make_messages_regenerate_fn(
        messages, llm, semaphores["llm"],
        temperature=0.3, max_tokens=max_tokens,
    )
    result = await parse_with_retry(
        final_response, _parse_step2, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step2 #{seed_entry['index']}.{entity_idx:02d}",
    )

    # Ensure required fields
    total = result.get("total_conditions", 0)
    found = result.get("found_count", 0)
    match_ratio = found / total if total > 0 else 0.0
    is_valid = match_ratio >= threshold

    # Build checkpoint data
    checkpoint_data = {
        "seed_index": seed_entry["index"],
        "entity_index": entity_idx,
        "entity": candidate_entity["entity"],
        "is_valid": is_valid,
        "total_conditions": total,
        "found_count": found,
        "match_ratio": round(match_ratio, 3),
        "conditions_found": result.get("conditions_found", []),
        "conditions_missing": result.get("conditions_missing", []),
        "timestamp": datetime.now().isoformat(),
    }
    save_checkpoint(checkpoint_path, checkpoint_data)

    status = "VALID" if is_valid else "DISCARDED"
    print(f"    [Step2] Entity {entity_idx} ({candidate_entity['entity']}): "
          f"{status} ({found}/{total} conditions, ratio={match_ratio:.2f})")

    return checkpoint_data if is_valid else None
