# -*- coding: utf-8 -*-
"""
Step 4: Verify Generated QA Pair
==================================
Use an Agent with search/visit tools to verify that the new answer actually
satisfies every condition described in the new question. Cross-references
multiple sources to check factual accuracy — not just the original source URLs.

Input: step3 result (new_problem, new_answer) + step2 result (conditions_found with source URLs)
Output: verification result with per-condition pass/fail detail
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

from config.config_loader import get_prompt
from core.agent_loop import run_agent_loop, make_search_tool, make_visit_tool, ToolDef
from core.json_utils import extract_and_parse
from core.parse_retry import parse_with_retry, make_messages_regenerate_fn
from pipeline.checkpoint import save_checkpoint, load_checkpoint


def _checkpoint_file(entity_idx: int) -> str:
    return f"step4_{entity_idx:02d}.json"


async def run_step4(
    step3_result: dict,
    step2_result: dict,
    entity_idx: int,
    task_dir: Path,
    llm,
    web_tools,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
) -> dict:
    """Verify a generated QA pair by cross-referencing web sources.

    Args:
        step3_result: {"new_problem": str, "new_answer": str, "problem_topic": str, ...}
        step2_result: {"conditions_found": [...], "conditions_missing": [...], ...}
        entity_idx: Index of this entity
        task_dir: Path to this entry's output subfolder
        llm: LLMClient instance
        web_tools: WebTools instance
        semaphores: {"search": Semaphore, "visit": Semaphore, "llm": Semaphore}
        config: Full config dict

    Returns:
        Verification result dict with verified flag and per-condition detail.
    """
    checkpoint_path = task_dir / _checkpoint_file(entity_idx)
    existing = load_checkpoint(checkpoint_path)
    if existing is not None and "verified" in existing:
        status = "PASS" if existing["verified"] else "FAIL"
        print(f"    [Step4] Loaded checkpoint for entity {entity_idx}: {status}")
        return existing

    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})

    # Load prompts
    system_prompt = get_prompt(prompt_cfg["STEP4_SYSTEM"])
    user_template = get_prompt(prompt_cfg["STEP4_USER"])
    visit_summarize_template = get_prompt(prompt_cfg["VISIT_SUMMARIZE"])
    final_turn_prompt = get_prompt(prompt_cfg["AGENT_FINAL_TURN"])

    # Format conditions reference from step2
    conditions_reference = json.dumps(
        step2_result.get("conditions_found", []),
        ensure_ascii=False, indent=2,
    )

    user_prompt = user_template.format(
        new_problem=step3_result["new_problem"],
        new_answer=step3_result["new_answer"],
        problem_topic=step3_result.get("problem_topic", ""),
        conditions_reference=conditions_reference,
    )

    max_turns = pipeline_cfg.get("STEP4_MAX_TURNS", 10)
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
        temperature=0.3,
        max_tokens=max_tokens,
        context_token_limit=context_limit,
        step_label=f"Step4 #{step3_result.get('seed_index')}.{entity_idx:02d}",
        final_turn_prompt=final_turn_prompt,
    )

    def _parse_step4(text: str) -> dict:
        parsed = extract_and_parse(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Step4 expected dict, got {type(parsed)}")
        return parsed

    max_parse_retries = pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3)
    regenerate = make_messages_regenerate_fn(
        messages, llm, semaphores["llm"],
        temperature=0.3, max_tokens=max_tokens,
    )
    result = await parse_with_retry(
        final_response, _parse_step4, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step4 #{step3_result.get('seed_index')}.{entity_idx:02d}",
    )

    # Normalize fields
    conditions_detail = result.get("conditions_detail", [])
    verified_count = sum(1 for c in conditions_detail if c.get("verified"))
    total_conditions = len(conditions_detail)
    is_verified = result.get("verified", verified_count == total_conditions and total_conditions > 0)

    checkpoint_data = {
        "seed_index": step3_result.get("seed_index"),
        "entity_index": entity_idx,
        "new_answer": step3_result["new_answer"],
        "verified": is_verified,
        "total_conditions": total_conditions,
        "verified_count": verified_count,
        "conditions_detail": conditions_detail,
        "timestamp": datetime.now().isoformat(),
    }
    save_checkpoint(checkpoint_path, checkpoint_data)

    status = "PASS" if is_verified else "FAIL"
    print(f"    [Step4] Entity {entity_idx} ({step3_result['new_answer']}): "
          f"{status} ({verified_count}/{total_conditions} conditions verified)")

    return checkpoint_data
