# -*- coding: utf-8 -*-
"""
Step 1: Find Similar Entities
==============================
Given a browsecomp seed entry (problem, answer, problem_topic),
use an Agent with search/visit tools to find entities similar to the
original answer — same category, similar significance, often mentioned together.

Output: list of candidate entities with similarity reasons and source URLs.
"""

import asyncio
from datetime import datetime
from pathlib import Path

from config.config_loader import get_prompt
from core.agent_loop import run_agent_loop, make_search_tool, make_visit_tool, ToolDef
from core.json_utils import extract_and_parse
from core.parse_retry import parse_with_retry, make_messages_regenerate_fn
from pipeline.checkpoint import save_checkpoint, load_checkpoint


CHECKPOINT_FILE = "step1_entities.json"


async def run_step1(
    seed_entry: dict,
    task_dir: Path,
    llm,
    web_tools,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
) -> list[dict]:
    """Find similar entities for a seed entry.

    Args:
        seed_entry: {"index": int, "problem": str, "answer": str, "problem_topic": str}
        task_dir: Path to this entry's output subfolder
        llm: LLMClient instance
        web_tools: WebTools instance
        semaphores: {"search": Semaphore, "visit": Semaphore, "llm": Semaphore}
        config: Full config dict

    Returns:
        List of entity dicts: [{"entity": str, "similarity_reason": str, "source_urls": list}, ...]
    """
    checkpoint_path = task_dir / CHECKPOINT_FILE
    existing = load_checkpoint(checkpoint_path)
    if existing is not None and "entities" in existing:
        print(f"    [Step1] Loaded checkpoint: {len(existing['entities'])} entities")
        return existing["entities"]

    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})

    # Load prompts
    system_prompt = get_prompt(prompt_cfg["STEP1_SYSTEM"])
    user_template = get_prompt(prompt_cfg["STEP1_USER"])
    visit_summarize_template = get_prompt(prompt_cfg["VISIT_SUMMARIZE"])
    final_turn_prompt = get_prompt(prompt_cfg["AGENT_FINAL_TURN"])

    max_entities = pipeline_cfg.get("STEP1_MAX_ENTITIES", 10)

    user_prompt = user_template.format(
        problem=seed_entry["problem"],
        answer=seed_entry["answer"],
        problem_topic=seed_entry["problem_topic"],
        max_entities=max_entities,
    )

    max_turns = pipeline_cfg.get("STEP1_MAX_TURNS", 10)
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
        temperature=0.7,
        max_tokens=max_tokens,
        context_token_limit=context_limit,
        step_label=f"Step1 #{seed_entry['index']}",
        final_turn_prompt=final_turn_prompt,
    )

    def _parse_step1(text: str) -> list[dict]:
        result = extract_and_parse(text)
        # Normalize: could be a list directly or {"entities": [...]}
        if isinstance(result, dict) and "entities" in result:
            ents = result["entities"]
        elif isinstance(result, list):
            ents = result
        else:
            raise ValueError(f"Unexpected Step1 output format: {type(result)}")
        if not ents:
            raise ValueError("Step1 returned empty entity list")
        for ent in ents:
            if not ent.get("entity"):
                raise ValueError(f"Step1 entity missing 'entity' field: {ent}")
        return ents

    max_parse_retries = pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3)
    regenerate = make_messages_regenerate_fn(
        messages, llm, semaphores["llm"],
        temperature=0.3, max_tokens=max_tokens,
    )
    entities = await parse_with_retry(
        final_response, _parse_step1, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step1 #{seed_entry['index']}",
    )

    # Cap at max
    entities = entities[:max_entities]

    # Save checkpoint
    checkpoint_data = {
        "seed_index": seed_entry["index"],
        "entities": entities,
        "agent_turns": len([1 for _ in entities]),  # simplified
        "timestamp": datetime.now().isoformat(),
    }
    save_checkpoint(checkpoint_path, checkpoint_data)
    print(f"    [Step1] Found {len(entities)} similar entities")

    return entities
