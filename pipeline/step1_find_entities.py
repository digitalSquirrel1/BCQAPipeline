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


def _format_existing_block(
    existing_entities: list[dict],
    max_new: int,
    required_min: int,
) -> str:
    """Render the "already generated" preamble injected before the user prompt
    when extending an existing entity list. Returns empty string when there is
    nothing to dedupe against."""
    if not existing_entities:
        return ""
    lines = ["## 已找到的相似实体（请勿重复，以下实体已经确认符合要求，不要再生成相同或高度相似的）"]
    for e in existing_entities:
        name = e.get("entity", "").strip()
        reason = e.get("similarity_reason", "").strip()
        if reason:
            lines.append(f"- {name}：{reason}")
        else:
            lines.append(f"- {name}")
    lines.append("")
    current_count = len(existing_entities)
    still_needed = max(required_min - current_count, 0)
    lines.append(f"下面是本轮任务：请**再找最多 {max_new} 个**与上述都不同的新相似实体，满足同样的筛选条件。")
    lines.append(
        f"注意：当前已找到 {current_count} 个，最终总数仍然必须至少达到 {required_min} 个；"
        f"本轮至少需要补足 {still_needed} 个才满足最小数量要求。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


async def run_step1(
    seed_entry: dict,
    task_dir: Path,
    llm,
    web_tools,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
) -> list[dict]:
    """Find similar entities for a seed entry.

    Behavior:
    - Loads any existing `step1_entities.json` checkpoint and extends it.
    - Runs up to `STEP1_EXTEND_MAX_ROUNDS` agent-loop rounds, each time telling
      the LLM which entities are already in the bag so it does not duplicate.
    - Stops early when entity count reaches `STEP1_MIN_ENTITIES` (capped at
      `STEP1_MAX_ENTITIES`). If still below the minimum after all rounds,
      warns and returns what we have (non-empty required).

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
    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})

    max_entities = int(pipeline_cfg.get("STEP1_MAX_ENTITIES", 10))
    min_entities = int(pipeline_cfg.get("STEP1_MIN_ENTITIES", 0))
    extend_rounds = int(pipeline_cfg.get("STEP1_EXTEND_MAX_ROUNDS", 3))

    # Effective lower bound: must be non-empty and at most max_entities
    required_min = max(1, min(min_entities, max_entities))

    checkpoint_path = task_dir / CHECKPOINT_FILE
    existing = load_checkpoint(checkpoint_path)
    entities: list[dict] = list(existing.get("entities", [])) if existing else []

    if len(entities) >= required_min:
        print(f"    [Step1] Loaded checkpoint: {len(entities)} entities (>= min {required_min})")
        return entities[:max_entities]

    # Load prompts and tools once; reuse across rounds
    system_prompt = get_prompt(prompt_cfg["STEP1_SYSTEM"])
    user_template = get_prompt(prompt_cfg["STEP1_USER"])
    visit_summarize_template = get_prompt(prompt_cfg["VISIT_SUMMARIZE"])
    final_turn_prompt = get_prompt(prompt_cfg["AGENT_FINAL_TURN"])

    max_turns = int(pipeline_cfg.get("STEP1_MAX_TURNS", 10))
    context_limit = int(pipeline_cfg.get("CONTEXT_TOKEN_LIMIT", 800_000))
    max_tokens = int(pipeline_cfg.get("LLM_MAX_TOKENS", 16384))
    max_parse_retries = int(pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3))

    tools: list[ToolDef] = [
        make_search_tool(web_tools, semaphores["search"]),
        make_visit_tool(web_tools, llm, semaphores["visit"],
                        semaphores["llm"], visit_summarize_template,
                        max_tokens=max_tokens),
    ]

    async def _generate_once(existing_entities: list[dict], max_new: int) -> list[dict]:
        """Run one agent-loop round asking for up to `max_new` new entities,
        optionally giving the LLM the list of entities already collected so it
        does not duplicate."""
        base_prompt = user_template.format(
            problem=seed_entry["problem"],
            answer=seed_entry["answer"],
            problem_topic=seed_entry["problem_topic"],
            min_entities=required_min,
            max_entities=max_new,
        )
        user_prompt = (
            _format_existing_block(existing_entities, max_new, required_min)
            + base_prompt
        )

        round_label = f"Step1 #{seed_entry['index']}"
        if existing_entities:
            round_label += f" (extend, have={len(existing_entities)}, need={max_new})"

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
            step_label=round_label,
            final_turn_prompt=final_turn_prompt,
        )

        def _parse_step1(text: str) -> list[dict]:
            result = extract_and_parse(text)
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

        regenerate = make_messages_regenerate_fn(
            messages, llm, semaphores["llm"],
            temperature=0.3, max_tokens=max_tokens,
        )
        return await parse_with_retry(
            final_response, _parse_step1, regenerate,
            max_retries=max_parse_retries,
            step_label=round_label,
        )

    def _dedupe_key(ent: dict) -> str:
        return (ent.get("entity") or "").strip().lower()

    round_idx = 0
    while len(entities) < required_min and round_idx < extend_rounds:
        round_idx += 1
        remaining = max_entities - len(entities)
        if remaining <= 0:
            break

        try:
            new_ents = await _generate_once(entities, remaining)
        except ValueError as e:
            # Empty list or malformed output from this round — log and try again
            print(f"    [Step1] round {round_idx} parse failure: {e}")
            new_ents = []

        seen = {_dedupe_key(e) for e in entities if _dedupe_key(e)}
        added_this_round = 0
        for ent in new_ents:
            key = _dedupe_key(ent)
            if not key or key in seen:
                continue
            entities.append(ent)
            seen.add(key)
            added_this_round += 1
            if len(entities) >= max_entities:
                break

        print(f"    [Step1] round {round_idx}: +{added_this_round} new "
              f"(total {len(entities)}/{max_entities}, min {required_min})")

        save_checkpoint(checkpoint_path, {
            "seed_index": seed_entry["index"],
            "entities": entities,
            "rounds_run": round_idx,
            "timestamp": datetime.now().isoformat(),
        })

        if added_this_round == 0:
            # No progress this round — keep trying remaining budget but don't loop forever
            # (loop naturally exits on round budget).
            continue

    entities = entities[:max_entities]

    if not entities:
        raise ValueError("Step1 returned empty entity list")

    if len(entities) < required_min:
        print(f"    [Step1] WARNING: only got {len(entities)} entities < min {required_min} "
              f"after {round_idx} rounds; proceeding with what we have")
    else:
        print(f"    [Step1] Found {len(entities)} similar entities (min {required_min})")

    return entities
