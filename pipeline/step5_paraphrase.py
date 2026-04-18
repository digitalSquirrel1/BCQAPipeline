# -*- coding: utf-8 -*-
"""
Step 5: Paraphrase Verified Questions
=====================================
Single LLM call. Given a verified question-answer pair, rewrite the question
so the meaning stays exactly the same while wording changes.
"""

import asyncio
from datetime import datetime
from pathlib import Path

from config.config_loader import get_prompt
from core.json_utils import extract_and_parse
from core.parse_retry import make_messages_regenerate_fn, parse_with_retry
from pipeline.checkpoint import load_checkpoint, save_checkpoint


def _checkpoint_file(entity_idx: int) -> str:
    return f"step5_{entity_idx:02d}.json"


async def run_step5(
    step3_result: dict,
    step4_result: dict,
    entity_idx: int,
    task_dir: Path,
    llm,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
) -> dict:
    """Paraphrase one verified browsecomp question."""
    checkpoint_path = task_dir / _checkpoint_file(entity_idx)
    existing = load_checkpoint(checkpoint_path)
    if existing is not None and "paraphrased_problem" in existing:
        print(f"    [Step5] Loaded checkpoint for entity {entity_idx}")
        return existing

    if not step4_result.get("verified", False):
        raise ValueError(f"Step5 requires a verified Step4 result for entity {entity_idx}")

    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})
    prompt_template = get_prompt(prompt_cfg["STEP5_PARAPHRASE"])

    prompt = prompt_template.format(
        problem_topic=step3_result.get("problem_topic", ""),
        verified_problem=step3_result["new_problem"],
        verified_answer=step3_result["new_answer"],
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You rewrite questions with exact semantic preservation. "
                "The final structured result must be valid JSON between the required markers."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    max_tokens = pipeline_cfg.get("LLM_MAX_TOKENS", 16384)
    async with semaphores["llm"]:
        response = await asyncio.to_thread(
            llm.chat, messages, 0.3, False, max_tokens,
        )
    messages.append({"role": "assistant", "content": response})
    print(f"    [Step5 #{step3_result.get('seed_index')}.{entity_idx:02d}] LLM response ready")

    def _parse_step5(text: str) -> dict:
        parsed = extract_and_parse(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Step5 expected dict, got {type(parsed)}")
        paraphrased_problem = parsed.get("paraphrased_problem", "")
        if not isinstance(paraphrased_problem, str) or not paraphrased_problem.strip():
            raise ValueError("Step5 returned empty paraphrased_problem")
        if paraphrased_problem.strip() == step3_result["new_problem"].strip():
            raise ValueError("Step5 returned the same problem without paraphrasing")
        return parsed

    max_parse_retries = pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3)
    regenerate = make_messages_regenerate_fn(
        messages, llm, semaphores["llm"],
        temperature=0.2, max_tokens=max_tokens,
    )
    result = await parse_with_retry(
        response, _parse_step5, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step5 #{step3_result.get('seed_index')}.{entity_idx:02d}",
    )

    checkpoint_data = {
        "seed_index": step3_result.get("seed_index"),
        "entity_index": entity_idx,
        "new_answer": step3_result["new_answer"],
        "ori_problem": step3_result["new_problem"],
        "paraphrased_problem": result["paraphrased_problem"].strip(),
        "problem_topic": step3_result.get("problem_topic", ""),
        "timestamp": datetime.now().isoformat(),
    }
    save_checkpoint(checkpoint_path, checkpoint_data)
    print(f"    [Step5] Paraphrased question for entity {entity_idx} ({step3_result['new_answer']})")

    return checkpoint_data
