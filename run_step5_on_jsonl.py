# -*- coding: utf-8 -*-
"""
Run Step5 paraphrasing prompt over an existing JSONL file.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from config.config_loader import load_config, get_prompt
from core.failure_monitor import FailureMonitor
from core.json_utils import extract_and_parse
from core.llm_client import LLMClient
from core.parse_retry import make_messages_regenerate_async_fn, parse_with_retry


def _derive_output_path(input_path: Path, output_path: str | None) -> Path:
    if output_path:
        return Path(output_path)
    return input_path.with_name(f"{input_path.stem}_para{input_path.suffix}")


def _iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at line {line_no}, got {type(record)}")
            yield line_no, record


def _record_resume_key(record: dict, line_no: int) -> str:
    """Build a stable key for resume/skip detection."""
    ori_problem = record.get("ori_problem")
    if isinstance(ori_problem, str) and ori_problem.strip():
        return ori_problem.strip()
    problem = record.get("problem")
    if isinstance(problem, str) and problem.strip():
        return problem.strip()
    raise ValueError(f"Line {line_no} missing non-empty `problem`/`ori_problem` for resume key")


def _load_completed_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    for line_no, record in _iter_jsonl(path):
        completed.add(_record_resume_key(record, line_no))
    return completed


async def _paraphrase_record(
    record: dict,
    line_no: int,
    llm,
    llm_semaphore: asyncio.Semaphore,
    config: dict,
) -> tuple[int, str, dict]:
    problem = record.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError(f"Line {line_no} missing non-empty `problem`")

    answer = (
        record.get("answer")
        or record.get("new_answer")
        or record.get("entity")
        or ""
    )
    if not isinstance(answer, str):
        answer = str(answer)

    problem_topic = record.get("problem_topic", "")
    if not isinstance(problem_topic, str):
        problem_topic = str(problem_topic)

    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})
    prompt_template = get_prompt(prompt_cfg["STEP5_PARAPHRASE"])

    prompt = prompt_template.format(
        problem_topic=problem_topic,
        verified_problem=problem,
        verified_answer=answer,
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
    async with llm_semaphore:
        response = await llm.chat_async(messages, 0.3, False, max_tokens)
    messages.append({"role": "assistant", "content": response})

    def _parse_step5(text: str) -> dict:
        parsed = extract_and_parse(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Step5 expected dict, got {type(parsed)}")
        paraphrased_problem = parsed.get("paraphrased_problem", "")
        if not isinstance(paraphrased_problem, str) or not paraphrased_problem.strip():
            raise ValueError("Step5 returned empty paraphrased_problem")
        if paraphrased_problem.strip() == problem.strip():
            raise ValueError("Step5 returned the same problem without paraphrasing")
        return parsed

    max_parse_retries = pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3)
    regenerate = make_messages_regenerate_async_fn(
        messages, llm, llm_semaphore,
        temperature=0.2, max_tokens=max_tokens,
    )
    result = await parse_with_retry(
        response, _parse_step5, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step5 line {line_no}",
    )

    updated = dict(record)
    updated["problem"] = result["paraphrased_problem"].strip()
    updated.setdefault("ori_problem", problem)
    return line_no, _record_resume_key(record, line_no), updated


async def _run(
    input_path_str: str,
    output_path_str: str | None = None,
    config_path_str: str | None = None,
) -> int:
    if config_path_str:
        os.environ["BC_PIPELINE_CONFIG_PATH"] = config_path_str

    config = load_config()
    api_cfg = config.get("api_config", {})
    pipeline_cfg = config.get("pipeline_config", {})

    failure_monitor = FailureMonitor(
        max_continuous_failure=int(pipeline_cfg.get("MAX_TOOL_CONTINUOUS_FAILURE", 20)),
        per_tool_thresholds={
            "llm": int(pipeline_cfg.get("MAX_LLM_CONTINUOUS_FAILURE", 30)),
        },
    )
    llm = LLMClient(
        api_key=api_cfg.get("LLM_API_KEY", ""),
        base_url=api_cfg.get("LLM_BASE_URL", ""),
        model=api_cfg.get("LLM_MODEL", "gpt-4o"),
        backend=api_cfg.get("LLM_BACKEND", "openai"),
        proxy=api_cfg.get("LLM_PROXY"),
        api_max_retries=int(pipeline_cfg.get("LLM_API_MAX_RETRIES", 3)),
        http_max_connections=int(pipeline_cfg.get("MAX_LLM_CONCURRENCY", 1)),
        http_max_keepalive_connections=int(pipeline_cfg.get("MAX_LLM_CONCURRENCY", 1)),
        failure_monitor=failure_monitor,
        recreate_on_conn_errors=int(pipeline_cfg.get("LLM_RECREATE_ON_CONN_ERRORS", 5)),
        cb_window_sec=float(pipeline_cfg.get("LLM_CB_WINDOW_SEC", 60)),
        cb_error_rate=float(pipeline_cfg.get("LLM_CB_ERROR_RATE", 0.5)),
        cb_min_calls=int(pipeline_cfg.get("LLM_CB_MIN_CALLS", 20)),
        cb_cooldown_sec=float(pipeline_cfg.get("LLM_CB_COOLDOWN_SEC", 90)),
    )
    llm_concurrency = int(pipeline_cfg.get("MAX_LLM_CONCURRENCY", 1))
    if llm_concurrency <= 0:
        raise ValueError(f"MAX_LLM_CONCURRENCY must be positive, got {llm_concurrency}")

    input_path = Path(input_path_str)
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")
    output_path = _derive_output_path(input_path, output_path_str)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_keys = _load_completed_keys(output_path)

    llm_semaphore = asyncio.Semaphore(llm_concurrency)
    input_records = list(_iter_jsonl(input_path))
    skipped_records: list[tuple[int, dict]] = []
    pending_records: list[tuple[int, dict]] = []
    for line_no, record in input_records:
        key = _record_resume_key(record, line_no)
        if key in completed_keys:
            skipped_records.append((line_no, record))
        else:
            pending_records.append((line_no, record))

    print(f"[Step5 JSONL] Skipped existing: {len(skipped_records)}")
    if skipped_records:
        skipped_preview = ", ".join(str(line_no) for line_no, _ in skipped_records[:20])
        suffix = " ..." if len(skipped_records) > 20 else ""
        print(f"[Step5 JSONL] Skipped line numbers: {skipped_preview}{suffix}")
    print(f"[Step5 JSONL] Pending: {len(pending_records)}")
    if pending_records:
        pending_preview = ", ".join(str(line_no) for line_no, _ in pending_records[:20])
        suffix = " ..." if len(pending_records) > 20 else ""
        print(f"[Step5 JSONL] Pending line numbers: {pending_preview}{suffix}")

    record_iter = iter(pending_records)
    pending: set[asyncio.Task] = set()
    count = 0

    def _schedule_next() -> bool:
        try:
            line_no, record = next(record_iter)
        except StopIteration:
            return False
        pending.add(
            asyncio.create_task(
                _paraphrase_record(record, line_no, llm, llm_semaphore, config)
            )
        )
        return True

    for _ in range(llm_concurrency):
        if not _schedule_next():
            break

    with open(output_path, "a", encoding="utf-8") as out_f:
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                try:
                    line_no, record_key, updated = task.result()
                except Exception:
                    for pending_task in pending:
                        pending_task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise
                out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
                out_f.flush()
                completed_keys.add(record_key)
                count += 1
                print(f"[Step5 JSONL] {count} lines processed (latest line {line_no})")
                _schedule_next()

    print(f"[Step5 JSONL] Input: {input_path}")
    print(f"[Step5 JSONL] Output: {output_path}")
    print(f"[Step5 JSONL] LLM concurrency: {llm_concurrency}")
    print(f"[Step5 JSONL] Total lines processed: {count}")
    return 0


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    config_path = globals().get("CONFIG_PATH")
    input_path = globals().get("INPUT_PATH")
    output_path = globals().get("OUTPUT_PATH")
    if not input_path:
        raise ValueError("INPUT_PATH must be configured in the __main__ block")
    return asyncio.run(_run(input_path, output_path, config_path))


if __name__ == "__main__":
    CONFIG_PATH = None
    INPUT_PATH = r"D:\PythonProject\browsecomp_train_data\new_queries_gather.jsonl"
    OUTPUT_PATH = None
    raise SystemExit(main())
