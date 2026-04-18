# -*- coding: utf-8 -*-
"""
Run Step5 paraphrasing prompt over an existing JSONL file.

Example:
    python run_step5_on_jsonl.py --input D:\\PythonProject\\browsecomp_train_data\\new_queries_gather.jsonl
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from config.config_loader import load_config, get_prompt
from core.failure_monitor import FailureMonitor
from core.json_utils import extract_and_parse
from core.llm_client import LLMClient
from core.parse_retry import make_messages_regenerate_fn, parse_with_retry


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paraphrase the `problem` field in a JSONL file using the Step5 prompt.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/running.yaml)",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL path. Default: add `_para` before the suffix.",
    )
    return parser


def _derive_output_path(input_path: Path, output_arg: str | None) -> Path:
    if output_arg:
        return Path(output_arg)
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


async def _paraphrase_record(
    record: dict,
    line_no: int,
    llm,
    llm_semaphore: asyncio.Semaphore,
    config: dict,
) -> tuple[int, dict]:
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
        response = await asyncio.to_thread(
            llm.chat, messages, 0.3, False, max_tokens,
        )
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
    regenerate = make_messages_regenerate_fn(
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
    return line_no, updated


async def _run(args: argparse.Namespace) -> int:
    if args.config:
        os.environ["BC_PIPELINE_CONFIG_PATH"] = args.config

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
        failure_monitor=failure_monitor,
        recreate_on_conn_errors=int(pipeline_cfg.get("LLM_RECREATE_ON_CONN_ERRORS", 5)),
        cb_window_sec=float(pipeline_cfg.get("LLM_CB_WINDOW_SEC", 60)),
        cb_error_rate=float(pipeline_cfg.get("LLM_CB_ERROR_RATE", 0.5)),
        cb_min_calls=int(pipeline_cfg.get("LLM_CB_MIN_CALLS", 20)),
        cb_cooldown_sec=float(pipeline_cfg.get("LLM_CB_COOLDOWN_SEC", 90)),
    )

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")
    output_path = _derive_output_path(input_path, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    llm_concurrency = int(pipeline_cfg.get("MAX_LLM_CONCURRENCY", 1))
    if llm_concurrency <= 0:
        raise ValueError(f"MAX_LLM_CONCURRENCY must be positive, got {llm_concurrency}")
    llm_semaphore = asyncio.Semaphore(llm_concurrency)
    record_iter = iter(_iter_jsonl(input_path))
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

    with open(output_path, "w", encoding="utf-8") as out_f:
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                try:
                    line_no, updated = task.result()
                except Exception:
                    for pending_task in pending:
                        pending_task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise
                out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
                out_f.flush()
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
    args = _build_argparser().parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
