# -*- coding: utf-8 -*-
"""
Run Step5 paraphrasing prompt over an existing JSONL file.

控制流：ThreadPoolExecutor + 同步 ``llm.chat``。单行失败就地打印、跳过、计数，
不向外传播，保持其它任务继续跑（与 OpenClawDataPipeline/generate_user_profile.py
的 _process_call 语义一致）。
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from config.config_loader import load_config, get_prompt
from core.failure_monitor import FailureMonitor
from core.json_utils import extract_and_parse
from core.llm_client import LLMClient
from core.parse_retry import (
    make_messages_regenerate_sync_fn,
    parse_with_retry_sync,
)

_STEP5_SYSTEM_MSG = (
    "You rewrite questions with exact semantic preservation. "
    "The final structured result must be valid JSON between the required markers."
)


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


@dataclass
class _PerfStats:
    """各阶段耗时与并发采样。线程安全。"""
    lock: threading.Lock = field(default_factory=threading.Lock)
    active: int = 0           # 当前正在执行 llm.chat 的 worker 数
    active_peak: int = 0      # 历史峰值
    llm_call_times: list[float] = field(default_factory=list)   # 第一次 llm.chat 的耗时
    parse_times: list[float] = field(default_factory=list)      # parse_with_retry_sync 阶段总耗时（含可能的重试 LLM）
    queue_wait_times: list[float] = field(default_factory=list) # submit -> worker 开始跑的等待
    worker_total_times: list[float] = field(default_factory=list)  # worker 开始到结束的总耗时
    retry_count: int = 0

    def enter(self) -> None:
        with self.lock:
            self.active += 1
            if self.active > self.active_peak:
                self.active_peak = self.active

    def leave(self) -> None:
        with self.lock:
            self.active -= 1

    def record(self, llm_dt: float, parse_dt: float, queue_dt: float, worker_dt: float, retries: int) -> None:
        with self.lock:
            self.llm_call_times.append(llm_dt)
            self.parse_times.append(parse_dt)
            self.queue_wait_times.append(queue_dt)
            self.worker_total_times.append(worker_dt)
            self.retry_count += retries

    def snapshot_active(self) -> tuple[int, int]:
        with self.lock:
            return self.active, self.active_peak


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(q * len(s)))
    return s[idx]


def _summarize(values: list[float]) -> str:
    if not values:
        return "n=0"
    avg = sum(values) / len(values)
    return (
        f"n={len(values)} avg={avg:.2f}s p50={_pct(values, 0.5):.2f}s "
        f"p95={_pct(values, 0.95):.2f}s max={max(values):.2f}s"
    )


def _paraphrase_record(
    record: dict,
    line_no: int,
    llm: LLMClient,
    prompt_template: str,
    max_tokens: int,
    max_parse_retries: int,
    stats: _PerfStats,
    submitted_at: float,
) -> tuple[int, str, dict, float, float, int]:
    worker_start = time.perf_counter()
    queue_dt = worker_start - submitted_at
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

    prompt = prompt_template.format(
        problem_topic=problem_topic,
        verified_problem=problem,
        verified_answer=answer,
    )
    messages = [
        {"role": "system", "content": _STEP5_SYSTEM_MSG},
        {"role": "user", "content": prompt},
    ]

    stats.enter()
    try:
        llm_start = time.perf_counter()
        response = llm.chat(messages, 0.3, False, max_tokens)
        llm_dt = time.perf_counter() - llm_start
    finally:
        stats.leave()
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

    # 记录 regenerate 调用次数（解析失败触发的额外 LLM 调用）
    retries_here = 0

    def _counting_regenerate_factory(inner_regen):
        def wrapper(prev_response: str, error_msg: str) -> str:
            nonlocal retries_here
            retries_here += 1
            return inner_regen(prev_response, error_msg)
        return wrapper

    parse_start = time.perf_counter()
    regenerate_raw = make_messages_regenerate_sync_fn(
        messages, llm, temperature=0.2, max_tokens=max_tokens,
    )
    regenerate = _counting_regenerate_factory(regenerate_raw)
    result = parse_with_retry_sync(
        response, _parse_step5, regenerate,
        max_retries=max_parse_retries,
        step_label=f"Step5 line {line_no}",
    )
    parse_dt = time.perf_counter() - parse_start

    worker_dt = time.perf_counter() - worker_start
    stats.record(llm_dt, parse_dt, queue_dt, worker_dt, retries_here)

    updated = dict(record)
    updated["problem"] = result["paraphrased_problem"].strip()
    updated.setdefault("ori_problem", problem)
    return (
        line_no,
        _record_resume_key(record, line_no),
        updated,
        llm_dt,
        worker_dt,
        retries_here,
    )


def _run(
    input_path_str: str,
    output_path_str: str | None = None,
    config_path_str: str | None = None,
) -> int:
    if config_path_str:
        os.environ["BC_PIPELINE_CONFIG_PATH"] = config_path_str

    config = load_config()
    api_cfg = config.get("api_config", {})
    pipeline_cfg = config.get("pipeline_config", {})
    prompt_cfg = config.get("prompt_config", {})

    failure_monitor = FailureMonitor(
        max_continuous_failure=int(pipeline_cfg.get("MAX_TOOL_CONTINUOUS_FAILURE", 20)),
        per_tool_thresholds={
            "llm": int(pipeline_cfg.get("MAX_LLM_CONTINUOUS_FAILURE", 30)),
        },
    )
    llm_concurrency = int(pipeline_cfg.get("MAX_LLM_CONCURRENCY", 120))
    if llm_concurrency <= 0:
        raise ValueError(f"MAX_LLM_CONCURRENCY must be positive, got {llm_concurrency}")
    keepalive_limit = int(pipeline_cfg.get("LLM_MAX_KEEPALIVE_CONNECTIONS", 20))

    llm = LLMClient(
        api_keys=api_cfg.get("LLM_API_KEY") or [],
        base_urls=api_cfg.get("LLM_BASE_URL") or [],
        model=api_cfg.get("LLM_MODEL", "gpt-4o"),
        backend=api_cfg.get("LLM_BACKEND", "openai"),
        proxy=api_cfg.get("LLM_PROXY"),
        api_max_retries=int(pipeline_cfg.get("LLM_API_MAX_RETRIES", 3)),
        http_max_connections=llm_concurrency,
        http_max_keepalive_connections=keepalive_limit,
        failure_monitor=failure_monitor,
        recreate_on_conn_errors=int(pipeline_cfg.get("LLM_RECREATE_ON_CONN_ERRORS", 5)),
    )

    input_path = Path(input_path_str)
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")
    output_path = _derive_output_path(input_path, output_path_str)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_keys = _load_completed_keys(output_path)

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
    print(
        f"[Step5 JSONL] LLM concurrency: {llm_concurrency} | "
        f"keep-alive: {keepalive_limit} | max_connections: {llm_concurrency}"
    )

    # 一次性加载 prompt 模板和常用参数，避免 worker 内重复读文件
    prompt_template = get_prompt(prompt_cfg["STEP5_PARAPHRASE"])
    # Step5 专用 max_tokens：优先读 STEP5_MAX_TOKENS，无则回退到全局 LLM_MAX_TOKENS
    max_tokens = int(
        pipeline_cfg.get("STEP5_MAX_TOKENS")
        or pipeline_cfg.get("LLM_MAX_TOKENS", 16384)
    )
    max_parse_retries = int(pipeline_cfg.get("LLM_PARSE_MAX_RETRIES", 3))
    print(f"[Step5 JSONL] max_tokens: {max_tokens}")

    completed_count = 0
    failed_count = 0
    write_lock = threading.Lock()
    stats = _PerfStats()
    run_start = time.perf_counter()
    # 每 N 条聚合打印一次耗时面板（N = max(20, concurrency//3)）
    report_every = max(20, llm_concurrency // 3)

    with open(output_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=llm_concurrency) as pool:
            submit_start = time.perf_counter()
            futures = {}
            for line_no, record in pending_records:
                submitted_at = time.perf_counter()
                fut = pool.submit(
                    _paraphrase_record,
                    record,
                    line_no,
                    llm,
                    prompt_template,
                    max_tokens,
                    max_parse_retries,
                    stats,
                    submitted_at,
                )
                futures[fut] = line_no
            print(
                f"[Step5 JSONL] Submitted {len(futures)} tasks in "
                f"{time.perf_counter() - submit_start:.2f}s; workers warming up..."
            )
            for future in as_completed(futures):
                submitted_line = futures[future]
                try:
                    line_no, record_key, updated, llm_dt, worker_dt, retries_here = future.result()
                except Exception as exc:
                    # 单任务异常隔离：不向外传播，不中断其它并发任务。
                    # 失败行未写入 output_path，下次 resume 仍会重跑。
                    with write_lock:
                        failed_count += 1
                    print(
                        f"[Step5 JSONL] 第 {submitted_line} 行失败（跳过）: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
                with write_lock:
                    out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
                    out_f.flush()
                    completed_keys.add(record_key)
                    completed_count += 1
                    current = completed_count
                active_now, _ = stats.snapshot_active()
                retry_tag = f" retries={retries_here}" if retries_here else ""
                print(
                    f"[Step5 JSONL] {current}/{len(pending_records)} done "
                    f"| line {line_no} | llm={llm_dt:.1f}s worker={worker_dt:.1f}s "
                    f"| active={active_now}/{llm_concurrency}{retry_tag}"
                )
                if current % report_every == 0 or current == len(pending_records):
                    elapsed = time.perf_counter() - run_start
                    rate = current / elapsed if elapsed > 0 else 0.0
                    active_now, active_peak = stats.snapshot_active()
                    with stats.lock:
                        llm_samples = list(stats.llm_call_times)
                        parse_samples = list(stats.parse_times)
                        queue_samples = list(stats.queue_wait_times)
                        retry_total = stats.retry_count
                    print(
                        f"[Step5 JSONL] {current}/{len(pending_records)} done "
                        f"| elapsed {elapsed:.1f}s ({rate:.2f}/s) "
                        f"| active={active_now}/{llm_concurrency} (peak {active_peak}) "
                        f"| parse_retries={retry_total}"
                    )
                    print(f"  [perf] llm_chat:    {_summarize(llm_samples)}")
                    print(f"  [perf] parse+retry:{_summarize(parse_samples)}")
                    print(f"  [perf] queue_wait: {_summarize(queue_samples)}")

    total_elapsed = time.perf_counter() - run_start
    print(f"[Step5 JSONL] Input: {input_path}")
    print(f"[Step5 JSONL] Output: {output_path}")
    print(
        f"[Step5 JSONL] Summary: pending={len(pending_records)} "
        f"| completed={completed_count} | failed={failed_count} "
        f"| total_elapsed={total_elapsed:.1f}s "
        f"| overall_rate={(completed_count / total_elapsed) if total_elapsed > 0 else 0:.2f}/s"
    )
    _, active_peak = stats.snapshot_active()
    with stats.lock:
        llm_samples = list(stats.llm_call_times)
        parse_samples = list(stats.parse_times)
        queue_samples = list(stats.queue_wait_times)
        worker_samples = list(stats.worker_total_times)
        retry_total = stats.retry_count
    print(
        f"[Step5 JSONL] Final perf | active_peak={active_peak}/{llm_concurrency} "
        f"| parse_retries={retry_total}"
    )
    print(f"  [perf] llm_chat:     {_summarize(llm_samples)}")
    print(f"  [perf] parse+retry:  {_summarize(parse_samples)}")
    print(f"  [perf] queue_wait:   {_summarize(queue_samples)}")
    print(f"  [perf] worker_total: {_summarize(worker_samples)}")
    if llm_samples and total_elapsed > 0:
        avg_llm = sum(llm_samples) / len(llm_samples)
        expected = avg_llm * len(pending_records) / llm_concurrency
        print(
            f"  [perf] 理论下界（仅 LLM 调用 + 满并发）: "
            f"avg_llm({avg_llm:.1f}s) * pending({len(pending_records)}) / "
            f"concurrency({llm_concurrency}) ≈ {expected:.1f}s "
            f"vs 实际 {total_elapsed:.1f}s"
        )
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
    return _run(input_path, output_path, config_path)


if __name__ == "__main__":
    CONFIG_PATH = None
    INPUT_PATH = r"D:\PythonProject\browsecomp_train_data\new_queries_gather.jsonl"
    OUTPUT_PATH = None
    raise SystemExit(main())
