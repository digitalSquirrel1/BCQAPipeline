# -*- coding: utf-8 -*-
"""
Pipeline Orchestrator
=====================
Loads seed CSV, dispatches per-entry processing with controlled concurrency,
tracks progress, and aggregates results.
"""

import asyncio
import concurrent.futures
import csv
import json
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import httpx

from config.config_loader import resolve_path
from pipeline.checkpoint import save_checkpoint, load_checkpoint, append_jsonl
from pipeline.step1_find_entities import run_step1
from pipeline.step2_find_conditions import run_step2
from pipeline.step3_generate_question import run_step3
from pipeline.step4_verify import run_step4
from pipeline.step5_paraphrase import run_step5

try:
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
except ImportError:  # pragma: no cover
    APIConnectionError = APITimeoutError = InternalServerError = RateLimitError = tuple()


def _sanitize_dirname(text: str, max_len: int = 30) -> str:
    """Sanitize text for use as directory name."""
    s = re.sub(r'[<>:"/\\|?*]', '_', text)
    s = re.sub(r'\s+', '_', s)
    s = s.strip('_.')
    return s[:max_len] if s else "unknown"


def _load_seed_csv(csv_path: Path) -> list[dict]:
    """Load browsecomp seed CSV. Returns list of dicts with index, problem, answer, problem_topic."""
    entries = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            entries.append({
                "index": idx,
                "problem": row["problem"],
                "answer": row["answer"],
                "problem_topic": row["problem_topic"],
            })
    return entries


def _is_retryable_entry_error(exc: Exception) -> bool:
    retryable_types = tuple(
        t for t in (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.ProtocolError,
            httpx.RemoteProtocolError,
        )
        if isinstance(t, type)
    )
    if retryable_types and isinstance(exc, retryable_types):
        return True

    name = type(exc).__name__
    msg = str(exc).lower()
    if name in {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"}:
        return True
    return any(
        token in msg for token in (
            "connection error",
            "server disconnected",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "remoteprotocolerror",
            "connection reset",
            "502",
            "503",
            "504",
            "rate limit",
        )
    )


class PipelineProgress:
    """Thread-safe progress tracker."""

    def __init__(self, total: int, output_dir: Path):
        self.total = total
        self.output_dir = output_dir
        self.completed = 0
        self.failed = 0
        self.skipped = 0
        self.total_new_pairs = 0
        self.failed_entries: list[int] = []
        self._lock = asyncio.Lock()
        self._start_time = time.time()

    async def record_complete(self, new_pairs_count: int = 0):
        async with self._lock:
            self.completed += 1
            self.total_new_pairs += new_pairs_count
            self._print_progress()

    async def record_skip(self):
        async with self._lock:
            self.skipped += 1
            self._print_progress()

    async def record_fail(self, entry_idx: int):
        async with self._lock:
            self.failed += 1
            self.failed_entries.append(entry_idx)
            self._print_progress()

    def _print_progress(self):
        done = self.completed + self.failed + self.skipped
        elapsed = time.time() - self._start_time
        h, rem = divmod(int(elapsed), 3600)
        m, s = divmod(rem, 60)
        print(f"[Progress] {done}/{self.total} entries "
              f"({self.completed} done, {self.skipped} skipped, {self.failed} failed) | "
              f"{self.total_new_pairs} new pairs | elapsed {h}h{m:02d}m{s:02d}s")

    async def save(self):
        """Save progress to JSON file."""
        data = {
            "total_entries": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "skipped": self.skipped,
            "total_new_pairs": self.total_new_pairs,
            "failed_entries": self.failed_entries,
            "last_updated": datetime.now().isoformat(),
        }
        progress_path = self.output_dir / "pipeline_progress.json"
        save_checkpoint(progress_path, data)


async def process_one_entry(
    seed_entry: dict,
    output_dir: Path,
    llm,
    web_tools,
    semaphores: dict[str, asyncio.Semaphore],
    config: dict,
    progress: PipelineProgress,
) -> None:
    """Process a single browsecomp seed entry through the full pipeline."""
    idx = seed_entry["index"]
    topic = seed_entry["problem_topic"]
    dir_name = f"{idx:04d}_{_sanitize_dirname(topic)}"
    task_dir = output_dir / dir_name
    task_dir.mkdir(parents=True, exist_ok=True)

    # Check if already complete
    done_marker = task_dir / "done.marker"
    if done_marker.exists():
        pipeline_cfg = config.get("pipeline_config", {})
        min_entities = int(pipeline_cfg.get("STEP1_MIN_ENTITIES", 0))
        needs_topup = False
        existing_count = 0
        if min_entities > 0:
            step1_data = load_checkpoint(task_dir / "step1_entities.json")
            if step1_data is not None:
                existing_count = len(step1_data.get("entities", []))
                if existing_count < min_entities:
                    needs_topup = True

        if needs_topup:
            print(f"  [Entry {idx}] Top-up: {existing_count} < min {min_entities}, "
                  f"reopening done entry")
            done_marker.unlink()
            # Wipe per-entry JSONLs so the re-run (which replays cached step2-5
            # results for old entities via checkpoint) does not duplicate their
            # pair records on top of what is already written.
            (task_dir / "new_pairs_verified.jsonl").unlink(missing_ok=True)
            (task_dir / "new_pairs_verified_paraphrased.jsonl").unlink(missing_ok=True)
            (task_dir / "new_pairs_failed.jsonl").unlink(missing_ok=True)
        else:
            await progress.record_skip()
            return

    # Save seed data
    seed_path = task_dir / "seed.json"
    if not seed_path.exists():
        save_checkpoint(seed_path, seed_entry)

    max_entry_retries = int(config.get("pipeline_config", {}).get("ENTRY_MAX_RETRIES", 2))
    total_attempts = max_entry_retries + 1

    for attempt in range(1, total_attempts + 1):
        try:
            # 每次 attempt 都从 cached stepN_NN.json 完整重建两个 jsonl,避免
            # attempt 1 中途失败、attempt 2 重跑时把同一 pair_record 再次 append
            # 而出现重复条目。step2/3/4 自身有 checkpoint 缓存,重建几乎零开销。
            # 同时清掉上次进程被硬杀残留的半行。
            verified_path = task_dir / "new_pairs_verified.jsonl"
            paraphrased_verified_path = task_dir / "new_pairs_verified_paraphrased.jsonl"
            failed_path = task_dir / "new_pairs_failed.jsonl"
            verified_path.unlink(missing_ok=True)
            paraphrased_verified_path.unlink(missing_ok=True)
            failed_path.unlink(missing_ok=True)

            # Step 1: Find similar entities
            print(f"\n{'='*60}")
            print(f"[Entry {idx}] {topic} | answer: {seed_entry['answer'][:50]}")
            print(f"[Entry {idx}] Attempt {attempt}/{total_attempts}")
            print(f"{'='*60}")
            entities = await run_step1(seed_entry, task_dir, llm, web_tools, semaphores, config)

            # Step 2-5: Process each candidate entity sequentially
            new_pairs_count = 0

            for ent_idx, entity in enumerate(entities):
                print(f"  [Entry {idx}] Processing entity {ent_idx}/{len(entities)}: {entity['entity']}")

                # Step 2: Find conditions
                step2_result = await run_step2(
                    seed_entry, entity, ent_idx, task_dir,
                    llm, web_tools, semaphores, config,
                )

                if step2_result is None:
                    continue  # Entity discarded

                # Step 3: Generate new question
                step3_result = await run_step3(
                    seed_entry, step2_result, ent_idx, task_dir,
                    llm, semaphores, config,
                )

                if step3_result is None:
                    continue

                # Step 4: Verify generated QA pair
                step4_result = await run_step4(
                    step3_result, step2_result, ent_idx, task_dir,
                    llm, web_tools, semaphores, config,
                )

                pair_record = {
                    "problem": step3_result["new_problem"],
                    "answer": step3_result["new_answer"],
                    "problem_topic": step3_result.get("problem_topic", topic),
                    "source_seed_index": idx,
                    "entity_index": ent_idx,
                }

                if step4_result["verified"]:
                    append_jsonl(verified_path, pair_record)
                    step5_result = await run_step5(
                        step3_result, step4_result, ent_idx, task_dir,
                        llm, semaphores, config,
                    )
                    paraphrased_pair_record = {
                        **pair_record,
                        "problem": step5_result["paraphrased_problem"],
                        "ori_problem": step5_result["ori_problem"],
                    }
                    append_jsonl(paraphrased_verified_path, paraphrased_pair_record)
                    new_pairs_count += 1
                else:
                    pair_record["verification_failures"] = [
                        c for c in step4_result.get("conditions_detail", [])
                        if not c.get("verified")
                    ]
                    append_jsonl(failed_path, pair_record)

            done_marker.write_text(datetime.now().isoformat(), encoding="utf-8")
            error_path = task_dir / "error.json"
            if error_path.exists():
                error_path.unlink()
            await progress.record_complete(new_pairs_count)
            return

        except Exception as e:
            if attempt < total_attempts and _is_retryable_entry_error(e):
                print(
                    f"  [Entry {idx}] RETRYABLE FAILURE {attempt}/{total_attempts}: "
                    f"{type(e).__name__}: {e}"
                )
                await asyncio.sleep(min(2 ** attempt, 10))
                continue

            print(f"  [Entry {idx}] FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            error_data = {
                "seed_index": idx,
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
                "timestamp": datetime.now().isoformat(),
                "attempt": attempt,
                "max_attempts": total_attempts,
            }
            save_checkpoint(task_dir / "error.json", error_data)
            await progress.record_fail(idx)
            return


async def run_pipeline(config: dict, llm, web_tools) -> dict:
    """Main pipeline entry point.

    Args:
        config: Full config dict from running.yaml
        llm: LLMClient instance
        web_tools: WebTools instance

    Returns:
        Summary dict with counts.
    """
    pipeline_cfg = config.get("pipeline_config", {})

    # ── 扩大默认线程池 ──
    # 所有 LLM/Serper/Jina 调用都用 asyncio.to_thread 包装同步 SDK，
    # 共享 asyncio 默认 executor。Python 默认只有 min(32, cpu+4) 个线程，
    # 会把下方信号量（LLM=90, search=100, visit=10）实际压到 32。
    # 这里把默认 executor 替换为配置指定大小的线程池。
    max_semaphore_sum = (
        pipeline_cfg.get("MAX_LLM_CONCURRENCY", 15)
        + pipeline_cfg.get("MAX_SEARCH_CONCURRENCY", 20)
        + pipeline_cfg.get("MAX_VISIT_CONCURRENCY", 8)
    )
    thread_pool_size = int(pipeline_cfg.get("THREAD_POOL_SIZE", max_semaphore_sum))
    assert thread_pool_size >= max_semaphore_sum, (
        f"THREAD_POOL_SIZE({thread_pool_size}) 必须 >= "
        f"MAX_LLM_CONCURRENCY + MAX_SEARCH_CONCURRENCY + MAX_VISIT_CONCURRENCY "
        f"({max_semaphore_sum})，否则信号量会被线程池挤占而失效"
    )
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        concurrent.futures.ThreadPoolExecutor(
            max_workers=thread_pool_size,
            thread_name_prefix="bc-pipeline",
        )
    )
    print(f"[Pipeline] 默认线程池大小: {thread_pool_size}")

    # Load seed data
    seed_csv_path = resolve_path(pipeline_cfg["SEED_CSV"])
    if not seed_csv_path.exists():
        raise FileNotFoundError(f"Seed CSV not found: {seed_csv_path}")
    entries = _load_seed_csv(seed_csv_path)
    print(f"[Pipeline] Loaded {len(entries)} seed entries from {seed_csv_path}")

    # Prepare output directory
    output_dir = resolve_path(pipeline_cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Pipeline] Output directory: {output_dir}")

    # Create semaphores
    semaphores = {
        "search": asyncio.Semaphore(pipeline_cfg.get("MAX_SEARCH_CONCURRENCY", 20)),
        "visit": asyncio.Semaphore(pipeline_cfg.get("MAX_VISIT_CONCURRENCY", 8)),
        "llm": asyncio.Semaphore(pipeline_cfg.get("MAX_LLM_CONCURRENCY", 15)),
    }
    entry_semaphore = asyncio.Semaphore(pipeline_cfg.get("MAX_ENTRY_CONCURRENCY", 5))

    # Progress tracker
    progress = PipelineProgress(len(entries), output_dir)

    # Process entries with concurrency control
    async def _bounded_process(entry: dict):
        async with entry_semaphore:
            await process_one_entry(entry, output_dir, llm, web_tools,
                                    semaphores, config, progress)

    tasks = [_bounded_process(entry) for entry in entries]
    await asyncio.gather(*tasks)

    # Save final progress
    await progress.save()

    # Aggregate verified and failed pairs into global files
    all_verified_path = output_dir / "all_new_pairs_verified.jsonl"
    all_paraphrased_verified_path = output_dir / "all_new_pairs_verified_paraphrased.jsonl"
    all_failed_path = output_dir / "all_new_pairs_failed.jsonl"
    total_verified = 0
    total_paraphrased_verified = 0
    total_failed = 0

    with open(all_verified_path, "w", encoding="utf-8") as v_out, \
         open(all_paraphrased_verified_path, "w", encoding="utf-8") as pv_out, \
         open(all_failed_path, "w", encoding="utf-8") as f_out:
        for entry in entries:
            dir_name = f"{entry['index']:04d}_{_sanitize_dirname(entry['problem_topic'])}"
            entry_dir = output_dir / dir_name

            for src, dst, counter_name in [
                (entry_dir / "new_pairs_verified.jsonl", v_out, "verified"),
                (entry_dir / "new_pairs_verified_paraphrased.jsonl", pv_out, "paraphrased_verified"),
                (entry_dir / "new_pairs_failed.jsonl", f_out, "failed"),
            ]:
                if src.exists():
                    for line in src.read_text(encoding="utf-8").strip().splitlines():
                        if line.strip():
                            dst.write(line.strip() + "\n")
                            if counter_name == "verified":
                                total_verified += 1
                            elif counter_name == "paraphrased_verified":
                                total_paraphrased_verified += 1
                            else:
                                total_failed += 1

    print(f"\n{'='*60}")
    print(f"[Pipeline] COMPLETE")
    print(f"  Total entries: {len(entries)}")
    print(f"  Completed: {progress.completed}")
    print(f"  Skipped: {progress.skipped}")
    print(f"  Failed: {progress.failed}")
    print(f"  Verified pairs: {total_verified}")
    print(f"  Paraphrased verified pairs: {total_paraphrased_verified}")
    print(f"  Failed pairs: {total_failed}")
    print(f"  Aggregated verified: {all_verified_path}")
    print(f"  Aggregated paraphrased verified: {all_paraphrased_verified_path}")
    print(f"  Aggregated failed: {all_failed_path}")
    print(f"{'='*60}")

    return {
        "total_entries": len(entries),
        "completed": progress.completed,
        "skipped": progress.skipped,
        "failed": progress.failed,
        "verified_pairs": total_verified,
        "paraphrased_verified_pairs": total_paraphrased_verified,
        "failed_pairs": total_failed,
    }
