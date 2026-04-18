# -*- coding: utf-8 -*-
"""
bc_data_pipeline — BrowseComp Data Synthesis Pipeline
=====================================================
Entry point. Loads config, initializes LLM/WebTools, runs the pipeline.

Usage:
    python main.py
    python main.py --config config/running.yaml
    python main.py --max-entry-concurrency 3 --max-llm-concurrency 10
"""

import argparse
import asyncio
import csv
import datetime
import html as _html
import json
import os
import sys
import threading
from pathlib import Path

# Ensure project root is on sys.path for imports
_PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))

from config.config_loader import load_config
from core.failure_monitor import FailureMonitor, ToolFailureFatal
from core.llm_client import LLMClient
from core.web_tools import WebTools
from pipeline.orchestrator import run_pipeline


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="BrowseComp Data Synthesis Pipeline",
    )
    p.add_argument("--config", type=str, default=None,
                   help="Path to YAML config file (default: config/running.yaml)")
    p.add_argument("--seed-csv", type=str, default=None,
                   help="Override SEED_CSV path")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Override OUTPUT_DIR path")
    p.add_argument("--max-entry-concurrency", type=int, default=None,
                   help="Override MAX_ENTRY_CONCURRENCY")
    p.add_argument("--max-llm-concurrency", type=int, default=None,
                   help="Override MAX_LLM_CONCURRENCY")
    p.add_argument("--max-search-concurrency", type=int, default=None,
                   help="Override MAX_SEARCH_CONCURRENCY")
    p.add_argument("--max-visit-concurrency", type=int, default=None,
                   help="Override MAX_VISIT_CONCURRENCY")
    return p


def _apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply CLI argument overrides to config. YAML values take priority
    over argparse defaults, but explicit CLI flags override YAML."""
    pc = config.setdefault("pipeline_config", {})

    if args.seed_csv is not None:
        pc["SEED_CSV"] = args.seed_csv
    if args.output_dir is not None:
        pc["OUTPUT_DIR"] = args.output_dir
    if args.max_entry_concurrency is not None:
        pc["MAX_ENTRY_CONCURRENCY"] = args.max_entry_concurrency
    if args.max_llm_concurrency is not None:
        pc["MAX_LLM_CONCURRENCY"] = args.max_llm_concurrency
    if args.max_search_concurrency is not None:
        pc["MAX_SEARCH_CONCURRENCY"] = args.max_search_concurrency
    if args.max_visit_concurrency is not None:
        pc["MAX_VISIT_CONCURRENCY"] = args.max_visit_concurrency

    return config


# ─── 进度追踪 ─────────────────────────────────────────────────────────────────

def _count_entry_entities(entry_dir: Path) -> tuple[int, int]:
    """Return per-entry entity progress as (completed_entities, total_entities).

    Entity completion is inferred only from per-entity step artifacts:
      - `step5_{i:02d}.json` exists
      - or `step4_{i:02d}.json` exists with `verified == False`
      - or `step2_{i:02d}.json` exists with `is_valid == False`

    `done.marker` is intentionally not used here because it is an entry-level
    marker and top-up logic may temporarily remove/recreate it.
    """
    step1_path = entry_dir / "step1_entities.json"
    if not step1_path.exists():
        return 0, 0
    try:
        entities = json.loads(step1_path.read_text(encoding="utf-8")).get("entities", [])
        total = len(entities)
    except Exception:
        return 0, 0
    if total == 0:
        return 0, 0

    completed = 0
    for i in range(total):
        if (entry_dir / f"step5_{i:02d}.json").exists():
            completed += 1
            continue
        step4_path = entry_dir / f"step4_{i:02d}.json"
        if step4_path.exists():
            try:
                step4_data = json.loads(step4_path.read_text(encoding="utf-8"))
                if not step4_data.get("verified", False):
                    completed += 1
                    continue
            except Exception:
                pass
        s2_path = entry_dir / f"step2_{i:02d}.json"
        if s2_path.exists():
            try:
                s2 = json.loads(s2_path.read_text(encoding="utf-8"))
                if not s2.get("is_valid", True):
                    completed += 1
            except Exception:
                pass
    return completed, total


def _count_completed(output_dir: Path) -> tuple[int, int, int, int, int]:
    """统计 output_dir 下的:
      completed_entries, verified_pairs, completed_entities, total_entities, failed_entries

    失败判定: error.json 存在 且 done.marker 不存在（后者优先，兼容重跑成功的情况）。
    """
    completed = 0
    failed = 0
    verified_pairs = 0
    completed_entities = 0
    total_entities = 0
    if not output_dir.exists():
        return 0, 0, 0, 0, 0
    for entry_dir in output_dir.iterdir():
        if not entry_dir.is_dir() or entry_dir.name.startswith("_"):
            continue
        done_exists = (entry_dir / "done.marker").exists()
        err_exists = (entry_dir / "error.json").exists()
        if done_exists:
            completed += 1
        elif err_exists:
            failed += 1
        ce, te = _count_entry_entities(entry_dir)
        completed_entities += ce
        total_entities += te
        verified_path = entry_dir / "new_pairs_verified_paraphrased.jsonl"
        if verified_path.exists():
            try:
                text = verified_path.read_text(encoding="utf-8").strip()
                verified_pairs += len([l for l in text.splitlines() if l.strip()])
            except Exception:
                pass
    return completed, verified_pairs, completed_entities, total_entities, failed


_STEP_PATTERNS = [
    ("step1", "step1_find_entities"),
    ("step2", "step2_find_conditions"),
    ("step3", "step3_generate_question"),
    ("step4", "step4_verify"),
    ("step5", "step5_paraphrase"),
]


def _infer_failed_step(traceback_str: str, entry_dir: Path) -> str:
    """从 traceback 推断失败发生的 step；兜底用 step 文件存在性猜测。"""
    if traceback_str:
        # 取 traceback 中最后一次出现的 stepN_* 模块名作为失败点
        last_step = ""
        for name, pattern in _STEP_PATTERNS:
            # rfind 支持大小写，但这里文件名都是小写 ASCII
            if pattern in traceback_str:
                last_step = name
        if last_step:
            return last_step
    # 兜底: 根据已存在的 step 文件猜
    if not (entry_dir / "step1_entities.json").exists():
        return "step1"
    # 查找最大的 stepN_ii 前缀
    latest = "step1"
    for f in entry_dir.iterdir():
        name = f.name
        if name.startswith("step5_"):
            latest = "step5"
        elif name.startswith("step4_") and latest != "step5":
            latest = "step4"
        elif name.startswith("step3_") and latest not in ("step4", "step5"):
            latest = "step3"
        elif name.startswith("step2_") and latest not in ("step3", "step4", "step5"):
            latest = "step2"
    return latest


def _collect_failures(output_dir: Path) -> list[dict]:
    """遍历所有 entry 目录，收集失败信息（未完成且有 error.json）。"""
    failures: list[dict] = []
    if not output_dir.exists():
        return failures
    for entry_dir in sorted(output_dir.iterdir()):
        if not entry_dir.is_dir() or entry_dir.name.startswith("_"):
            continue
        if (entry_dir / "done.marker").exists():
            continue
        err_path = entry_dir / "error.json"
        if not err_path.exists():
            continue
        try:
            data = json.loads(err_path.read_text(encoding="utf-8"))
        except Exception as e:
            failures.append({
                "dir_name": entry_dir.name,
                "seed_index": -1,
                "failed_step": "unknown",
                "error": f"<error.json 解析失败: {e}>",
                "timestamp": "",
            })
            continue
        failures.append({
            "dir_name": entry_dir.name,
            "seed_index": data.get("seed_index", -1),
            "failed_step": _infer_failed_step(data.get("traceback", ""), entry_dir),
            "error": (data.get("error") or "").strip(),
            "timestamp": data.get("timestamp", ""),
        })
    failures.sort(key=lambda x: x.get("seed_index", -1))
    return failures


def _draw_progress_chart(
    jsonl_path: Path,
    chart_path: Path,
    total_tasks: int,
    failures: list[dict] | None = None,
) -> None:
    """读取 jsonl 记录，生成自包含 HTML 进度页面（Chart.js CDN）。"""
    if not jsonl_path.exists():
        return

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if len(records) < 2:
        return

    timestamps = [r["timestamp"] for r in records]
    completed_list = [r["completed"] for r in records]
    ratios = [r["ratio"] for r in records]
    verified_list = [r.get("verified_pairs", 0) for r in records]
    entity_completed_list = [r.get("completed_entities", 0) for r in records]
    entity_total_list = [r.get("total_entities", 0) for r in records]
    entity_ratios = [r.get("entity_ratio", 0) for r in records]
    failed_list = [r.get("failed", 0) for r in records]
    failed_ratios = [r.get("failed_ratio", 0) for r in records]
    failures = failures or []

    # ── 统计信息 ──
    ts_objs = [datetime.datetime.fromisoformat(t) for t in timestamps]
    now = ts_objs[-1]
    total_elapsed_min = (now - ts_objs[0]).total_seconds() / 60

    # 近 20min 平均速度
    window_start = now - datetime.timedelta(minutes=20)
    window = [(t, c) for t, c in zip(ts_objs, completed_list) if t >= window_start]
    if len(window) >= 2:
        delta_tasks = window[-1][1] - window[0][1]
        delta_min = (window[-1][0] - window[0][0]).total_seconds() / 60
        avg_speed_20m = delta_tasks / delta_min if delta_min > 0 else 0
    else:
        avg_speed_20m = 0

    # 全程平均速度
    if total_elapsed_min > 0 and completed_list[-1] > completed_list[0]:
        avg_speed_all = (completed_list[-1] - completed_list[0]) / total_elapsed_min
    else:
        avg_speed_all = 0

    # 预计剩余时间
    remaining = total_tasks - completed_list[-1]
    if avg_speed_20m > 0:
        eta_min = remaining / avg_speed_20m
        eta_str = f"{int(eta_min // 60)}h {int(eta_min % 60)}m" if eta_min >= 60 else f"{int(eta_min)}m"
    else:
        eta_str = "N/A"

    # 短格式时间标签
    labels = [datetime.datetime.fromisoformat(t).strftime("%H:%M") for t in timestamps]

    # 每个采样间隔内完成的任务数（瞬时速度）
    speed_list = [0] + [
        max(completed_list[i] - completed_list[i - 1], 0)
        for i in range(1, len(completed_list))
    ]

    # ── 失败详情表格 HTML ──
    _step_color = {
        "step1": "#ff9800",
        "step2": "#ff6d01",
        "step3": "#e8453c",
        "step4": "#b71c1c",
        "unknown": "#888",
    }
    if failures:
        _rows = []
        for f in failures:
            step = f.get("failed_step", "unknown")
            color = _step_color.get(step, "#888")
            ts_short = (f.get("timestamp") or "")[:19].replace("T", " ")
            err_raw = f.get("error", "") or ""
            err_first = err_raw.split("\n", 1)[0]
            err_full = _html.escape(err_raw)
            err_short = _html.escape(err_first[:180] + ("…" if len(err_first) > 180 else ""))
            dir_name = _html.escape(f.get("dir_name", ""))
            _rows.append(
                f'<tr>'
                f'<td>{f.get("seed_index", -1)}</td>'
                f'<td>{dir_name}</td>'
                f'<td><span class="step-badge" style="background:{color}">{step}</span></td>'
                f'<td><details><summary>{err_short}</summary>'
                f'<pre>{err_full}</pre></details></td>'
                f'<td>{_html.escape(ts_short)}</td>'
                f'</tr>'
            )
        _rows_html = "\n".join(_rows)
        failures_table_html = (
            '<div class="chart-container">'
            f'<h3 style="margin-top:0">失败 Entry 详情（共 {len(failures)} 条）</h3>'
            '<table class="fail-table">'
            '<thead><tr>'
            '<th>seed_index</th><th>目录</th><th>失败步骤</th>'
            '<th>错误信息（点击展开完整）</th><th>时间</th>'
            '</tr></thead>'
            f'<tbody>{_rows_html}</tbody></table></div>'
        )
    else:
        failures_table_html = (
            '<div class="chart-container">'
            '<h3 style="margin-top:0">失败 Entry 详情</h3>'
            '<div style="color:#888">目前没有失败的 entry。</div></div>'
        )

    html = f"""\
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="120">
<title>进度追踪 — BrowseComp Pipeline</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  body {{ font-family: "Microsoft YaHei", "SimHei", sans-serif; margin: 20px; background: #f7f8fa; }}
  .stats {{ display: flex; gap: 24px; flex-wrap: wrap; margin-bottom: 20px; }}
  .stat-card {{ background: #fff; border-radius: 8px; padding: 16px 24px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); min-width: 160px; }}
  .stat-card .label {{ color: #888; font-size: 13px; margin-bottom: 4px; }}
  .stat-card .value {{ font-size: 24px; font-weight: bold; color: #333; }}
  .stat-card .value.highlight {{ color: #1a73e8; }}
  .chart-container {{ background: #fff; border-radius: 8px; padding: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); margin-bottom: 20px; }}
  h2 {{ margin-top: 0; color: #333; }}
  .footer {{ margin-top: 12px; color: #aaa; font-size: 12px; }}
  table.fail-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  table.fail-table th, table.fail-table td {{ border: 1px solid #eee; padding: 6px 8px; vertical-align: top; text-align: left; }}
  table.fail-table th {{ background: #fafafa; color: #555; }}
  table.fail-table tr:nth-child(even) {{ background: #fcfcfd; }}
  table.fail-table details pre {{ white-space: pre-wrap; word-break: break-word; background: #f7f8fa; padding: 8px; border-radius: 4px; margin-top: 6px; max-height: 320px; overflow: auto; font-size: 12px; }}
  table.fail-table summary {{ cursor: pointer; }}
  .step-badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; color: #fff; font-size: 12px; font-weight: bold; }}
</style>
</head>
<body>
<h2>进度追踪 — BrowseComp Data Pipeline</h2>
<div class="stats">
  <div class="stat-card">
    <div class="label">已完成 / 总数</div>
    <div class="value highlight">{completed_list[-1]} / {total_tasks}</div>
  </div>
  <div class="stat-card">
    <div class="label">完成比例</div>
    <div class="value">{ratios[-1]:.1%}</div>
  </div>
  <div class="stat-card">
    <div class="label">已失败 Entry</div>
    <div class="value" style="color:#e8453c">{failed_list[-1]}</div>
  </div>
  <div class="stat-card">
    <div class="label">失败比例</div>
    <div class="value" style="color:#e8453c">{failed_ratios[-1]:.1%}</div>
  </div>
  <div class="stat-card">
    <div class="label">已验证 Pairs</div>
    <div class="value highlight">{verified_list[-1]}</div>
  </div>
  <div class="stat-card">
    <div class="label">已完成 Entities</div>
    <div class="value">{entity_completed_list[-1]} / {entity_total_list[-1]}</div>
  </div>
  <div class="stat-card">
    <div class="label">Entity 完成比例</div>
    <div class="value">{entity_ratios[-1]:.1%}</div>
  </div>
  <div class="stat-card">
    <div class="label">近 20min 平均速度</div>
    <div class="value">{avg_speed_20m:.2f} <span style="font-size:14px">entry/分钟</span></div>
  </div>
  <div class="stat-card">
    <div class="label">全程平均速度</div>
    <div class="value">{avg_speed_all:.2f} <span style="font-size:14px">entry/分钟</span></div>
  </div>
  <div class="stat-card">
    <div class="label">已运行</div>
    <div class="value">{int(total_elapsed_min // 60)}h {int(total_elapsed_min % 60)}m</div>
  </div>
  <div class="stat-card">
    <div class="label">预计剩余 (按近20min速度)</div>
    <div class="value">{eta_str}</div>
  </div>
</div>
<div class="chart-container">
  <canvas id="progressChart"></canvas>
</div>
<div class="chart-container">
  <canvas id="speedChart"></canvas>
</div>
<div class="chart-container">
  <canvas id="pairsChart"></canvas>
</div>
<div class="chart-container">
  <canvas id="entityChart"></canvas>
</div>
{failures_table_html}
<div class="footer">最后更新: {now.strftime("%Y-%m-%d %H:%M:%S")} · 页面每 2 分钟自动刷新</div>
<script>
const ctx = document.getElementById("progressChart").getContext("2d");
new Chart(ctx, {{
  type: "line",
  data: {{
    labels: {json.dumps(labels)},
    datasets: [
      {{
        label: "累计完成 Entry 数",
        data: {json.dumps(completed_list)},
        borderColor: "#1a73e8",
        backgroundColor: "rgba(26,115,232,0.08)",
        fill: true,
        yAxisID: "y",
        tension: 0.2,
        pointRadius: 2,
      }},
      {{
        label: "累计失败 Entry 数",
        data: {json.dumps(failed_list)},
        borderColor: "#ff6d01",
        backgroundColor: "rgba(255,109,1,0.15)",
        fill: true,
        yAxisID: "y",
        tension: 0.2,
        pointRadius: 2,
      }},
      {{
        label: "完成比例",
        data: {json.dumps(ratios)},
        borderColor: "#1a73e8",
        borderDash: [6, 3],
        fill: false,
        yAxisID: "y1",
        tension: 0.2,
        pointRadius: 0,
      }},
      {{
        label: "失败比例",
        data: {json.dumps(failed_ratios)},
        borderColor: "#e8453c",
        borderDash: [2, 3],
        fill: false,
        yAxisID: "y1",
        tension: 0.2,
        pointRadius: 0,
      }}
    ]
  }},
  options: {{
    responsive: true,
    interaction: {{ mode: "index", intersect: false }},
    plugins: {{
      title: {{
        display: true,
        text: "近20min平均速度: {avg_speed_20m:.2f} entry/分钟",
        font: {{ size: 14 }}
      }}
    }},
    scales: {{
      x: {{ title: {{ display: true, text: "时间" }} }},
      y: {{
        type: "linear",
        position: "left",
        title: {{ display: true, text: "累计 Entry 数 (完成 / 失败)" }},
      }},
      y1: {{
        type: "linear",
        position: "right",
        title: {{ display: true, text: "比例" }},
        min: 0, max: {min(max(ratios[-1], failed_ratios[-1]) + 0.1, 1)},
        grid: {{ drawOnChartArea: false }},
      }}
    }}
  }}
}});

const ctx2 = document.getElementById("speedChart").getContext("2d");
new Chart(ctx2, {{
  type: "bar",
  data: {{
    labels: {json.dumps(labels)},
    datasets: [{{
      label: "每采样间隔完成 Entry 数",
      data: {json.dumps(speed_list)},
      backgroundColor: "rgba(52,168,83,0.5)",
      borderColor: "#34a853",
      borderWidth: 1,
    }}]
  }},
  options: {{
    responsive: true,
    interaction: {{ mode: "index", intersect: false }},
    plugins: {{
      title: {{
        display: true,
        text: "瞬时速度（每采样间隔完成的 Entry 数）",
        font: {{ size: 14 }}
      }}
    }},
    scales: {{
      x: {{ title: {{ display: true, text: "时间" }} }},
      y: {{
        type: "linear",
        title: {{ display: true, text: "完成 Entry 数" }},
        beginAtZero: true,
      }}
    }}
  }}
}});

const ctx3 = document.getElementById("pairsChart").getContext("2d");
new Chart(ctx3, {{
  type: "line",
  data: {{
    labels: {json.dumps(labels)},
    datasets: [{{
      label: "累计已验证 Pairs",
      data: {json.dumps(verified_list)},
      borderColor: "#ff6d01",
      backgroundColor: "rgba(255,109,1,0.08)",
      fill: true,
      tension: 0.2,
      pointRadius: 2,
    }}]
  }},
  options: {{
    responsive: true,
    plugins: {{
      title: {{
        display: true,
        text: "已验证 QA Pairs 累计数量",
        font: {{ size: 14 }}
      }}
    }},
    scales: {{
      x: {{ title: {{ display: true, text: "时间" }} }},
      y: {{
        type: "linear",
        title: {{ display: true, text: "已验证 Pairs" }},
        beginAtZero: true,
      }}
    }}
  }}
}});

const ctx4 = document.getElementById("entityChart").getContext("2d");
new Chart(ctx4, {{
  type: "line",
  data: {{
    labels: {json.dumps(labels)},
    datasets: [
      {{
        label: "累计完成 Entity 数",
        data: {json.dumps(entity_completed_list)},
        borderColor: "#9c27b0",
        backgroundColor: "rgba(156,39,176,0.08)",
        fill: true,
        yAxisID: "y",
        tension: 0.2,
        pointRadius: 2,
      }},
      {{
        label: "Entity 完成比例",
        data: {json.dumps(entity_ratios)},
        borderColor: "#e8453c",
        borderDash: [6, 3],
        fill: false,
        yAxisID: "y1",
        tension: 0.2,
        pointRadius: 0,
      }}
    ]
  }},
  options: {{
    responsive: true,
    interaction: {{ mode: "index", intersect: false }},
    plugins: {{
      title: {{
        display: true,
        text: "Entity 级别进度 (total_entities 随 step1 完成动态增长)",
        font: {{ size: 14 }}
      }}
    }},
    scales: {{
      x: {{ title: {{ display: true, text: "时间" }} }},
      y: {{
        type: "linear",
        position: "left",
        title: {{ display: true, text: "累计完成 Entity 数" }},
      }},
      y1: {{
        type: "linear",
        position: "right",
        title: {{ display: true, text: "Entity 完成比例" }},
        min: {entity_ratios[0]}, max: {min(entity_ratios[-1] + 0.1, 1)},
        grid: {{ drawOnChartArea: false }},
      }}
    }}
  }}
}});
</script>
</body>
</html>"""

    chart_path.write_text(html, encoding="utf-8")
    print(f"  [进度] 图表已保存: {chart_path}")


def _progress_tracker_loop(
    output_dir: Path,
    total_tasks: int,
    stop_event: threading.Event,
    snapshot_interval: int,
    chart_interval: int,
) -> None:
    """进度追踪守护线程：定时记录进度到 jsonl，定时画图。"""
    jsonl_path = output_dir / "_progress_tracker.jsonl"
    chart_path = output_dir / "_progress_chart.html"
    start_time = datetime.datetime.now()
    ticks_per_chart = chart_interval // snapshot_interval
    tick = 0

    def _snapshot():
        now = datetime.datetime.now()
        completed, verified_pairs, completed_entities, total_entities, failed = _count_completed(output_dir)
        ratio = completed / total_tasks if total_tasks > 0 else 0
        failed_ratio = failed / total_tasks if total_tasks > 0 else 0
        entity_ratio = completed_entities / total_entities if total_entities > 0 else 0
        elapsed = (now - start_time).total_seconds()
        record = {
            "timestamp": now.isoformat(),
            "elapsed_seconds": round(elapsed),
            "completed": completed,
            "failed": failed,
            "total": total_tasks,
            "ratio": round(ratio, 4),
            "failed_ratio": round(failed_ratio, 4),
            "verified_pairs": verified_pairs,
            "completed_entities": completed_entities,
            "total_entities": total_entities,
            "entity_ratio": round(entity_ratio, 4),
        }
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  [进度] {now.strftime('%H:%M:%S')} — entries {completed}/{total_tasks} ({ratio:.1%}) | 失败 {failed} ({failed_ratio:.1%}) | entities {completed_entities}/{total_entities} ({entity_ratio:.1%}) | 已验证 pairs: {verified_pairs}")

    # 初始快照
    _snapshot()

    while not stop_event.wait(snapshot_interval):
        tick += 1
        _snapshot()
        if tick % ticks_per_chart == 0:
            _draw_progress_chart(jsonl_path, chart_path, total_tasks, _collect_failures(output_dir))

    # 结束时最终快照 + 画图
    _snapshot()
    _draw_progress_chart(jsonl_path, chart_path, total_tasks, _collect_failures(output_dir))


def _count_seed_csv_rows(csv_path: Path) -> int:
    """快速计算 seed CSV 的行数（不含表头）。"""
    count = 0
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for _ in reader:
            count += 1
    return count


def main():
    # Windows UTF-8 support
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = _build_argparser()
    args = parser.parse_args()

    # Set config path via env if provided
    if args.config:
        os.environ["BC_PIPELINE_CONFIG_PATH"] = args.config

    config = load_config()
    config = _apply_overrides(config, args)

    # Initialize LLM client
    api_cfg = config.get("api_config", {})
    pipeline_cfg = config.get("pipeline_config", {})
    max_tool_continuous_failure = int(
        pipeline_cfg.get("MAX_TOOL_CONTINUOUS_FAILURE", 20)
    )
    max_llm_continuous_failure = int(
        pipeline_cfg.get("MAX_LLM_CONTINUOUS_FAILURE", 30)
    )
    failure_monitor = FailureMonitor(
        max_continuous_failure=max_tool_continuous_failure,
        per_tool_thresholds={"llm": max_llm_continuous_failure},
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

    # Initialize web tools with failure monitor
    web_cfg = config.get("web_tools_config", {})
    web_tools = WebTools(
        serper_key=web_cfg.get("SERPER_KEY"),
        jina_key=web_cfg.get("JINA_KEY"),
        llm_api_key=api_cfg.get("LLM_API_KEY"),
        llm_base_url=api_cfg.get("LLM_BASE_URL"),
        failure_monitor=failure_monitor,
    )
    print(f"[Main] Serper/Jina 连续失败阈值: {max_tool_continuous_failure}")
    print(f"[Main] LLM 连续失败阈值: {max_llm_continuous_failure}")
    print(f"[Main] LLM API 最大重试次数: {llm.api_max_retries}")
    print(
        f"[Main] LLM 连接池中毒保护: 连续 "
        f"{pipeline_cfg.get('LLM_RECREATE_ON_CONN_ERRORS', 5)} 次 APIConnectionError 后重建客户端"
    )
    print(
        f"[Main] LLM 熔断器: 窗口 {pipeline_cfg.get('LLM_CB_WINDOW_SEC', 60)}s "
        f"| 错误率阈值 {pipeline_cfg.get('LLM_CB_ERROR_RATE', 0.5)} "
        f"| 最少 {pipeline_cfg.get('LLM_CB_MIN_CALLS', 20)} 次 "
        f"| 冷却 {pipeline_cfg.get('LLM_CB_COOLDOWN_SEC', 90)}s"
    )
    print(f"[Main] WebTools 模式: {'yibuapi 代理' if web_tools.proxy_mode else '直连'}")

    print(f"[Main] Model: {api_cfg.get('LLM_MODEL')}")
    print(f"[Main] Backend: {api_cfg.get('LLM_BACKEND')}")
    print(f"[Main] Base URL: {api_cfg.get('LLM_BASE_URL')}")

    # ── 进度追踪配置 ──
    snapshot_interval = int(pipeline_cfg.get("PROGRESS_SNAPSHOT_INTERVAL", 60))
    chart_interval = int(pipeline_cfg.get("PROGRESS_CHART_INTERVAL", 300))
    assert chart_interval % snapshot_interval == 0, (
        f"PROGRESS_CHART_INTERVAL({chart_interval}) 必须能被 "
        f"PROGRESS_SNAPSHOT_INTERVAL({snapshot_interval}) 整除"
    )

    # 计算总任务数 & 输出目录
    from config.config_loader import resolve_path
    seed_csv_path = resolve_path(pipeline_cfg["SEED_CSV"])
    total_tasks = _count_seed_csv_rows(seed_csv_path)
    output_dir = resolve_path(pipeline_cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Main] 进度追踪: 快照间隔 {snapshot_interval}s, 图表间隔 {chart_interval}s")
    print(f"[Main] 总任务数: {total_tasks}")

    # ── 启动 TCP 状态监控（用于事后对齐 LLM 爆发时间点的连接池变化） ──
    tcp_monitor = None
    if bool(pipeline_cfg.get("TCP_MONITOR_ENABLED", True)):
        from core.tcp_monitor import TCPMonitor, set_global_monitor
        tcp_monitor = TCPMonitor(
            log_path=output_dir / "tcp_monitor.log",
            interval_sec=float(pipeline_cfg.get("TCP_MONITOR_INTERVAL_SEC", 10)),
        )
        tcp_monitor.start()
        set_global_monitor(tcp_monitor)
        print(
            f"[Main] TCP 状态监控已启动: {tcp_monitor.log_path} "
            f"(每 {tcp_monitor.interval:.0f}s 采样一次)"
        )

    # ── 启动进度追踪线程 ──
    stop_tracker = threading.Event()
    tracker_thread = threading.Thread(
        target=_progress_tracker_loop,
        args=(output_dir, total_tasks, stop_tracker,
              snapshot_interval, chart_interval),
        daemon=True,
    )
    tracker_thread.start()

    # Run pipeline
    fatal_exc: ToolFailureFatal | None = None
    try:
        asyncio.run(run_pipeline(config, llm, web_tools))
    except ToolFailureFatal as e:
        fatal_exc = e
        # BaseException 子类，这里显式接住：打印致命信息，让 finally 完成清理后再 sys.exit(1)
        print(f"\n{'='*60}", file=sys.stderr)
        print(f"[FATAL] 外部工具连续失败，终止整个管线", file=sys.stderr)
        print(f"[FATAL] 原因: {e}", file=sys.stderr)
        print(f"[FATAL] 请检查 API Key / 网络连通性 / 外部服务状态", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)
    finally:
        # ── 停止进度追踪 ──
        stop_tracker.set()
        tracker_thread.join(timeout=5)
        # ── 停止 TCP 状态监控 ──
        if tcp_monitor is not None:
            tcp_monitor.stop()

    if fatal_exc is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
