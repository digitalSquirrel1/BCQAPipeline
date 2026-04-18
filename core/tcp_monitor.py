# -*- coding: utf-8 -*-
"""
tcp_monitor.py — 运行期 TCP 连接状态持续监控
============================================

后台线程周期性采样本机所有 TCP 连接的状态分布（ESTABLISHED / TIME_WAIT /
CLOSE_WAIT 等），写入独立日志文件 ``output/tcp_monitor.log``。

用途：定位「LLM 批量 APIConnectionError 爆发」时的连接池/端口池变化：
  - ESTABLISHED 骤降：一批连接被对端/中间设备 RST
  - CLOSE_WAIT 骤升：httpx 池里堆积「对端已关、本地没释放」的僵尸连接
  - TIME_WAIT 快速增长：大量短连接爆发，ephemeral port 即将耗尽
  - SYN_SENT 堆积：本地发出 SYN 但收不到回复（代理/防火墙卡壳）

机制：
  - 通过 subprocess 调 ``netstat -an``，零第三方依赖
  - 用 latin-1 强制解码输出（state 名全 ASCII，不受中文 Windows locale 影响）
  - 低频后台写文件 + LLM 事件（客户端重建/熔断）同步打一行到 stdout，
    让 TCP 状态与 LLM 事件在主日志里直接时间对齐

不做：
  - 不做自动告警判定（阈值因机器负载而异，交给人看日志）
  - 不做按 remote_port 拆分（分析时用 awk/grep 即可）
"""

import subprocess
import threading
import time
from pathlib import Path

# 按「爆发时最关心」排序；其余状态合并到 Other
_PRIMARY_STATES = (
    "ESTABLISHED",
    "TIME_WAIT",
    "CLOSE_WAIT",
    "SYN_SENT",
    "SYN_RECEIVED",
    "FIN_WAIT_1",
    "FIN_WAIT_2",
    "LAST_ACK",
    "CLOSING",
)
# Windows 输出 LISTENING，Linux 输出 LISTEN；不关心服务端口
_IGNORE_STATES = {"LISTENING", "LISTEN"}


def snapshot_tcp_states() -> dict[str, int]:
    """调用 netstat -an，返回 {state: count}（不含 LISTENING）。

    返回 ``{"_error": 1}`` 表示 netstat 调用失败。
    """
    try:
        proc = subprocess.run(
            ["netstat", "-an"],
            capture_output=True,
            timeout=15,
        )
    except Exception as exc:
        return {"_error": 1, "_err_msg": type(exc).__name__}

    # state 名全 ASCII，latin-1 能无损解码任何字节流
    text = proc.stdout.decode("latin-1", errors="replace") if proc.stdout else ""
    counts: dict[str, int] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        up = line.upper()
        # Windows: "TCP " / "TCP6"；Linux: "tcp " / "tcp6"
        if not (up.startswith("TCP") or up.startswith("TCP6")):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        state = parts[-1].upper()
        if state in _IGNORE_STATES:
            continue
        # 过滤「最后一列不是 state 而是端口号」的异常行
        if not state.replace("_", "").isalpha():
            continue
        counts[state] = counts.get(state, 0) + 1
    return counts


def format_compact(counts: dict[str, int]) -> str:
    """把 counts 压缩成一行人读的字符串：ESTABLISHED=31 TIME_WAIT=0 ..."""
    if counts.get("_error"):
        return f"(netstat 调用失败: {counts.get('_err_msg', 'unknown')})"
    parts = []
    for s in _PRIMARY_STATES:
        v = counts.get(s, 0)
        if v:
            parts.append(f"{s}={v}")
    other = sum(
        v for k, v in counts.items()
        if k not in _PRIMARY_STATES and not k.startswith("_")
    )
    if other:
        parts.append(f"Other={other}")
    return " | ".join(parts) if parts else "空"


class TCPMonitor:
    """后台线程采样 TCP 状态并写文件；也支持同步快照到 stdout。"""

    def __init__(self, log_path: Path, interval_sec: float = 10.0):
        self._log_path = Path(log_path)
        self._interval = max(1.0, float(interval_sec))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def interval(self) -> float:
        return self._interval

    @property
    def log_path(self) -> Path:
        return self._log_path

    def start(self) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._log_path.exists() or self._log_path.stat().st_size == 0:
            header = "timestamp\t" + "\t".join(_PRIMARY_STATES) + "\tOther\n"
            self._log_path.write_text(header, encoding="utf-8")
        self._thread = threading.Thread(
            target=self._loop, name="tcp-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            counts = snapshot_tcp_states()
            self._write_row(counts)
            self._stop.wait(self._interval)

    def _write_row(self, counts: dict[str, int]) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        row = [ts]
        for s in _PRIMARY_STATES:
            row.append(str(counts.get(s, 0)))
        other = sum(
            v for k, v in counts.items()
            if k not in _PRIMARY_STATES and not k.startswith("_")
        )
        row.append(str(other))
        try:
            with self._log_path.open("a", encoding="utf-8") as f:
                f.write("\t".join(row) + "\n")
        except Exception as exc:
            print(f"  [TCPMonitor] 写入日志失败: {type(exc).__name__}: {exc}")

    def snapshot_to_stdout(self, reason: str = "") -> None:
        """同步采样并打印到 stdout，用于 LLM rebuild/熔断等事件的现场快照。

        与后台线程互不干扰：即使二者同时采样，也只是各自跑一次 netstat。
        """
        counts = snapshot_tcp_states()
        tag = f" {reason}" if reason else ""
        print(f"  [TCP 状态{tag}] {format_compact(counts)}")
        # 同步也写一条到日志文件，方便事后对齐（时间戳 + reason）
        self._write_row(counts)


# ── 全局单例：供 llm_client 在事件发生时调用 ──
_global_monitor: TCPMonitor | None = None


def set_global_monitor(m: TCPMonitor | None) -> None:
    global _global_monitor
    _global_monitor = m


def get_global_monitor() -> TCPMonitor | None:
    return _global_monitor
