# -*- coding: utf-8 -*-
"""
failure_monitor.py — 外部工具接口连续失败监控
==============================================

用于检测 Serper / Jina 等外部 API 是否发生连续失败。当某个工具的连续失败
计数达到阈值时，立刻抛出 ``ToolFailureFatal`` 终止整条管线。

设计要点:
  - ``ToolFailureFatal`` 继承自 ``BaseException`` 而非 ``Exception``，
    确保不会被 agent_loop / orchestrator 中的 ``except Exception`` 误吞。
  - 线程安全：``WebTools.search`` / ``read_url`` 是同步方法，通过
    ``asyncio.to_thread`` 并发调用，因此用 ``threading.Lock`` 保护计数器。
  - ``record_success`` 清零该工具计数器；``record_failure`` 自增并在达到
    阈值时抛异常。任意成功都会重置「连续失败」计数。
  - 支持 ``sub`` 子标识把同一 tool 拆成多个独立计数器（例如 LLM 有多个
    endpoint index）。同一 ``(tool, sub)`` 的成功才会清零对应计数；
    其它 sub 的成功/失败互不影响，阈值仍用 ``tool`` 级别配置。
  - 一旦进入致命状态，``ensure_alive`` 会让后续所有调用立即失败，避免在
    asyncio 取消 pending task 之前继续无效请求。
"""

import threading


class ToolFailureFatal(BaseException):
    """外部工具连续失败超过阈值时抛出的致命异常。

    继承 ``BaseException`` 是为了绕过 agent_loop 内 ``except Exception`` 的
    工具执行错误捕获逻辑，让异常能一路传播到 ``asyncio.run`` 之外。
    """
    pass


class FailureMonitor:
    """跟踪多个工具的连续失败次数，超过阈值则抛出 ``ToolFailureFatal``。"""

    def __init__(
        self,
        max_continuous_failure: int,
        per_tool_thresholds: dict[str, int] | None = None,
    ):
        if max_continuous_failure <= 0:
            raise ValueError(
                f"MAX_TOOL_CONTINUOUS_FAILURE 必须 > 0，当前值: {max_continuous_failure}"
            )
        self._max = max_continuous_failure
        self._per_tool_thresholds = dict(per_tool_thresholds or {})
        # 计数器 key = (tool_name, sub)；sub=None 表示该 tool 不拆分子计数。
        self._counters: dict[tuple[str, str | None], int] = {}
        self._fatal: bool = False
        self._fatal_reason: str = ""
        self._lock = threading.Lock()

    @property
    def max_continuous_failure(self) -> int:
        return self._max

    def threshold_for(self, tool_name: str) -> int:
        return self._per_tool_thresholds.get(tool_name, self._max)

    def ensure_alive(self) -> None:
        """在发起新调用前检查状态；若已进入致命状态则立即抛异常。"""
        if self._fatal:
            raise ToolFailureFatal(
                f"管线已进入致命状态，拒绝新的工具调用: {self._fatal_reason}"
            )

    def record_success(self, tool_name: str, sub: str | None = None) -> None:
        """调用成功：(tool_name, sub) 对应的连续失败计数清零。

        注意：只清零本 sub 自己的计数，不影响同 tool 下其它 sub 的计数。
        例如 llm idx=1 成功不会重置 llm idx=0 的累计失败数。
        """
        with self._lock:
            self._counters[(tool_name, sub)] = 0

    def record_failure(self, tool_name: str, sub: str | None = None) -> None:
        """调用失败：累加 (tool_name, sub) 的计数；达到阈值时抛 ``ToolFailureFatal``。

        阈值仍按 ``tool_name`` 级别取：任意一个 sub 的连续失败数独立触发熔断。
        """
        with self._lock:
            key = (tool_name, sub)
            n = self._counters.get(key, 0) + 1
            self._counters[key] = n
            threshold = self.threshold_for(tool_name)
            if n >= threshold:
                self._fatal = True
                sub_tag = f" [sub={sub}]" if sub is not None else ""
                self._fatal_reason = (
                    f"{tool_name}{sub_tag} 连续失败 {n} 次 "
                    f"(>= threshold={threshold})"
                )
                raise ToolFailureFatal(self._fatal_reason)
