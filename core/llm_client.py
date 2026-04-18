# -*- coding: utf-8 -*-
"""
LLM client wrapper - OpenAI-compatible / Anthropic SDK dual backend.

Self-contained module: retry logic, timeout control, JSON generation
all live here. No external shared module dependency.
"""

import json
import os
import random
import re
import ssl
import asyncio
import threading
import time
from collections import deque

import httpx
from openai import OpenAI, AsyncOpenAI, BadRequestError, APIConnectionError

from core.failure_monitor import FailureMonitor
from core.json_utils import strip_json_fence, clean_json

# Disable SSL verification globally for proxy/relay endpoints
ssl._create_default_https_context = ssl._create_unverified_context


class LLMClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        backend: str = "openai",
        proxy: str | None = None,
        api_max_retries: int = 3,
        http_max_connections: int = 100,
        http_max_keepalive_connections: int = 100,
        failure_monitor: FailureMonitor | None = None,
        recreate_on_conn_errors: int = 5,
        rebuild_min_interval_sec: float = 15.0,
        cb_window_sec: float = 60.0,
        cb_error_rate: float = 0.5,
        cb_min_calls: int = 20,
        cb_cooldown_sec: float = 90.0,
    ):
        self.model = model
        self.backend = backend
        self.api_max_retries = api_max_retries
        self.failure_monitor = failure_monitor
        self._api_key = api_key
        self._base_url = base_url
        self._proxy = proxy
        self._http_limits = httpx.Limits(
            max_connections=int(http_max_connections),
            max_keepalive_connections=int(http_max_keepalive_connections),
        )

        # ── 连接池中毒保护：累计连续 APIConnectionError 达阈值后重建 client ──
        # 并发很高时，多个线程可能几乎同时越过阈值而各自触发重建。用
        # _last_rebuild_at + _rebuild_min_interval_sec 合并这段时间内的
        # 重复触发，避免「连续 APIConnectionError 3/4/5/.../20 次触发重建」
        # 的重建风暴日志。
        self._recreate_on_conn_errors = int(recreate_on_conn_errors)
        self._rebuild_min_interval_sec = float(rebuild_min_interval_sec)
        self._conn_err_count = 0
        self._last_rebuild_at: float = 0.0
        self._client_lock = threading.Lock()
        self._async_client_lock = asyncio.Lock()

        # ── 熔断器：全局错误率统计 + 冷却窗口 ──
        self._cb_window_sec = float(cb_window_sec)
        self._cb_error_rate = float(cb_error_rate)
        self._cb_min_calls = int(cb_min_calls)
        self._cb_cooldown_sec = float(cb_cooldown_sec)
        self._cb_events: deque[tuple[float, bool]] = deque()  # (ts, is_error)
        self._cb_open_until: float = 0.0
        self._cb_lock = threading.Lock()

        if backend == "anthropic":
            import anthropic

            self._ant = anthropic.Anthropic(
                api_key=api_key or os.getenv("ANTHROPIC_API_KEY", ""),
                timeout=60.0,
            )
            self._ant_async = anthropic.AsyncAnthropic(
                api_key=api_key or os.getenv("ANTHROPIC_API_KEY", ""),
                timeout=60.0,
            )
            self._oai = None
            self._oai_async = None
        else:
            self._ant = None
            self._ant_async = None
            self._oai = self._build_oai_client()
            self._oai_async = self._build_oai_async_client()

    def _build_oai_client(self) -> OpenAI:
        """构造一个全新的 OpenAI client（含独立 httpx.Client）。"""
        return OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=60.0,
            http_client=httpx.Client(
                verify=False,
                proxy=self._proxy or None,
                timeout=60,
                limits=self._http_limits,
            ),
        )

    def _build_oai_async_client(self) -> AsyncOpenAI:
        """Build a fresh async OpenAI client with its own httpx.AsyncClient."""
        return AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=60.0,
            http_client=httpx.AsyncClient(
                verify=False,
                proxy=self._proxy or None,
                timeout=60,
                limits=self._http_limits,
            ),
        )

    def _rebuild_oai_client(self) -> None:
        """连续连接错误达阈值时重建 OpenAI client，清空中毒的 keep-alive 连接池。

        当代理/防火墙/中间设备瞬间 RST 掉一批 TCP 连接后，httpx 连接池里会残留
        「本地以为还活着、对端已单方面关闭」的僵尸连接。后续调用优先复用它们会
        持续失败。此方法强制替换 client 实例，迫使所有后续请求重新三次握手。
        """
        with self._client_lock:
            now = time.time()
            if now - self._last_rebuild_at < self._rebuild_min_interval_sec:
                # 最近刚重建过，合并本次重复触发
                self._conn_err_count = 0
                return
            old = self._oai
            try:
                new_client = self._build_oai_client()
            except Exception as exc:
                print(
                    f"  [LLM] 重建客户端失败，保持旧实例: "
                    f"{type(exc).__name__}: {exc}"
                )
                return
            self._oai = new_client
            self._conn_err_count = 0
            self._last_rebuild_at = now
        try:
            old.close()  # 锁外关闭，避免 close 阻塞其它调用
        except Exception:
            pass
        print(
            f"  [LLM] 已重建客户端 (url={self._base_url})，"
            f"清空可能中毒的 keep-alive 连接池"
        )
        self._event_tcp_snapshot("rebuild")

    async def _rebuild_oai_async_client(self) -> None:
        """Rebuild the async OpenAI client."""
        async with self._async_client_lock:
            now = time.time()
            if now - self._last_rebuild_at < self._rebuild_min_interval_sec:
                self._conn_err_count = 0
                return
            old = self._oai_async
            try:
                new_client = self._build_oai_async_client()
            except Exception as exc:
                print(f"  [LLM] Async rebuild failed: {type(exc).__name__}: {exc}")
                return
            self._oai_async = new_client
            self._conn_err_count = 0
            self._last_rebuild_at = now
        try:
            if old is not None:
                await old.close()
        except Exception:
            pass
        print(f"  [LLM] Async client rebuilt (url={self._base_url})")
        self._event_tcp_snapshot("rebuild-async")

    def _cb_record(self, is_error: bool) -> None:
        """记录一次 LLM 调用的成败；滑动窗口内错误率过阈值则触发全局熔断。"""
        if self._cb_cooldown_sec <= 0 or self._cb_error_rate <= 0:
            return
        now = time.time()
        trip_reason: str | None = None
        with self._cb_lock:
            self._cb_events.append((now, is_error))
            cutoff = now - self._cb_window_sec
            while self._cb_events and self._cb_events[0][0] < cutoff:
                self._cb_events.popleft()
            # 已在熔断中 / 样本不足：不触发，但记录已写入
            if now >= self._cb_open_until and len(self._cb_events) >= self._cb_min_calls:
                err = sum(1 for _, e in self._cb_events if e)
                rate = err / len(self._cb_events)
                if rate >= self._cb_error_rate:
                    self._cb_open_until = now + self._cb_cooldown_sec
                    self._cb_events.clear()
                    print(
                        f"  [LLM 熔断] 最近 {self._cb_window_sec:.0f}s 内 LLM 错误率 "
                        f"{rate:.1%} (>= {self._cb_error_rate:.1%})，"
                        f"全局暂停 LLM 调用 {self._cb_cooldown_sec:.0f}s"
                    )
                    trip_reason = f"CB tripped rate={rate:.1%}"
        # 锁外做 TCP 快照，避免阻塞其它并发调用
        if trip_reason is not None:
            self._event_tcp_snapshot(trip_reason)

    def _cb_wait_if_open(self) -> None:
        """若熔断开启，阻塞到冷却结束再返回。加抖动避免线程同时醒来。"""
        while True:
            with self._cb_lock:
                remaining = self._cb_open_until - time.time()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 2.0) + random.uniform(0, 0.5))

    async def _cb_wait_if_open_async(self) -> None:
        """Async wait when the circuit breaker is open."""
        while True:
            with self._cb_lock:
                remaining = self._cb_open_until - time.time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining, 2.0) + random.uniform(0, 0.5))

    def _event_tcp_snapshot(self, reason: str) -> None:
        """客户端重建 / 熔断触发时，打一行当前 TCP 状态到 stdout 以便事件对齐。

        TCPMonitor 可能未启动（配置关闭或导入失败）；静默跳过。
        """
        try:
            from core.tcp_monitor import get_global_monitor
            mon = get_global_monitor()
            if mon is not None:
                mon.snapshot_to_stdout(reason=reason)
        except Exception:
            pass

    def chat(
        self,
        messages: list,
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int = 16384,
    ) -> str:
        """Synchronous chat call with built-in retry."""
        if self.failure_monitor is not None:
            self.failure_monitor.ensure_alive()
        # 熔断器：若全局错误率过高，阻塞到冷却结束再开始新调用
        self._cb_wait_if_open()
        if self.backend == "anthropic":
            return self._ant_chat(messages, temperature, max_tokens)
        return self._oai_chat(messages, temperature, json_mode, max_tokens)

    async def chat_async(
        self,
        messages: list,
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int = 16384,
    ) -> str:
        """Asynchronous chat call with built-in retry."""
        if self.failure_monitor is not None:
            self.failure_monitor.ensure_alive()
        await self._cb_wait_if_open_async()
        if self.backend == "anthropic":
            return await self._ant_chat_async(messages, temperature, max_tokens)
        return await self._oai_chat_async(messages, temperature, json_mode, max_tokens)

    def _sleep_before_retry(self, attempt: int, base_delay: float) -> None:
        backoff = base_delay * (2 ** (attempt - 1))
        time.sleep(backoff + random.uniform(0, 0.5))

    async def _sleep_before_retry_async(self, attempt: int, base_delay: float) -> None:
        backoff = base_delay * (2 ** (attempt - 1))
        await asyncio.sleep(backoff + random.uniform(0, 0.5))

    def _oai_chat(
        self,
        messages: list,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        max_retries = max_retries or self.api_max_retries
        kwargs: dict = dict(temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            # 每次重试前都重新抓取当前 client；若刚被 _rebuild_oai_client
            # 替换过，这里拿到的就是新实例，不会继续走中毒连接池。
            with self._client_lock:
                oai_client = self._oai
            # 熔断器若在重试期间开启，先等冷却结束
            self._cb_wait_if_open()
            try:
                resp = oai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                with self._client_lock:
                    self._conn_err_count = 0
                self._cb_record(is_error=False)
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.choices[0].message.content
            except BadRequestError:
                raise
            except APIConnectionError as exc:
                # 连接级错误：计入中毒计数，达阈值则重建 client
                last_exc = exc
                self._cb_record(is_error=True)
                with self._client_lock:
                    self._conn_err_count += 1
                    n_conn = self._conn_err_count
                    need_rebuild = (
                        self._recreate_on_conn_errors > 0
                        and n_conn >= self._recreate_on_conn_errors
                    )
                if need_rebuild:
                    print(
                        f"  [LLM] 连续 APIConnectionError {n_conn} 次 "
                        f"(>= {self._recreate_on_conn_errors})，触发客户端重建"
                    )
                    self._rebuild_oai_client()
                if attempt < max_retries:
                    print(
                        f"  [LLM retry {attempt}/{max_retries}] "
                        f"APIConnectionError: {exc}"
                    )
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(
                        f"  [LLM] Failed after {max_retries} retries (conn)"
                    )
            except Exception as exc:
                last_exc = exc
                self._cb_record(is_error=True)
                if attempt < max_retries:
                    print(f"  [LLM retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}")
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [LLM] Failed after {max_retries} retries")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm")
        raise last_exc

    async def _oai_chat_async(
        self,
        messages: list,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        max_retries = max_retries or self.api_max_retries
        kwargs: dict = dict(temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            oai_client = self._oai_async
            await self._cb_wait_if_open_async()
            try:
                resp = await oai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                with self._client_lock:
                    self._conn_err_count = 0
                self._cb_record(is_error=False)
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.choices[0].message.content
            except BadRequestError:
                raise
            except APIConnectionError as exc:
                last_exc = exc
                self._cb_record(is_error=True)
                with self._client_lock:
                    self._conn_err_count += 1
                    n_conn = self._conn_err_count
                    need_rebuild = (
                        self._recreate_on_conn_errors > 0
                        and n_conn >= self._recreate_on_conn_errors
                    )
                if need_rebuild:
                    print(
                        f"  [LLM] Async APIConnectionError {n_conn} "
                        f"(>= {self._recreate_on_conn_errors}), rebuilding async client"
                    )
                    await self._rebuild_oai_async_client()
                if attempt < max_retries:
                    print(
                        f"  [LLM async retry {attempt}/{max_retries}] "
                        f"APIConnectionError: {exc}"
                    )
                    await self._sleep_before_retry_async(attempt, retry_delay)
                else:
                    print(f"  [LLM async] Failed after {max_retries} retries (conn)")
            except Exception as exc:
                last_exc = exc
                self._cb_record(is_error=True)
                if attempt < max_retries:
                    print(f"  [LLM async retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}")
                    await self._sleep_before_retry_async(attempt, retry_delay)
                else:
                    print(f"  [LLM async] Failed after {max_retries} retries")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm")
        raise last_exc

    def _ant_chat(
        self,
        messages: list,
        temperature: float,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        max_retries = max_retries or self.api_max_retries
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_msgs = [m for m in messages if m["role"] != "system"]
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=user_msgs,
            temperature=temperature,
        )
        if sys_msg:
            kwargs["system"] = sys_msg

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            # 熔断器若在重试期间开启，先等冷却结束
            self._cb_wait_if_open()
            try:
                resp = self._ant.messages.create(**kwargs)
                self._cb_record(is_error=False)
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.content[0].text
            except Exception as exc:
                last_exc = exc
                self._cb_record(is_error=True)
                if attempt < max_retries:
                    print(f"  [Anthropic retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}")
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [Anthropic] Failed after {max_retries} retries")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm")
        raise last_exc

    async def _ant_chat_async(
        self,
        messages: list,
        temperature: float,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        max_retries = max_retries or self.api_max_retries
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_msgs = [m for m in messages if m["role"] != "system"]
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=user_msgs,
            temperature=temperature,
        )
        if sys_msg:
            kwargs["system"] = sys_msg

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            await self._cb_wait_if_open_async()
            try:
                resp = await self._ant_async.messages.create(**kwargs)
                self._cb_record(is_error=False)
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.content[0].text
            except Exception as exc:
                last_exc = exc
                self._cb_record(is_error=True)
                if attempt < max_retries:
                    print(f"  [Anthropic async retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}")
                    await self._sleep_before_retry_async(attempt, retry_delay)
                else:
                    print(f"  [Anthropic async] Failed after {max_retries} retries")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm")
        raise last_exc

    def generate(
        self,
        prompt: str,
        system: str = "You are a professional and rigorous AI assistant.",
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int = 16384,
    ) -> str:
        return self.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )

    async def generate_async(
        self,
        prompt: str,
        system: str = "You are a professional and rigorous AI assistant.",
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int = 16384,
    ) -> str:
        return await self.chat_async(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )

    def generate_json(
        self,
        prompt: str,
        system: str = "You are a professional AI assistant. Output valid JSON as requested.",
        max_retry: int = 3,
    ) -> dict:
        """Generate and parse JSON, with fallback extraction."""
        raw = ""
        for i_try in range(max_retry):
            raw = self.generate(prompt, system=system, json_mode=True)
            try:
                if not isinstance(raw, str):
                    raise TypeError(f"LLM did not return a string: type={type(raw)}, {raw=}")
                stripped = strip_json_fence(raw.strip())
                if stripped.startswith("{{") and stripped.endswith("}}"):
                    stripped = stripped[1:-1]
                return json.loads(stripped)
            except json.JSONDecodeError:
                cleaned = clean_json(raw)
                try:
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    pass
                m = re.search(r"(\{[\s\S]+\}|\[[\s\S]+\])", cleaned)
                if m:
                    try:
                        return json.loads(m.group())
                    except json.JSONDecodeError:
                        pass
                print(f"  [generate_json] Cannot parse JSON, retry {i_try}/{max_retry - 1}")
            except Exception as e:
                print(f"  [generate_json] Error: {repr(e)}")
        raise ValueError(f"Cannot parse JSON after {max_retry} retries:\n{raw[:500]}")

    async def generate_json_async(
        self,
        prompt: str,
        system: str = "You are a professional AI assistant. Output valid JSON as requested.",
        max_retry: int = 3,
    ) -> dict:
        """Async generate-and-parse JSON with fallback extraction."""
        raw = ""
        for i_try in range(max_retry):
            raw = await self.generate_async(prompt, system=system, json_mode=True)
            try:
                if not isinstance(raw, str):
                    raise TypeError(f"LLM did not return a string: type={type(raw)}, {raw=}")
                stripped = strip_json_fence(raw.strip())
                if stripped.startswith("{{") and stripped.endswith("}}"):
                    stripped = stripped[1:-1]
                return json.loads(stripped)
            except json.JSONDecodeError:
                cleaned = clean_json(raw)
                try:
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    pass
                m = re.search(r"(\{[\s\S]+\}|\[[\s\S]+\])", cleaned)
                if m:
                    try:
                        return json.loads(m.group())
                    except json.JSONDecodeError:
                        pass
                print(f"  [generate_json_async] Cannot parse JSON, retry {i_try}/{max_retry - 1}")
            except Exception as e:
                print(f"  [generate_json_async] Error: {repr(e)}")
        raise ValueError(f"Cannot parse JSON after {max_retry} retries:\n{raw[:500]}")
