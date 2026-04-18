# -*- coding: utf-8 -*-
"""
LLM client wrapper - OpenAI-compatible / Anthropic SDK dual backend.

Self-contained module: retry logic, timeout control, JSON generation
all live here. No external shared module dependency.

本模块只提供**同步**接口（chat / generate / generate_json）。异步场景请在
asyncio 中用 ``asyncio.to_thread(llm.chat, ...)`` 包装，或在线程池里直接调用。

多接口轮询
----------
api_keys / base_urls 为等长非空 list；每次 ``chat()`` 调用前随机挑同一索引的
(key, url) 组合，该次调用（含内部重试）都固定使用该索引的 client，以分散
单接口并发限制。连接池中毒保护、keep-alive 池等配置对每个索引独立生效。
"""

import json
import os
import random
import re
import ssl
import threading
import time

import httpx
from openai import OpenAI, BadRequestError, APIConnectionError

from core.failure_monitor import FailureMonitor
from core.json_utils import strip_json_fence, clean_json

# Disable SSL verification globally for proxy/relay endpoints
ssl._create_default_https_context = ssl._create_unverified_context


class LLMClient:
    def __init__(
        self,
        api_keys: list[str],
        base_urls: list[str],
        model: str,
        backend: str = "openai",
        proxy: str | None = None,
        api_max_retries: int = 3,
        http_max_connections: int = 100,
        http_max_keepalive_connections: int = 20,
        failure_monitor: FailureMonitor | None = None,
        recreate_on_conn_errors: int = 5,
        rebuild_min_interval_sec: float = 15.0,
    ):
        assert isinstance(api_keys, list) and isinstance(base_urls, list), (
            "api_keys 和 base_urls 必须是 list"
        )
        assert len(api_keys) == len(base_urls) and len(api_keys) > 0, (
            f"api_keys 和 base_urls 必须等长且非空: "
            f"len(api_keys)={len(api_keys)}, len(base_urls)={len(base_urls)}"
        )
        self.model = model
        self.backend = backend
        self.api_max_retries = api_max_retries
        self.failure_monitor = failure_monitor
        self._api_keys = list(api_keys)
        self._base_urls = list(base_urls)
        self._proxy = proxy
        self._http_limits = httpx.Limits(
            max_connections=int(http_max_connections),
            max_keepalive_connections=int(http_max_keepalive_connections),
        )

        n = len(self._api_keys)

        # ── 连接池中毒保护（每个索引独立计数/重建状态） ──
        # 并发很高时，多个线程可能几乎同时越过阈值而各自触发重建。用
        # _last_rebuild_ats[idx] + _rebuild_min_interval_sec 合并这段时间内的
        # 重复触发，避免「连续 APIConnectionError 3/4/5/.../20 次触发重建」
        # 的重建风暴日志。
        self._recreate_on_conn_errors = int(recreate_on_conn_errors)
        self._rebuild_min_interval_sec = float(rebuild_min_interval_sec)
        self._conn_err_counts: list[int] = [0] * n
        self._last_rebuild_ats: list[float] = [0.0] * n
        self._client_locks: list[threading.Lock] = [threading.Lock() for _ in range(n)]

        if backend == "anthropic":
            import anthropic

            self._ant_clients = [
                anthropic.Anthropic(
                    api_key=(k or os.getenv("ANTHROPIC_API_KEY", "")),
                    timeout=60.0,
                )
                for k in self._api_keys
            ]
            self._oai_clients = None
        else:
            self._ant_clients = None
            self._oai_clients = [self._build_oai_client(i) for i in range(n)]

    def _build_oai_client(self, idx: int) -> OpenAI:
        """构造第 idx 个端点对应的全新 OpenAI client（含独立 httpx.Client）。"""
        return OpenAI(
            api_key=self._api_keys[idx],
            base_url=self._base_urls[idx],
            timeout=60.0,
            http_client=httpx.Client(
                verify=False,
                proxy=self._proxy or None,
                timeout=60,
                limits=self._http_limits,
            ),
        )

    def _rebuild_oai_client(self, idx: int) -> None:
        """连续连接错误达阈值时重建 OpenAI client，清空中毒的 keep-alive 连接池。

        当代理/防火墙/中间设备瞬间 RST 掉一批 TCP 连接后，httpx 连接池里会残留
        「本地以为还活着、对端已单方面关闭」的僵尸连接。后续调用优先复用它们会
        持续失败。此方法强制替换 client 实例，迫使所有后续请求重新三次握手。
        每个索引独立重建，互不影响。
        """
        url = self._base_urls[idx]
        with self._client_locks[idx]:
            now = time.time()
            if now - self._last_rebuild_ats[idx] < self._rebuild_min_interval_sec:
                # 最近刚重建过，合并本次重复触发
                self._conn_err_counts[idx] = 0
                return
            old = self._oai_clients[idx]
            try:
                new_client = self._build_oai_client(idx)
            except Exception as exc:
                print(
                    f"  [LLM] 重建客户端失败，保持旧实例 url={url}: "
                    f"{type(exc).__name__}: {exc}"
                )
                return
            self._oai_clients[idx] = new_client
            self._conn_err_counts[idx] = 0
            self._last_rebuild_ats[idx] = now
        try:
            old.close()  # 锁外关闭，避免 close 阻塞其它调用
        except Exception:
            pass
        print(
            f"  [LLM] 已重建客户端 (idx={idx} url={url})，"
            f"清空可能中毒的 keep-alive 连接池"
        )
        self._event_tcp_snapshot(f"rebuild idx={idx}")

    def _event_tcp_snapshot(self, reason: str) -> None:
        """客户端重建时打一行当前 TCP 状态到 stdout 以便事件对齐。

        TCPMonitor 可能未启动（配置关闭或导入失败）；静默跳过。
        """
        try:
            from core.tcp_monitor import get_global_monitor
            mon = get_global_monitor()
            if mon is not None:
                mon.snapshot_to_stdout(reason=reason)
        except Exception:
            pass

    def _pick_index(self) -> int:
        """随机挑选一个端点索引（key 与 url 共用该索引）。"""
        return random.randrange(len(self._api_keys))

    def chat(
        self,
        messages: list,
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int = 16384,
    ) -> str:
        """Synchronous chat call with built-in retry.

        每次 chat() 调用前随机挑选一个 (api_key, base_url) 组合（两者同索引），
        该次调用（含内部重试）都使用同一个 client。
        """
        if self.failure_monitor is not None:
            self.failure_monitor.ensure_alive()
        idx = self._pick_index()
        if self.backend == "anthropic":
            return self._ant_chat(idx, messages, temperature, max_tokens)
        return self._oai_chat(idx, messages, temperature, json_mode, max_tokens)

    def _sleep_before_retry(self, attempt: int, base_delay: float) -> None:
        backoff = base_delay * (2 ** (attempt - 1))
        time.sleep(backoff + random.uniform(0, 0.5))

    def _oai_chat(
        self,
        idx: int,
        messages: list,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        url = self._base_urls[idx]
        max_retries = max_retries or self.api_max_retries
        kwargs: dict = dict(temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            # 每次重试前都重新抓取当前 idx 的 client；若刚被 _rebuild_oai_client
            # 替换过，这里拿到的就是新实例，不会继续走中毒连接池。
            with self._client_locks[idx]:
                oai_client = self._oai_clients[idx]
            try:
                resp = oai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                with self._client_locks[idx]:
                    self._conn_err_counts[idx] = 0
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.choices[0].message.content
            except BadRequestError:
                raise
            except APIConnectionError as exc:
                # 连接级错误：计入中毒计数，达阈值则重建 client
                last_exc = exc
                with self._client_locks[idx]:
                    self._conn_err_counts[idx] += 1
                    n_conn = self._conn_err_counts[idx]
                    need_rebuild = (
                        self._recreate_on_conn_errors > 0
                        and n_conn >= self._recreate_on_conn_errors
                    )
                if need_rebuild:
                    print(
                        f"  [LLM] 连续 APIConnectionError {n_conn} 次 "
                        f"(>= {self._recreate_on_conn_errors}) url={url}，触发客户端重建"
                    )
                    self._rebuild_oai_client(idx)
                if attempt < max_retries:
                    print(
                        f"  [LLM retry {attempt}/{max_retries}] url={url} "
                        f"APIConnectionError: {exc}"
                    )
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(
                        f"  [LLM] Failed after {max_retries} retries (conn) url={url}"
                    )
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(
                        f"  [LLM retry {attempt}/{max_retries}] url={url} "
                        f"{type(exc).__name__}: {exc}"
                    )
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [LLM] Failed after {max_retries} retries url={url}")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm")
        raise last_exc

    def _ant_chat(
        self,
        idx: int,
        messages: list,
        temperature: float,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        url = self._base_urls[idx]
        ant_client = self._ant_clients[idx]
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
            try:
                resp = ant_client.messages.create(**kwargs)
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.content[0].text
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(
                        f"  [Anthropic retry {attempt}/{max_retries}] url={url} "
                        f"{type(exc).__name__}: {exc}"
                    )
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(
                        f"  [Anthropic] Failed after {max_retries} retries url={url}"
                    )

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
