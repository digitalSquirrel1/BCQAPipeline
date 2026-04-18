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
import time

import httpx
from openai import OpenAI, BadRequestError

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
        failure_monitor: FailureMonitor | None = None,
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

        if backend == "anthropic":
            import anthropic

            self._ant_clients = [
                anthropic.Anthropic(
                    api_key=(k or os.getenv("ANTHROPIC_API_KEY", "")),
                    timeout=60.0,
                )
                for k in api_keys
            ]
            self._oai_clients = None
        else:
            self._ant_clients = None
            self._oai_clients = [
                OpenAI(
                    api_key=k,
                    base_url=u,
                    timeout=60.0,
                    http_client=httpx.Client(
                        verify=False,
                        proxy=proxy or None,
                        timeout=60,
                    ),
                )
                for k, u in zip(api_keys, base_urls)
            ]

    def _pick_index(self) -> int:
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
        # 记录本次挑选的 endpoint，供调用方在结束后读取（单线程/同步调用安全）。
        self._last_idx = idx
        if self.backend == "anthropic":
            return self._ant_chat(idx, self._ant_clients[idx], messages, temperature, max_tokens)
        return self._oai_chat(idx, self._oai_clients[idx], messages, temperature, json_mode, max_tokens)

    @property
    def last_endpoint(self) -> tuple[int, str] | None:
        """返回最近一次 chat() 调用挑选的 (idx, base_url)；尚未调用则返回 None。"""
        idx = getattr(self, "_last_idx", None)
        if idx is None:
            return None
        return idx, self._base_urls[idx]

    def _sleep_before_retry(self, attempt: int, base_delay: float) -> None:
        backoff = base_delay * (2 ** (attempt - 1))
        time.sleep(backoff + random.uniform(0, 0.5))

    def _oai_chat(
        self,
        idx: int,
        oai_client: OpenAI,
        messages: list,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        max_retries = max_retries or self.api_max_retries
        endpoint_tag = f"idx={idx} url={self._base_urls[idx]}"
        kwargs: dict = dict(temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = oai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm", sub=str(idx))
                return resp.choices[0].message.content
            except BadRequestError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(
                        f"  [LLM retry {attempt}/{max_retries}] [{endpoint_tag}] "
                        f"{type(exc).__name__}: {exc}"
                    )
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [LLM] [{endpoint_tag}] Failed after {max_retries} retries")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm", sub=str(idx))
        raise last_exc

    def _ant_chat(
        self,
        idx: int,
        ant_client,
        messages: list,
        temperature: float,
        max_tokens: int,
        max_retries: int | None = None,
        retry_delay: float = 2.0,
    ) -> str:
        max_retries = max_retries or self.api_max_retries
        endpoint_tag = f"idx={idx} url={self._base_urls[idx]}"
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
                    self.failure_monitor.record_success("llm", sub=str(idx))
                return resp.content[0].text
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(
                        f"  [Anthropic retry {attempt}/{max_retries}] [{endpoint_tag}] "
                        f"{type(exc).__name__}: {exc}"
                    )
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [Anthropic] [{endpoint_tag}] Failed after {max_retries} retries")

        if self.failure_monitor is not None:
            self.failure_monitor.record_failure("llm", sub=str(idx))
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
