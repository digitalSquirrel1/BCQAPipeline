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
        api_key: str,
        base_url: str,
        model: str,
        backend: str = "openai",
        proxy: str | None = None,
        api_max_retries: int = 3,
        failure_monitor: FailureMonitor | None = None,
    ):
        self.model = model
        self.backend = backend
        self.api_max_retries = api_max_retries
        self.failure_monitor = failure_monitor

        if backend == "anthropic":
            import anthropic

            self._ant = anthropic.Anthropic(
                api_key=api_key or os.getenv("ANTHROPIC_API_KEY", ""),
                timeout=60.0,
            )
            self._oai = None
        else:
            self._ant = None
            self._oai = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=60.0,
                http_client=httpx.Client(
                    verify=False,
                    proxy=proxy or None,
                    timeout=60,
                ),
            )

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
        if self.backend == "anthropic":
            return self._ant_chat(messages, temperature, max_tokens)
        return self._oai_chat(messages, temperature, json_mode, max_tokens)

    def _sleep_before_retry(self, attempt: int, base_delay: float) -> None:
        backoff = base_delay * (2 ** (attempt - 1))
        time.sleep(backoff + random.uniform(0, 0.5))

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
            try:
                resp = self._oai.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.choices[0].message.content
            except BadRequestError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(f"  [LLM retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}")
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [LLM] Failed after {max_retries} retries")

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
            try:
                resp = self._ant.messages.create(**kwargs)
                if self.failure_monitor is not None:
                    self.failure_monitor.record_success("llm")
                return resp.content[0].text
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    print(f"  [Anthropic retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}")
                    self._sleep_before_retry(attempt, retry_delay)
                else:
                    print(f"  [Anthropic] Failed after {max_retries} retries")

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
