# -*- coding: utf-8 -*-
"""
Web tools: Serper (search) + Jina Reader (visit/read URL).

Stripped-down version — only search and read_url are needed for this pipeline.
"""

import http.client
import json
import time

import requests
import urllib3

from core.failure_monitor import FailureMonitor

# Suppress SSL warnings for Jina Reader
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,*/*",
}


class WebTools:
    def __init__(
        self,
        serper_key: str,
        jina_key: str,
        failure_monitor: FailureMonitor | None = None,
    ):
        self.serper_key = serper_key
        self.jina_key = jina_key
        self._sess = requests.Session()
        self._sess.headers.update(_HEADERS)
        self._monitor = failure_monitor

    def search(self, query: str, num: int = 5) -> list[dict]:
        """Search via Serper API. Returns list of {title, link, snippet}.

        Retries up to 3 times with exponential backoff. 3 次重试全部抛异常
        视为一次 Serper 失败；任一次成功清零连续失败计数。
        """
        if self._monitor is not None:
            self._monitor.ensure_alive()

        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                conn = http.client.HTTPSConnection("google.serper.dev", timeout=15)
                conn.request(
                    "POST", "/search",
                    body=json.dumps({"q": query, "num": num}),
                    headers={
                        "X-API-KEY": self.serper_key,
                        "Content-Type": "application/json",
                    },
                )
                data = conn.getresponse().read()
                result = json.loads(data).get("organic", [])
                if self._monitor is not None:
                    self._monitor.record_success("serper")
                return result
            except Exception as e:
                last_exc = e
                if attempt < 3:
                    time.sleep(1 * attempt)
                    continue
        print(f"  [Serper Error] {last_exc}")
        if self._monitor is not None:
            self._monitor.record_failure("serper")  # 达到阈值会抛 ToolFailureFatal
        return []

    def read_url(self, url: str, timeout: int = 50) -> str | None:
        """Fetch URL content as markdown via Jina Reader.

        - SSL verification disabled for r.jina.ai intermittent SSL EOF errors.
        - Split connect/read timeout: connect 10s, read uses `timeout` param.
        - Up to 3 retries with exponential backoff.

        失败语义（影响连续失败计数）:
          - 200 + 正文 > 100 字符  → 成功（清零计数）
          - 200 + 正文短           → 成功（视为页面内容空，不是 Jina 故障）
          - 非 200                 → 失败（Jina 接口返回异常状态码）
          - 重试全部抛异常         → 失败（网络/超时/SSL 等）
        """
        if self._monitor is not None:
            self._monitor.ensure_alive()

        connect_timeout = 10
        max_attempts = 3
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self._sess.get(
                    f"https://r.jina.ai/{url}",
                    headers={
                        "Authorization": f"Bearer {self.jina_key}",
                        "X-Return-Format": "markdown",
                    },
                    timeout=(connect_timeout, timeout),
                    verify=False,
                )
                if resp.status_code == 200:
                    if self._monitor is not None:
                        self._monitor.record_success("jina")
                    return resp.text[:25000] if len(resp.text) > 100 else None
                # 非 200：Jina 接口自身异常，不再重试，交给 monitor 计数
                last_exc = RuntimeError(
                    f"Jina HTTP {resp.status_code}: {resp.text[:200]}"
                )
                break
            except Exception as e:
                last_exc = e
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
        print(f"  [Jina Error] {last_exc}")
        if self._monitor is not None:
            self._monitor.record_failure("jina")  # 达到阈值会抛 ToolFailureFatal
        return None
