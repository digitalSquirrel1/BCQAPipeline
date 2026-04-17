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

        Retries up to 3 times with exponential backoff.

        失败语义（影响 FailureMonitor 连续失败计数）:
          - 任一次 retry 成功拿到 API 响应（即使 organic 为空）视为整次
            工具调用成功，清零连续失败计数；不会记录任何失败。
          - 仅当 3 次 retry 全部抛异常时，记 1 次 serper 失败。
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

        失败语义（影响 FailureMonitor 连续失败计数）:
          - 任一次 retry 拿到 HTTP 响应（不论 status code、不论正文长度）
            即视为整次工具调用成功，清零连续失败计数；返回值仍按
            "200 + 正文 > 100 字符" 的规则给出内容或 None。
          - 仅当所有 retry 都抛异常（网络/超时/SSL 等）才记 1 次 jina 失败。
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
                # 拿到响应 = retry 成功（无论 status code），清零计数
                if self._monitor is not None:
                    self._monitor.record_success("jina")
                if resp.status_code == 200 and len(resp.text) > 100:
                    return resp.text[:25000]
                return None
            except Exception as e:
                last_exc = e
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
        print(f"  [Jina Error] {last_exc}")
        if self._monitor is not None:
            self._monitor.record_failure("jina")  # 达到阈值会抛 ToolFailureFatal
        return None
