# -*- coding: utf-8 -*-
"""
Web tools: Serper (search) + Jina Reader (visit/read URL).

两种运行模式（由 __init__ 参数决定）:
  - 直连模式: SERPER_KEY 和 JINA_KEY 同时非空，直接调用 google.serper.dev 和
    r.jina.ai。
  - yibuapi 代理模式: SERPER_KEY 和 JINA_KEY 同时为空（null），LLM_BASE_URL
    必须含 "yibuapi.com"，两个 API 都通过 yibuapi 域名下的代理端点调用，
    使用 LLM_API_KEY 作为 Bearer token。
"""

import http.client
import json
import time
from urllib.parse import urlparse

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
        serper_key: str | None,
        jina_key: str | None,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        failure_monitor: FailureMonitor | None = None,
    ):
        self._sess = requests.Session()
        self._sess.headers.update(_HEADERS)
        self._monitor = failure_monitor

        has_serper = bool(serper_key)
        has_jina = bool(jina_key)

        if not has_serper and not has_jina:
            # yibuapi 代理模式
            assert not serper_key and not jina_key, (
                "yibuapi 代理模式要求 SERPER_KEY 和 JINA_KEY 同时为空"
            )
            assert llm_base_url and "yibuapi.com" in llm_base_url, (
                f"yibuapi 代理模式要求 LLM_BASE_URL 包含 'yibuapi.com'，"
                f"当前: {llm_base_url!r}"
            )
            assert llm_api_key, "yibuapi 代理模式要求 LLM_API_KEY 非空"
            parsed = urlparse(llm_base_url)
            self._proxy_mode = True
            self._proxy_base = f"{parsed.scheme}://{parsed.netloc}"
            self._proxy_auth = f"Bearer {llm_api_key}"
            self.serper_key = None
            self.jina_key = None
        else:
            assert has_serper and has_jina, (
                "直连模式要求 SERPER_KEY 和 JINA_KEY 同时非空；"
                "若要走 yibuapi 代理，请将两者都设为 null"
            )
            self._proxy_mode = False
            self._proxy_base = None
            self._proxy_auth = None
            self.serper_key = serper_key
            self.jina_key = jina_key

    @property
    def proxy_mode(self) -> bool:
        return self._proxy_mode

    def search(self, query: str, num: int = 5) -> list[dict]:
        """Search via Serper API. Returns list of {title, link, snippet}.

        Retries up to 3 times with exponential backoff.

        失败语义（影响 FailureMonitor 连续失败计数）:
          - 任一次 retry 成功拿到 API 响应（即使 organic 为空）视为整次
            工具调用成功，清零连续失败计数；不会记录任何失败。
          - 仅当 3 次 retry 全部抛异常时，记 1 次 serper 失败。

        直连 vs 代理:
          - 直连: POST https://google.serper.dev/search, header X-API-KEY。
          - 代理: POST {yibuapi_base}/serper/search, header Authorization
            Bearer {LLM_API_KEY}。两者响应均为 JSON，顶层含 organic 数组。
        """
        if self._monitor is not None:
            self._monitor.ensure_alive()

        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                if self._proxy_mode:
                    resp = self._sess.post(
                        f"{self._proxy_base}/serper/search",
                        headers={
                            "Authorization": self._proxy_auth,
                            "Content-Type": "application/json",
                        },
                        data=json.dumps({"q": query, "num": num}),
                        timeout=15,
                        verify=False,
                    )
                    result = resp.json().get("organic", [])
                else:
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

        直连 vs 代理:
          - 直连: GET https://r.jina.ai/{url}, 响应是原始 markdown 文本。
          - 代理: POST {yibuapi_base}/jina_reader/read/ body={"url": url},
            响应是 JSON: {"code":200,"status":20000,"data":{"content":"<md>",...}}。
            markdown 内容在 resp.json()["data"]["content"]，其他字段忽略。
        """
        if self._monitor is not None:
            self._monitor.ensure_alive()

        connect_timeout = 10
        max_attempts = 3
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self._proxy_mode:
                    resp = self._sess.post(
                        f"{self._proxy_base}/jina_reader/read/",
                        headers={
                            "Authorization": self._proxy_auth,
                            "Content-Type": "application/json",
                        },
                        data=json.dumps({"url": url}),
                        timeout=(connect_timeout, timeout),
                        verify=False,
                    )
                else:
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
                if resp.status_code != 200:
                    return None
                # 提取 markdown
                if self._proxy_mode:
                    try:
                        content = resp.json().get("data", {}).get("content", "") or ""
                    except (json.JSONDecodeError, ValueError):
                        content = ""
                else:
                    content = resp.text
                return content[:25000] if len(content) > 100 else None
            except Exception as e:
                last_exc = e
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
        print(f"  [Jina Error] {last_exc}")
        if self._monitor is not None:
            self._monitor.record_failure("jina")  # 达到阈值会抛 ToolFailureFatal
        return None
