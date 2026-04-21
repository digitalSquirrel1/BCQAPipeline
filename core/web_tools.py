# -*- coding: utf-8 -*-
"""
Web tools: Serper (search) + Jina Reader (visit/read URL).

两种运行模式（由 __init__ 参数决定）:
  - 直连模式: SERPER_KEY 和 JINA_KEY 同时非空，直接调用 google.serper.dev 和
    r.jina.ai。
  - yibuapi 代理模式: SERPER_KEY 和 JINA_KEY 同时为空（null），LLM_BASE_URL
    是等长的 list，只要其中至少一组 URL 含 "yibuapi.com" 即可；初始化时会
    自动过滤出所有含 yibuapi.com 的 (key, url) 同索引对，两个 API 都通过
    yibuapi 域名下的代理端点调用，使用同索引位置的 LLM_API_KEY 作为 Bearer
    token。每次调用前随机挑一个 yibuapi 端点以分散单接口并发限制。
"""

import http.client
import json
import random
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
        llm_api_keys: list[str] | None = None,
        llm_base_urls: list[str] | None = None,
        failure_monitor: FailureMonitor | None = None,
    ):
        self._sess = requests.Session()
        self._sess.headers.update(_HEADERS)
        self._monitor = failure_monitor

        has_serper = bool(serper_key)
        has_jina = bool(jina_key)

        if not has_serper and not has_jina:
            # yibuapi 代理模式：LLM_API_KEY / LLM_BASE_URL 是等长 list，
            # 每次调用前随机挑同一索引的 (key, url) 组合，以分散单接口并发限制。
            assert not serper_key and not jina_key, (
                "yibuapi 代理模式要求 SERPER_KEY 和 JINA_KEY 同时为空"
            )
            assert isinstance(llm_api_keys, list) and isinstance(llm_base_urls, list), (
                "yibuapi 代理模式要求 llm_api_keys / llm_base_urls 为 list"
            )
            assert (
                len(llm_api_keys) == len(llm_base_urls) and len(llm_api_keys) > 0
            ), (
                f"llm_api_keys 和 llm_base_urls 必须等长且非空："
                f"len(keys)={len(llm_api_keys)}, len(urls)={len(llm_base_urls)}"
            )
            # 仅保留 URL 含 yibuapi.com 的同索引 (key, url) 对
            yibu_pairs = [
                (k, u) for k, u in zip(llm_api_keys, llm_base_urls)
                if k and u and "yibuapi.com" in u
            ]
            assert yibu_pairs, (
                "yibuapi 代理模式要求 LLM_BASE_URL 中至少有一组含 'yibuapi.com'，"
                f"当前: {llm_base_urls!r}"
            )
            self._proxy_mode = True
            self._proxy_endpoints: list[tuple[str, str]] = []
            for key, url in yibu_pairs:
                parsed = urlparse(url)
                base = f"{parsed.scheme}://{parsed.netloc}"
                self._proxy_endpoints.append((base, f"Bearer {key}"))
            self.serper_key = None
            self.jina_key = None
        else:
            assert has_serper and has_jina, (
                "直连模式要求 SERPER_KEY 和 JINA_KEY 同时非空；"
                "若要走 yibuapi 代理，请将两者都设为 null"
            )
            self._proxy_mode = False
            self._proxy_endpoints = []
            self.serper_key = serper_key
            self.jina_key = jina_key

    @property
    def proxy_mode(self) -> bool:
        return self._proxy_mode

    def _pick_proxy(self) -> tuple[str, str]:
        """随机挑选一个 (proxy_base, proxy_auth)。仅在 proxy_mode 下可用。"""
        return random.choice(self._proxy_endpoints)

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
        last_url: str | None = None
        for attempt in range(1, 4):
            try:
                if self._proxy_mode:
                    proxy_base, proxy_auth = self._pick_proxy()
                    last_url = proxy_base
                    resp = self._sess.post(
                        f"{proxy_base}/serper/search",
                        headers={
                            "Authorization": proxy_auth,
                            "Content-Type": "application/json",
                        },
                        data=json.dumps({"q": query, "num": num}),
                        timeout=15,
                        verify=False,
                    )
                    result = resp.json().get("organic", [])
                else:
                    last_url = "https://google.serper.dev"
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
                print(
                    f"  [Serper retry {attempt}/3] url={last_url} "
                    f"{type(e).__name__}: {e}"
                )
                if attempt < 3:
                    time.sleep(1 * attempt)
                    continue
        print(f"  [Serper Error] url={last_url} {last_exc}")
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
        last_url: str | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self._proxy_mode:
                    proxy_base, proxy_auth = self._pick_proxy()
                    last_url = proxy_base
                    resp = self._sess.post(
                        f"{proxy_base}/jina_reader/read/",
                        headers={
                            "Authorization": proxy_auth,
                            "Content-Type": "application/json",
                        },
                        data=json.dumps({"url": url}),
                        timeout=(connect_timeout, timeout),
                        verify=False,
                    )
                else:
                    last_url = "https://r.jina.ai"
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
                print(
                    f"  [Jina retry {attempt}/{max_attempts}] url={last_url} "
                    f"{type(e).__name__}: {e}"
                )
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
        print(f"  [Jina Error] url={last_url} {last_exc}")
        if self._monitor is not None:
            self._monitor.record_failure("jina")  # 达到阈值会抛 ToolFailureFatal
        return None
