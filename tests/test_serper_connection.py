# -*- coding: utf-8 -*-
"""
Serper connectivity check helper.

同时支持两种模式:
  - 直连模式: SERPER_KEY 非空 → 直接打 https://google.serper.dev/search
  - yibuapi 代理模式: SERPER_KEY 为空 & LLM_BASE_URL 含 'yibuapi.com'
    → POST {yibuapi_base}/serper/search, Bearer {LLM_API_KEY}
"""

import http.client
import json
import random
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_ROOT = Path(__file__).resolve().parent.parent  # bc_data_pipeline/
sys.path.insert(0, str(_ROOT))

from config.config_loader import load_config


_AUTH_HINT_WORDS = ("quota", "unauthorized", "invalid", "payment", "exceeded")


def _check_direct(api_key: str, query: str, timeout: int) -> dict:
    conn = http.client.HTTPSConnection("google.serper.dev", timeout=timeout)
    try:
        payload = json.dumps({"q": query, "num": 1})
        conn.request(
            "POST", "/search", payload,
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        return _interpret(raw, response.status, query, mode="direct")
    finally:
        conn.close()


def _check_proxy(
    llm_api_key: str, llm_base_url: str, query: str, timeout: int,
) -> dict:
    parsed = urlparse(llm_base_url)
    proxy_base = f"{parsed.scheme}://{parsed.netloc}"
    response = requests.post(
        f"{proxy_base}/serper/search",
        headers={
            "Authorization": f"Bearer {llm_api_key}",
            "Content-Type": "application/json",
        },
        data=json.dumps({"q": query, "num": 1}),
        timeout=timeout,
        verify=False,
    )
    return _interpret(response.text, response.status_code, query, mode="proxy")


def _interpret(raw: str, http_status: int, query: str, mode: str) -> dict:
    lowered = raw.lower()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "status": "fail",
            "mode": mode,
            "http_status": http_status,
            "summary": "Serper returned non-JSON response",
            "raw_excerpt": raw[:500],
        }
    if http_status != 200:
        return {
            "status": "fail",
            "mode": mode,
            "http_status": http_status,
            "summary": f"Serper returned HTTP {http_status}",
            "raw_excerpt": raw[:500],
        }
    if any(w in lowered for w in _AUTH_HINT_WORDS):
        return {
            "status": "fail",
            "mode": mode,
            "http_status": http_status,
            "summary": "Serper response indicates auth/quota issue",
            "raw_excerpt": raw[:500],
        }
    organic = data.get("organic", [])
    if not isinstance(organic, list):
        return {
            "status": "fail",
            "mode": mode,
            "http_status": http_status,
            "summary": "Serper response missing organic results list",
            "raw_excerpt": raw[:500],
        }
    return {
        "status": "ok",
        "mode": mode,
        "http_status": http_status,
        "summary": f"Serper returned {len(organic)} organic results (query={query!r})",
        "raw_excerpt": raw,
    }


def check_serper_connection(query: str = "OpenAI", timeout: int = 15) -> dict:
    cfg = load_config()
    api_cfg = cfg.get("api_config", {})
    web_cfg = cfg.get("web_tools_config", {})
    serper_key = web_cfg.get("SERPER_KEY")
    jina_key = web_cfg.get("JINA_KEY")
    llm_api_keys = api_cfg.get("LLM_API_KEY") or []
    llm_base_urls = api_cfg.get("LLM_BASE_URL") or []

    try:
        if not serper_key and not jina_key:
            # 代理模式：从 LLM_BASE_URL 中自动过滤出含 yibuapi.com 的同索引对，
            # 再随机挑一组调用
            assert (
                isinstance(llm_api_keys, list) and isinstance(llm_base_urls, list)
                and len(llm_api_keys) == len(llm_base_urls) and len(llm_api_keys) > 0
            ), "LLM_API_KEY / LLM_BASE_URL 必须是等长非空 list"
            yibu_pairs = [
                (k, u) for k, u in zip(llm_api_keys, llm_base_urls)
                if k and u and "yibuapi.com" in u
            ]
            assert yibu_pairs, (
                "SERPER_KEY/JINA_KEY 为空时，LLM_BASE_URL 中至少要有一组含 yibuapi.com"
            )
            llm_api_key, llm_base_url = random.choice(yibu_pairs)
            print(f"[test_serper] proxy picked url={llm_base_url}")
            return _check_proxy(llm_api_key, llm_base_url, query, timeout)
        # 直连模式
        assert serper_key and jina_key, (
            "直连模式要求 SERPER_KEY 和 JINA_KEY 同时非空"
        )
        return _check_direct(serper_key, query, timeout)
    except Exception as exc:
        return {
            "status": "fail",
            "mode": "unknown",
            "http_status": None,
            "summary": f"{type(exc).__name__}: {exc}",
            "raw_excerpt": "",
        }


def main() -> int:
    result = check_serper_connection()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
