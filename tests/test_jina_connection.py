# -*- coding: utf-8 -*-
"""
Jina Reader connectivity check helper.

同时支持两种模式:
  - 直连模式: JINA_KEY 非空 → GET https://r.jina.ai/{url}，响应是原始 markdown
  - yibuapi 代理模式: SERPER_KEY 和 JINA_KEY 同时为空 & LLM_BASE_URL 含
    'yibuapi.com' → POST {yibuapi_base}/jina_reader/read/,
    Bearer {LLM_API_KEY}。响应是 JSON, markdown 在 data.content。
"""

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


_AUTH_HINT_WORDS = ("unauthorized", "payment required", "insufficient")


def _check_direct(api_key: str, url: str, timeout: int) -> dict:
    response = requests.get(
        f"https://r.jina.ai/{url}",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Return-Format": "markdown",
        },
        timeout=timeout,
        verify=False,
    )
    return _interpret_markdown(response.text, response.status_code, mode="direct")


def _check_proxy(
    llm_api_key: str, llm_base_url: str, url: str, timeout: int,
) -> dict:
    parsed = urlparse(llm_base_url)
    proxy_base = f"{parsed.scheme}://{parsed.netloc}"
    response = requests.post(
        f"{proxy_base}/jina_reader/read/",
        headers={
            "Authorization": f"Bearer {llm_api_key}",
            "Content-Type": "application/json",
        },
        data=json.dumps({"url": url}),
        timeout=timeout,
        verify=False,
    )
    if response.status_code != 200:
        return {
            "status": "fail",
            "mode": "proxy",
            "http_status": response.status_code,
            "summary": f"yibuapi jina proxy returned HTTP {response.status_code}",
            "raw_excerpt": response.text[:500],
        }
    try:
        data = response.json()
    except json.JSONDecodeError:
        return {
            "status": "fail",
            "mode": "proxy",
            "http_status": response.status_code,
            "summary": "yibuapi jina proxy returned non-JSON",
            "raw_excerpt": response.text[:500],
        }
    content = (data.get("data") or {}).get("content", "")
    if not isinstance(content, str):
        return {
            "status": "fail",
            "mode": "proxy",
            "http_status": response.status_code,
            "summary": "yibuapi jina proxy: data.content is not a string",
            "raw_excerpt": response.text[:500],
        }
    return _interpret_markdown(content, response.status_code, mode="proxy")


def _interpret_markdown(markdown: str, http_status: int, mode: str) -> dict:
    lowered = markdown.lower()
    if any(w in lowered for w in _AUTH_HINT_WORDS):
        return {
            "status": "fail",
            "mode": mode,
            "http_status": http_status,
            "summary": "Jina response indicates auth/quota issue",
            "raw_excerpt": markdown[:500],
        }
    if len(markdown.strip()) < 100:
        return {
            "status": "fail",
            "mode": mode,
            "http_status": http_status,
            "summary": f"Jina content too short ({len(markdown.strip())} chars)",
            "raw_excerpt": markdown[:500],
        }
    return {
        "status": "ok",
        "mode": mode,
        "http_status": http_status,
        "summary": f"Jina returned {len(markdown)} chars of markdown",
        "raw_excerpt": markdown[:500],
    }


def check_jina_connection(url: str = "https://example.com", timeout: int = 20) -> dict:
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
            print(f"[test_jina] proxy picked url={llm_base_url}")
            return _check_proxy(llm_api_key, llm_base_url, url, timeout)
        # 直连模式
        assert serper_key and jina_key, (
            "直连模式要求 SERPER_KEY 和 JINA_KEY 同时非空"
        )
        return _check_direct(jina_key, url, timeout)
    except Exception as exc:
        return {
            "status": "fail",
            "mode": "unknown",
            "http_status": None,
            "summary": f"{type(exc).__name__}: {exc}",
            "raw_excerpt": "",
        }


def main() -> int:
    result = check_jina_connection()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
