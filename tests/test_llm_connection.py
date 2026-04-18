# -*- coding: utf-8 -*-
"""
Simple LLM connectivity test and reusable health-check helper.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent  # bc_data_pipeline/
sys.path.insert(0, str(_ROOT))

from config.config_loader import load_config
from core.llm_client import LLMClient

EVAL_COUNT = 10


def _build_client() -> tuple[LLMClient, dict]:
    cfg = load_config()
    api_cfg = cfg.get("api_config", {})
    client = LLMClient(
        api_keys=api_cfg.get("LLM_API_KEY") or [],
        base_urls=api_cfg.get("LLM_BASE_URL") or [],
        model=api_cfg.get("LLM_MODEL", "gpt-4o"),
        backend=api_cfg.get("LLM_BACKEND", "openai"),
        proxy=api_cfg.get("LLM_PROXY"),
    )
    return client, api_cfg


def check_llm_connection(
    prompt: str = "请用一句话回复：连接测试成功。",
    max_retries: int = 2,
) -> dict:
    """Single-shot LLM connectivity check.

    返回结果里额外带 `endpoint` 字段 (idx, base_url)，记录本次实际挑到的
    LLM 端点，调用方可据此打印命中哪个 URL/KEY。
    """
    client, _ = _build_client()
    try:
        reply = client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=256,
        )
    except Exception as exc:
        return {
            "status": "fail",
            "http_status": None,
            "summary": f"{type(exc).__name__}: {exc}",
            "raw_excerpt": "",
            "endpoint": client.last_endpoint,
        }

    endpoint = client.last_endpoint
    reply = (reply or "").strip()
    if not reply:
        return {
            "status": "fail",
            "http_status": None,
            "summary": "LLM returned empty response",
            "raw_excerpt": "",
            "endpoint": endpoint,
        }

    lowered = reply.lower()
    if any(word in lowered for word in ("quota", "insufficient", "unauthorized", "invalid api key")):
        return {
            "status": "fail",
            "http_status": None,
            "summary": "LLM returned auth/quota related message",
            "raw_excerpt": reply[:500],
            "endpoint": endpoint,
        }

    return {
        "status": "ok",
        "http_status": 200,
        "summary": "LLM returned non-empty response",
        "raw_excerpt": reply[:500],
        "endpoint": endpoint,
    }


def main() -> int:
    _, api_cfg = _build_client()
    api_keys = api_cfg.get("LLM_API_KEY") or []
    base_urls = api_cfg.get("LLM_BASE_URL") or []
    masked_keys = [
        f"{k[:8]}...{k[-4:]}" if k else "(empty)" for k in api_keys
    ]

    print(f"BASE_URL   : ({len(base_urls)}) {base_urls}")
    print(f"MODEL      : {api_cfg.get('LLM_MODEL')}")
    print(f"API_KEY    : ({len(masked_keys)}) {masked_keys}")
    print(f"PROXY      : {api_cfg.get('LLM_PROXY') or '(none)'}")
    print(f"BACKEND    : {api_cfg.get('LLM_BACKEND')}")
    print(f"EVAL_COUNT : {EVAL_COUNT}")
    print("=" * 60)

    successes = 0
    for i in range(1, EVAL_COUNT + 1):
        print(f"[{i:02d}/{EVAL_COUNT}] ", end="", flush=True)
        result = check_llm_connection(prompt="你叫什么名字？", max_retries=5)
        endpoint = result.get("endpoint")
        ep_tag = (
            f"[idx={endpoint[0]} url={endpoint[1]}]" if endpoint else "[idx=? url=?]"
        )
        if result["status"] == "ok":
            successes += 1
            short = result["raw_excerpt"][:60].replace("\n", " ")
            print(f"PASS  {ep_tag}  {short!r}")
        else:
            print(f"FAIL  {ep_tag}  {result['summary']}")

    print("=" * 60)
    print(f"Success: {successes}/{EVAL_COUNT}  ({successes / EVAL_COUNT * 100:.1f}%)")
    return 0 if successes > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
