# -*- coding: utf-8 -*-
"""
agent_loop.py — Async multi-turn Agent loop + tool registration/parsing/execution
==================================================================================
Tool calling protocol using <tool>...</tool> tags:
  - Model learns available tools and calling format from system prompt
  - Model uses <tool>{"name":"xxx","arguments":{...}}</tool> in assistant replies
  - Framework parses <tool> tags, concurrently executes tools, returns results
    as user role messages with <tool_response> tags
  - When model reply contains no <tool> tags, loop ends (final answer)

Async design:
  - run_agent_loop is async
  - LLM calls via asyncio.to_thread (underlying SDK is synchronous)
  - Multiple tool calls within same turn via asyncio.gather
  - Tool execute functions are async (support native async operations)
"""

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Callable, Awaitable


# ─── Tool definition ─────────────────────────────────────────────────────────

@dataclass
class ToolDef:
    """A tool available to the Agent."""
    name: str
    description: str                                    # Placed in system prompt
    execute: Callable[[dict], Awaitable[str]]           # async: arguments dict -> result text


# ─── <tool> tag parsing ──────────────────────────────────────────────────────

_TOOL_PATTERN = re.compile(
    r"<tool>\s*(\{.+?\})\s*</tool>",
    re.DOTALL,
)


def _fix_double_braces(s: str) -> str:
    """Fix model-output double braces {{...}} → {...}."""
    s = s.strip()
    if s.startswith("{{") and s.endswith("}}"):
        s = s[1:-1]
    return s


def _repair_unescaped_quotes(s: str) -> str:
    """Fix unescaped double quotes inside JSON string values.

    LLMs often output JSON like:
        {"queries": ["Ken Walibora "writing stories""]}
    where the inner quotes should be escaped. This function uses a state
    machine to detect quotes that appear inside an already-opened string
    and escapes them with backslash.

    Heuristic: when a `"` is encountered inside a string, if the next
    non-whitespace character is NOT one of `,`, `}`, `]`, `:` then it
    is an unescaped internal quote.
    """
    result = []
    i = 0
    n = len(s)
    in_string = False

    while i < n:
        ch = s[i]

        # Handle escape sequences inside strings
        if ch == '\\' and in_string:
            result.append(ch)
            if i + 1 < n:
                result.append(s[i + 1])
                i += 2
            else:
                i += 1
            continue

        if ch == '"':
            if not in_string:
                in_string = True
                result.append(ch)
            else:
                # In a string — is this the closing quote or an unescaped inner quote?
                rest = s[i + 1:].lstrip()
                if not rest or rest[0] in ',}]:':
                    # Legitimate string close
                    in_string = False
                    result.append(ch)
                else:
                    # Unescaped quote inside string value — escape it
                    result.append('\\')
                    result.append(ch)
        else:
            result.append(ch)

        i += 1

    return ''.join(result)


def _try_parse_json(raw: str) -> dict | None:
    """Try multiple strategies to parse a tool call JSON string.

    Returns parsed dict on success, None on failure.
    """
    # Strategy 1: direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strategy 2: fix double braces
    fixed = _fix_double_braces(raw)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Strategy 3: repair unescaped quotes
    repaired = _repair_unescaped_quotes(raw)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    # Strategy 4: fix double braces + repair quotes
    repaired2 = _repair_unescaped_quotes(fixed)
    try:
        return json.loads(repaired2)
    except json.JSONDecodeError:
        pass

    return None


def parse_tool_calls(response_text: str) -> list[dict]:
    """Extract all <tool>{...}</tool> blocks from model response.

    Returns:
        [{"name": str, "arguments": dict}, ...]
        Empty list if no matches.
    """
    results = []
    for match in _TOOL_PATTERN.finditer(response_text):
        raw = match.group(1)
        parsed = _try_parse_json(raw)
        if parsed is None:
            print(f"    [Agent] Skipping unparseable tool call: {raw[:200]}")
            continue
        if "name" not in parsed:
            print(f"    [Agent] Skipping tool call missing 'name': {raw[:200]}")
            continue
        results.append({
            "name": parsed["name"],
            "arguments": parsed.get("arguments", {}),
        })
    return results


# ─── Tool factories: search / visit ──────────────────────────────────────────

def make_search_tool(web_tools, search_semaphore: asyncio.Semaphore) -> ToolDef:
    """Create search tool wrapping WebTools.search()."""

    async def execute(arguments: dict) -> str:
        queries = arguments.get("queries", [])
        if isinstance(queries, str):
            queries = [queries]
        num_results = int(arguments.get("num_results", 5))

        async def _run_one(q: str) -> list[dict]:
            async with search_semaphore:
                return await asyncio.to_thread(web_tools.search, q, num_results)

        results_per_query = await asyncio.gather(*[_run_one(q) for q in queries])

        all_results = []
        for results in results_per_query:
            for r in results:
                all_results.append({
                    "title": r.get("title", ""),
                    "link": r.get("link", ""),
                    "snippet": r.get("snippet", ""),
                })
        return json.dumps(all_results, ensure_ascii=False, indent=2)

    return ToolDef(
        name="search",
        description=(
            "搜索工具：通过关键词搜索互联网。\n"
            "参数:\n"
            "  - queries (List[str]): 搜索关键词列表\n"
            "  - num_results (int, 默认5): 每个关键词返回的结果数量\n"
            "返回: JSON 列表，每条包含 title, link, snippet。"
        ),
        execute=execute,
    )


def make_visit_tool(web_tools, llm, visit_semaphore: asyncio.Semaphore,
                    llm_semaphore: asyncio.Semaphore,
                    summarize_prompt_template: str,
                    max_tokens: int = 16384) -> ToolDef:
    """Create visit tool: fetch URL via Jina, then LLM-summarize relevant to question.

    Unlike the reference project's visit tool which returns raw markdown,
    this one uses an LLM call to extract/summarize content relevant to the question.
    """
    MAX_CONTENT_FOR_LLM = 20000

    async def execute(arguments: dict) -> str:
        url = arguments.get("url", "")
        question = arguments.get("question", "")
        if not url:
            return "错误：缺少 url 参数"
        if not question:
            return "错误：缺少 question 参数（请说明你想从此网页了解什么）"

        # Phase 1: fetch page via Jina
        async with visit_semaphore:
            content = await asyncio.to_thread(web_tools.read_url, url)

        if content is None:
            return f"无法访问该网页: {url}"

        if len(content) > MAX_CONTENT_FOR_LLM:
            content = content[:MAX_CONTENT_FOR_LLM] + f"\n\n[内容已截断，原文共 {len(content)} 字符]"

        # Phase 2: LLM summarize
        prompt = summarize_prompt_template.format(
            url=url,
            question=question,
            content=content,
        )
        async with llm_semaphore:
            summary = await asyncio.to_thread(
                llm.chat,
                [{"role": "user", "content": prompt}],
                0.3, False, max_tokens,
            )
        return summary

    return ToolDef(
        name="visit",
        description=(
            "访问网页工具：访问指定URL并根据问题总结相关内容。\n"
            "参数:\n"
            "  - url (str): 要访问的网页URL\n"
            "  - question (str): 你想从此网页了解的问题/信息\n"
            "返回: 根据你的问题总结的网页相关内容。"
        ),
        execute=execute,
    )


# ─── Context compaction ──────────────────────────────────────────────────────

_COMPACT_PLACEHOLDER = "[tool result compacted to save context length]"

_TOOL_RESPONSE_RE = re.compile(
    r"(<tool_response\b[^>]*>)\n.*?\n(</tool_response>)",
    re.DOTALL,
)


def _estimate_tokens(messages: list[dict]) -> int:
    """Rough token estimate (mixed CJK/Latin ≈ 2 chars/token)."""
    total_chars = sum(len(m.get("content", "")) for m in messages)
    return total_chars // 2


def _compact_tool_results(messages: list[dict], token_limit: int) -> list[dict]:
    """Compress old tool results when estimated tokens exceed token_limit.

    Strategy: keep the latest tool_response intact, replace older ones
    with placeholders. Model still sees full conversation structure and
    its own reasoning, only old tool returns are compressed.
    """
    if _estimate_tokens(messages) <= token_limit:
        return messages

    tool_result_indices = [
        i for i in range(2, len(messages))
        if messages[i]["role"] == "user" and "<tool_response" in messages[i]["content"]
    ]

    if len(tool_result_indices) <= 1:
        return messages

    messages = [m.copy() for m in messages]
    compacted_count = 0
    for idx in tool_result_indices[:-1]:
        original = messages[idx]["content"]
        compacted = _TOOL_RESPONSE_RE.sub(
            rf"\1\n{_COMPACT_PLACEHOLDER}\n\2",
            original,
        )
        if compacted != original:
            messages[idx] = {**messages[idx], "content": compacted}
            compacted_count += 1

        if _estimate_tokens(messages) <= token_limit:
            break

    if compacted_count > 0:
        print(f"    [Agent] Context too long, compacted {compacted_count} old tool results")
    return messages


# ─── Agent multi-turn loop (async) ───────────────────────────────────────────

async def run_agent_loop(
    system_prompt: str,
    user_prompt: str,
    tools: list[ToolDef],
    llm,
    llm_semaphore: asyncio.Semaphore,
    max_turns: int = 8,
    temperature: float = 0.7,
    max_tokens: int = 16384,
    context_token_limit: int = 800_000,
    step_label: str = "Agent",
    final_turn_prompt: str | None = None,
) -> tuple[str, list[dict]]:
    """Run async multi-turn Agent loop.

    - LLM calls via asyncio.to_thread (sync SDK)
    - Multiple tool calls per turn via asyncio.gather
    - Auto-compacts old tool results when context exceeds limit
    """
    tool_map = {t.name: t for t in tools}
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for turn in range(max_turns):
        # Compact context if too long
        messages = _compact_tool_results(messages, context_token_limit)

        # LLM call (async via thread)
        try:
            async with llm_semaphore:
                response = await asyncio.to_thread(
                    llm.chat, messages,
                    temperature, False, max_tokens,
                )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            last_msg = messages[-1] if messages else {}
            if (status == 400
                    and last_msg.get("role") == "user"
                    and "<tool_response" in last_msg.get("content", "")):
                print(f"    [{step_label}] LLM 400 error, cleaning tool_response and retrying")
                messages[-1] = {
                    **last_msg,
                    "content": _TOOL_RESPONSE_RE.sub(
                        r"\1\n[Content contained unprocessable data, removed]\n\2",
                        last_msg["content"],
                    ),
                }
                async with llm_semaphore:
                    response = await asyncio.to_thread(
                        llm.chat, messages,
                        temperature, False, max_tokens,
                    )
            else:
                raise
        print(f"    [{step_label}] LLM 轮次 {turn + 1}/{max_turns} 完成")
        messages.append({"role": "assistant", "content": response})

        # Parse tool calls
        tool_calls = parse_tool_calls(response)

        if not tool_calls:
            return response, messages

        # Execute all tools concurrently
        async def _exec_one(tc: dict) -> tuple[str, str]:
            name = tc["name"]
            args = tc["arguments"]
            if name not in tool_map:
                return name, f"未知工具: {name}"
            try:
                result = await tool_map[name].execute(args)
                return name, result
            except Exception as e:
                return name, f"工具执行错误 ({name}): {type(e).__name__}: {e}"

        exec_results = await asyncio.gather(
            *[_exec_one(tc) for tc in tool_calls]
        )

        # Append tool results to messages
        tool_result_parts = [
            f'<tool_response name="{name}">\n{result}\n</tool_response>'
            for name, result in exec_results
        ]
        messages.append({
            "role": "user",
            "content": "\n\n".join(tool_result_parts),
        })

    # Reached max_turns — locate the last assistant reply so we can decide
    # whether to grant one extra "final answer" turn.
    last_assistant = ""
    for m in reversed(messages):
        if m["role"] == "assistant":
            last_assistant = m["content"]
            break

    # If the last assistant reply still contains tool calls, the result would
    # fail JSON-marker parsing downstream. Grant one extra turn that forbids
    # tools and forces a final answer grounded in existing history.
    if final_turn_prompt and parse_tool_calls(last_assistant):
        print(
            f"    [{step_label}] Reached max turns ({max_turns}) with pending tool calls; "
            f"granting one final-answer turn (no tools)"
        )
        messages.append({"role": "user", "content": final_turn_prompt})
        messages = _compact_tool_results(messages, context_token_limit)
        try:
            async with llm_semaphore:
                final_response = await asyncio.to_thread(
                    llm.chat, messages,
                    temperature, False, max_tokens,
                )
        except Exception as exc:
            print(f"    [{step_label}] Final-answer turn failed ({type(exc).__name__}: {exc}); "
                  f"falling back to last assistant reply")
            return last_assistant, messages
        messages.append({"role": "assistant", "content": final_response})
        # Note: we do NOT parse/execute tool calls here even if the model still emits them —
        # parse_with_retry on the caller side will handle any residual parse failures.
        return final_response, messages

    print(f"    [{step_label}] Reached max turns ({max_turns}), returning current result")
    return last_assistant, messages
