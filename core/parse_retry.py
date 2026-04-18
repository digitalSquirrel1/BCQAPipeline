# -*- coding: utf-8 -*-
"""
LLM 输出格式遵从防护 + 重试工具
===============================
当模型最终输出无法按预期 JSON 格式解析时，将解析错误回传给模型，
要求其在同一会话中重新输出合规结果，最多重试 max_retries 次。

典型用法（run_agent_loop 之后）：
    final_response, messages = await run_agent_loop(...)

    def _parse(text): ...  # 抛 ValueError 即视为格式不遵从

    regenerate = make_messages_regenerate_fn(
        messages, llm, llm_semaphore, temperature=0.3, max_tokens=16384,
    )
    result = await parse_with_retry(
        final_response, _parse, regenerate,
        max_retries=3, step_label="Step1 #42",
    )
"""

import asyncio
from typing import Any, Awaitable, Callable


RETRY_PROMPT_TEMPLATE = (
    "你的上一次输出无法被解析为合法的 JSON。\n"
    "解析错误信息：{error}\n\n"
    "请重新输出最终结果（不要调用任何工具，不要输出多余的解释）。必须严格遵守：\n"
    "1. 使用 <<<JSON_START>>> 和 <<<JSON_END>>> 标记包裹 JSON 内容\n"
    "2. 两个标记之间必须是完整、合法的 JSON（不要截断，不要用 markdown 代码块包裹）\n"
    "3. 字符串内部的双引号、反斜杠、换行等必须正确转义"
)


def build_retry_prompt(error_msg: str, max_len: int = 500) -> str:
    """用解析错误构造给模型的重试提示。"""
    if len(error_msg) > max_len:
        error_msg = error_msg[:max_len] + "..."
    return RETRY_PROMPT_TEMPLATE.format(error=error_msg)


def _log_parse_failure(
    step_label: str,
    attempt_idx: int,
    total_attempts: int,
    error_msg: str,
    response: str,
    head_chars: int = 500,
    tail_chars: int = 500,
) -> None:
    """统一打印一次 parse 失败：错误摘要 + 模型输出头尾预览。"""
    err_preview = error_msg.replace("\n", " ")[:200]
    resp_len = len(response) if isinstance(response, str) else -1
    print(
        f"    [{step_label}] 输出解析失败 "
        f"({attempt_idx}/{total_attempts}): {err_preview}"
    )
    print(f"      [模型输出长度] {resp_len} 字符")
    if not isinstance(response, str):
        print(f"      [模型输出非字符串] type={type(response).__name__}")
        return
    if resp_len <= head_chars + tail_chars:
        print(f"      [模型输出全文]\n{response}")
    else:
        print(f"      [模型输出前{head_chars}字]\n{response[:head_chars]}")
        print(f"      [模型输出后{tail_chars}字]\n{response[-tail_chars:]}")


async def parse_with_retry(
    initial_response: str,
    parse_fn: Callable[[str], Any],
    regenerate_fn: Callable[[str, str], Awaitable[str]],
    max_retries: int = 3,
    step_label: str = "",
) -> Any:
    """解析 LLM 输出，失败则回传错误让模型重新输出，最多 max_retries 次。

    Args:
        initial_response: 第一次 LLM 的最终输出文本。
        parse_fn: 同步解析函数。成功返回结果，失败抛 ValueError。
        regenerate_fn: 异步 (prev_response, error_msg) -> new_response。
        max_retries: 解析失败后重新让模型生成的次数（默认 3）。
        step_label: 日志前缀。

    Raises:
        ValueError: 若 max_retries+1 次尝试均失败，抛出最后一次错误。
    """
    response = initial_response
    last_error: Exception | None = None
    total_attempts = max_retries + 1
    for attempt in range(total_attempts):
        try:
            return parse_fn(response)
        except ValueError as e:
            last_error = e
            _log_parse_failure(
                step_label, attempt + 1, total_attempts, str(e), response,
            )
            if attempt >= max_retries:
                print(
                    f"    [{step_label}] 已用尽 {total_attempts} 次尝试（含 "
                    f"{max_retries} 次重新生成），放弃解析"
                )
                break
            print(
                f"    [{step_label}] 触发重新生成 "
                f"(retry {attempt + 1}/{max_retries})"
            )
            try:
                response = await regenerate_fn(response, str(e))
            except Exception as regen_exc:
                print(f"    [{step_label}] 重新生成失败: "
                      f"{type(regen_exc).__name__}: {regen_exc}")
                raise
    assert last_error is not None
    raise last_error


def make_messages_regenerate_fn(
    messages: list[dict],
    llm,
    llm_semaphore: asyncio.Semaphore,
    temperature: float = 0.3,
    max_tokens: int = 16384,
) -> Callable[[str, str], Awaitable[str]]:
    """基于现有 messages 会话构造 regenerate_fn。

    会话状态会被原地追加：[..., user(retry_prompt), assistant(new_response)]。
    若 messages 当前末尾不是 assistant 的 prev_response，会先追加一条
    assistant 消息，确保重试提示上下文连贯（例如 run_agent_loop 因
    max_turns 退出，末尾可能是 user 的 tool_response）。
    """

    async def regenerate(prev_response: str, error_msg: str) -> str:
        if (not messages
                or messages[-1].get("role") != "assistant"
                or messages[-1].get("content") != prev_response):
            messages.append({"role": "assistant", "content": prev_response})
        messages.append({
            "role": "user",
            "content": build_retry_prompt(error_msg),
        })
        async with llm_semaphore:
            new_response = await asyncio.to_thread(
                llm.chat, messages, temperature, False, max_tokens,
            )
        messages.append({"role": "assistant", "content": new_response})
        return new_response

    return regenerate


def parse_with_retry_sync(
    initial_response: str,
    parse_fn: Callable[[str], Any],
    regenerate_fn: Callable[[str, str], str],
    max_retries: int = 3,
    step_label: str = "",
) -> Any:
    """Sync 版 parse_with_retry。

    用于 ThreadPoolExecutor 模式下的 per-line 处理（例如 run_step5_on_jsonl.py）。
    regenerate_fn 是同步的 (prev_response, error_msg) -> new_response。
    """
    response = initial_response
    last_error: Exception | None = None
    total_attempts = max_retries + 1
    for attempt in range(total_attempts):
        try:
            return parse_fn(response)
        except ValueError as e:
            last_error = e
            _log_parse_failure(
                step_label, attempt + 1, total_attempts, str(e), response,
            )
            if attempt >= max_retries:
                print(
                    f"    [{step_label}] 已用尽 {total_attempts} 次尝试（含 "
                    f"{max_retries} 次重新生成），放弃解析"
                )
                break
            print(
                f"    [{step_label}] 触发重新生成 "
                f"(retry {attempt + 1}/{max_retries})"
            )
            try:
                response = regenerate_fn(response, str(e))
            except Exception as regen_exc:
                print(f"    [{step_label}] 重新生成失败: "
                      f"{type(regen_exc).__name__}: {regen_exc}")
                raise
    assert last_error is not None
    raise last_error


def make_messages_regenerate_sync_fn(
    messages: list[dict],
    llm,
    temperature: float = 0.3,
    max_tokens: int = 16384,
) -> Callable[[str, str], str]:
    """Sync 版 regenerate_fn 构造器（配合 parse_with_retry_sync）。

    与 async 版区别：
    - 不接 asyncio.Semaphore（ThreadPoolExecutor 的 max_workers 本身就是并发上限）
    - 直接 ``llm.chat(...)``，不走 ``asyncio.to_thread``
    """

    def regenerate(prev_response: str, error_msg: str) -> str:
        if (not messages
                or messages[-1].get("role") != "assistant"
                or messages[-1].get("content") != prev_response):
            messages.append({"role": "assistant", "content": prev_response})
        messages.append({
            "role": "user",
            "content": build_retry_prompt(error_msg),
        })
        new_response = llm.chat(messages, temperature, False, max_tokens)
        messages.append({"role": "assistant", "content": new_response})
        return new_response

    return regenerate
