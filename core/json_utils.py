# -*- coding: utf-8 -*-
"""
JSON extraction and cleaning utilities.
Uses <<<JSON_START>>> / <<<JSON_END>>> markers for reliable JSON extraction
from LLM output.
"""

import json
import re

JSON_START = "<<<JSON_START>>>"
JSON_END = "<<<JSON_END>>>"


def extract_json_block(text: str,
                       start_marker: str = JSON_START,
                       end_marker: str = JSON_END) -> str | None:
    """Extract text between the last occurrence of start/end markers.

    Returns None if markers are not found.
    """
    start_idx = text.rfind(start_marker)
    if start_idx == -1:
        return None
    content_start = start_idx + len(start_marker)
    end_idx = text.find(end_marker, content_start)
    if end_idx == -1:
        return None
    return text[content_start:end_idx].strip()


def strip_json_fence(raw: str) -> str:
    """Strip a surrounding markdown code fence if JSON is wrapped in ```json ... ```."""
    s = raw.strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if not lines:
        return s
    if not lines[0].strip().startswith("```"):
        return s
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return s


def clean_json(raw: str) -> str:
    """Attempt to fix common JSON formatting issues from LLM output."""
    s = strip_json_fence(raw)
    # Remove // line comments
    s = re.sub(r'//[^\n]*', '', s)
    # Remove /* ... */ block comments
    s = re.sub(r'/\*[\s\S]*?\*/', '', s)
    # Remove trailing commas before } or ]
    s = re.sub(r',\s*([}\]])', r'\1', s)
    # Fix unclosed braces
    opens = s.count('{') - s.count('}')
    if opens > 0:
        s = s.rstrip()
        s += '}' * opens
    opens = s.count('[') - s.count(']')
    if opens > 0:
        s = s.rstrip().rstrip(',')
        s += ']' * opens
        opens2 = s.count('{') - s.count('}')
        if opens2 > 0:
            s += '}' * opens2
    return s


def parse_json_safe(raw: str) -> dict | list:
    """Parse JSON with multi-level fallback.

    Tries: direct parse -> strip fence -> clean -> regex extract outermost {}/[].
    Raises ValueError if all attempts fail.
    """
    # Fix double braces {{ ... }} -> { ... }
    stripped = strip_json_fence(raw.strip())
    if stripped.startswith('{{') and stripped.endswith('}}'):
        stripped = stripped[1:-1]

    # Attempt 1: direct parse
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Attempt 2: clean and parse
    cleaned = clean_json(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 3: regex extract outermost { ... } or [ ... ]
    m = re.search(r"(\{[\s\S]+\}|\[[\s\S]+\])", cleaned)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Cannot parse JSON from LLM output:\n{raw[:250]}...{raw[-250:]}")


def extract_and_parse(text: str,
                      start_marker: str = JSON_START,
                      end_marker: str = JSON_END) -> dict | list:
    """Extract JSON between markers and parse it. Raises ValueError on failure."""
    block = extract_json_block(text, start_marker, end_marker)
    if block is None:
        raise ValueError(
            f"JSON markers {start_marker} / {end_marker} not found in text:\n{text[:500]}"
        )
    return parse_json_safe(block)
