"""Resilient JSON extraction helper for LLM text responses."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def parse_json_payload(raw_text: str) -> Any:
    """Extract and parse a JSON object or array from raw LLM text."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM response when JSON was expected")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            text = inner

    # Fallback: locate outermost {...} or [...]
    obj_start = text.find("{")
    arr_start = text.find("[")
    starts = [i for i in (obj_start, arr_start) if i != -1]
    if not starts:
        raise ValueError(f"No JSON structure found in response: {text[:160]}")

    start = min(starts)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = text.rfind(close_ch)
    if end <= start:
        raise ValueError(f"Unclosed JSON structure in response: {text[:160]}")
    return json.loads(text[start : end + 1])
