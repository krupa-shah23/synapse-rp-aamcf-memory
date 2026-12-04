"""Parse a teacher LLM reply. Never invents a label."""

from __future__ import annotations

import json


def parse_label(text: str) -> dict:
    """First JSON object in text -> {label, reason, ok}. ok=False and label=None on failure."""
    failed = {"label": None, "reason": "", "ok": False}
    decoder = json.JSONDecoder()
    start = (text or "").find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        label = obj.get("label")
        if type(label) is not int or label not in (0, 1):
            return failed
        return {"label": label, "reason": str(obj.get("reason", "")), "ok": True}
    return failed
