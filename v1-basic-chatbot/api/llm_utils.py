"""Shared helpers for normalizing responses from language models."""

import json
import re
from typing import Any


def normalize_llm_content(content: Any) -> str:
    """Convert common LangChain response content shapes to text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        return "".join(text_parts).strip()

    return str(content).strip()


def parse_json_response(content: Any) -> Any:
    """Parse JSON from an LLM response, including fenced code blocks."""
    text = normalize_llm_content(content)

    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    elif text.startswith("```"):
        closing = text.find("```", 3)
        text = text[3:closing] if closing >= 0 else text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    return json.loads(text)
