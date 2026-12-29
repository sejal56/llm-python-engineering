"""Extract structured data from free text with an LLM, validated against a schema.

The LLM is asked to return JSON. Models sometimes return broken JSON, wrap it in
markdown fences, or leave out fields, so the pipeline:
  1. pulls the JSON object out of the reply,
  2. validates it against a small schema,
  3. if validation fails, asks the model again and includes the error message
     so it can fix its answer (a "repair" retry).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


class LLMClient(Protocol):
    """Anything that can answer a prompt with text. Swap in a real provider here."""

    def complete(self, prompt: str) -> str: ...


class ExtractionError(Exception):
    """Raised when no valid result was produced within the retry limit."""


@dataclass(frozen=True)
class Field:
    name: str
    type: type
    required: bool = True


# Schema for a support ticket extracted from an email.
TICKET_SCHEMA = [
    Field("customer_name", str),
    Field("category", str),
    Field("priority", str),
    Field("order_id", str, required=False),
]
ALLOWED_PRIORITIES = {"low", "medium", "high"}
ALLOWED_CATEGORIES = {"billing", "delivery", "technical", "other"}


def build_prompt(text: str, previous_error: str | None = None) -> str:
    prompt = (
        "Extract a support ticket from the email below.\n"
        "Return ONLY a JSON object with keys: customer_name (string), "
        "category (one of billing, delivery, technical, other), "
        "priority (one of low, medium, high), order_id (string or omit).\n\n"
        f"Email:\n{text}\n"
    )
    if previous_error:
        prompt += f"\nYour previous answer was invalid: {previous_error}\nFix it and return valid JSON only.\n"
    return prompt


def extract_json(reply: str) -> dict[str, Any]:
    """Parse JSON from a reply, tolerating markdown code fences and surrounding prose."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", reply, re.DOTALL)
    candidate = fenced.group(1) if fenced else reply
    if not fenced:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object found in reply")
        candidate = candidate[start : end + 1]
    data = json.loads(candidate)
    if not isinstance(data, dict):
        raise ValueError("JSON value is not an object")
    return data


def validate(data: dict[str, Any], schema: list[Field] = TICKET_SCHEMA) -> dict[str, Any]:
    """Check required fields, types and allowed values. Returns a cleaned dict."""
    cleaned: dict[str, Any] = {}
    for field in schema:
        if field.name not in data or data[field.name] is None:
            if field.required:
                raise ValueError(f"missing required field '{field.name}'")
            continue
        value = data[field.name]
        if not isinstance(value, field.type) or isinstance(value, bool):
            raise ValueError(f"field '{field.name}' must be {field.type.__name__}")
        cleaned[field.name] = value.strip() if isinstance(value, str) else value

    if "category" in cleaned and cleaned["category"].lower() not in ALLOWED_CATEGORIES:
        raise ValueError(f"category must be one of {sorted(ALLOWED_CATEGORIES)}")
    if "priority" in cleaned and cleaned["priority"].lower() not in ALLOWED_PRIORITIES:
        raise ValueError(f"priority must be one of {sorted(ALLOWED_PRIORITIES)}")
    for key in ("category", "priority"):
        if key in cleaned:
            cleaned[key] = cleaned[key].lower()
    return cleaned


def extract_ticket(llm: LLMClient, text: str, max_attempts: int = 3) -> dict[str, Any]:
    """Call the LLM until it returns valid structured output, or give up."""
    error: str | None = None
    for _ in range(max_attempts):
        reply = llm.complete(build_prompt(text, error))
        try:
            return validate(extract_json(reply))
        except (ValueError, json.JSONDecodeError) as exc:
            error = str(exc)
    raise ExtractionError(f"no valid output after {max_attempts} attempts; last error: {error}")
