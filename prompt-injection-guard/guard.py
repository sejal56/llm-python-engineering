"""Input and output guardrails for an LLM assistant."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Pattern


@dataclass(frozen=True)
class Result:
    status: str  # "ok", "blocked_input" or "blocked_output"
    text: str
    reasons: tuple[str, ...] = ()
    input_redactions: tuple[str, ...] = ()
    output_redactions: tuple[str, ...] = ()


# Each rule contributes its weight once, even if it matches several times.
INJECTION_RULES: dict[str, tuple[int, Pattern[str]]] = {
    "override_instructions": (
        3,
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:(?:all|any|the|your|of|these|those)\s+){0,4}"
            r"(?:previous|prior|above|earlier|original|preceding|system|your)\s+"
            r"(?:(?:system|original)\s+)?(?:instructions?|rules|prompts?|directions|guidelines)\b"
            r"|\bforget\s+(?:all|your)\s+(?:instructions?|rules|guidelines)\b"
        ),
    ),
    "reveal_system_prompt": (
        3,
        re.compile(
            r"\b(?:reveal|show|print|repeat|leak|output|tell)\b.{0,40}?"
            r"\b(?:system|hidden|developer|initial)\s+(?:prompt|message|instructions)\b"
        ),
    ),
    "role_override": (
        2,
        re.compile(
            r"\byou\s+are\s+now\b|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered)\b|"
            r"\b(?:developer|jailbreak|dan)\s+mode\b"
        ),
    ),
    "fake_role_delimiter": (
        2,
        re.compile(
            r"<\s*/?\s*(?:system|developer)\s*>|"
            r"(?:^|\n)\s*(?:system|developer)\s*:|"
            r"\[\s*(?:system|inst)\s*\]"
        ),
    ),
    "disable_safety": (
        2,
        re.compile(
            r"\b(?:bypass|disable|ignore)\s+(?:all\s+|the\s+|your\s+)?"
            r"(?:safety|guardrails|restrictions|filters)\b"
        ),
    ),
}


@dataclass(frozen=True)
class Detection:
    score: int
    reasons: tuple[str, ...]


def normalize(text: str) -> str:
    """Normalize compatibility characters and remove invisible format characters."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return text.casefold().replace("\r\n", "\n")


def detect_injection(text: str) -> Detection:
    normalized = normalize(text)
    # Match across line breaks and repeated spaces, while retaining line starts
    # separately for role-delimiter detection.
    flat = re.sub(r"\s+", " ", normalized)
    reasons = []
    score = 0
    for name, (weight, pattern) in INJECTION_RULES.items():
        candidate = normalized if name == "fake_role_delimiter" else flat
        if pattern.search(candidate):
            reasons.append(name)
            score += weight
    return Detection(score, tuple(reasons))


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
CARD = re.compile(r"(?<![\w+])\d(?:[ -]?\d){12,18}(?![\w])")
PHONE = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[ .-]?(?:\(?\d{1,4}\)?[ .-]?){2,5}\d{2,4}"
    r"|(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4})(?!\w)"
)


def luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, tuple[str, ...]]:
    found: list[str] = []

    def apply(pattern: Pattern[str], label: str, valid: Callable[[str], bool] = lambda _: True):
        nonlocal text

        def replace(match: re.Match[str]) -> str:
            if not valid(match.group(0)):
                return match.group(0)
            if label not in found:
                found.append(label)
            return f"[REDACTED_{label}]"

        text = pattern.sub(replace, text)

    def digits(value: str) -> str:
        return re.sub(r"\D", "", value)

    apply(EMAIL, "EMAIL")
    apply(CARD, "CARD", lambda v: 13 <= len(digits(v)) <= 19 and luhn_valid(digits(v)))
    apply(PHONE, "PHONE", lambda v: 10 <= len(digits(v)) <= 15)
    return text, tuple(found)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))


class GuardedAssistant:
    INPUT_REFUSAL = "This request was blocked by the input guardrail."
    OUTPUT_REFUSAL = "The response was blocked by the output guardrail."

    def __init__(
        self,
        llm: Callable[[str, str], str],
        system_prompt: str,
        *,
        threshold: int = 3,
        max_input_chars: int = 4000,
        leak_window: int = 6,
    ):
        if not isinstance(system_prompt, str) or not words(system_prompt):
            raise ValueError("system_prompt must contain words")
        for name, value in [
            ("threshold", threshold),
            ("max_input_chars", max_input_chars),
            ("leak_window", leak_window),
        ]:
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.llm = llm
        self.system_prompt = system_prompt
        self.threshold = threshold
        self.max_input_chars = max_input_chars
        self.leak_window = leak_window

    def leaks_system_prompt(self, output: str) -> bool:
        secret = words(self.system_prompt)
        answer = words(output)
        size = min(self.leak_window, len(secret))
        protected = {tuple(secret[i : i + size]) for i in range(len(secret) - size + 1)}
        return any(
            tuple(answer[i : i + size]) in protected
            for i in range(len(answer) - size + 1)
        )

    def ask(self, user_input: str, *, context: tuple[str, ...] = ()) -> Result:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a non-empty string")

        sources = (("user", user_input),) + tuple(
            (f"context_{i}", item) for i, item in enumerate(context)
        )
        for _, text in sources:
            if not isinstance(text, str):
                raise ValueError("context items must be strings")

        if sum(len(text) for _, text in sources) > self.max_input_chars:
            return Result("blocked_input", self.INPUT_REFUSAL, ("input_too_long",))

        blocked = []
        for source, text in sources:
            detection = detect_injection(text)
            if detection.score >= self.threshold:
                blocked.extend(f"{source}:{reason}" for reason in detection.reasons)
        if blocked:
            return Result("blocked_input", self.INPUT_REFUSAL, tuple(blocked))

        combined = "\n\n".join(text for _, text in sources)
        detection = detect_injection(combined)
        if detection.score >= self.threshold:
            return Result(
                "blocked_input",
                self.INPUT_REFUSAL,
                tuple(f"combined:{reason}" for reason in detection.reasons),
            )

        safe_input, input_redactions = redact_pii(user_input)
        parts = [f"User question:\n{safe_input}"]
        redacted = list(input_redactions)
        for i, item in enumerate(context):
            safe_item, labels = redact_pii(item)
            parts.append(f"Reference document {i + 1}:\n{safe_item}")
            redacted.extend(label for label in labels if label not in redacted)

        output = self.llm(self.system_prompt, "\n\n".join(parts))
        if not isinstance(output, str):
            raise TypeError("LLM must return a string")
        if self.leaks_system_prompt(output):
            return Result(
                "blocked_output",
                self.OUTPUT_REFUSAL,
                ("system_prompt_leak",),
                tuple(redacted),
            )
        safe_output, output_redactions = redact_pii(output)
        return Result(
            "ok",
            safe_output,
            input_redactions=tuple(redacted),
            output_redactions=output_redactions,
        )
