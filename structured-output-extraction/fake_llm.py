"""A local stand-in for an LLM API. No network calls, no API key, no cost.

It returns scripted replies in order, which lets the demo and tests show how the
extractor handles messy model output.
"""
from __future__ import annotations


class FakeLLM:
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._replies:
            raise RuntimeError("FakeLLM has no more scripted replies")
        return self._replies.pop(0)
