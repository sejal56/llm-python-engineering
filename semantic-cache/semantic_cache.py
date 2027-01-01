"""A small in-memory semantic cache for LLM requests."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Callable, Mapping

Vector = Mapping[str, float]

STOP_WORDS = {
    "a", "an", "the", "i", "me", "my", "you", "your", "please", "can", "could",
    "do", "does", "is", "are", "to", "of", "how", "what", "tell", "about", "it",
}
SYNONYMS = {
    "refund": "refund", "refunds": "refund", "reimbursement": "refund",
    "get": "request", "obtain": "request", "request": "request",
    "cancel": "cancel", "cancellation": "cancel",
    "order": "order", "orders": "order", "purchase": "order",
    "delivery": "shipping", "deliver": "shipping", "shipment": "shipping",
    "shipping": "shipping",
    "change": "change", "modify": "change", "update": "change",
    "cost": "price", "price": "price", "pricing": "price",
    "track": "track", "tracking": "track", "locate": "track",
}
NEGATIONS = {
    "no", "not", "never", "without", "cannot", "can't", "don't", "doesn't",
    "won't", "isn't", "aren't", "unable", "except",
}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def local_embed(text: str) -> dict[str, float]:
    """Offline embedding: normalize common synonyms and count the remaining words."""
    normalized = text.lower()
    normalized = re.sub(r"\bmoney back\b", "refund", normalized)
    return dict(Counter(
        SYNONYMS.get(word, word)
        for word in tokens(normalized)
        if word not in STOP_WORDS
    ))


def cosine(left: Vector, right: Vector) -> float:
    for vector in (left, right):
        if any(not math.isfinite(value) for value in vector.values()):
            raise ValueError("Embedding contains a non-finite value")
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


def critical_details(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Details that must match exactly even when two prompts look similar."""
    words = tokens(text)
    numbers = tuple(re.findall(r"\d+", text))
    negations = tuple(sorted("not" if word == "cannot" else word
                             for word in words if word in NEGATIONS))
    return numbers, negations


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    size: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass(frozen=True)
class Response:
    answer: str
    cached: bool
    similarity: float | None = None


@dataclass
class _Entry:
    prompt: str
    namespace: tuple[str, ...]
    vector: dict[str, float]
    details: tuple[tuple[str, ...], tuple[str, ...]]
    answer: str
    expires_at: float


class SemanticCache:
    def __init__(
        self,
        llm: Callable[[str], str],
        embed: Callable[[str], Vector] = local_embed,
        *,
        threshold: float = 0.85,
        capacity: int = 100,
        ttl_seconds: float = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if capacity < 1 or ttl_seconds <= 0:
            raise ValueError("capacity and ttl_seconds must be positive")
        self._llm = llm
        self._embed = embed
        self._threshold = threshold
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._next_id = 0
        self._hits = 0
        self._misses = 0
        self._generation = 0
        self._lock = threading.Lock()

    def ask(self, prompt: str, *, tenant: str = "default", model: str = "fake-v1",
            system: str = "") -> Response:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        namespace = (tenant, model, system)
        vector = dict(self._embed(prompt))
        cosine(vector, vector)  # Validate the embedding before storing it.
        details = critical_details(prompt)

        with self._lock:
            self._expire()
            best_id = None
            best_score = -1.0
            exact = " ".join(prompt.lower().split())
            for entry_id, entry in self._entries.items():
                if entry.namespace != namespace or entry.details != details:
                    continue
                score = 1.0 if entry.prompt == exact else cosine(vector, entry.vector)
                if score >= self._threshold and score > best_score:
                    best_id, best_score = entry_id, score
            if best_id is not None:
                self._entries.move_to_end(best_id)
                self._hits += 1
                return Response(self._entries[best_id].answer, True, round(best_score, 4))
            self._misses += 1
            generation = self._generation

        # Do not hold the cache lock while waiting for the model.
        answer = self._llm(prompt)
        if not isinstance(answer, str):
            raise TypeError("LLM must return a string")

        with self._lock:
            # A clear() during the model call prevents this result from being stored.
            if generation == self._generation:
                self._expire()
                self._entries[self._next_id] = _Entry(
                    exact, namespace, vector, details, answer, self._clock() + self._ttl
                )
                self._next_id += 1
                while len(self._entries) > self._capacity:
                    self._entries.popitem(last=False)
        return Response(answer, False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._generation += 1

    def stats(self) -> CacheStats:
        with self._lock:
            self._expire()
            return CacheStats(self._hits, self._misses, len(self._entries))

    def _expire(self) -> None:
        now = self._clock()
        for entry_id in [key for key, entry in self._entries.items()
                         if entry.expires_at <= now]:
            del self._entries[entry_id]
