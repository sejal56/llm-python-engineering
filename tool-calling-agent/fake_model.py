"""Deterministic local fake model and sample read-only tools. No API calls."""
from __future__ import annotations

import json
import re
from typing import Any

from agent import FinalAnswer, Tool, ToolCall

INVENTORY = {
    "keyboard": {"stock": 12, "price_cents": 4950},
    "mouse": {"stock": 0, "price_cents": 2500},
    "monitor": {"stock": 4, "price_cents": 18000},
}


def lookup_product(product: str) -> dict[str, int]:
    key = product.strip().lower()
    if key not in INVENTORY:
        raise LookupError(f"Unknown product: {product}")
    return dict(INVENTORY[key])


def calculate_total(unit_price_cents: int, quantity: int) -> int:
    if unit_price_cents < 0 or quantity < 1:
        raise ValueError("Price must be non-negative and quantity must be positive")
    return unit_price_cents * quantity


TOOLS = [
    Tool("lookup_product", "Find stock and unit price in cents for a product.", {"product": str}, lookup_product),
    Tool("calculate_total", "Calculate the total price in cents.", {"unit_price_cents": int, "quantity": int}, calculate_total),
]


class FakeShopModel:
    """Understands questions containing a quantity followed by a product name."""

    def next_step(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]):
        question = messages[1]["content"]
        match = re.search(r"(\d+)\s+([a-zA-Z]+)", question)
        if not match:
            return FinalAnswer("Ask a shopping question such as: What is the cost of 3 keyboard?")
        quantity, product = int(match.group(1)), match.group(2).lower()
        results = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}

        if "lookup" not in results:
            return ToolCall("lookup", "lookup_product", {"product": product})
        lookup = results["lookup"]
        if not lookup["ok"]:
            return FinalAnswer(f"I could not answer that: {lookup['error']}")

        info = lookup["result"]
        if "total" not in results:
            return ToolCall("total", "calculate_total",
                            {"unit_price_cents": info["price_cents"], "quantity": quantity})
        total = results["total"]
        if not total["ok"]:
            return FinalAnswer(f"I could not calculate that: {total['error']}")

        availability = "in stock" if info["stock"] >= quantity else f"not enough stock ({info['stock']} available)"
        return FinalAnswer(f"{quantity} x {product} costs USD {total['result'] / 100:.2f}; {availability}.")
