"""Deterministic local stand-in for an LLM. No network or API key is used."""


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        text = prompt.lower()
        if any(word in text for word in ("refund", "money back", "reimbursement")):
            return "Open your order and choose Request refund within 30 days."
        if any(word in text for word in ("delivery", "shipping", "shipment")):
            return "Standard shipping takes three to five business days."
        if "cancel" in text:
            return "You can cancel an order before it leaves the warehouse."
        return f"Local demo answer to: {prompt}"
