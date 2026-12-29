"""Run: python3 demo.py"""
from extractor import ExtractionError, extract_ticket
from fake_llm import FakeLLM

EMAIL = """Hi, I'm Priya. My order ORD-1042 still hasn't arrived after two weeks.
This is really urgent, I need it for an event tomorrow."""

# The fake model first returns JSON in a markdown fence with a bad priority,
# then fixes itself after seeing the validation error.
llm = FakeLLM([
    'Sure! Here is the result:\n```json\n{"customer_name": "Priya", "category": "delivery", '
    '"priority": "urgent", "order_id": "ORD-1042"}\n```',
    '{"customer_name": "Priya", "category": "Delivery", "priority": "High", "order_id": "ORD-1042"}',
])

try:
    ticket = extract_ticket(llm, EMAIL)
    print("Extracted ticket:", ticket)
    print("LLM calls:", len(llm.prompts))
    print("Second prompt included feedback:", "previous answer was invalid" in llm.prompts[1])
except ExtractionError as exc:
    print("Failed:", exc)
