# LLM Tool-Calling Agent Loop (Python)

## Purpose
A shopping assistant that answers price and stock questions by calling tools. It looks up a product, uses the returned price to calculate a total, and then writes a final answer.

## Concept
- The model **does not execute tools itself**. It returns a tool request; the host application decides whether and how to run it.
- The host allows only registered tools and validates argument names and types.
- Each result is appended to the conversation with the matching `tool_call_id`, and the model is called again.
- Expected tool errors (unknown tool, bad arguments, missing product) go back to the model so it can correct itself or explain the problem.
- Limits on model calls and on tool calls per step prevent runaway loops.
- Each run has its own conversation history. The model receives a copy of that history.

**No paid API is used.** `FakeShopModel` is a deterministic, rule-based local stand-in for an LLM. To connect a real LLM, implement the `ChatModel` protocol in `agent.py` and translate its tool-call messages to the provider's format.

Uses only the Python standard library (Python 3.10+).

## How to run
```bash
python3 demo.py
```

## How to test
```bash
python3 -m unittest -v
```
