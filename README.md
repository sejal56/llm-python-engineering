# llm-python-engineering
Python projects covering LLM APIs, structured outputs, tool calling, streaming, and document processing.

## Projects

- [structured-output-extraction](structured-output-extraction/) - Python pipeline that extracts schema-validated JSON from LLM replies, with tolerant parsing and repair retries (local fake LLM).
- [tool-calling-agent](tool-calling-agent/) - Python LLM agent loop that validates and executes tool calls, returns errors to the model and enforces step limits (local fake LLM).
- [semantic-cache](semantic-cache/) - Python semantic cache for LLM calls using cosine similarity, isolated namespaces, TTL and LRU eviction (local fake LLM).
- [prompt-injection-guard](prompt-injection-guard/) - Python input and output guardrails for LLM calls with prompt-injection detection, PII redaction and system-prompt leak checks (local fake LLM).
