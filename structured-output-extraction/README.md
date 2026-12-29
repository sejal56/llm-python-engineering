# Structured Output Extraction with Validation and Repair Retries (Python)

## Purpose
Turn free text (here, a customer support email) into structured JSON that application code can trust. Getting reliable structured output from an LLM is one of the most common tasks in LLM engineering.

## Concept
- **Schema validation**: the reply must be a JSON object with the required fields, correct types and allowed values (`category`, `priority`).
- **Tolerant parsing**: models often wrap JSON in markdown fences or add prose; the parser extracts the JSON object anyway.
- **Repair retries**: if parsing or validation fails, the next prompt includes the exact error so the model can correct itself. After a fixed number of attempts the pipeline fails loudly instead of returning bad data.
- **Swappable client**: the extractor depends only on a small `LLMClient` interface (`complete(prompt) -> str`).

**No paid API is used.** `fake_llm.py` is a local fake that returns scripted replies, so the example runs offline with no API key. To use a real model, write a class with a `complete` method that calls the provider.

Uses only the Python standard library (Python 3.10+).

## How to run
```bash
python3 demo.py
```

Expected: the first fake reply has an invalid priority, the retry succeeds, and the extracted ticket is printed.

## How to test
```bash
python3 -m unittest -v
```
