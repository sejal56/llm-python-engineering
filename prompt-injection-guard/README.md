# Input and Output Guardrails for an LLM (Python)

## Purpose
A support assistant should stop suspicious instructions before calling a model, avoid sending personal data to it, and check the model's answer before showing it to the user.

## Concept
- **Heuristic prompt-injection detection**: weighted patterns detect attempts to override instructions, reveal the system prompt, change the assistant's role or insert fake role delimiters. Unicode normalization and removal of invisible characters happen first.
- Both the user's message and untrusted reference documents are checked. A blocked request never reaches the model.
- **PII redaction**: email addresses, phone numbers and payment card numbers are replaced before the model call and again in the output. Card numbers must pass the Luhn checksum.
- **System-prompt leak check**: the response is blocked if it repeats six consecutive words from the system prompt, ignoring case and punctuation.
- Requests that exceed the input length limit are rejected.

**The LLM is a local fake** in `fake_llm.py`. All example email addresses, phone numbers and card numbers are fictional or standard test values.

These guardrails are only one layer of defense. Heuristics can miss paraphrased or encoded attacks and can block legitimate messages. Do not put actual secrets in a system prompt, and enforce permissions outside the model.

Requires Python 3.10+ and only the standard library. No network, API key or paid service is used.

## How to run
```bash
python3 demo.py
```

## How to test
```bash
python3 -m unittest -v
```
