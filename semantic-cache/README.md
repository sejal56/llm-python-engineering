# Semantic Cache for LLM Calls (Python)

## Purpose
Many users ask an assistant the same question in different words. This project reuses an earlier answer when a new prompt is similar enough, reducing the number of model calls.

## Concept
- Prompts are converted to vectors, and **cosine similarity** measures how close they are. A cached answer is reused only above a configurable threshold.
- **Namespace isolation**: tenant, model and system prompt must all match.
- **Exact-match guards**: different numbers or negations prevent reuse, because similar wording can change the meaning.
- **TTL and LRU eviction** limit how old cached answers become and how much memory the cache uses.
- Model errors are not cached, and cache statistics show hits and misses.

**Both the LLM and the embeddings are local fakes.** The LLM returns fixed demo answers, and the embedding normalizes a small set of synonyms. A real application would pass its own embedding function and LLM to \`SemanticCache\`; the embedding must return a sparse mapping from feature names to numbers. This cache is single-process and scans stored entries linearly.

Requires Python 3.10+ and only the standard library. No network, API key or paid service is used.

## How to run
\`\`\`bash
python3 demo.py
\`\`\`

## How to test
\`\`\`bash
python3 -m unittest -v
\`\`\`
