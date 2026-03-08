# Token Budget Context Builder

A tiny Python utility that builds a compact RAG context under a token budget.

It helps reduce LLM cost by selecting only the most query-relevant sentences from source documents.

## Features
- Zero third-party dependencies
- Fast keyword-based relevance scoring
- Hard token budget enforcement
- Simple CLI for local pipelines

## Usage
```bash
python context_builder.py \
  --query "how to rotate API keys safely" \
  --docs docs/security.md docs/runbook.txt \
  --max-tokens 180
```

## Output
- Prints selected context
- Shows token estimate and source sentence count

## Why this is useful
In many AI apps, most prompt tokens come from oversized context blocks. This tool trims context before inference to keep quality while lowering spend.
