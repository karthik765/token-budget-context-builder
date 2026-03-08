#!/usr/bin/env python3
import argparse
import math
import re
from pathlib import Path
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str):
    return [w.lower() for w in WORD_RE.findall(text)]


def est_tokens(text: str) -> int:
    # Practical approximation for many BPE tokenizers
    return max(1, math.ceil(len(text) / 4))


def split_sentences(text: str):
    parts = SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def score_sentence(sentence: str, q_terms, global_df, n_sentences):
    terms = tokenize(sentence)
    if not terms:
        return 0.0
    tf = Counter(terms)
    score = 0.0
    length_penalty = 1.0 / (1.0 + 0.02 * max(0, len(terms) - 25))
    for t in q_terms:
        if t in tf:
            df = global_df.get(t, 1)
            idf = math.log((n_sentences + 1) / (df + 0.5))
            score += (1 + math.log1p(tf[t])) * idf
    return score * length_penalty


def build_context(query: str, docs: list[str], max_tokens: int):
    sentences = []
    for p in docs:
        text = Path(p).read_text(encoding="utf-8", errors="ignore")
        sentences.extend(split_sentences(text))

    if not sentences:
        return []

    q_terms = tokenize(query)
    if not q_terms:
        q_terms = []

    # Document frequency across sentences
    df = Counter()
    for s in sentences:
        for t in set(tokenize(s)):
            df[t] += 1

    ranked = sorted(
        (
            (score_sentence(s, q_terms, df, len(sentences)), s)
            for s in sentences
        ),
        key=lambda x: x[0],
        reverse=True,
    )

    chosen = []
    used = 0
    for score, sent in ranked:
        if score <= 0 and chosen:
            break
        t = est_tokens(sent)
        if used + t <= max_tokens:
            chosen.append(sent)
            used += t

    return chosen


def main():
    ap = argparse.ArgumentParser(description="Build compact context under token budget")
    ap.add_argument("--query", required=True, help="User query")
    ap.add_argument("--docs", nargs="+", required=True, help="Input text/markdown files")
    ap.add_argument("--max-tokens", type=int, default=200, help="Token budget (estimated)")
    args = ap.parse_args()

    selected = build_context(args.query, args.docs, args.max_tokens)
    out = "\n".join(selected)
    print(out)
    print("\n---")
    print(f"Estimated tokens: {est_tokens(out)} / {args.max_tokens}")
    print(f"Selected sentences: {len(selected)}")


if __name__ == "__main__":
    main()
