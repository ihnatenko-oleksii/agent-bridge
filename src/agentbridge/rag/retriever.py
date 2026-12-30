"""Hybrid BM25 + optional dense-vector retriever for client architecture documents."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from agentbridge.rag.ingest import DocumentChunk

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+-]*")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def _bm25_scores(
    query_tokens: list[str],
    doc_tokens: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(doc_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    avg_dl = sum(len(tokens) for tokens in doc_tokens) / n_docs
    if avg_dl == 0:
        return [0.0] * n_docs

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for term in set(tokens):
            df[term] += 1

    scores: list[float] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_relevant_chunks(
    query: str,
    chunks: list[DocumentChunk],
    *,
    top_k: int = 5,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the most relevant client-doc chunks with BM25 (plus RRF if embed_fn is supplied)."""
    if not chunks or top_k <= 0:
        return []

    query_tokens = _tokenize(query)
    doc_tokens = [_tokenize(chunk.text) for chunk in chunks]
    bm25 = _bm25_scores(query_tokens, doc_tokens)

    if embed_fn is not None:
        vectors = embed_fn([query, *[chunk.text for chunk in chunks]])
        q_vec = vectors[0]
        dense = [_cosine_similarity(q_vec, vec) for vec in vectors[1:]]

        bm25_order = sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)
        dense_order = sorted(range(len(chunks)), key=lambda i: dense[i], reverse=True)
        rrf_k = 60.0
        combined = [0.0] * len(chunks)
        for rank, idx in enumerate(bm25_order, start=1):
            combined[idx] += 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(dense_order, start=1):
            combined[idx] += 1.0 / (rrf_k + rank)
        scores = combined
    else:
        scores = bm25

    ranked_indices = sorted(range(len(chunks)), key=lambda i: (scores[i], -i), reverse=True)
    selected = ranked_indices[:top_k]

    return [
        {
            "doc_id": chunks[idx].doc_id,
            "chunk_index": chunks[idx].chunk_index,
            "citation": chunks[idx].citation,
            "text": chunks[idx].text,
            "score": round(scores[idx], 4),
        }
        for idx in selected
    ]
