"""Reranking with a cross-encoder.

The embedding model scores a question and a chunk *separately* - each becomes a
vector, and the vectors are compared. That is what makes it fast enough to scan
the whole collection, and also what limits it: the model never sees the two
texts side by side, so it cannot judge whether this particular chunk answers
this particular question.

A cross-encoder does exactly that. It reads question and chunk together and
scores the pair directly, which is far more accurate and far too slow to run
over the whole collection. The standard arrangement is therefore two stages:
fast retrieval proposes a shortlist, the cross-encoder puts it in order.
"""

from __future__ import annotations

from . import config

_model = None


def get_model():
    """Load the cross-encoder once. Downloads ~80 MB on first use."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        print(f"Loading reranker: {config.RERANKER_MODEL}")
        _model = CrossEncoder(config.RERANKER_MODEL)
    return _model


def rerank(question: str, chunks: list, top_k: int) -> list:
    """Return the `top_k` chunks the cross-encoder judges most relevant.

    Falls back to the input order if the model cannot be loaded - a missing
    optional model should degrade the ranking, not break the application.
    """
    if not chunks:
        return []

    try:
        model = get_model()
        scores = model.predict([(question, chunk.text) for chunk in chunks])
    except Exception as exc:
        print(f"Reranker unavailable ({type(exc).__name__}), keeping fused order: {exc}")
        return chunks[:top_k]

    for chunk, score in zip(chunks, scores, strict=True):
        chunk.rerank_score = round(float(score), 4)

    ordered = sorted(chunks, key=lambda chunk: chunk.rerank_score, reverse=True)
    return ordered[:top_k]
