"""Keyword search over the same chunks, using BM25.

Embeddings match on meaning, which is what makes them good at paraphrase - and
exactly what makes them miss a specific term. Ask about "cybersecurity" and
every risk-factor chunk looks vaguely relevant, so the one chunk that actually
contains the word gets crowded out by generic neighbours.

BM25 is the classic keyword ranking function: it rewards chunks containing the
query's words, and weights each word by how rare it is across the collection.
"cybersecurity" appears in few chunks, so it counts heavily; "the" appears
everywhere and counts for nothing.

The two methods fail in opposite directions, which is why combining them works
better than either alone.
"""

from __future__ import annotations

import re

from . import vectorstore

_index = None


# Words stripped from the *query* only - documents keep every word.
#
# Two groups, both harmful for different reasons. Company names: the search is
# already filtered to a company, so leaving "AMD" in the query simply rewards
# whichever chunk repeats the name most - which turned out to be a boilerplate
# forward-looking-statements paragraph, beating all thirteen chunks that
# actually discussed third-party foundries. Question scaffolding ("compare",
# "describe", "what") carries no topic information but does carry BM25 weight.
QUERY_STOPWORDS = {
    # company names and tickers
    "nvidia",
    "nvda",
    "amd",
    "advanced",
    "micro",
    "devices",
    "intel",
    "intc",
    "qualcomm",
    "qcom",
    "company",
    "companies",
    # question scaffolding
    "compare",
    "comparison",
    "contrast",
    "describe",
    "describes",
    "description",
    "what",
    "which",
    "how",
    "why",
    "who",
    "does",
    "do",
    "did",
    "say",
    "says",
    "cite",
    "cites",
    "mention",
    "mentions",
    "discuss",
    "discusses",
    "flag",
    "flags",
    "tell",
    "give",
    "these",
    "their",
    "them",
    "its",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "for",
    "and",
    "or",
    "is",
    "are",
    "as",
    "about",
    "with",
    "from",
    "any",
    "each",
    "both",
    "that",
    "this",
    "it",
}


def tokenize(text: str) -> list[str]:
    """Lowercase and split on anything that is not a letter or digit."""
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def tokenize_query(text: str) -> list[str]:
    """Tokenize a question, dropping words that would only add noise.

    If every token is a stopword the query is left intact - an empty query
    would score nothing at all, and a weak ranking beats no ranking.
    """
    tokens = tokenize(text)
    filtered = [token for token in tokens if token not in QUERY_STOPWORDS]
    return filtered or tokens


class KeywordIndex:
    """BM25 over every chunk in the collection, with metadata kept alongside."""

    def __init__(self, records: list[dict]):
        from rank_bm25 import BM25Okapi

        self.records = records
        self.bm25 = BM25Okapi([tokenize(record["text"]) for record in records])

    def search(
        self,
        query: str,
        top_k: int,
        tickers: list[str] | None = None,
        section: str | None = None,
    ) -> list[dict]:
        """Return the best-scoring records, after applying metadata filters.

        Scoring runs over the whole collection and filtering happens afterwards.
        With ~1,200 chunks that is instant, and it keeps the filter logic
        identical to the vector side.
        """
        scores = self.bm25.get_scores(tokenize_query(query))

        scored = []
        for record, score in zip(self.records, scores, strict=True):
            if score <= 0:
                continue
            if tickers and record["metadata"]["ticker"] not in tickers:
                continue
            if section and record["metadata"]["section"] != section:
                continue
            scored.append((score, record))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [record for _, record in scored[:top_k]]


def get_index() -> KeywordIndex:
    """Build the BM25 index once per process and reuse it."""
    global _index
    if _index is None:
        collection = vectorstore.require_collection()
        data = collection.get(include=["documents", "metadatas"])

        # Chroma types these as optional. They are present for a collection
        # that has documents, but zip(strict=True) would raise on None, so the
        # empty-list fallbacks keep a malformed store from crashing startup.
        ids = data["ids"] or []
        documents = data["documents"] or []
        metadatas = data["metadatas"] or []

        records = [
            {"id": chunk_id, "text": text, "metadata": metadata}
            for chunk_id, text, metadata in zip(ids, documents, metadatas, strict=True)
        ]
        _index = KeywordIndex(records)

    return _index
