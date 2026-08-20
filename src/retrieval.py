"""Step 4 - turn a question into the most relevant chunks.

This module holds the one genuinely interesting problem in the project.

A naive RAG system embeds the question, grabs the `k` nearest chunks and stops.
That works for "what does NVIDIA say about export controls". It fails badly for
"compare how AMD and Intel describe competition": the nearest five chunks are
whichever five are most similar overall, and they can easily all come from one
company. The model then writes a confident comparison of one company against
itself.

The fix is to detect which companies a question is about and run a separate,
metadata-filtered search for each, then merge. Every company in the question is
guaranteed representation in the context.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from . import config, financials, keyword, rerank, telemetry, vectorstore

# Per-stage timings for the query being served, in milliseconds.
#
# A ContextVar rather than a plain global: under the API, several requests are
# in flight at once, and a shared dict would interleave their measurements into
# numbers belonging to no single query. ContextVars give each request - and each
# asyncio task or thread - its own view, while still keeping the timings out of
# every function signature along the call path.
_timings: ContextVar[dict[str, float]] = ContextVar("retrieval_timings")


def reset_timings() -> None:
    """Start a fresh measurement for the current request."""
    _timings.set({})


def get_timings() -> dict[str, float]:
    """Stage timings accumulated for the current request."""
    return dict(_timings.get({}))


def _add_timing(laps: dict[str, float]) -> None:
    """Accumulate stage timings across the searches of one query.

    A comparison question runs one search per company, so the stages happen
    several times. Recording only the last would make reranking look four
    times cheaper than it is.
    """
    current = dict(_timings.get({}))
    for stage, value in laps.items():
        current[stage] = round(current.get(stage, 0.0) + value, 1)
    _timings.set(current)


# Semiconductor companies a user is likely to ask about that are NOT indexed.
# Answering "what does Broadcom say about tariffs" from Qualcomm's filing would
# be worse than useless, and retrieval alone cannot notice: the question is
# full of on-topic vocabulary and returns confident, well-scored chunks from
# the wrong company. Naming the peers is a small, honest fix for a failure the
# scores cannot see - it is not a general entity check, and does not pretend to
# be one.
UNSUPPORTED_COMPANIES: dict[str, list[str]] = {
    "Broadcom": ["broadcom", "avgo"],
    "TSMC": ["tsmc", "taiwan semiconductor manufacturing"],
    "Samsung": ["samsung"],
    "Micron": ["micron"],
    "Texas Instruments": ["texas instruments"],
    "Marvell": ["marvell"],
    "Analog Devices": ["analog devices"],
    "Apple": ["apple"],
    "Arm Holdings": ["arm holdings"],
}


def detect_unsupported_companies(question: str) -> list[str]:
    """Companies named in the question that this system does not have filings for."""
    lowered = question.lower()
    return [
        name
        for name, aliases in UNSUPPORTED_COMPANIES.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases)
    ]


# Spellings a user might type for each ticker.
COMPANY_ALIASES: dict[str, list[str]] = {
    "NVDA": ["nvidia", "nvda"],
    "AMD": ["amd", "advanced micro devices"],
    "INTC": ["intel", "intc"],
    "QCOM": ["qualcomm", "qcom"],
}


@dataclass
class RetrievedChunk:
    """A chunk returned by search, with its score and how it was found."""

    text: str
    company: str
    ticker: str
    section: str
    fiscal_year: str
    source_url: str
    citation: str
    score: float
    chunk_id: str = ""
    # "semantic", "keyword" or "both" - shown in the UI so it is visible which
    # half of the hybrid search surfaced a given excerpt.
    match: str = "semantic"
    # Cross-encoder score, present only when reranking ran.
    rerank_score: float | None = None


def detect_companies(question: str) -> list[str]:
    """Return the tickers mentioned in `question`.

    An empty list means "no company named" - the caller then searches across
    everything, which is the right behaviour for a question like
    "which companies mention AI competition?".
    """
    lowered = question.lower()
    found: list[str] = []

    for ticker, aliases in COMPANY_ALIASES.items():
        # Word boundaries stop "amd" from matching inside another word.
        if any(re.search(rf"\b{re.escape(a)}\b", lowered) for a in aliases):
            found.append(ticker)

    return found


# Phrases that pin a question to one section of the filing. Kept deliberately
# narrow: a wrong section filter hides the answer entirely, which is worse than
# searching a little too widely.
SECTION_KEYWORDS: dict[str, list[str]] = {
    "Item 1A": ["risk factor", "risk factors", "risks", "what risks", "threats"],
    "Item 7": ["md&a", "management's discussion", "managements discussion"],
}


def detect_section(question: str) -> str | None:
    """Return the 10-K section a question is clearly about, if any.

    "How do AMD and Intel describe competition in their risk factors?" should
    not be answered out of the Business section, which describes competition
    too but in marketing terms rather than as a risk.
    """
    lowered = question.lower()
    for section, keywords in SECTION_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return section
    return None


# Matched against the question to decide whether it spans several companies.
# Regexes rather than substrings because the phrasings vary more than they look:
# "which company", "which of these companies" and "do any of them" all ask the
# same thing, and missing one silently downgrades the search to a single pool
# where one company's chunks can crowd out the rest.
_COMPARISON_PATTERNS = [
    r"\bcompare[ds]?\b",
    r"\bcomparison\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bdiffer(ence|ences|ent|s)?\b",
    r"\bcontrast\b",
    r"\bboth\b",
    r"\bcompanies\b",  # any plural reference covers "which of these companies"
    r"\bwhich\b.*\bcompany\b",  # "which company is most exposed..." ranks all of them
    r"\ball (four|of them)\b",
    r"\beach (company|of them|one)\b",
    r"\bany of (them|these)\b",
    r"\bwho\b.*\b(most|least|more|less)\b",
]


def is_comparison(question: str) -> bool:
    """True when the question asks about more than one company."""
    if len(detect_companies(question)) > 1:
        return True

    lowered = question.lower()
    return any(re.search(pattern, lowered) for pattern in _COMPARISON_PATTERNS)


def _from_metadata(
    text: str, metadata: dict, score: float, chunk_id: str, match: str
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        company=str(metadata.get("company", "")),
        ticker=str(metadata.get("ticker", "")),
        section=str(metadata.get("section", "")),
        fiscal_year=str(metadata.get("fiscal_year", "")),
        source_url=str(metadata.get("source_url", "")),
        citation=str(metadata.get("citation", "")),
        score=score,
        chunk_id=chunk_id,
        match=match,
    )


def _to_retrieved(results: Mapping[str, Any]) -> list[RetrievedChunk]:
    """Reshape Chroma's column-oriented response into objects."""
    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]
    distances = results.get("distances") or [[]]
    ids = results.get("ids") or [[]]

    return [
        _from_metadata(
            text,
            metadata,
            # Chroma returns cosine distance; 1 - distance reads as similarity.
            round(1 - float(distance), 4),
            chunk_id,
            "semantic",
        )
        for text, metadata, distance, chunk_id in zip(
            documents[0], metadatas[0], distances[0], ids[0], strict=True
        )
    ]


def _build_where(tickers: list[str] | None, section: str | None) -> dict | None:
    """Assemble Chroma's metadata filter from the company and section filters."""
    conditions: list[dict] = []

    if tickers:
        conditions.append(
            {"ticker": tickers[0]} if len(tickers) == 1 else {"ticker": {"$in": tickers}}
        )
    if section:
        conditions.append({"section": section})

    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def _semantic_search(
    question: str,
    top_k: int,
    tickers: list[str] | None,
    section: str | None,
) -> list[RetrievedChunk]:
    collection = vectorstore.require_collection()

    results = collection.query(
        # As above: the runtime accepts plain float lists.
        query_embeddings=vectorstore.embed([question]),  # type: ignore[arg-type]
        n_results=min(top_k, max(collection.count(), 1)),
        where=_build_where(tickers, section),
        include=["documents", "metadatas", "distances"],
    )
    return _to_retrieved(results)  # QueryResult is a TypedDict, read here as a mapping


def _keyword_search(
    question: str,
    top_k: int,
    tickers: list[str] | None,
    section: str | None,
) -> list[RetrievedChunk]:
    records = keyword.get_index().search(question, top_k, tickers, section)

    return [
        _from_metadata(record["text"], record["metadata"], 0.0, record["id"], "keyword")
        for record in records
    ]


def _fuse(
    semantic: list[RetrievedChunk],
    keyword_hits: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """Combine two ranked lists with Reciprocal Rank Fusion.

    RRF scores a result by 1/(k + rank) in each list it appears in, and sums
    those. It only uses *positions*, never the underlying scores - which is the
    point, because a cosine similarity of 0.52 and a BM25 score of 8.3 are not
    comparable quantities and any attempt to normalise them is arbitrary.

    A chunk ranked highly by both methods therefore beats one ranked highly by
    only a single method, which is exactly the behaviour worth having: agreement
    between two different notions of relevance is good evidence.
    """
    fused: dict[str, tuple[float, RetrievedChunk]] = {}

    for ranked in (semantic, keyword_hits):
        for rank, chunk in enumerate(ranked, start=1):
            contribution = 1.0 / (config.RRF_K + rank)
            key = chunk.chunk_id

            if key in fused:
                previous_score, previous_chunk = fused[key]
                # Keep the semantic copy: it carries the real similarity score.
                winner = previous_chunk if previous_chunk.match == "semantic" else chunk
                winner.match = "both"
                fused[key] = (previous_score + contribution, winner)
            else:
                fused[key] = (contribution, chunk)

    ordered = sorted(fused.values(), key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ordered[:top_k]]


def search(
    question: str,
    top_k: int = config.TOP_K,
    tickers: list[str] | None = None,
    section: str | None = None,
) -> list[RetrievedChunk]:
    """Hybrid search: semantic and keyword results, fused.

    Each half is asked for more candidates than we ultimately need, so that a
    chunk ranked mid-table by one method still has a chance to win on the
    combined score. When reranking is enabled the fused list is kept longer
    still and the cross-encoder makes the final cut.
    """
    candidates = max(top_k * config.CANDIDATE_MULTIPLIER, 25)

    watch = telemetry.Stopwatch()
    with watch.stage("semantic"):
        semantic = _semantic_search(question, candidates, tickers, section)
    with watch.stage("keyword"):
        keyword_hits = _keyword_search(question, candidates, tickers, section)

    if not config.USE_RERANKER:
        _add_timing(watch.laps)
        return _fuse(semantic, keyword_hits, top_k)

    pool = _fuse(semantic, keyword_hits, max(config.RERANK_POOL, top_k))
    with watch.stage("rerank"):
        results = rerank.rerank(question, pool, top_k)

    _add_timing(watch.laps)
    return results


def wants_financial_data(question: str) -> bool:
    """True when a question should be answered from XBRL rather than from text.

    The keyword test alone is too eager: "what risks does NVIDIA cite about
    revenue concentration" contains "revenue" but wants the risk factors, not
    the income statement. A question that names a section, or asks about risk,
    is therefore always routed to the narrative text.
    """
    if not financials.is_financial_question(question):
        return False
    if detect_section(question) or "risk" in question.lower():
        return False
    return bool(financials.load())


def _financial_chunks(tickers: list[str]) -> list[RetrievedChunk]:
    """Wrap XBRL figures as chunks so the rest of the pipeline is unchanged."""
    records = financials.as_excerpts(tickers)

    # For multi-company questions, a pre-sorted ranking goes first: it is the
    # excerpt the model needs most and the one it cannot derive reliably.
    ranking = financials.ranking_excerpt(tickers)
    if ranking:
        records = [ranking, *records]

    return [
        RetrievedChunk(
            text=record["text"],
            company=record["company"],
            ticker=record["ticker"],
            section="XBRL financial data",
            fiscal_year=record["fiscal_year"],
            source_url="https://www.sec.gov/cgi-bin/browse-edgar",
            citation=record["citation"],
            score=1.0,
            chunk_id=f"xbrl-{record['ticker']}",
            match="structured data",
        )
        for record in records
    ]


def _search_with_fallback(
    question: str,
    top_k: int,
    tickers: list[str] | None,
    section: str | None,
) -> list[RetrievedChunk]:
    """Search with the section filter, dropping it if it returns nothing.

    Not every company has every section - Intel's latest 10-K has no usable
    Item 1 - and an empty result for one company is exactly the silent gap the
    per-company strategy exists to prevent.
    """
    results = search(question, top_k=top_k, tickers=tickers, section=section)
    if not results and section:
        results = search(question, top_k=top_k, tickers=tickers)
    return results


def search_per_company(
    question: str,
    tickers: list[str],
    top_k_each: int = config.TOP_K_PER_COMPANY,
    section: str | None = None,
) -> list[RetrievedChunk]:
    """Run one filtered search per company and merge the results.

    This is what stops a comparison from being answered out of a single
    company's filing.
    """
    merged: list[RetrievedChunk] = []
    for ticker in tickers:
        merged.extend(_search_with_fallback(question, top_k_each, [ticker], section))
    return merged


def retrieve(question: str) -> tuple[list[RetrievedChunk], str]:
    """Pick a retrieval strategy for `question` and run it.

    Returns the chunks and a description of the strategy used, so the UI can
    show which path was taken.
    """
    reset_timings()

    mentioned = detect_companies(question)
    section = detect_section(question)
    suffix = f", {section}" if section else ""

    if wants_financial_data(question):
        targets = mentioned or list(config.COMPANIES)
        chunks = _financial_chunks(targets)
        if chunks:
            return chunks, f"XBRL financials ({', '.join(targets)})"

    if is_comparison(question):
        # No company named but clearly comparative ("which company...") - cover all.
        targets = mentioned if len(mentioned) > 1 else list(config.COMPANIES)
        chunks = search_per_company(question, targets, section=section)
        return chunks, f"per-company ({', '.join(targets)}{suffix})"

    if len(mentioned) == 1:
        chunks = _search_with_fallback(question, config.TOP_K, mentioned, section)
        return chunks, f"filtered ({mentioned[0]}{suffix})"

    chunks = _search_with_fallback(question, config.TOP_K, None, section)
    return chunks, f"global{suffix or ''}"
