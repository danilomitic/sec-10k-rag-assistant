"""Request and response models for the HTTP API.

These are the contract. They exist separately from the internal dataclasses in
`src/` on purpose: the pipeline's shape should be free to change without
breaking clients, and a client should never receive an internal field just
because it happened to be on an object.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src import config


class Turn(BaseModel):
    """One previous exchange, used to resolve follow-up questions."""

    question: str = Field(..., max_length=config.MAX_QUESTION_CHARS)
    answer: str = Field("", max_length=20_000)


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=config.MAX_QUESTION_CHARS,
        description="A question about the indexed filings.",
        examples=["Compare how AMD and Intel describe competition in their risk factors."],
    )
    provider: str | None = Field(
        None,
        pattern="^(ollama|claude|openai)$",
        description="Overrides the server's configured LLM provider.",
    )
    history: list[Turn] = Field(
        default_factory=list,
        max_length=config.MAX_HISTORY_TURNS,
        description="Previous turns, oldest first, so follow-ups can be resolved.",
    )


class SearchRequest(BaseModel):
    """Retrieval without generation - no model is called."""

    query: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(config.TOP_K, ge=1, le=20)
    tickers: list[str] | None = Field(
        None, description="Restrict to these companies. Omit to let routing decide."
    )
    section: str | None = Field(
        None, description='Restrict to one section, e.g. "Item 1A".'
    )


class SourceOut(BaseModel):
    index: int = Field(..., description="The number this excerpt is cited by, e.g. [1].")
    company: str
    ticker: str
    section: str
    fiscal_year: str
    citation: str
    match: str = Field(..., description="semantic, keyword, both, or structured data.")
    score: float
    rerank_score: float | None = None
    text: str
    source_url: str = ""


class CitationOut(BaseModel):
    cited: list[int]
    invalid: list[int] = Field(..., description="Cited numbers with no such source.")
    unused: list[int]
    coverage: float = Field(..., description="Share of sentences carrying a citation.")
    has_problems: bool
    summary: str


class AskResponse(BaseModel):
    request_id: str
    question: str
    search_question: str = Field(
        ..., description="After follow-up rewriting; equals question if unchanged."
    )
    answer: str
    strategy: str = Field(..., description="Which retrieval route was taken.")
    provider: str
    sources: list[SourceOut]
    citations: CitationOut
    warnings: list[str] = Field(
        default_factory=list,
        description="Claims of absence, which rest on a few excerpts rather than the filing.",
    )
    timings_ms: dict[str, float]


class SearchResponse(BaseModel):
    request_id: str
    query: str
    strategy: str
    results: list[SourceOut]
    timings_ms: dict[str, float]


class CompanyOut(BaseModel):
    ticker: str
    name: str
    fiscal_years: list[str] = Field(default_factory=list)
    indexed_chunks: int = 0
    sections: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = Field(..., description="ok, degraded or unavailable.")
    index_chunks: int
    companies: int
    financials_loaded: bool
    provider: str
    reranker: bool
    detail: str | None = None


class ErrorResponse(BaseModel):
    request_id: str
    error: str = Field(..., description="Machine-readable error type.")
    message: str = Field(..., description="Safe to show a user.")
