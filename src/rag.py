"""Step 6 - the pipeline: question -> retrieval -> prompt -> grounded answer.

The prompt does the heavy lifting for trustworthiness. It gives the model
numbered sources, forbids outside knowledge, requires inline citations, and
tells it to say so when the filings do not contain the answer. Without that last
instruction a model will confabulate a plausible-sounding answer rather than
admit a gap, which is the failure mode that makes RAG demos untrustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import llm, retrieval
from .retrieval import RetrievedChunk

SYSTEM_PROMPT = """You are a financial research assistant. You answer questions \
about US semiconductor companies using only the excerpts from their SEC 10-K \
annual reports that you are given.

Rules:
1. Use ONLY the provided excerpts. Never rely on outside knowledge about these \
companies, even if you are confident it is correct.
2. Cite every claim with the bracketed number of the excerpt it came from, like [2].
3. If the excerpts do not contain the answer, say so plainly. Do not guess.
4. When the question compares companies, address each company separately and \
make the contrast explicit. If you have excerpts for one company but not \
another, say which one is missing rather than filling the gap.
5. Be specific and quote the filing's own wording where it is telling. Keep the \
answer under 300 words.
6. These excerpts are narrative sections, not financial statements. If asked for \
a precise figure that is not stated verbatim in an excerpt, say it is not \
available here instead of inferring it."""


@dataclass
class Answer:
    """The result of one question, including everything needed to show sources."""

    question: str
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    strategy: str = ""
    provider: str = ""

    @property
    def companies_cited(self) -> list[str]:
        seen: list[str] = []
        for source in self.sources:
            if source.company not in seen:
                seen.append(source.company)
        return seen


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Assemble the numbered excerpts and the question into one prompt."""
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{index}] {chunk.company} - {chunk.section} "
            f"(FY{chunk.fiscal_year})\n{chunk.text}"
        )

    excerpts = "\n\n---\n\n".join(blocks)
    return f"EXCERPTS FROM 10-K FILINGS:\n\n{excerpts}\n\nQUESTION: {question}\n\nANSWER:"


def ask(question: str, provider: str | None = None) -> Answer:
    """Answer `question` from the indexed filings."""
    chunks, strategy = retrieval.retrieve(question)

    if not chunks:
        return Answer(
            question=question,
            answer=(
                "Nothing was found in the indexed filings. Has the index been "
                "built? Run: python -m scripts.build_index"
            ),
            strategy=strategy,
            provider=llm.describe(provider),
        )

    text = llm.complete(
        prompt=build_prompt(question, chunks),
        system=SYSTEM_PROMPT,
        provider=provider,
    )

    return Answer(
        question=question,
        answer=text,
        sources=chunks,
        strategy=strategy,
        provider=llm.describe(provider),
    )
