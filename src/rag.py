"""Step 6 - the pipeline: question -> retrieval -> prompt -> grounded answer.

The prompt does the heavy lifting for trustworthiness. It gives the model
numbered sources, forbids outside knowledge, requires inline citations, and
tells it to say so when the filings do not contain the answer. Without that last
instruction a model will confabulate a plausible-sounding answer rather than
admit a gap, which is the failure mode that makes RAG demos untrustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import citations, config, conversation, guardrails, llm, retrieval, telemetry
from .errors import NoEvidenceError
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
6. Excerpts are of two kinds. Narrative sections are prose from the filing: if \
asked for a figure that is not stated verbatim in one, say it is not available \
rather than inferring it. Excerpts labelled "SEC XBRL" are the exact tagged \
figures from the filing - quote those numbers directly, state the fiscal year, \
and note that fiscal years differ between these companies when comparing them.
7. Amounts are in millions of US dollars unless stated otherwise. Repeat them \
exactly as given. Do NOT do arithmetic: never compute differences, ratios, \
sums or percentages yourself. Growth rates and margins are already provided \
where they apply - quote those. To compare two companies, state each figure \
and say which is larger; do not calculate by how much."""


@dataclass
class Plan:
    """Everything decided before the model is called.

    Separated out so the UI can show sources and stream the answer at the same
    time, rather than waiting for the whole response to arrive.
    """

    question: str
    search_question: str  # after follow-up rewriting; equal to question if unchanged
    chunks: list[RetrievedChunk]
    strategy: str
    prompt: str
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def was_rewritten(self) -> bool:
        return self.search_question != self.question

    @property
    def sufficient(self) -> bool:
        """Whether there is enough evidence to justify calling the model."""
        return guardrails.has_sufficient_evidence(self.chunks)


@dataclass
class Answer:
    """The result of one question, including everything needed to show sources."""

    question: str
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    strategy: str = ""
    provider: str = ""
    citation_report: citations.CitationReport | None = None
    search_question: str = ""
    # Claims of absence ("Intel does not mention X"), which the system reads a
    # few excerpts to make and is therefore not entitled to assert confidently.
    warnings: list[str] = field(default_factory=list)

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
            f"[{index}] {chunk.company} - {chunk.section} (FY{chunk.fiscal_year})\n{chunk.text}"
        )

    excerpts = "\n\n---\n\n".join(blocks)
    return f"EXCERPTS FROM 10-K FILINGS:\n\n{excerpts}\n\nQUESTION: {question}\n\nANSWER:"


def plan(
    question: str,
    history: list[dict] | None = None,
    provider: str | None = None,
) -> Plan:
    """Rewrite a follow-up if needed, retrieve, and build the prompt.

    Raises InvalidQuestionError for input that should not reach a model at all.
    """
    question = guardrails.validate_question(question)

    # A question about a company we do not index cannot be answered from the
    # ones we do, and retrieval will happily return confident chunks from the
    # wrong filing if allowed to try.
    unsupported = retrieval.detect_unsupported_companies(question)
    if unsupported and not retrieval.detect_companies(question):
        raise NoEvidenceError(
            f"question names companies that are not indexed: {unsupported}",
            user_message=(
                f"{', '.join(unsupported)} is not among the indexed filings. "
                f"This system covers only {', '.join(config.COMPANIES.values())}."
            ),
        )

    watch = telemetry.Stopwatch()

    with watch.stage("rewrite"):
        search_question = conversation.rewrite(question, history or [], provider=provider)

    with watch.stage("retrieval"):
        chunks, strategy = retrieval.retrieve(search_question)

    # Reranking happens inside retrieval; surface it as its own stage so the
    # latency table can show what it costs rather than hiding it in the total.
    inner = retrieval.get_timings()
    if "rerank" in inner:
        watch.record("rerank", inner["rerank"])
        watch.laps["retrieval"] = round(watch.laps["retrieval"] - inner["rerank"], 1)

    return Plan(
        question=question,
        search_question=search_question,
        chunks=chunks,
        strategy=strategy,
        prompt=build_prompt(search_question, chunks) if chunks else "",
        timings=watch.laps,
    )


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find passages in these filings that address that question, "
    "so there is nothing to base an answer on. Try naming a company, or asking "
    "about business, risk factors or results - the sections that are indexed."
)


def require_evidence(plan: Plan) -> None:
    """Refuse to generate when retrieval came back with nothing usable.

    This is the difference between a system that says "I do not know" and one
    that writes a fluent paragraph out of four irrelevant excerpts. The model is
    never given the chance to do the second.
    """
    if not plan.sufficient:
        raise NoEvidenceError(
            f"no chunk cleared the evidence threshold for: {plan.search_question!r}",
            user_message=INSUFFICIENT_EVIDENCE_MESSAGE,
        )


def finalize(
    plan: Plan,
    text: str,
    provider: str | None = None,
    llm_ms: float | None = None,
) -> Answer:
    """Wrap a generated answer with its sources and citation check, and log it."""
    answer = Answer(
        question=plan.question,
        answer=text,
        sources=plan.chunks,
        strategy=plan.strategy,
        provider=llm.describe(provider),
        citation_report=citations.validate(text, len(plan.chunks)),
        search_question=plan.search_question,
        warnings=guardrails.negative_claims(text),
    )

    if llm_ms is not None:
        plan.timings["llm"] = round(llm_ms, 1)
    record_query(plan, answer)
    return answer


def record_query(plan: Plan, answer: Answer, error: str | None = None) -> None:
    """Write one line of telemetry for this query."""
    report = answer.citation_report

    telemetry.log_query(
        {
            "question": plan.question,
            "search_question": plan.search_question,
            "rewritten": plan.was_rewritten,
            "strategy": plan.strategy,
            "provider": answer.provider,
            "sources": len(plan.chunks),
            "companies": sorted({c.ticker for c in plan.chunks}),
            "sections": sorted({c.section for c in plan.chunks}),
            "timings": plan.timings,
            "total_ms": round(sum(plan.timings.values()), 1),
            "prompt_tokens": telemetry.estimate_tokens(plan.prompt + SYSTEM_PROMPT),
            "answer_tokens": telemetry.estimate_tokens(answer.answer),
            "citations_cited": len(report.cited) if report else 0,
            "citations_invalid": len(report.invalid) if report else 0,
            "citation_problem": bool(report and report.has_problems),
            "citation_coverage": round(report.coverage, 3) if report else 0.0,
            "negative_claims": len(answer.warnings),
            "error": error,
        }
    )


def stream(plan: Plan, provider: str | None = None):
    """Yield the answer piece by piece for a prepared plan."""
    require_evidence(plan)
    return llm.stream(prompt=plan.prompt, system=SYSTEM_PROMPT, provider=provider)


def ask(
    question: str,
    provider: str | None = None,
    history: list[dict] | None = None,
) -> Answer:
    """Answer `question` from the indexed filings, waiting for the full text."""
    prepared = plan(question, history=history, provider=provider)
    require_evidence(prepared)

    watch = telemetry.Stopwatch()
    with watch.stage("llm"):
        text = llm.complete(
            prompt=prepared.prompt,
            system=SYSTEM_PROMPT,
            provider=provider,
        )
    return finalize(prepared, text, provider=provider, llm_ms=watch.laps["llm"])
