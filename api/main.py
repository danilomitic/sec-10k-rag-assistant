"""HTTP API over the RAG pipeline.

This layer does three things and nothing else: it validates input, it calls
`src/`, and it turns results and errors into HTTP. There is no retrieval logic
here, no prompt construction and no provider handling - if any of that appeared
in an endpoint, the API and the Streamlit UI would start to disagree about what
the system does.

Everything blocking runs in a worker thread. Retrieval and generation are
synchronous, CPU-bound and slow; awaiting them directly would block the event
loop and let one long question stall every other request.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from api import schemas
from api.ratelimit import client_key, limiter
from src import config, financials, llm, rag, rerank, retrieval, telemetry, vectorstore
from src.errors import IndexUnavailableError, RAGError, RateLimitedError

logger = logging.getLogger("tenk.api")

REQUEST_ID_HEADER = "X-Request-ID"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup rather than on the first unlucky request.

    Without this, whoever asks the first question waits an extra few seconds
    for an 80 MB embedding model to load, and a health check would report the
    service ready before it could actually answer anything.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    for name, load in (
        ("embedding model", vectorstore.get_embedding_model),
        # The cross-encoder costs ~5 seconds to load. Left to the first
        # request, that appears as one mysteriously slow query rather than as
        # startup time, and a load balancer would already be sending traffic.
        ("reranker", rerank.get_model if config.USE_RERANKER else None),
    ):
        if load is None:
            continue
        try:
            await run_in_threadpool(load)
            logger.info("%s loaded", name)
        except Exception as exc:
            logger.warning("could not preload the %s: %s", name, exc)
    yield


app = FastAPI(
    title="10-K Research Assistant API",
    version="1.0.0",
    summary="Question answering over SEC 10-K filings, with cited sources.",
    description=(
        "Narrative questions are answered from the filing text; numeric ones "
        "from SEC XBRL data. Every answer carries the excerpts it was built "
        "from, and citations are checked before the response is returned."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Tag every request so a log line and a response can be joined up."""
    request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:12]
    request.state.request_id = request_id

    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - started) * 1000

    response.headers[REQUEST_ID_HEADER] = request_id
    logger.info(
        "%s %s -> %s in %.0fms [%s]",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        request_id,
    )
    return response


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def _enforce_rate_limit(request: Request) -> None:
    """Throttle the endpoints that call a model.

    /health and /companies are exempt: they are cheap, and a load balancer
    polling health should never be turned away.
    """
    allowed, retry_after = limiter.allow(client_key(request))
    if allowed:
        return

    raise RateLimitedError(
        f"rate limit exceeded by {client_key(request)}",
        user_message=(f"Too many requests. Please wait {retry_after:.0f}s and try again."),
    )


@app.exception_handler(RAGError)
async def handle_rag_error(request: Request, exc: RAGError) -> JSONResponse:
    """Known failures become their own status code and a safe message.

    The detail goes to the log; the client gets `user_message`. That split is
    the point of the error taxonomy - a caller should never receive a
    provider's internal message or a filesystem path.
    """
    logger.warning("%s: %s [%s]", type(exc).__name__, exc.detail or exc, _request_id(request))
    return JSONResponse(
        status_code=exc.status_code,
        content=schemas.ErrorResponse(
            request_id=_request_id(request),
            error=type(exc).__name__,
            message=exc.user_message,
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    return JSONResponse(
        status_code=422,
        content=schemas.ErrorResponse(
            request_id=_request_id(request),
            error="ValidationError",
            message=f"{field or 'request'}: {first.get('msg', 'is invalid')}",
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Anything unanticipated is logged in full and reported without detail."""
    logger.exception("unhandled error [%s]", _request_id(request))
    return JSONResponse(
        status_code=500,
        content=schemas.ErrorResponse(
            request_id=_request_id(request),
            error="InternalError",
            message="Something went wrong. The failure has been logged.",
        ).model_dump(),
    )


def _to_sources(chunks: list) -> list[schemas.SourceOut]:
    return [
        schemas.SourceOut(
            index=index,
            company=chunk.company,
            ticker=chunk.ticker,
            section=chunk.section,
            fiscal_year=chunk.fiscal_year,
            citation=chunk.citation,
            match=chunk.match,
            score=chunk.score,
            rerank_score=chunk.rerank_score,
            text=chunk.text,
            source_url=chunk.source_url,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


@app.get("/health", response_model=schemas.HealthResponse, tags=["operations"])
async def health() -> schemas.HealthResponse:
    """Whether this instance can answer, not merely whether it is listening.

    A process with no index cannot serve anyone, so that reports `unavailable`
    and lets a deployment stop routing traffic to it.
    """
    try:
        collection = await run_in_threadpool(vectorstore.require_collection)
        count = collection.count()
        status, detail = "ok", None
    except IndexUnavailableError as exc:
        count, status, detail = 0, "unavailable", exc.user_message

    return schemas.HealthResponse(
        status=status,
        index_chunks=count,
        companies=len(config.COMPANIES),
        financials_loaded=bool(financials.load()),
        provider=llm.describe(),
        reranker=config.USE_RERANKER,
        detail=detail,
    )


@app.get("/companies", response_model=list[schemas.CompanyOut], tags=["data"])
async def companies() -> list[schemas.CompanyOut]:
    """What is indexed, so a client need not hardcode tickers."""
    stats = await run_in_threadpool(vectorstore.collection_stats)
    finance = financials.load()

    result = []
    for ticker, name in config.COMPANIES.items():
        record = finance.get(ticker)
        result.append(
            schemas.CompanyOut(
                ticker=ticker,
                name=name,
                fiscal_years=record.fiscal_years if record else [],
                indexed_chunks=stats.get(name, 0),
                sections=config.TARGET_SECTIONS,
            )
        )
    return result


@app.post("/search", response_model=schemas.SearchResponse, tags=["retrieval"])
async def search(payload: schemas.SearchRequest, request: Request) -> schemas.SearchResponse:
    """Retrieval only - no model is called, so this returns in milliseconds.

    Useful on its own: it shows what the model *would* have been given, which
    is the first thing to look at when an answer seems wrong.
    """

    _enforce_rate_limit(request)

    def run():
        retrieval.reset_timings()
        if payload.tickers or payload.section:
            chunks = retrieval.search(
                payload.query,
                top_k=payload.top_k,
                tickers=payload.tickers,
                section=payload.section,
            )
            strategy = "explicit filter"
        else:
            chunks, strategy = retrieval.retrieve(payload.query)
            chunks = chunks[: payload.top_k]
        return chunks, strategy, retrieval.get_timings()

    chunks, strategy, timings = await run_in_threadpool(run)

    return schemas.SearchResponse(
        request_id=_request_id(request),
        query=payload.query,
        strategy=strategy,
        results=_to_sources(chunks),
        timings_ms=timings,
    )


@app.post("/ask", response_model=schemas.AskResponse, tags=["retrieval"])
async def ask(payload: schemas.AskRequest, request: Request) -> schemas.AskResponse:
    """Full pipeline: route, retrieve, generate, check citations.

    Returns 404 when retrieval found nothing worth answering from. That is
    deliberate - the alternative is a 200 carrying an answer built on no
    evidence, which is the failure this project exists to avoid.
    """
    _enforce_rate_limit(request)
    history = [turn.model_dump() for turn in payload.history]

    def run():
        prepared = rag.plan(payload.question, history=history, provider=payload.provider)
        rag.require_evidence(prepared)

        watch = telemetry.Stopwatch()
        with watch.stage("llm"):
            text = llm.complete(
                prompt=prepared.prompt,
                system=rag.SYSTEM_PROMPT,
                provider=payload.provider,
            )
        answer = rag.finalize(prepared, text, provider=payload.provider, llm_ms=watch.laps["llm"])
        return answer, prepared.timings

    answer, timings = await run_in_threadpool(run)

    report = answer.citation_report
    return schemas.AskResponse(
        request_id=_request_id(request),
        question=answer.question,
        search_question=answer.search_question or answer.question,
        answer=answer.answer,
        strategy=answer.strategy,
        provider=answer.provider,
        sources=_to_sources(answer.sources),
        citations=schemas.CitationOut(
            cited=report.cited if report else [],
            invalid=report.invalid if report else [],
            unused=report.unused if report else [],
            coverage=round(report.coverage, 3) if report else 0.0,
            has_problems=bool(report and report.has_problems),
            summary=report.summary() if report else "",
        ),
        warnings=answer.warnings,
        timings_ms=timings,
    )


@app.get("/metrics", tags=["operations"])
async def metrics(limit: int = 500) -> dict:
    """Aggregated telemetry: latency per stage, routes taken, failure rates.

    Reads the same query log the Metrics page reads, so the API and the UI
    report identical numbers rather than each computing their own.
    """
    records = await run_in_threadpool(telemetry.read_log, limit)
    summary = telemetry.summarize(records)
    return summary or {"queries": 0, "detail": "no queries logged yet"}
