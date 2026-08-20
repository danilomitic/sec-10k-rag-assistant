"""Shared fixtures.

The suite is deliberately split in two. Most tests touch no index, no model and
no network: routing, citation parsing, guardrails and API validation are pure
functions of their input, so they run in under a second and are safe to demand
on every push.

The rest need the built index, and a few need a language model. Those are
marked and skipped automatically when the thing they need is absent, so a fresh
clone can run `pytest` and get a meaningful result rather than a wall of
errors.
"""

from __future__ import annotations

import pytest

from src import config, vectorstore
from src.errors import IndexUnavailableError


def _index_available() -> bool:
    try:
        vectorstore.require_collection()
        return True
    except IndexUnavailableError:
        return False
    except Exception:
        return False


def _llm_available() -> bool:
    """Whether the configured provider can actually be reached."""
    if config.LLM_PROVIDER == "ollama":
        import requests

        try:
            response = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=3)
            models = [m["name"] for m in response.json().get("models", [])]
            return any(m.startswith(config.OLLAMA_MODEL.split(":")[0]) for m in models)
        except Exception:
            return False

    if config.LLM_PROVIDER == "claude":
        return bool(config.ANTHROPIC_API_KEY)
    if config.LLM_PROVIDER == "openai":
        return bool(config.OPENAI_API_KEY)
    return False


INDEX_AVAILABLE = _index_available()
LLM_AVAILABLE = _llm_available()

requires_index = pytest.mark.skipif(
    not INDEX_AVAILABLE,
    reason="no vector index; run `python -m scripts.build_index`",
)

requires_llm = pytest.mark.skipif(
    not LLM_AVAILABLE,
    reason=f"provider {config.LLM_PROVIDER!r} is not reachable",
)


@pytest.fixture(scope="session")
def client():
    """A TestClient with the app's lifespan run, so models are loaded once."""
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def production_client():
    """A client that returns 500 instead of re-raising, as a real server does.

    TestClient defaults to re-raising unhandled exceptions, which is helpful
    while debugging and wrong for testing the last-resort handler: in
    production that handler is what stops a stack trace reaching a caller.
    """
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def fresh_rate_limiter(monkeypatch):
    """Give every test its own bucket.

    The limiter is process-global by design, which would otherwise let one
    test's requests throttle another's and make failures depend on test order.
    """
    from api import ratelimit

    bucket = ratelimit.TokenBucket(rate=ratelimit.limiter.rate, capacity=ratelimit.limiter.capacity)
    monkeypatch.setattr(ratelimit, "limiter", bucket)
    monkeypatch.setattr("api.main.limiter", bucket)
    return bucket


@pytest.fixture
def chunk_factory():
    """Build RetrievedChunk objects without touching the index.

    Lets the failure paths - empty results, weak scores, wrong company - be
    tested deterministically rather than by hoping retrieval misbehaves.
    """
    from src.retrieval import RetrievedChunk

    def make(
        text: str = "Some passage from a filing.",
        ticker: str = "NVDA",
        company: str = "NVIDIA",
        section: str = "Item 1A",
        score: float = 0.7,
        rerank_score: float | None = None,
        match: str = "semantic",
    ) -> RetrievedChunk:
        return RetrievedChunk(
            text=text,
            company=company,
            ticker=ticker,
            section=section,
            fiscal_year="2026",
            source_url="https://www.sec.gov/",
            citation=f"{company} 10-K (2026), {section}",
            score=score,
            chunk_id=f"{ticker}-{section}-0".replace(" ", ""),
            match=match,
            rerank_score=rerank_score,
        )

    return make
