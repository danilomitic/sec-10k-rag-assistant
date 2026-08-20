"""API contract and failure behaviour.

The endpoints are tested through FastAPI's TestClient rather than by calling
the handlers, so validation, error mapping and middleware are exercised the way
a real client would meet them.

Provider and pipeline failures are injected rather than provoked: waiting for a
real timeout would make the suite slow and flaky, and the point is to check
that each failure becomes the right status code and a message safe to show.
"""

from __future__ import annotations

import pytest

from src import rag
from src.errors import (
    IndexUnavailableError,
    NoEvidenceError,
    ProviderError,
    ProviderTimeoutError,
)
from tests.conftest import requires_index


class TestHealth:
    def test_reports_readiness_and_configuration(self, client) -> None:
        body = client.get("/health").json()

        assert body["status"] in {"ok", "unavailable"}
        assert body["companies"] == 4
        assert "provider" in body

    @requires_index
    def test_reports_ok_when_the_index_is_built(self, client) -> None:
        body = client.get("/health").json()

        assert body["status"] == "ok"
        assert body["index_chunks"] > 0

    def test_reports_unavailable_when_the_index_is_missing(self, client, monkeypatch) -> None:
        """A process that cannot answer should not report itself healthy."""
        monkeypatch.setattr(
            "api.main.vectorstore.require_collection",
            lambda: (_ for _ in ()).throw(IndexUnavailableError("not built")),
        )
        body = client.get("/health").json()

        assert body["status"] == "unavailable"
        assert body["index_chunks"] == 0
        assert body["detail"]


class TestCompanies:
    def test_lists_every_configured_company(self, client) -> None:
        body = client.get("/companies").json()

        assert {c["ticker"] for c in body} == {"NVDA", "AMD", "INTC", "QCOM"}
        assert all(c["name"] for c in body)


class TestValidation:
    """Input that should never reach a model is refused at the edge."""

    @pytest.mark.parametrize(
        "payload",
        [
            {"question": ""},
            {"question": "x" * 5000},
            {"question": "valid question", "provider": "not-a-provider"},
            {"not_a_question": "hello"},
        ],
    )
    def test_bad_requests_are_rejected_with_422(self, client, payload: dict) -> None:
        response = client.post("/ask", json=payload)

        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "ValidationError"
        assert body["message"]
        assert body["request_id"]

    def test_history_length_is_bounded(self, client) -> None:
        """An unbounded history would grow the rewrite prompt without limit."""
        payload = {
            "question": "and what about AMD?",
            "history": [{"question": f"q{i}", "answer": "a"} for i in range(50)],
        }
        assert client.post("/ask", json=payload).status_code == 422

    def test_search_rejects_an_absurd_top_k(self, client) -> None:
        response = client.post("/search", json={"query": "risk", "top_k": 5000})
        assert response.status_code == 422


class TestErrorMapping:
    """Every known failure becomes its own status code and a safe message."""

    @pytest.mark.parametrize(
        "exception,expected_status",
        [
            (NoEvidenceError("nothing retrieved"), 404),
            (ProviderError("ollama refused"), 502),
            (ProviderTimeoutError("model too slow"), 504),
            (IndexUnavailableError("no index"), 503),
        ],
    )
    def test_failures_map_to_status_codes(
        self, client, monkeypatch, exception: Exception, expected_status: int
    ) -> None:
        def explode(*args, **kwargs):
            raise exception

        monkeypatch.setattr(rag, "plan", explode)
        response = client.post("/ask", json={"question": "What does AMD say?"})

        assert response.status_code == expected_status
        assert response.json()["error"] == type(exception).__name__

    def test_internal_details_never_reach_the_client(self, production_client, monkeypatch) -> None:
        """A leaked path or provider message is an information disclosure."""
        secret = "postgres://user:hunter2@10.0.0.5/db"

        def explode(*args, **kwargs):
            raise RuntimeError(secret)

        monkeypatch.setattr(rag, "plan", explode)
        response = production_client.post("/ask", json={"question": "What does AMD say?"})

        assert response.status_code == 500
        assert secret not in response.text
        assert response.json()["error"] == "InternalError"

    def test_provider_message_is_replaced_by_a_safe_one(self, client, monkeypatch) -> None:
        def explode(*args, **kwargs):
            raise ProviderError(
                "traceback with /home/deploy/app/secrets.py inside",
                user_message="The language model is unavailable.",
            )

        monkeypatch.setattr(rag, "plan", explode)
        body = client.post("/ask", json={"question": "What does AMD say?"}).json()

        assert body["message"] == "The language model is unavailable."
        assert "secrets.py" not in str(body)


class TestRequestTracing:
    def test_every_response_carries_a_request_id(self, client) -> None:
        response = client.get("/health")
        assert response.headers.get("X-Request-ID")

    def test_a_supplied_request_id_is_preserved(self, client) -> None:
        """Lets a caller correlate its own logs with the service's."""
        response = client.get("/health", headers={"X-Request-ID": "caller-123"})
        assert response.headers["X-Request-ID"] == "caller-123"


class TestMetrics:
    def test_returns_a_summary(self, client) -> None:
        body = client.get("/metrics").json()
        assert "queries" in body


class TestRateLimiting:
    """Every /ask costs a model call, so an unprotected endpoint is a bill."""

    def test_bursts_are_allowed_then_throttled(self, client, monkeypatch) -> None:
        from api import ratelimit

        # No refill and a burst of two, so the third request must be refused.
        bucket = ratelimit.TokenBucket(rate=0.0, capacity=2)
        monkeypatch.setattr(ratelimit, "limiter", bucket)
        monkeypatch.setattr("api.main.limiter", bucket)

        codes = [client.post("/search", json={"query": "tariffs"}).status_code for _ in range(4)]

        assert codes[:2] == [200, 200], "the burst allowance should be honoured"
        assert 429 in codes[2:], "further requests should be throttled"

    def test_health_is_never_throttled(self, client, monkeypatch) -> None:
        """A load balancer polling health must not be turned away."""
        from api import ratelimit

        exhausted = ratelimit.TokenBucket(rate=0.0, capacity=0)
        monkeypatch.setattr(ratelimit, "limiter", exhausted)
        monkeypatch.setattr("api.main.limiter", exhausted)

        assert client.get("/health").status_code == 200

    def test_forwarded_header_identifies_the_client(self) -> None:
        """Behind a proxy the socket address is the proxy's, not the caller's."""
        from types import SimpleNamespace

        from api.ratelimit import client_key

        request = SimpleNamespace(
            headers={"x-forwarded-for": "203.0.113.7, 10.0.0.1"},
            client=SimpleNamespace(host="10.0.0.1"),
        )
        # Only the first entry is trusted; the rest can be set by the caller.
        assert client_key(request) == "203.0.113.7"
