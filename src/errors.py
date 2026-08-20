"""The error taxonomy this system speaks.

Two rules behind these classes.

First, a user should never see a stack trace or a library's internal message.
`user_message` is what is safe and useful to show; the exception's own string
carries the detail that belongs in a log.

Second, the caller needs to know what *kind* of thing went wrong without
inspecting text: a missing index is the operator's problem and is permanent
until fixed, a provider timeout is transient and worth retrying, an
over-long question is the caller's problem. The API layer maps these to
status codes, and the UI maps them to messages.
"""

from __future__ import annotations


class RAGError(Exception):
    """Base class. Carries a message safe to show a user."""

    status_code = 500
    user_message = "Something went wrong while answering the question."

    def __init__(self, detail: str = "", user_message: str | None = None):
        super().__init__(detail or self.user_message)
        self.detail = detail
        if user_message:
            self.user_message = user_message


class ConfigurationError(RAGError):
    """The deployment is missing something it needs - a key, an identity."""

    status_code = 503
    user_message = "The service is not configured correctly. Check the server logs."


class IndexUnavailableError(RAGError):
    """The vector store is missing, empty or unreadable."""

    status_code = 503
    user_message = (
        "The search index is unavailable. It may not have been built yet: "
        "run `python -m scripts.build_index`."
    )


class RetrievalError(RAGError):
    """Search failed for a reason other than an unavailable index."""

    status_code = 500
    user_message = "The search step failed. Please try again."


class NoEvidenceError(RAGError):
    """Retrieval succeeded but found nothing worth answering from.

    Deliberately an error rather than an empty answer: the alternative is
    handing a model an empty or weak context and asking it to write something,
    which is exactly how a confident, invented answer gets produced.
    """

    status_code = 404
    user_message = (
        "No relevant passages were found in the indexed filings, so there is "
        "nothing to base an answer on."
    )


class ProviderError(RAGError):
    """The language model could not be reached or refused the request."""

    status_code = 502
    user_message = "The language model is unavailable. Please try again shortly."


class ProviderTimeoutError(ProviderError):
    status_code = 504
    user_message = "The language model took too long to respond."


class RateLimitedError(RAGError):
    """The caller is asking faster than the service will answer."""

    status_code = 429
    user_message = "Too many requests. Please wait a moment and try again."


class InvalidQuestionError(RAGError):
    """The question itself is unusable - empty, or far too long."""

    status_code = 422
    user_message = "The question is empty or too long."
