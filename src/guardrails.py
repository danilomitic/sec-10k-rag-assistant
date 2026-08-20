"""Checks applied to a question before answering and to an answer afterwards.

RAG fails quietly. The dangerous output is not a crash but a fluent paragraph
built on evidence that was never there, and the two moments where that can be
caught cheaply are before the model is called and after it has replied.

Nothing here calls a model. These are deterministic checks, so they cost
nothing and behave the same on every run.
"""

from __future__ import annotations

import re

from . import config
from .errors import InvalidQuestionError

# Phrases an answer uses when it is declining rather than answering. A decline
# legitimately cites nothing, so it must not be reported as an uncited answer.
REFUSAL_MARKERS = [
    r"not available",
    r"do(es)? not (contain|include|mention|provide|cover)",
    r"no (relevant )?(information|excerpt|passage|mention)",
    r"cannot (be )?(answer|determine|find)",
    r"is not (stated|provided|available|covered)",
    r"insufficient (evidence|information)",
]

# Claims that something is *absent* from a filing. The system reads a handful
# of excerpts, never the whole document, so it is not in a position to know.
NEGATIVE_CLAIM_PATTERNS = [
    r"\b(does|do) not (mention|discuss|cite|address|identify|flag|list)\b",
    r"\b(makes|make) no mention\b",
    r"\bnever mentions?\b",
    r"\bno mention of\b",
    r"\bis silent (on|about)\b",
    r"\bfails? to (mention|discuss|address)\b",
]


def validate_question(question: str) -> str:
    """Return a cleaned question, or raise if it cannot be used.

    Length is capped for two reasons. A question far longer than a sentence is
    usually a paste accident, and an unbounded question is the simplest way to
    push instructions into a prompt that is otherwise built from filings.
    """
    cleaned = (question or "").strip()

    if not cleaned:
        raise InvalidQuestionError("empty question", user_message="Please enter a question.")

    if len(cleaned) > config.MAX_QUESTION_CHARS:
        raise InvalidQuestionError(
            f"question of {len(cleaned)} characters exceeds the "
            f"{config.MAX_QUESTION_CHARS} character limit",
            user_message=(
                f"That question is too long ({len(cleaned)} characters). "
                f"Please keep it under {config.MAX_QUESTION_CHARS}."
            ),
        )

    return cleaned


def is_refusal(answer: str) -> bool:
    """True when the answer declines rather than asserts."""
    lowered = answer.lower()
    return any(re.search(pattern, lowered) for pattern in REFUSAL_MARKERS)


def negative_claims(answer: str) -> list[str]:
    """Find assertions that a company does *not* say something.

    Returned as warnings rather than blocked. The claim may well be true, and
    for a question like "which companies mention tariffs" it is the answer the
    user asked for - but it rests on absence from a few excerpts, which is not
    the same as absence from a 100-page filing. Surfacing it lets the reader
    apply the discount themselves.
    """
    found: list[str] = []

    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if any(re.search(p, sentence, re.IGNORECASE) for p in NEGATIVE_CLAIM_PATTERNS):
            found.append(" ".join(sentence.split())[:160])

    return found


def has_sufficient_evidence(chunks: list) -> bool:
    """Whether the retrieved chunks are worth building an answer from.

    Structured XBRL excerpts are exact lookups and always count. Retrieved text
    counts only if at least one passage clears the similarity floor: a context
    made entirely of near-misses invites the model to invent a connection
    between them and the question.
    """
    if not chunks:
        return False

    for chunk in chunks:
        if getattr(chunk, "match", "") == "structured data":
            return True

        rerank_score = getattr(chunk, "rerank_score", None)
        if rerank_score is not None:
            # When a cross-encoder has judged this pair, its verdict is the one
            # that counts: it read the question and the passage together, while
            # the embedding similarity compared them only in the abstract. A
            # chunk the reranker scored negative is not rescued by having
            # looked superficially similar.
            if rerank_score >= config.MIN_RERANK_SCORE:
                return True
            continue

        if chunk.score >= config.MIN_EVIDENCE_SCORE:
            return True

    return False
