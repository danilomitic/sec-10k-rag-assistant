"""Turning follow-up questions into standalone ones.

"And what does Intel say about that?" is a perfectly clear question to a human
and useless to a search engine: the words carry almost no topic. Embedded, it
retrieves whatever is vaguely about Intel. The subject lives in the previous
turn, not in this one.

So before retrieval, a follow-up is rewritten into a question that stands on
its own - "What does Intel say about export controls to China?" - using the
conversation so far. Retrieval then behaves exactly as it would have if the
user had typed the full question.

The rewrite costs an extra model call, so it only runs when the question
actually looks dependent on context. Most questions are self-contained and skip
it entirely.
"""

from __future__ import annotations

import re

from . import llm

# Words that point at something outside this sentence.
REFERENTIAL = [
    r"\bthat\b",
    r"\bthis\b",
    r"\bit\b",
    r"\bthey\b",
    r"\bthem\b",
    r"\bthose\b",
    r"\bthese\b",
    r"\bits\b",
    r"\btheir\b",
    r"\bthere\b",
    r"\bthe same\b",
    r"\bsimilar\b",
    r"\btoo\b",
    r"\balso\b",
    r"\bwhat about\b",
    r"\bhow about\b",
    r"\band (nvidia|amd|intel|qualcomm)\b",
]

REWRITE_SYSTEM = """You rewrite follow-up questions so they can stand alone.

Given a conversation and the user's latest message, output a single question \
that contains all the context needed to answer it, with pronouns and \
references replaced by what they refer to.

Output only the rewritten question. No preamble, no explanation, no quotes. \
If the latest message is already self-contained, output it unchanged."""


def looks_like_followup(question: str, history: list[dict]) -> bool:
    """True when `question` appears to depend on earlier turns."""
    if not history:
        return False

    lowered = question.lower().strip()

    # A very short question is almost always leaning on context.
    if len(lowered.split()) <= 4:
        return True

    return any(re.search(pattern, lowered) for pattern in REFERENTIAL)


def _format_history(history: list[dict], turns: int = 2) -> str:
    """Render the last few turns compactly.

    Answers are truncated hard: the rewrite needs the subject matter, not the
    full text, and a long history would cost more than the rewrite saves.
    """
    lines = []
    for turn in history[-turns:]:
        lines.append(f"User: {turn['question']}")
        answer = " ".join(turn.get("answer", "").split())
        if answer:
            lines.append(f"Assistant: {answer[:300]}")
    return "\n".join(lines)


def rewrite(question: str, history: list[dict], provider: str | None = None) -> str:
    """Rewrite `question` to stand alone, or return it unchanged.

    Any failure returns the original question: a rewrite is an optimisation,
    and losing it should degrade retrieval rather than break the answer.
    """
    if not looks_like_followup(question, history):
        return question

    prompt = (
        f"Conversation so far:\n{_format_history(history)}\n\n"
        f"Latest message: {question}\n\nRewritten standalone question:"
    )

    try:
        rewritten = llm.complete(prompt, system=REWRITE_SYSTEM, provider=provider)
    except Exception:
        return question

    rewritten = rewritten.strip().strip('"').split("\n")[0].strip()

    # Guard against a model that returns commentary instead of a question.
    if not rewritten or len(rewritten) > 300:
        return question

    return rewritten
