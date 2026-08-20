"""Check an answer's citations against the excerpts it was actually given.

The prompt asks the model to cite every claim as [1], [2] and so on. Nothing
enforces that. A model can cite [7] when six excerpts were supplied, or write
three paragraphs and cite nothing at all, and the result looks equally
authoritative either way.

These checks are deterministic - no second model, no extra cost - and they
catch the cheapest kind of fabrication: a citation that cannot possibly be
real. They do not verify that a cited excerpt actually supports the claim; that
needs a judge model and is listed as future work in the README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import guardrails

CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# Split on sentence enders, keeping it crude on purpose: this only feeds a
# coverage ratio, so the occasional abbreviation counted as a sentence break
# does not matter.
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


@dataclass
class CitationReport:
    """What the answer cited, and what is wrong with it."""

    cited: list[int] = field(default_factory=list)
    invalid: list[int] = field(default_factory=list)
    unused: list[int] = field(default_factory=list)
    sentences: int = 0
    sentences_with_citation: int = 0

    @property
    def coverage(self) -> float:
        """Share of sentences carrying at least one citation."""
        return self.sentences_with_citation / self.sentences if self.sentences else 0.0

    is_refusal: bool = False

    @property
    def has_problems(self) -> bool:
        # Low coverage alone is not an error - a closing summary sentence
        # legitimately carries no citation - so only fabricated numbers and
        # wholly uncited answers count as problems.
        #
        # A refusal is exempt from the second rule: "the filings do not cover
        # this" is the correct answer to some questions and has nothing to
        # cite. Flagging it would train the reader to ignore the warning.
        if self.invalid:
            return True
        return self.sentences > 0 and not self.cited and not self.is_refusal

    def summary(self) -> str:
        if self.is_refusal and not self.cited:
            return "Answer declines to assert anything; nothing to cite."
        if self.invalid:
            numbers = ", ".join(f"[{n}]" for n in self.invalid)
            return f"Answer cites {numbers}, which do not exist among the sources."
        if self.sentences and not self.cited:
            return "Answer cites no sources at all."
        return f"{len(self.cited)} of {len(self.cited) + len(self.unused)} sources cited."


def _numbers_in(text: str) -> list[int]:
    """Every citation number, including grouped forms such as [2, 4]."""
    numbers: list[int] = []
    for group in CITATION_PATTERN.findall(text):
        numbers.extend(int(part) for part in re.split(r"\s*,\s*", group))
    return numbers


def validate(answer: str, source_count: int) -> CitationReport:
    """Compare the citations in `answer` against `source_count` excerpts."""
    cited_numbers = _numbers_in(answer)

    cited = sorted({n for n in cited_numbers if 1 <= n <= source_count})
    invalid = sorted({n for n in cited_numbers if n < 1 or n > source_count})
    unused = [n for n in range(1, source_count + 1) if n not in cited]

    sentences = [s for s in SENTENCE_PATTERN.split(answer) if s.strip()]
    with_citation = sum(1 for s in sentences if CITATION_PATTERN.search(s))

    return CitationReport(
        cited=cited,
        invalid=invalid,
        unused=unused,
        sentences=len(sentences),
        sentences_with_citation=with_citation,
        is_refusal=guardrails.is_refusal(answer),
    )
