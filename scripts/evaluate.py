"""Measure retrieval quality against facts verified in the filings themselves.

Why this exists: an answer can be fluent, well-formatted and cite its sources
while being wrong, because the retrieval step handed the model the wrong
evidence. Reading answers cannot detect that at scale. This can.

How the ground truth was built - the order matters:

1. Each topic below was searched for in `data/raw/*.json` with a regex, to find
   which companies genuinely discuss it and in which section.
2. Only then were the questions written.

Doing it the other way round - running the system and recording what it returns
as "correct" - would measure nothing at all.

Three things are measured, none of which need an LLM, so this runs in seconds
and costs nothing:

  coverage  did at least one chunk come back from every company that discusses
            the topic? This is the multi-company failure mode: a missing company
            becomes "AMD does not mention this", stated confidently.
  evidence  did the retrieved chunks for that company actually contain the
            wording the topic is about? Coverage only proves *something* came
            back; this proves the right thing did.
  section   what share of retrieved chunks came from the expected section.
  position  where the first supporting excerpt lands in the list handed to the
            model. Presence is not enough: excerpt 1 gets read more carefully
            than excerpt 12, so a change that only reorders results still
            matters. This is the metric that shows what reranking does, once
            "is it there at all" has saturated.

Run with:  python -m scripts.evaluate
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass

from src import retrieval


@dataclass
class Case:
    question: str
    expect_companies: list[str]  # verified present in data/raw before writing the question
    pattern: str  # the wording that proves the topic is really there
    expect_section: str | None = None


# Every `expect_companies` list below was taken from a regex sweep of the raw
# filings, not from the system's own output.
CASES: list[Case] = [
    Case(
        "Which of these companies discuss export controls as a risk?",
        ["NVDA", "AMD", "INTC"],  # Qualcomm's filing does not raise them
        r"export control",
        "Item 1A",
    ),
    Case(
        "Which companies flag dependence on a small number of customers?",
        ["NVDA", "AMD", "INTC", "QCOM"],
        r"small number of (customers|distributors)|limited number of customers",
        "Item 1A",
    ),
    Case(
        "Compare how AMD and Intel describe reliance on third-party foundries.",
        ["AMD", "INTC"],
        r"third.party (foundr|manufactur)|foundry partners",
        "Item 1A",
    ),
    Case(
        "How does Qualcomm describe its licensing business?",
        ["QCOM"],
        r"licensing (program|revenue)|license our",
    ),
    Case(
        "Which companies mention tariffs as a risk?",
        ["NVDA", "AMD", "INTC", "QCOM"],
        r"tariff",
        "Item 1A",
    ),
    Case(
        "What does NVIDIA say about cryptocurrency mining demand?",
        ["NVDA"],
        r"cryptocurrenc|crypto mining|digital currenc",
        "Item 1A",
    ),
    Case(
        "What risks does NVIDIA cite about China?",
        ["NVDA"],
        r"\bChina\b",
        "Item 1A",
    ),
    Case(
        "Compare how AMD and Intel describe the ARM architecture.",
        ["AMD", "INTC"],
        r"\bArm\b|ARM.based",
    ),
    Case(
        "Which companies warn about cybersecurity incidents?",
        ["NVDA", "AMD", "INTC", "QCOM"],
        r"cybersecurity (incident|attack|breach)",
        "Item 1A",
    ),
    Case(
        "How do AMD and Intel describe retaining key talent?",
        ["AMD", "INTC"],
        r"attract and retain|retain (key|our) (talent|personnel|employees)",
        "Item 1A",
    ),
    Case(
        "What does AMD say about data center demand?",
        ["AMD"],
        r"data center",
    ),
    Case(
        "Which companies mention supply shortages or capacity constraints?",
        ["NVDA", "AMD", "INTC", "QCOM"],
        r"supply (shortage|constraint)|capacity constraint",
        "Item 1A",
    ),
]


def evaluate(min_evidence: float = 0.0) -> int:
    total_expected = 0
    total_covered = 0
    total_with_evidence = 0
    section_scores: list[float] = []
    first_positions: list[int] = []

    print(f"{'':2} {'question':58} {'cover':>6} {'evid':>6} {'sect':>6}")
    print("-" * 82)

    failures: list[str] = []

    for case in CASES:
        chunks, _ = retrieval.retrieve(case.question)

        returned = {chunk.ticker for chunk in chunks}
        covered = [t for t in case.expect_companies if t in returned]

        # Evidence is stricter: the company's chunks must contain the wording.
        with_evidence = []
        for ticker in case.expect_companies:
            # Ranked within that company's own excerpts. A comparison question
            # returns the companies in blocks, so an absolute position would
            # mostly measure which block a company happens to sit in rather
            # than how well its excerpts were ordered.
            own = [chunk for chunk in chunks if chunk.ticker == ticker]
            positions = [
                position
                for position, chunk in enumerate(own, start=1)
                if re.search(case.pattern, chunk.text, re.IGNORECASE)
            ]
            if positions:
                with_evidence.append(ticker)
                first_positions.append(positions[0])

        if case.expect_section and chunks:
            in_section = sum(1 for c in chunks if c.section == case.expect_section)
            section_score = in_section / len(chunks)
            section_scores.append(section_score)
            section_display = f"{section_score:.0%}"
        else:
            section_display = "-"

        total_expected += len(case.expect_companies)
        total_covered += len(covered)
        total_with_evidence += len(with_evidence)

        missing = [t for t in case.expect_companies if t not in with_evidence]
        marker = "ok" if not missing else "!!"
        if missing:
            failures.append(
                f"{case.question}\n      no supporting text retrieved for: {', '.join(missing)}"
            )

        print(
            f"{marker:2} {case.question[:58]:58} "
            f"{len(covered)}/{len(case.expect_companies):<4} "
            f"{len(with_evidence)}/{len(case.expect_companies):<4} "
            f"{section_display:>6}"
        )

    print("-" * 82)
    print(
        f"Company coverage : {total_covered}/{total_expected} ({total_covered / total_expected:.0%})"
    )
    print(
        f"Evidence found   : {total_with_evidence}/{total_expected} ({total_with_evidence / total_expected:.0%})"
    )
    if section_scores:
        mean_section = sum(section_scores) / len(section_scores)
        print(f"Section accuracy : {mean_section:.0%} of retrieved chunks in the expected section")
    if first_positions:
        mean_position = sum(first_positions) / len(first_positions)
        print(
            f"First evidence at: rank {mean_position:.2f} within the company's "
            "own excerpts (lower is better)"
        )

    if failures:
        print(
            f"\n{len(failures)} case(s) where a company was named but its evidence never surfaced:"
        )
        for failure in failures:
            print(f"  - {failure}")

    evidence_rate = total_with_evidence / total_expected * 100
    if min_evidence and evidence_rate < min_evidence:
        print(f"\nFAILED: evidence {evidence_rate:.0f}% is below the {min_evidence:.0f}% threshold")
        return 1

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument(
        "--min-evidence",
        type=float,
        default=0.0,
        help=(
            "Exit non-zero if the evidence rate falls below this percentage. "
            "Used in CI so a change that quietly degrades retrieval fails the build."
        ),
    )
    return evaluate(parser.parse_args().min_evidence)


if __name__ == "__main__":
    raise SystemExit(main())
