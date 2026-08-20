"""Citation checking: what an answer claims to have cited, versus what exists."""

from __future__ import annotations

import pytest

from src import citations

# (answer, source count, expected cited, expected invalid, has problems?)
CASES: list[tuple[str, int, list[int], list[int], bool]] = [
    # Well-behaved answers.
    ("AMD says X [1]. Intel says Y [2].", 3, [1, 2], [], False),
    ("Both mention tariffs [1][3].", 3, [1, 3], [], False),
    ("Grouped citations count too [2, 4].", 4, [2, 4], [], False),
    # The failure worth catching: a citation that cannot exist.
    ("Qualcomm derives revenue from licensing [7].", 5, [], [7], True),
    ("Partly real, partly not [2] and [9].", 4, [2], [9], True),
    # An answer that asserts things and cites nothing.
    ("All four companies face competition.", 4, [], [], True),
    # A refusal asserts nothing, so it has nothing to cite.
    ("The filings do not contain that information.", 4, [], [], False),
    ("", 0, [], [], False),
]


@pytest.mark.parametrize("answer,count,expect_cited,expect_invalid,expect_problem", CASES)
def test_citation_validation(
    answer: str,
    count: int,
    expect_cited: list[int],
    expect_invalid: list[int],
    expect_problem: bool,
) -> None:
    report = citations.validate(answer, count)

    assert report.cited == expect_cited
    assert report.invalid == expect_invalid
    assert report.has_problems is expect_problem


def test_unused_sources_are_reported_but_not_errors() -> None:
    """Retrieving more than the answer needed is normal, not a fault."""
    report = citations.validate("Only the first matters [1].", 4)

    assert report.unused == [2, 3, 4]
    assert report.has_problems is False


def test_coverage_counts_sentences_carrying_a_citation() -> None:
    report = citations.validate("First claim [1]. Second claim. Third [2].", 2)

    assert report.sentences == 3
    assert report.sentences_with_citation == 2
    assert report.coverage == pytest.approx(2 / 3)


def test_refusal_is_summarised_as_a_refusal() -> None:
    report = citations.validate("That figure is not available in these excerpts.", 3)

    assert report.is_refusal is True
    assert "declines" in report.summary()
