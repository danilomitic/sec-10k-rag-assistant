"""Routing rules: which companies, which section, which strategy.

Routing is where a mistake is invisible. The answer still reads well; it is
just built on the wrong evidence. None of this needs an index or a model, so it
runs in milliseconds and can gate every push.
"""

from __future__ import annotations

import pytest

from src import retrieval

CASES: list[tuple[str, list[str], bool, str | None]] = [
    # Single company, no comparison.
    ("How does Qualcomm describe its licensing business?", ["QCOM"], False, None),
    ("What is NVIDIA's data center strategy?", ["NVDA"], False, None),
    # Company detection across spellings.
    ("What does Advanced Micro Devices say about supply?", ["AMD"], False, None),
    ("Summarise INTC's outlook", ["INTC"], False, None),
    # Two companies named - always a comparison.
    ("Compare AMD and Intel on competition", ["AMD", "INTC"], True, None),
    ("How do NVIDIA and Qualcomm differ on China?", ["NVDA", "QCOM"], True, None),
    # Comparative phrasing without naming any company. These are the ones that
    # regressed: a plural reference has to route per-company, or one company's
    # chunks can fill the whole context.
    ("Which of these companies flags customer concentration?", [], True, None),
    ("Which company is most exposed to export controls?", [], True, None),
    ("Do any of them mention tariffs?", [], True, None),
    ("Compare the competitive positions described in the filings", [], True, None),
    # Section detection.
    ("What risks does NVIDIA cite about China?", ["NVDA"], False, "Item 1A"),
    ("Compare the risk factors of AMD and Intel", ["AMD", "INTC"], True, "Item 1A"),
    ("What does the MD&A say about margins?", [], False, "Item 7"),
    # No section signal - must stay unfiltered rather than guess.
    ("How does Qualcomm make money?", ["QCOM"], False, None),
]


# (question, should it be answered from XBRL financial data?)
FINANCIAL_CASES: list[tuple[str, bool]] = [
    ("What was NVIDIA's revenue last year?", True),
    ("Compare revenue and net income across all four companies.", True),
    ("Which company has the best gross margin?", True),
    ("How much did AMD spend on R&D?", True),
    # Narrative questions that happen to contain a financial word. These must
    # stay on the text path - the risk factors discuss revenue concentration,
    # and an income statement cannot answer them.
    ("What risks does NVIDIA cite about revenue concentration?", False),
    ("Compare how AMD and Intel describe competition in their risk factors.", False),
    ("How does Qualcomm describe its licensing business?", False),
]


FINANCIAL_CASES: list[tuple[str, bool]] = [
    ("What was NVIDIA's revenue last year?", True),
    ("Compare revenue and net income across all four companies.", True),
    ("Which company has the best gross margin?", True),
    ("How much did AMD spend on R&D?", True),
    # Narrative questions that happen to contain a financial word. These must
    # stay on the text path - the risk factors discuss revenue concentration,
    # and an income statement cannot answer them.
    ("What risks does NVIDIA cite about revenue concentration?", False),
    ("Compare how AMD and Intel describe competition in their risk factors.", False),
    ("How does Qualcomm describe its licensing business?", False),
]


@pytest.mark.parametrize("question,expected_tickers,expected_comparison,expected_section", CASES)
def test_routing_decisions(
    question: str,
    expected_tickers: list[str],
    expected_comparison: bool,
    expected_section: str | None,
) -> None:
    assert retrieval.detect_companies(question) == expected_tickers
    assert retrieval.is_comparison(question) is expected_comparison
    assert retrieval.detect_section(question) == expected_section


@pytest.mark.parametrize("question,expect_financial", FINANCIAL_CASES)
def test_financial_routing(question: str, expect_financial: bool) -> None:
    """A financial word does not make a question financial.

    "What risks does NVIDIA cite about revenue concentration" contains the word
    revenue but wants the risk factors, and an income statement cannot answer
    it.
    """
    assert retrieval.wants_financial_data(question) is expect_financial
