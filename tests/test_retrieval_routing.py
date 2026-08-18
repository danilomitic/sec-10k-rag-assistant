"""Tests for the retrieval routing rules.

These need no vector store and no LLM: they check the decisions made *before*
any search runs. Routing is where this project's real logic lives, and a
routing mistake is invisible in the output - the answer still reads fluently,
it is just based on the wrong evidence.

Run with:  python -m tests.test_retrieval_routing
"""

from __future__ import annotations

from src import retrieval

# (question, expected tickers, expected comparison?, expected section)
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


def main() -> int:
    failures = 0

    for question, expected_tickers, expected_comparison, expected_section in CASES:
        tickers = retrieval.detect_companies(question)
        comparison = retrieval.is_comparison(question)
        section = retrieval.detect_section(question)

        problems = []
        if tickers != expected_tickers:
            problems.append(f"companies {tickers} != {expected_tickers}")
        if comparison != expected_comparison:
            problems.append(f"comparison {comparison} != {expected_comparison}")
        if section != expected_section:
            problems.append(f"section {section} != {expected_section}")

        if problems:
            failures += 1
            print(f"FAIL  {question}")
            for problem in problems:
                print(f"        {problem}")
        else:
            print(f"ok    {question}")

    for question, expect_financial in FINANCIAL_CASES:
        actual = retrieval.wants_financial_data(question)
        if actual != expect_financial:
            failures += 1
            print(f"FAIL  {question}\n        financial routing {actual} != {expect_financial}")
        else:
            print(f"ok    {question}")

    total = len(CASES) + len(FINANCIAL_CASES)
    print(f"\n{total - failures}/{total} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
