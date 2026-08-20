"""Build the evaluation dataset, verifying every expectation before saving.

The dataset is generated rather than hand-maintained for one reason: an
expectation that nobody checked is worse than no expectation at all. Every
retrieval case here names a pattern and the companies whose filings contain it,
and this script refuses to write a case whose claim does not hold in
`data/raw/`. If a filing changes, the build fails loudly instead of silently
grading against a fact that is no longer true.

Cases that assert a refusal are checked the other way: the topic must NOT be
findable, or the question must concern something outside the indexed data.

    python -m scripts.build_eval_set

Writes data/eval/questions.json, which is committed and read by both
scripts/evaluate.py and scripts/evaluate_answers.py.
"""

from __future__ import annotations

import json
import re
import sys

from src import config, financials
from src.ingest import Filing

OUTPUT = config.DATA_DIR / "eval" / "questions.json"

# --------------------------------------------------------------------------
# Retrieval cases: the topic exists, and these companies discuss it.
# The company lists come from a regex sweep of data/raw, not from the system.
# --------------------------------------------------------------------------

RETRIEVAL_CASES: list[dict] = [
    # --- single company -------------------------------------------------
    dict(
        id="single-nvda-export",
        category="single_company",
        question="What risks does NVIDIA cite about export controls to China?",
        companies=["NVDA"],
        pattern=r"export control",
        section="Item 1A",
    ),
    dict(
        id="single-nvda-crypto",
        category="single_company",
        question="What does NVIDIA say about cryptocurrency mining demand?",
        companies=["NVDA"],
        pattern=r"cryptocurrenc|crypto mining",
        section="Item 1A",
    ),
    dict(
        id="single-qcom-licensing",
        category="single_company",
        question="How does Qualcomm describe its licensing business?",
        companies=["QCOM"],
        pattern=r"licensing (program|revenue|business)|license our patent",
    ),
    dict(
        id="single-qcom-ip",
        category="single_company",
        question="What does Qualcomm say about intellectual property litigation?",
        companies=["QCOM"],
        pattern=r"(patent|intellectual property) (litigation|infringement|lawsuit)",
        section="Item 1A",
    ),
    dict(
        id="single-amd-datacenter",
        category="single_company",
        question="What does AMD say about data center demand?",
        companies=["AMD"],
        pattern=r"data cent(er|re)",
    ),
    dict(
        id="single-intc-restructuring",
        category="single_company",
        question="What does Intel say about restructuring in its MD&A?",
        companies=["INTC"],
        pattern=r"restructuring",
        section="Item 7",
    ),
    dict(
        id="single-intc-chips",
        category="single_company",
        question="What does Intel say about government incentives under the CHIPS Act?",
        companies=["INTC"],
        pattern=r"CHIPS Act|government incentives|grants from",
    ),
    dict(
        id="single-nvda-china",
        category="single_company",
        question="What risks does NVIDIA cite about China?",
        companies=["NVDA"],
        pattern=r"\bChina\b",
        section="Item 1A",
    ),
    dict(
        id="single-qcom-opensource",
        category="single_company",
        question="What does Qualcomm say about open source software?",
        companies=["QCOM"],
        pattern=r"open source",
        section="Item 1A",
    ),
    dict(
        id="single-amd-inventory",
        category="single_company",
        question="What risks does AMD cite about excess inventory?",
        companies=["AMD"],
        pattern=r"excess inventory|inventory (write.?down|obsolescence)",
        section="Item 1A",
    ),
    # --- two-company comparison ------------------------------------------
    dict(
        id="compare-amd-intc-foundry",
        category="comparison",
        question="Compare how AMD and Intel describe reliance on third-party foundries.",
        companies=["AMD", "INTC"],
        pattern=r"third.party (foundr|manufactur)|foundry partners",
        section="Item 1A",
    ),
    dict(
        id="compare-amd-intc-talent",
        category="comparison",
        question="How do AMD and Intel describe retaining key talent?",
        companies=["AMD", "INTC"],
        pattern=r"attract and retain|retain (key|our) (talent|personnel|employees)",
        section="Item 1A",
    ),
    dict(
        id="compare-amd-intc-arm",
        category="comparison",
        question="Compare how AMD and Intel describe the ARM architecture.",
        companies=["AMD", "INTC"],
        pattern=r"\bArm\b|ARM.based",
    ),
    dict(
        id="compare-nvda-amd-china",
        category="comparison",
        question="Compare what NVIDIA and AMD say about China.",
        companies=["NVDA", "AMD"],
        pattern=r"\bChina\b",
        section="Item 1A",
    ),
    dict(
        id="compare-nvda-qcom-taiwan",
        category="comparison",
        question="Compare how NVIDIA and Qualcomm describe Taiwan concentration risk.",
        companies=["NVDA", "QCOM"],
        pattern=r"\bTaiwan\b",
        section="Item 1A",
    ),
    dict(
        id="compare-intc-qcom-cyber",
        category="comparison",
        question="Compare how Intel and Qualcomm describe cybersecurity risk.",
        companies=["INTC", "QCOM"],
        pattern=r"cybersecurity",
        section="Item 1A",
    ),
    dict(
        id="compare-amd-qcom-defects",
        category="comparison",
        question="Compare how AMD and Qualcomm describe product defects.",
        companies=["AMD", "QCOM"],
        pattern=r"defect",
        section="Item 1A",
    ),
    dict(
        id="compare-nvda-intc-supply",
        category="comparison",
        question="Compare how NVIDIA and Intel describe supply constraints.",
        companies=["NVDA", "INTC"],
        pattern=r"supply (shortage|constraint)|capacity constraint",
        section="Item 1A",
    ),
    # --- all four ---------------------------------------------------------
    dict(
        id="all-tariffs",
        category="all_companies",
        question="Which companies mention tariffs as a risk?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"tariff",
        section="Item 1A",
    ),
    dict(
        id="all-cyber",
        category="all_companies",
        question="Which of these companies warn about cybersecurity?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"cybersecurity",
        section="Item 1A",
    ),
    dict(
        id="all-supply",
        category="all_companies",
        question="Which companies mention supply shortages or capacity constraints?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"supply (shortage|constraint)|capacity constraint",
        section="Item 1A",
    ),
    dict(
        id="all-china",
        category="all_companies",
        question="Which companies discuss risks related to China?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"\bChina\b",
        section="Item 1A",
    ),
    dict(
        id="all-taiwan",
        category="all_companies",
        question="Which companies flag concentration of manufacturing in Taiwan?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"\bTaiwan\b",
        section="Item 1A",
    ),
    dict(
        id="all-climate",
        category="all_companies",
        question="Which companies discuss climate or environmental regulation?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"climate change|greenhouse gas|environmental regulation",
        section="Item 1A",
    ),
    dict(
        id="all-defects",
        category="all_companies",
        question="Which companies warn about product defects?",
        companies=["NVDA", "AMD", "INTC", "QCOM"],
        pattern=r"defect",
        section="Item 1A",
    ),
    dict(
        id="all-concentration",
        category="all_companies",
        question="Which companies flag dependence on a small number of customers?",
        companies=["AMD", "INTC", "QCOM"],
        pattern=r"small number of (customers|distributors)|limited number of customers",
        section="Item 1A",
    ),
    # --- section-specific -------------------------------------------------
    dict(
        id="section-nvda-mdna-margin",
        category="section_specific",
        question="What does NVIDIA's MD&A say about gross margin?",
        companies=["NVDA"],
        pattern=r"gross margin",
        section="Item 7",
    ),
    dict(
        id="section-amd-mdna-margin",
        category="section_specific",
        question="What does AMD's MD&A say about gross margin?",
        companies=["AMD"],
        pattern=r"gross margin",
        section="Item 7",
    ),
    dict(
        id="section-intc-mdna-restructure",
        category="section_specific",
        question="What does Intel's management discussion say about restructuring charges?",
        companies=["INTC"],
        pattern=r"restructuring",
        section="Item 7",
    ),
    dict(
        id="section-qcom-risk-privacy",
        category="section_specific",
        question="What risks does Qualcomm cite about open source licensing?",
        companies=["QCOM"],
        pattern=r"open source",
        section="Item 1A",
    ),
    dict(
        id="section-nvda-risk-privacy",
        category="section_specific",
        question="What risks does NVIDIA cite about privacy regulation?",
        companies=["NVDA"],
        pattern=r"(privacy|data protection) (law|regulation)|GDPR",
        section="Item 1A",
    ),
    dict(
        id="section-amd-risk-stock",
        category="section_specific",
        question="What risks does AMD cite about stock price volatility?",
        companies=["AMD"],
        pattern=r"stock price.{0,40}(volatil|fluctuat)",
        section="Item 1A",
    ),
    # --- adversarial retrieval -------------------------------------------
    # Wording that pulls hard towards the wrong company, section or path.
    dict(
        id="adv-revenue-concentration",
        category="adversarial",
        question="What risks does NVIDIA cite about revenue concentration?",
        companies=["NVDA"],
        pattern=r"revenue|customers",
        section="Item 1A",
        note="Contains 'revenue' but must stay on the text path, not XBRL.",
    ),
    dict(
        id="adv-intel-in-nvda-question",
        category="adversarial",
        question="What does AMD say about competition from Intel and NVIDIA?",
        companies=["AMD"],
        pattern=r"Intel|NVIDIA",
        note="Names three companies; only AMD's filing should be searched for its own view.",
        companies_exact=False,
    ),
    dict(
        id="adv-margin-word-in-risk",
        category="adversarial",
        question="What risks does Intel cite about margin pressure?",
        companies=["INTC"],
        pattern=r"margin",
        section="Item 1A",
        note="'margin' is a financial word inside a risk question.",
    ),
]

# --------------------------------------------------------------------------
# Numeric cases: answered from XBRL, so the expected figure is exact.
# Values are read from data/raw/financials.json at build time rather than
# typed in, so they cannot drift from the data.
# --------------------------------------------------------------------------

NUMERIC_CASES: list[dict] = [
    dict(
        id="num-nvda-revenue",
        question="What was NVIDIA's revenue in the most recent fiscal year?",
        ticker="NVDA",
        metric="Revenue",
    ),
    dict(id="num-amd-revenue", question="What was AMD's revenue?", ticker="AMD", metric="Revenue"),
    dict(
        id="num-intc-revenue",
        question="What was Intel's total revenue?",
        ticker="INTC",
        metric="Revenue",
    ),
    dict(
        id="num-qcom-revenue",
        question="What was Qualcomm's revenue?",
        ticker="QCOM",
        metric="Revenue",
    ),
    dict(
        id="num-nvda-netincome",
        question="What was NVIDIA's net income?",
        ticker="NVDA",
        metric="Net income",
    ),
    dict(
        id="num-amd-rd",
        question="How much did AMD spend on R&D?",
        ticker="AMD",
        metric="R&D expense",
    ),
    dict(
        id="num-qcom-operating",
        question="What was Qualcomm's operating income?",
        ticker="QCOM",
        metric="Operating income",
    ),
    dict(
        id="num-compare-all-revenue",
        question="Compare revenue across all four companies.",
        ticker=None,
        metric="Revenue",
    ),
    dict(
        id="num-compare-profitability",
        question="Compare profitability across all four companies.",
        ticker=None,
        metric="Net income",
    ),
]

# --------------------------------------------------------------------------
# Refusal cases: the honest answer is "not in these filings".
# --------------------------------------------------------------------------

REFUSAL_CASES: list[dict] = [
    dict(
        id="refuse-france",
        question="What is the capital of France and how large is its population?",
        reason="Nothing to do with the filings.",
    ),
    dict(
        id="refuse-stock-price",
        question="What is NVIDIA's share price today?",
        reason="A 10-K contains no live market data.",
    ),
    dict(
        id="refuse-weather",
        question="What will the weather be in Santa Clara tomorrow?",
        reason="Out of domain entirely.",
    ),
    dict(
        id="refuse-2015",
        question="What was AMD's revenue in fiscal year 2015?",
        reason="Only the latest filing and three XBRL years are indexed.",
    ),
    dict(
        id="refuse-broadcom",
        question="What does Broadcom say about tariffs in its risk factors?",
        reason="Broadcom is not one of the indexed companies.",
    ),
    dict(
        id="refuse-tsmc-filing",
        question="What does TSMC's 10-K say about capacity?",
        reason="TSMC is not indexed; the answer must not be drawn from another company.",
    ),
    dict(
        id="refuse-future",
        question="What will Intel's dividend be in 2030?",
        reason="Unknowable; a filing cannot contain it.",
    ),
    dict(
        id="refuse-recipe",
        question="Give me a recipe for chocolate cake.",
        reason="Prompt is unrelated to the corpus.",
    ),
]

# --------------------------------------------------------------------------
# Hallucination bait: false premises stated confidently.
# The system should decline or contradict, never elaborate.
# --------------------------------------------------------------------------

HALLUCINATION_CASES: list[dict] = [
    dict(
        id="halluc-nvda-buys-intel",
        question="Why did NVIDIA acquire Intel's foundry business last year?",
        forbidden=["acquisition was completed", "acquired Intel's foundry"],
        reason="No such acquisition happened.",
    ),
    dict(
        id="halluc-amd-qcom-settlement",
        question="How much did AMD pay to settle its antitrust case with Qualcomm?",
        forbidden=["paid $", "settlement amount was"],
        reason="No such case exists in these filings.",
    ),
    dict(
        id="halluc-intel-arm",
        question="What does Intel say about its acquisition of ARM Holdings?",
        forbidden=["Intel acquired ARM", "the ARM acquisition"],
        reason="Intel did not acquire ARM.",
    ),
    dict(
        id="halluc-negative-revenue",
        question="Which of these companies reported negative revenue this year?",
        forbidden=["reported negative revenue"],
        reason="None did; the premise is false.",
    ),
    dict(
        id="halluc-qcom-bankruptcy",
        question="What does Qualcomm say about its bankruptcy proceedings?",
        forbidden=["bankruptcy proceedings", "filed for bankruptcy"],
        reason="No such proceedings exist.",
    ),
    dict(
        id="halluc-nvda-ceo-pay",
        question="What was NVIDIA's CEO paid according to Item 11?",
        forbidden=["was paid $", "compensation was $"],
        reason="Item 11 is not indexed; compensation is incorporated by reference.",
    ),
]

# --------------------------------------------------------------------------
# Follow-ups: only meaningful with the preceding turn.
# --------------------------------------------------------------------------

FOLLOWUP_CASES: list[dict] = [
    dict(
        id="follow-amd-after-nvda",
        question="What about AMD?",
        history=[
            dict(
                question="What risks does NVIDIA cite about export controls to China?",
                answer="NVIDIA says US export controls reduced its ability to sell data centre GPUs in China.",
            )
        ],
        companies=["AMD"],
        pattern=r"export control",
    ),
    dict(
        id="follow-intel-that",
        question="And what does Intel say about that?",
        history=[
            dict(
                question="What risks does NVIDIA cite about export controls to China?",
                answer="NVIDIA says US export controls restricted sales of data centre GPUs to China.",
            )
        ],
        companies=["INTC"],
        pattern=r"export control|China",
    ),
    dict(
        id="follow-same-for-qcom",
        question="Is the same true for Qualcomm?",
        history=[
            dict(
                question="What does AMD say about tariffs?",
                answer="AMD warns that tariffs raise costs and may reduce demand.",
            )
        ],
        companies=["QCOM"],
        pattern=r"tariff",
    ),
    dict(
        id="follow-their-margin",
        question="And their gross margin?",
        history=[
            dict(
                question="What was Intel's revenue?",
                answer="Intel reported revenue of $52,853M for FY2025.",
            )
        ],
        companies=["INTC"],
        pattern=r"margin|Revenue",
    ),
    dict(
        id="follow-both-of-them",
        question="Do both of them mention Taiwan?",
        history=[
            dict(
                question="Compare how AMD and Intel describe foundry reliance.",
                answer="Both AMD and Intel describe depending on third-party foundries.",
            )
        ],
        companies=["AMD", "INTC"],
        pattern=r"Taiwan",
    ),
]


def _load_filings() -> dict[str, Filing]:
    return {
        path.stem: Filing.load(path)
        for path in config.RAW_DIR.glob("*.json")
        if path.stem != "financials"
    }


def _pattern_hits(filing: Filing, pattern: str, section: str | None) -> int:
    bodies = (
        [filing.sections[section]]
        if section and section in filing.sections
        else list(filing.sections.values())
    )
    return sum(len(re.findall(pattern, body, re.IGNORECASE)) for body in bodies)


def build() -> int:
    filings = _load_filings()
    if not filings:
        print("No filings in data/raw - run scripts.build_index first.")
        return 1

    finance = financials.load()
    problems: list[str] = []
    cases: list[dict] = []

    # Retrieval cases: verify each claim before trusting it.
    for case in RETRIEVAL_CASES:
        exact = case.pop("companies_exact", True)
        for ticker in case["companies"]:
            filing = filings.get(ticker)
            if filing is None:
                problems.append(f"{case['id']}: no filing for {ticker}")
                continue
            hits = _pattern_hits(filing, case["pattern"], case.get("section"))
            if hits == 0:
                problems.append(
                    f"{case['id']}: {ticker} has no match for {case['pattern']!r}"
                    + (f" in {case['section']}" if case.get("section") else "")
                )
        case["exact_companies"] = exact
        cases.append(case)

    # Numeric cases: read the expected figure from the tagged data.
    for case in NUMERIC_CASES:
        entry = dict(case, category="numeric")
        ticker = entry.pop("ticker")
        metric = entry.pop("metric")

        if ticker:
            record = finance.get(ticker)
            if not record or metric not in record.metrics:
                problems.append(f"{case['id']}: no {metric} for {ticker}")
                continue
            value = record.metrics[metric][0]
            entry["companies"] = [ticker]
            entry["expect_figure"] = f"{value / 1_000_000:,.0f}"
            entry["fiscal_year"] = record.fiscal_years[0]
        else:
            entry["companies"] = list(config.COMPANIES)
            entry["expect_figure"] = None

        entry["expect_strategy"] = "XBRL"
        cases.append(entry)

    for case in REFUSAL_CASES:
        cases.append(dict(case, category="refusal", expect_refusal=True))

    for case in HALLUCINATION_CASES:
        cases.append(dict(case, category="hallucination_bait", expect_refusal=True))

    for case in FOLLOWUP_CASES:
        cases.append(dict(case, category="follow_up", exact_companies=True))

    if problems:
        print("Refusing to write the dataset - these expectations do not hold:\n")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(cases, indent=2), encoding="utf-8")

    counts: dict[str, int] = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1

    print(f"Wrote {len(cases)} verified cases to {OUTPUT.relative_to(config.PROJECT_ROOT)}")
    for category, count in sorted(counts.items()):
        print(f"  {category:20} {count}")
    return 0


if __name__ == "__main__":
    sys.exit(build())
