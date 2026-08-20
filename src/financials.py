"""Structured financial data from SEC XBRL.

Every filing is published twice: as the narrative document the rest of this
project indexes, and as tagged, machine-readable data. Reading revenue out of
the narrative works - the figures appear in MD&A sentences - but it depends on
a language model correctly pairing numbers with labels in text that sometimes
arrives as a flattened table like `(0.5) (18,756) (35.3) $ 1,689`. There is no
reason to accept that risk when the exact number is published separately.

So numeric questions take a different path: the figures are looked up here and
handed to the model already labelled, leaving it to narrate rather than to
extract. The same data drives the table and chart in the UI.

A caveat worth stating: these companies have different fiscal calendars.
NVIDIA's FY2026 ends in January 2026, Qualcomm's FY2025 in September 2025. Each
company's own fiscal year is used, and the period end date is always shown,
because a comparison of "the latest year" spans slightly different months.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import config

# Concepts to pull, in the order they should be displayed. Keys are the
# standardised concept names XBRL exposes; values are the labels we show.
METRICS: dict[str, str] = {
    "Revenue": "Revenue",
    "GrossProfit": "Gross profit",
    "OperatingIncomeLoss": "Operating income",
    "NetIncome": "Net income",
    "ResearchAndDevelopmentExpenses": "R&D expense",
}

FINANCIAL_KEYWORDS = [
    r"\brevenue[s]?\b",
    r"\bsales\b",
    r"\bprofitab\w*\b",  # profitable, profitability
    r"\bincome\b",
    r"\bearnings\b",
    r"\bmargin[s]?\b",
    r"\bgrew\b",
    r"\bgrowth\b",
    r"\br&d\b",
    r"\bresearch spend",
    r"\bhow much (money|did .* (make|earn|spend))\b",
    r"\bbottom line\b",
    r"\btop line\b",
    r"\bfinancials?\b",
    r"\bnet loss\b",
]


@dataclass
class CompanyFinancials:
    """One company's headline figures for the years the filing reports."""

    ticker: str
    company: str
    period_ends: list[str] = field(default_factory=list)  # e.g. ["2026-01-25", ...]
    fiscal_years: list[str] = field(default_factory=list)  # e.g. ["FY2026", ...]
    metrics: dict[str, list[float | None]] = field(default_factory=dict)

    def latest(self, metric: str) -> float | None:
        values = self.metrics.get(metric) or []
        return values[0] if values else None

    def growth(self, metric: str) -> float | None:
        """Percentage change between the two most recent years."""
        values = self.metrics.get(metric) or []
        if len(values) < 2 or not values[0] or not values[1]:
            return None
        return (values[0] - values[1]) / abs(values[1]) * 100


def is_financial_question(question: str) -> bool:
    """True when the question asks for figures rather than narrative."""
    lowered = question.lower()
    return any(re.search(pattern, lowered) for pattern in FINANCIAL_KEYWORDS)


def _millions(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"${value / 1_000_000:,.0f}M"


def fetch(ticker: str) -> CompanyFinancials:
    """Pull the income statement for `ticker` from SEC XBRL."""
    from edgar import Company, set_identity

    if not config.SEC_IDENTITY:
        raise RuntimeError("SEC_IDENTITY is not set; see .env.example.")
    set_identity(config.SEC_IDENTITY)

    statements = Company(ticker).get_financials()
    if statements is None:
        raise RuntimeError(f"no XBRL financial statements published for {ticker}")

    frame = statements.income_statement().to_dataframe()

    # Rows carrying a dimension are segment or geography breakdowns; the
    # consolidated totals are the ones without.
    totals = frame[~frame["dimension"].astype(bool)]

    year_columns = [column for column in frame.columns if column.startswith("20")]
    period_ends = [column.split(" ")[0] for column in year_columns]
    fiscal_years = [f"FY{end[:4]}" for end in period_ends]

    def series(concept: str) -> list[float | None] | None:
        rows = totals[totals["standard_concept"] == concept]
        if rows.empty:
            return None
        row = rows.iloc[0]
        return [None if row[c] != row[c] else float(row[c]) for c in year_columns]

    metrics: dict[str, list[float | None]] = {}
    for concept, label in METRICS.items():
        values = series(concept)

        # Not every filer tags gross profit - Qualcomm reports total costs
        # instead - so derive it when revenue and cost of sales are available.
        if values is None and concept == "GrossProfit":
            revenue = series("Revenue")
            cost = series("CostOfGoodsAndServicesSold")
            if revenue and cost:
                values = [
                    None if r is None or c is None else r - c
                    for r, c in zip(revenue, cost, strict=True)
                ]

        if values is not None:
            metrics[label] = values

    return CompanyFinancials(
        ticker=ticker,
        company=config.COMPANIES.get(ticker, ticker),
        period_ends=period_ends,
        fiscal_years=fiscal_years,
        metrics=metrics,
    )


def fetch_all(
    tickers: list[str] | None = None, force: bool = False
) -> dict[str, CompanyFinancials]:
    """Download and cache financials for every configured company."""
    path = config.RAW_DIR / "financials.json"

    if path.exists() and not force:
        return load()

    results = {}
    for ticker in tickers or list(config.COMPANIES):
        print(f"  {ticker}: fetching XBRL financials...")
        data = fetch(ticker)
        results[ticker] = data
        print(f"  {ticker}: {', '.join(data.fiscal_years)} - {len(data.metrics)} metrics")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({t: asdict(d) for t, d in results.items()}, indent=2),
        encoding="utf-8",
    )

    global _cache
    _cache = results  # keep the in-process cache consistent with the file
    return results


_cache: dict[str, CompanyFinancials] | None = None


def load() -> dict[str, CompanyFinancials]:
    """Read cached financials. Returns {} when they have not been fetched.

    Parsed once per process. This is called on the routing path of every single
    query, so re-reading and re-parsing the file each time was pure waste.
    """
    global _cache
    if _cache is not None:
        return _cache

    path = config.RAW_DIR / "financials.json"
    if not path.exists():
        _cache = {}
        return _cache

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        # Corrupt or unreadable financials should disable the numeric path,
        # not take down text questions with it.
        _cache = {}
        return _cache

    _cache = {ticker: CompanyFinancials(**data) for ticker, data in raw.items()}
    return _cache


def as_excerpts(tickers: list[str]) -> list[dict]:
    """Render each company's figures as a labelled block.

    Returns records shaped like retrieved chunks, so numeric answers flow
    through the same citation machinery as text answers - the model still cites
    [1], [2], and the UI still shows what each number came from.
    """
    data = load()
    excerpts: list[dict] = []

    for ticker in tickers:
        record = data.get(ticker)
        if not record:
            continue

        lines = [
            f"{record.company} - figures as tagged in SEC XBRL data",
            "Fiscal year:      " + "  ".join(f"{y:>12}" for y in record.fiscal_years),
            "Period ended:     " + "  ".join(f"{e:>12}" for e in record.period_ends),
        ]
        for label, values in record.metrics.items():
            lines.append(f"{label:<18}" + "  ".join(f"{_millions(v):>12}" for v in values))

        # Derived figures are computed here rather than left to the model.
        # Small local models get this arithmetic wrong - one comparison run
        # claimed AMD's $34,639M exceeded Intel's $52,853M - and a wrong number
        # stated confidently is worse than no number. Code computes, the model
        # narrates.
        for label, numerator in (
            ("Gross", "Gross profit"),
            ("Operating", "Operating income"),
            ("Net", "Net income"),
        ):
            margins = []
            revenue = record.metrics.get("Revenue") or []
            values = record.metrics.get(numerator) or []
            for rev, val in zip(revenue, values, strict=True):
                margins.append("n/a" if not rev or val is None else f"{val / rev * 100:.1f}%")
            if margins:
                lines.append(f"{label + ' margin':<18}" + "  ".join(f"{m:>12}" for m in margins))

        growth = record.growth("Revenue")
        if growth is not None:
            lines.append(f"Revenue change year over year: {growth:+.1f}%")

        excerpts.append(
            {
                "ticker": record.ticker,
                "company": record.company,
                "fiscal_year": record.fiscal_years[0].replace("FY", ""),
                "citation": f"{record.company} - SEC XBRL ({record.fiscal_years[0]})",
                "text": "\n".join(lines),
            }
        )

    return excerpts


def ranking_excerpt(tickers: list[str]) -> dict | None:
    """Pre-sorted cross-company rankings, as one extra excerpt.

    Providing the figures is not enough for a small model: given NVIDIA's
    $215,938M and Intel's $52,853M side by side, llama3.1:8b still wrote that
    Intel's was the larger. Ordering numbers is arithmetic too, so it is done
    here and the model is left with nothing to compute - only a sorted list to
    put into words.
    """
    data = load()
    records = [data[t] for t in tickers if t in data]
    if len(records) < 2:
        return None

    lines = ["Cross-company rankings, computed from the XBRL figures above.", ""]

    def rank_line(title: str, pairs: list[tuple[str, float]], render) -> None:
        if not pairs:
            return
        ordered = sorted(pairs, key=lambda pair: pair[1], reverse=True)
        lines.append(
            f"{title}: " + "  >  ".join(f"{name} {render(value)}" for name, value in ordered)
        )

    for label in METRICS.values():
        pairs: list[tuple[str, float]] = []
        for record in records:
            value = record.latest(label)
            if value is not None:
                pairs.append((record.company, value))
        rank_line(f"{label}, most recent fiscal year", pairs, _millions)

    margins: list[tuple[str, float]] = []
    for record in records:
        revenue = record.latest("Revenue")
        gross = record.latest("Gross profit")
        if revenue and gross is not None:
            margins.append((record.company, gross / revenue * 100))
    rank_line("Gross margin", margins, lambda v: f"{v:.1f}%")

    growth: list[tuple[str, float]] = []
    for record in records:
        change = record.growth("Revenue")
        if change is not None:
            growth.append((record.company, change))
    rank_line("Revenue growth year over year", growth, lambda v: f"{v:+.1f}%")

    lines.append("")
    lines.append(
        "Fiscal years differ: "
        + ", ".join(f"{r.company} {r.fiscal_years[0]} ended {r.period_ends[0]}" for r in records)
    )

    return {
        "ticker": "ALL",
        "company": "Cross-company comparison",
        "fiscal_year": records[0].fiscal_years[0].replace("FY", ""),
        "citation": "Rankings computed from SEC XBRL data",
        "text": "\n".join(lines),
    }


def comparison_table(tickers: list[str], metric: str = "Revenue") -> dict:
    """Data for the UI table and chart: {fiscal_year: {company: value}}."""
    data = load()
    table: dict[str, dict[str, float]] = {}

    for ticker in tickers:
        record = data.get(ticker)
        if not record or metric not in record.metrics:
            continue
        for fiscal_year, value in zip(record.fiscal_years, record.metrics[metric], strict=True):
            if value is None:
                continue
            table.setdefault(fiscal_year, {})[record.company] = value / 1_000_000

    # Oldest first, so a chart reads left to right.
    return dict(sorted(table.items()))
