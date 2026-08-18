"""Step 1 - download 10-K filings from SEC EDGAR and store them as plain text.

Design note: downloading and indexing are deliberately separate steps. This
module writes JSON files to `data/raw/`; nothing downstream touches the network.
That keeps the app runnable offline, makes indexing reproducible, and means an
EDGAR outage or API change cannot break a demo.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config

# Below this length a "section" is a table-of-contents line or a cross-reference,
# not the section itself.
MIN_SECTION_CHARS = 2000


@dataclass
class Filing:
    """One 10-K, reduced to the sections we care about."""

    ticker: str
    company: str
    fiscal_year: str
    filing_date: str
    accession: str
    source_url: str
    sections: dict[str, str]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.ticker}.json"
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "Filing":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _clean(text: str) -> str:
    """Collapse the whitespace noise left over from HTML-to-text conversion."""
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Headings, in the order they appear in a 10-K. The "Item N" prefix is optional
# because not every filer uses it in the heading itself - Intel's MD&A is titled
# only "Management's Discussion and Analysis", with no item number attached.
# Items 2, 7A and 8 are here purely as boundaries: they mark where the sections
# we do want come to an end.
_HEADING_PATTERNS: list[tuple[str, str]] = [
    ("Item 1", r"Item\s+1\.?\s*[:\-]?\s*Business"),
    ("Item 1A", r"(?:Item\s+1A\.?\s*[:\-]?\s*)?Risk\s+Factors"),
    ("Item 2", r"Item\s+2\.?\s*[:\-]?\s*Propert"),
    ("Item 7", r"(?:Item\s+7\.?\s*[:\-]?\s*)?Management.{0,3}s\s+Discussion\s+and\s+Analysis"),
    ("Item 7A", r"(?:Item\s+7A\.?\s*[:\-]?\s*)?Quantitative\s+and\s+Qualitative"),
    ("Item 8", r"(?:Item\s+8\.?\s*[:\-]?\s*)?Financial\s+Statements\s+and\s+Supplementary"),
]


def _sections_via_regex(full_text: str) -> dict[str, list[str]]:
    """Fallback section splitter, used when the structured lookup comes up short.

    Every heading appears several times in a 10-K: once in the table of
    contents, once at the section itself, and often again as a cross-reference
    ("see Item 1A"). Picking the wrong occurrence is what makes naive splitters
    fail - taking the last match stretches a section across half the document,
    taking the first one returns a table-of-contents line.

    So for each candidate start position the section is cut at the *nearest*
    following heading of any kind. Table of contents entries produce a span one
    line long, cross-references produce a short one, and the real section body
    is long.

    Every plausible span is returned, longest first, because the longest is not
    always the right one: a stray "Management's Discussion" inside Intel's
    exhibit index produces a long span made entirely of exhibit tables. The
    caller applies quality checks and takes the first span that passes.
    """
    if not full_text:
        return {}

    # Every heading occurrence in the document, regardless of which item it is.
    all_positions: list[int] = []
    starts_by_section: dict[str, list[int]] = {}

    for name, pattern in _HEADING_PATTERNS:
        # Anchored to the start of a line: a real heading opens one, while a
        # cross-reference ("...described in Risk Factors below") sits mid
        # sentence. Without the anchor those references act as false section
        # boundaries and cut a section short - Intel's MD&A was being clipped
        # to its first 3,000 characters by exactly that.
        anchored = rf"(?m)^[ \t]*(?:{pattern})"
        starts = [m.start() for m in re.finditer(anchored, full_text, re.IGNORECASE)]
        starts_by_section[name] = starts
        all_positions.extend(starts)

    all_positions.sort()

    sections: dict[str, list[str]] = {}
    for name, starts in starts_by_section.items():
        spans: list[str] = []
        for start in starts:
            following = [p for p in all_positions if p > start]
            end = following[0] if following else len(full_text)
            body = _clean(full_text[start:end])
            if len(body) > 500:
                spans.append(body)
        if spans:
            sections[name] = sorted(spans, key=len, reverse=True)[:5]

    return sections


def _is_low_quality(text: str) -> bool:
    """True when `text` is a listing rather than narrative prose.

    Two kinds of impostor pass a naive length check:

    * a cross-reference index - Intel satisfies Item 1 with one, pointing at
      page numbers instead of containing the narrative;
    * an exhibit table - pages of "Incorporated by Reference" rows that follow
      a late mention of a section title.

    Both are long enough to look real and would fill the vector store with
    fragments that match many queries and answer none of them. This is the
    check that keeps "garbage in, garbage out" from being invisible.
    """
    head = text[:6000]

    item_references = len(re.findall(r"Item\s+\d+[A-C]?\.", head))
    page_references = len(re.findall(r"Pages?\s+\d+", head))
    if item_references >= 8 or page_references >= 8:
        return True

    exhibit_references = len(re.findall(r"Incorporated by Reference|Exhibit\s+\d", text))
    if exhibit_references >= 10:
        return True

    # Finally, check the shape of the text rather than its wording. Narrative
    # sections are built from long paragraphs; glossaries, exhibit tables and
    # financial tables are built from short lines. Measuring what share of the
    # characters sit in long lines separates the two cleanly - across these four
    # filings every real section scores 0.81 or above, while Intel's spurious
    # Item 7 candidate (a glossary followed by exhibit rows) scores 0.51.
    lines = [line for line in text.split("\n") if line.strip()]
    total = sum(len(line) for line in lines)
    if not total:
        return True

    prose = sum(len(line) for line in lines if len(line) >= 200)
    return prose / total < 0.70


def _extract_sections(tenk, full_text: str) -> dict[str, str]:
    """Pull the target sections out of a filing.

    Two extraction paths run for every section and the longer result wins.
    edgartools' structured lookup is cleaner when it works, but 10-K layouts
    vary enough that it silently returns nothing - or a short stub - for some
    filers. Comparing against a regex pass over the raw text catches that.

    Silently missing a section is the dangerous failure here: a comparison
    would still produce a fluent answer, just one where a company contributed
    no risk factors at all.
    """
    structured: dict[str, str] = {}
    for item in config.TARGET_SECTIONS:
        try:
            body = tenk[item]
        except Exception:
            body = None
        if body:
            structured[item] = _clean(str(body))

    try:
        regex_based = _sections_via_regex(full_text)
    except Exception:
        regex_based = {}

    sections: dict[str, str] = {}
    for item in config.TARGET_SECTIONS:
        # The structured extraction is tried first: it knows where a section
        # really ends, whereas the regex pass only measures the gap between two
        # headings. The regex spans follow as fallbacks, longest first.
        candidates = [structured.get(item), *regex_based.get(item, [])]

        for candidate in candidates:
            if not candidate or len(candidate) <= MIN_SECTION_CHARS:
                continue
            if _is_low_quality(candidate):
                continue
            sections[item] = candidate
            break

    return sections


def download_filing(ticker: str) -> Filing:
    """Download the most recent 10-K for `ticker`."""
    from edgar import Company, set_identity

    if not config.SEC_IDENTITY:
        raise RuntimeError(
            "SEC_IDENTITY is not set. Copy .env.example to .env and add your "
            'name and email, e.g. SEC_IDENTITY="Jane Doe jane@example.com". '
            "The SEC requires this on automated requests."
        )
    set_identity(config.SEC_IDENTITY)

    filings = Company(ticker).get_filings(form="10-K")
    if not filings:
        raise RuntimeError(f"No 10-K filings found for {ticker}.")

    # EDGAR returns amendments (10-K/A) under the same form query, and an
    # amendment often sorts first. An amendment restates only the items it
    # changes, so taking it would silently drop most of the report - AMD's
    # latest 10-K/A contains Item 7 and nothing else.
    originals = [f for f in filings if str(f.form).upper() == "10-K"]
    if not originals:
        raise RuntimeError(f"Only amended 10-K filings found for {ticker}.")

    filing = max(originals, key=lambda f: str(f.filing_date))

    tenk = filing.obj()
    try:
        full_text = filing.text()
    except Exception:
        full_text = ""

    sections = _extract_sections(tenk, full_text)

    if not sections:
        raise RuntimeError(
            f"Downloaded the {ticker} 10-K but could not extract any section. "
            "The filing layout may have changed."
        )

    filing_date = str(getattr(filing, "filing_date", ""))
    return Filing(
        ticker=ticker,
        company=config.COMPANIES.get(ticker, ticker),
        fiscal_year=filing_date[:4],
        filing_date=filing_date,
        accession=str(getattr(filing, "accession_no", "")),
        source_url=str(getattr(filing, "filing_url", "")),
        sections=sections,
    )


def ingest(tickers: list[str], force: bool = False) -> list[Filing]:
    """Download filings for `tickers`, skipping any already on disk."""
    results: list[Filing] = []

    for ticker in tickers:
        path = config.RAW_DIR / f"{ticker}.json"

        if path.exists() and not force:
            filing = Filing.load(path)
            print(f"  {ticker}: already downloaded ({filing.filing_date})")
            results.append(filing)
            continue

        print(f"  {ticker}: downloading from EDGAR...")
        filing = download_filing(ticker)
        filing.save(config.RAW_DIR)

        summary = ", ".join(
            f"{name} {len(body):,} chars" for name, body in filing.sections.items()
        )
        print(f"  {ticker}: saved {filing.filing_date} - {summary}")

        # Surface gaps loudly. A company indexed without its Risk Factors still
        # answers comparison questions, just wrongly and without saying so.
        missing = [s for s in config.TARGET_SECTIONS if s not in filing.sections]
        if missing:
            print(f"  {ticker}: WARNING - could not extract {', '.join(missing)}")

        results.append(filing)

    return results


def load_all() -> list[Filing]:
    """Read every downloaded filing from disk."""
    return [Filing.load(path) for path in sorted(config.RAW_DIR.glob("*.json"))]
