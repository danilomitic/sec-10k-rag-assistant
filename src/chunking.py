"""Step 2 - split filing sections into overlapping chunks.

Why chunk at all: an embedding model turns a passage into a single vector, so
feeding it a 200-page section would blur every topic in it into one meaningless
average. Small chunks keep one idea per vector, which is what makes retrieval
precise.

The splitter is "recursive": it tries to break on the largest natural boundary
first (blank line, then line, then sentence) and only cuts mid-word if a single
run of text is longer than the chunk size. That keeps chunks readable, which
matters because they end up quoted as sources in the UI.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from . import config
from .ingest import Filing

# Tried in order, from strongest boundary to weakest.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    """A slice of a filing, plus the metadata needed to cite it."""

    text: str
    ticker: str
    company: str
    section: str
    fiscal_year: str
    source_url: str
    chunk_index: int

    @property
    def id(self) -> str:
        return f"{self.ticker}-{self.section.replace(' ', '')}-{self.chunk_index}"

    @property
    def citation(self) -> str:
        return f"{self.company} 10-K ({self.fiscal_year}), {self.section}"

    def metadata(self) -> dict[str, str | int]:
        """Chroma stores these alongside the vector; retrieval filters on them."""
        return {
            "ticker": self.ticker,
            "company": self.company,
            "section": self.section,
            "fiscal_year": self.fiscal_year,
            "source_url": self.source_url,
            "chunk_index": self.chunk_index,
            "citation": self.citation,
        }


def _split_text(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Split `text` into pieces no longer than `chunk_size`, without overlap."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    separator = separators[0]
    remaining = separators[1:]

    if separator == "":
        # Last resort: no natural boundary left, cut on length.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    pieces = text.split(separator)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else current + separator + piece

        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)

        if len(piece) > chunk_size:
            # This single piece is still too big - try a weaker separator.
            chunks.extend(_split_text(piece, chunk_size, remaining))
            current = ""
        else:
            current = piece

    if current.strip():
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]


def _add_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Prefix each chunk with the tail of the previous one.

    A sentence that happens to straddle a boundary would otherwise be split
    across two vectors and match neither query well. The repeated tail gives it
    one home where it appears intact.
    """
    if overlap <= 0 or len(chunks) < 2:
        return chunks

    result = [chunks[0]]
    for previous, current in itertools.pairwise(chunks):
        result.append(previous[-overlap:].lstrip() + " " + current)
    return result


def chunk_filing(
    filing: Filing,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Turn one filing into a list of Chunk objects."""
    chunks: list[Chunk] = []

    for section, body in filing.sections.items():
        pieces = _add_overlap(_split_text(body, chunk_size, SEPARATORS), overlap)

        for index, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    text=piece,
                    ticker=filing.ticker,
                    company=filing.company,
                    section=section,
                    fiscal_year=filing.fiscal_year,
                    source_url=filing.source_url,
                    chunk_index=index,
                )
            )

    return chunks


def chunk_filings(filings: list[Filing]) -> list[Chunk]:
    return [chunk for filing in filings for chunk in chunk_filing(filing)]
