"""Build the search index: download filings, chunk them, embed them.

Run once before using the app, and again whenever new filings are added:

    python -m scripts.build_index                # all configured companies
    python -m scripts.build_index --tickers NVDA # just one
    python -m scripts.build_index --force        # re-download from EDGAR
"""

from __future__ import annotations

import argparse
import sys

from src import chunking, config, financials, ingest, vectorstore


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the 10-K vector index.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(config.COMPANIES),
        help="Tickers to index (default: all configured companies).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download filings even if they are already in data/raw/.",
    )
    args = parser.parse_args()

    unknown = [t for t in args.tickers if t not in config.COMPANIES]
    if unknown:
        print(f"Unknown ticker(s): {', '.join(unknown)}")
        print(f"Configured: {', '.join(config.COMPANIES)}")
        return 1

    print(f"\n1/4  Downloading 10-K filings: {', '.join(args.tickers)}")
    try:
        filings = ingest.ingest(args.tickers, force=args.force)
    except RuntimeError as exc:
        print(f"\nDownload failed: {exc}")
        return 1

    print("\n2/4  Fetching XBRL financials")
    try:
        financials.fetch_all(args.tickers, force=args.force)
    except Exception as exc:
        # Not fatal: without these, numeric questions fall back to reading
        # figures out of the narrative text, which mostly works.
        print(f"  warning: could not fetch financials ({type(exc).__name__}: {exc})")

    print("\n3/4  Chunking")
    chunks = chunking.chunk_filings(filings)
    for ticker in args.tickers:
        count = sum(1 for c in chunks if c.ticker == ticker)
        print(f"  {ticker}: {count:,} chunks")

    print("\n4/4  Embedding and indexing")
    total = vectorstore.index_chunks(chunks, reset=True)

    print(f"\nDone. {total:,} chunks indexed in {config.CHROMA_DIR}")
    print("Ask a question with:  python -m scripts.ask \"your question\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
