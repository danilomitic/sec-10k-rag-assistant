"""Measure where a query's time actually goes.

"It takes about a minute" is not a useful statement about a system. This runs
each retrieval route several times and reports per-stage timings, so the cost
of a design decision - reranking, say - can be weighed against what the
evaluation says it buys.

    python -m scripts.benchmark                # retrieval only, seconds
    python -m scripts.benchmark --with-llm     # includes generation, minutes
    python -m scripts.benchmark --repeat 5

Results are also written to the query log, so they show up on the Metrics page.
"""

from __future__ import annotations

import argparse
import statistics
import time

from src import config, rag, retrieval, telemetry

# One question per route, so the table shows how the route changes the cost.
QUESTIONS: list[tuple[str, str]] = [
    ("single company", "What risks does NVIDIA cite about export controls to China?"),
    ("two companies", "Compare how AMD and Intel describe competition in their risk factors."),
    ("all four", "Which companies mention supply shortages or capacity constraints?"),
    ("XBRL financials", "Compare revenue and profitability across all four companies."),
]


def measure_retrieval(question: str, repeat: int) -> dict[str, list[float]]:
    """Time the retrieval stages, discarding the first run as a warm-up."""
    collected: dict[str, list[float]] = {}

    for attempt in range(repeat + 1):
        prepared = rag.plan(question)
        if attempt == 0:
            continue  # first call loads models and caches; not representative

        for stage, value in prepared.timings.items():
            collected.setdefault(stage, []).append(value)

        # Benchmark runs are logged like any other query, tagged so they can be
        # told apart from questions a person actually asked.
        telemetry.log_query(
            {
                "mode": "benchmark",
                "question": question,
                "search_question": question,
                "strategy": prepared.strategy,
                "sources": len(prepared.chunks),
                "companies": sorted({c.ticker for c in prepared.chunks}),
                "timings": prepared.timings,
                "total_ms": round(sum(prepared.timings.values()), 1),
                "prompt_tokens": telemetry.estimate_tokens(prepared.prompt),
            }
        )

    return collected


def main() -> int:
    parser = argparse.ArgumentParser(description="Latency budget for one query.")
    parser.add_argument("--repeat", type=int, default=3, help="Timed runs per question.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also generate an answer, which dominates the total.",
    )
    args = parser.parse_args()

    print(
        f"Reranker: {'on' if config.USE_RERANKER else 'off'}   "
        f"Provider: {config.LLM_PROVIDER}   Repeats: {args.repeat}\n"
    )

    header = (
        f"{'route':<18}{'rewrite':>9}{'semantic':>10}{'keyword':>9}{'rerank':>9}{'retrieval':>11}"
    )
    if args.with_llm:
        header += f"{'llm':>10}{'total':>10}"
    print(header)
    print("-" * len(header))

    for label, question in QUESTIONS:
        timings = measure_retrieval(question, args.repeat)
        inner = retrieval.get_timings()

        def median(stage: str, source: dict) -> float:
            values = source.get(stage)
            if isinstance(values, list):
                return statistics.median(values) if values else 0.0
            return float(values or 0.0)

        row = (
            f"{label:<18}"
            f"{median('rewrite', timings):>8.0f}ms"
            f"{median('semantic', inner):>9.0f}ms"
            f"{median('keyword', inner):>8.0f}ms"
            f"{median('rerank', timings):>8.0f}ms"
            f"{median('retrieval', timings):>10.0f}ms"
        )

        if args.with_llm:
            started = time.perf_counter()
            answer = rag.ask(question)
            llm_seconds = time.perf_counter() - started
            row += f"{llm_seconds:>9.1f}s"
            row += f"{llm_seconds + median('retrieval', timings) / 1000:>9.1f}s"
            if not answer.answer:
                row += "  (no answer)"

        print(row)

    print("\nLogged to the query log; see the Metrics page in the app.")
    print(f"Log file: {telemetry.LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
