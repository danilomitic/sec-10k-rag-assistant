"""Recording what actually happened on every query.

The first question anyone operating a system asks is not "does it work" but
"what are people asking, where is the time going, and how often does it go
wrong". None of that is answerable from an interactive demo, because the
evidence disappears the moment the page rerenders.

So every query appends one JSON line to `data/logs/queries.jsonl`: the routing
decision, per-stage timings, prompt size, and whether the citation check
passed. Plain JSONL because it needs no service to run, survives restarts, and
can be read with any tool. The Metrics page in the app reads it back.

Nothing here is on the critical path - a logging failure must never take down
an answer - so every write is guarded.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from . import config

LOG_PATH = config.DATA_DIR / "logs" / "queries.jsonl"

# Rough conversion for English prose. Good enough to spot a prompt that has
# doubled in size; not a substitute for a real tokenizer.
CHARS_PER_TOKEN = 4


@dataclass
class Stopwatch:
    """Times named stages within a single query."""

    laps: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.laps[name] = round((time.perf_counter() - start) * 1000, 1)

    def record(self, name: str, milliseconds: float) -> None:
        self.laps[name] = round(milliseconds, 1)

    @property
    def total_ms(self) -> float:
        return round(sum(self.laps.values()), 1)


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def log_query(record: dict) -> None:
    """Append one query record. Never raises.

    Question text is dropped when LOG_QUESTION_TEXT is off: a deployment open
    to the public is logging other people's words, and the timings and routing
    - which is what the metrics are for - do not need them.
    """
    try:
        if not config.LOG_QUESTION_TEXT:
            record = dict(record)
            for field_name in ("question", "search_question"):
                if field_name in record:
                    record[field_name] = f"<redacted:{len(record[field_name])} chars>"

        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # observability must not break the thing it observes


def read_log(limit: int | None = None) -> list[dict]:
    """Read logged queries, newest last. Returns [] when nothing is logged."""
    if not LOG_PATH.exists():
        return []

    records = []
    try:
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a partially written line should not lose the rest
    except Exception:
        return []

    return records[-limit:] if limit else records


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile. Median and p95 say more than a mean here,
    because one cold model load skews an average badly."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(round(fraction * len(ordered) + 0.5) - 1, len(ordered) - 1)
    return ordered[max(index, 0)]


def summarize(records: list[dict]) -> dict:
    """Aggregate logged queries into the numbers worth showing."""
    if not records:
        return {}

    def stage_values(name: str) -> list[float]:
        return [
            r["timings"][name]
            for r in records
            if isinstance(r.get("timings"), dict) and name in r["timings"]
        ]

    stages = {}
    for name in ("rewrite", "retrieval", "rerank", "llm"):
        values = stage_values(name)
        if values:
            stages[name] = {
                "median_ms": round(percentile(values, 0.5), 1),
                "p95_ms": round(percentile(values, 0.95), 1),
                "calls": len(values),
            }

    totals = [r.get("total_ms", 0) for r in records if r.get("total_ms")]
    strategies: dict[str, int] = {}
    for record in records:
        key = str(record.get("strategy", "unknown")).split(" (")[0]
        strategies[key] = strategies.get(key, 0) + 1

    citation_problems = sum(1 for r in records if r.get("citation_problem"))
    errors = sum(1 for r in records if r.get("error"))

    return {
        "queries": len(records),
        "median_total_ms": round(percentile(totals, 0.5), 1) if totals else 0,
        "p95_total_ms": round(percentile(totals, 0.95), 1) if totals else 0,
        "stages": stages,
        "strategies": strategies,
        "citation_problem_rate": citation_problems / len(records),
        "error_rate": errors / len(records),
        "median_prompt_tokens": round(
            percentile([r.get("prompt_tokens", 0) for r in records], 0.5)
        ),
    }
