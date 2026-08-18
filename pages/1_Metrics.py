"""Operational view of the queries this deployment has served.

Reads `data/logs/queries.jsonl`, written by `telemetry.log_query` on every
answer. The point is to answer the questions you cannot answer from a demo:
what are people asking, which route did those questions take, where does the
time go, and how often does the citation check fail.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import telemetry

st.set_page_config(page_title="Metrics", page_icon="📈", layout="wide")

st.title("📈 Query metrics")
st.caption(
    "Every answer appends one line to data/logs/queries.jsonl. These are real "
    "measurements from this machine, not benchmarks copied from anywhere."
)

all_records = telemetry.read_log()

if not all_records:
    st.info(
        "No queries logged yet. Ask something on the main page, or run "
        "`python -m scripts.benchmark` to fill this in."
    )
    st.stop()

benchmark_count = sum(1 for r in all_records if r.get("mode") == "benchmark")

# Benchmark runs stop before generation, so mixing them in drags the median
# down to about a second while p95 sits at two minutes - a summary that
# describes neither population. They are excluded unless asked for.
include_benchmarks = st.checkbox(
    f"Include benchmark runs ({benchmark_count} of {len(all_records)})",
    value=False,
    help=(
        "Benchmark runs measure retrieval only and never call the model, so "
        "their latency is not comparable with a real answer's."
    ),
)

records = (
    all_records
    if include_benchmarks
    else [r for r in all_records if r.get("mode") != "benchmark"]
)

if not records:
    st.info("Only benchmark runs are logged so far. Tick the box above to see them.")
    st.stop()

summary = telemetry.summarize(records)

left, middle, right, far_right = st.columns(4)
left.metric("Queries", summary["queries"])
middle.metric("Median latency", f"{summary['median_total_ms'] / 1000:.1f}s")
right.metric("p95 latency", f"{summary['p95_total_ms'] / 1000:.1f}s")
far_right.metric("Citation problems", f"{summary['citation_problem_rate']:.0%}")

st.subheader("Where the time goes")
st.caption(
    "Median and p95 per stage, in milliseconds. p95 rather than mean because a "
    "single cold model load skews an average and hides the typical case."
)

stage_rows = [
    {
        "stage": name,
        "median ms": values["median_ms"],
        "p95 ms": values["p95_ms"],
        "calls": values["calls"],
    }
    for name, values in summary["stages"].items()
]
if stage_rows:
    st.dataframe(pd.DataFrame(stage_rows).set_index("stage"), use_container_width=True)

column_left, column_right = st.columns(2)

with column_left:
    st.subheader("Retrieval strategies used")
    st.caption("Which route questions took. A route nobody uses is a route nobody tested.")
    st.bar_chart(pd.Series(summary["strategies"], name="queries"))

with column_right:
    st.subheader("Prompt size")
    st.caption(
        f"Median {summary['median_prompt_tokens']:,} estimated tokens. Worth "
        "watching: the context limit is where evidence gets silently dropped."
    )
    sizes = [r.get("prompt_tokens", 0) for r in records]
    st.line_chart(pd.Series(sizes, name="prompt tokens"))

st.subheader("Recent queries")

frame = pd.DataFrame(
    [
        {
            "time": r.get("timestamp", ""),
            "question": r.get("question", "")[:70],
            "strategy": r.get("strategy", ""),
            "sources": r.get("sources", 0),
            "total s": round(r.get("total_ms", 0) / 1000, 1),
            "cited": r.get("citations_cited", 0),
            "invalid": r.get("citations_invalid", 0),
            "problem": "yes" if r.get("citation_problem") else "",
            "error": (r.get("error") or "")[:40],
        }
        for r in reversed(records[-40:])
    ]
)
st.dataframe(frame, use_container_width=True, hide_index=True)
