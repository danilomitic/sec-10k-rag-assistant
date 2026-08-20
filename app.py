"""Streamlit UI for the 10-K research assistant.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from src import config, financials, llm, rag, vectorstore
from src.errors import NoEvidenceError, RAGError

st.set_page_config(page_title="10-K RAG Assistant", page_icon="📊", layout="wide")

EXAMPLE_QUESTIONS = [
    "What risks does NVIDIA cite regarding export controls to China?",
    "Compare how AMD and Intel describe competition in their risk factors.",
    "Compare revenue and profitability across all four companies.",
]

# Shown when an answer claims a filing does *not* say something.
ABSENCE_WARNING = (
    "This answer states that something is **absent** from a filing. The system reads "
    "a handful of excerpts rather than the whole document, so read it as \"not found "
    "in what was retrieved\" rather than as proof of absence."
)

MATCH_LABELS = {
    "semantic": "meaning match",
    "keyword": "keyword match",
    "both": "meaning + keyword",
    "structured data": "SEC XBRL data",
}


@st.cache_resource(show_spinner=False)
def warm_up() -> dict[str, int]:
    """Load the embedding model once per session and report what is indexed."""
    vectorstore.get_embedding_model()
    return vectorstore.collection_stats()


def render_financial_view(chunks: list) -> None:
    """Table and chart for a question answered from XBRL data.

    The model narrates; this is where the actual comparison happens. Numbers
    and ordering are computed, never generated.
    """
    tickers = [c.ticker for c in chunks if c.ticker != "ALL"]
    if not tickers:
        return

    metric = st.selectbox(
        "Metric",
        options=["Revenue", "Gross profit", "Operating income", "Net income", "R&D expense"],
        key=f"metric_{len(st.session_state.get('history', []))}",
    )

    table = financials.comparison_table(tickers, metric=metric)
    if not table:
        return

    frame = pd.DataFrame(table).T.sort_index()

    st.caption(f"{metric}, in millions of USD, as tagged in each filing's XBRL data")
    st.dataframe(frame.style.format("{:,.0f}"), use_container_width=True)
    st.bar_chart(frame)
    st.caption(
        "Fiscal years are each company's own and do not line up: NVIDIA's FY2026 "
        "ended January 2026, Qualcomm's FY2025 in September 2025."
    )


def render_sources(answer: rag.Answer) -> None:
    with st.expander(f"Sources ({len(answer.sources)})", expanded=False):
        st.caption("Every excerpt the model was given, in the order it was cited.")

        for index, source in enumerate(answer.sources, start=1):
            found_by = MATCH_LABELS.get(source.match, source.match)
            header = f"**[{index}] {source.company} — {source.section}** · {found_by}"
            if source.rerank_score is not None:
                header += f" · rerank {source.rerank_score}"
            elif source.score:
                header += f" · similarity {source.score}"

            st.markdown(header)
            st.text(source.text[:1200] + ("..." if len(source.text) > 1200 else ""))
            st.divider()


def render_answer(answer: rag.Answer) -> None:
    """Metadata shown under a completed answer."""
    bits = [f"`{answer.strategy}`", f"`{answer.provider}`"]
    if answer.search_question and answer.search_question != answer.question:
        bits.append(f"searched as: *{answer.search_question}*")
    st.caption(" · ".join(bits))

    if answer.warnings:
        st.warning(ABSENCE_WARNING)
        for claim in answer.warnings:
            st.caption(f"> {claim}")

    report = answer.citation_report
    if report:
        if report.has_problems:
            st.warning(f"Citation check: {report.summary()}")
        else:
            st.caption(
                f"Citation check: {report.summary()} "
                f"{report.coverage:.0%} of sentences carry a citation."
            )

    if answer.sources:
        render_sources(answer)


def sidebar() -> str:
    with st.sidebar:
        st.header("Settings")

        options = ["ollama", "claude", "openai"]
        provider = st.selectbox(
            "LLM provider",
            options=options,
            index=options.index(config.LLM_PROVIDER) if config.LLM_PROVIDER in options else 0,
            help="Retrieval always runs locally; only the wording uses this model.",
        )
        st.caption(f"Model: {llm.describe(provider)}")

        st.divider()
        st.header("Indexed filings")

        stats = warm_up()
        if stats:
            for company, count in sorted(stats.items()):
                st.write(f"**{company}** — {count:,} chunks")
        else:
            st.warning("The index is empty. Run `python -m scripts.build_index` first.")

        if financials.load():
            st.caption("XBRL financials loaded for numeric questions.")

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.history = []
            st.rerun()

        st.caption(
            "Narrative questions (risks, strategy, competition) are answered from "
            "the filing text. Numeric ones are answered from SEC XBRL data, where "
            "the figures are exact and the arithmetic is done in code."
        )

    return provider


def handle(question: str, provider: str) -> None:
    """Run one turn: retrieve, stream the answer, then store it."""
    st.session_state.history.append({"question": question, "answer": ""})

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the filings..."):
            try:
                prepared = rag.plan(
                    question,
                    history=st.session_state.history[:-1],
                    provider=provider,
                )
            except RAGError as exc:
                # A known failure mode: show what it means, not a traceback.
                st.error(exc.user_message)
                return
            except Exception as exc:  # noqa: BLE001 - last line of defence
                st.error("Something went wrong while searching. See the logs.")
                st.caption(f"`{type(exc).__name__}`")
                return

        if prepared.was_rewritten:
            st.caption(f"Follow-up understood as: *{prepared.search_question}*")

        if prepared.chunks and prepared.chunks[0].match == "structured data":
            render_financial_view(prepared.chunks)

        started = time.perf_counter()
        try:
            text = st.write_stream(rag.stream(prepared, provider=provider))
        except NoEvidenceError as exc:
            # Not an error the user caused, and not a failure of the system:
            # it is the honest outcome when nothing relevant was retrieved.
            st.info(exc.user_message)
            rag.record_query(
                prepared,
                rag.Answer(question=question, answer=""),
                error="insufficient evidence",
            )
            return
        except RAGError as exc:
            st.error(exc.user_message)
            rag.record_query(
                prepared, rag.Answer(question=question, answer=""), error=str(exc)
            )
            return
        llm_ms = (time.perf_counter() - started) * 1000

        answer = rag.finalize(prepared, text, provider=provider, llm_ms=llm_ms)
        st.session_state.history[-1]["answer"] = text
        render_answer(answer)
        st.session_state.answers[len(st.session_state.history) - 1] = answer


def replay_history() -> None:
    """Redraw previous turns after a rerun."""
    for index, turn in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            answer = st.session_state.answers.get(index)
            if answer:
                render_answer(answer)


def main() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("answers", {})

    st.title("📊 10-K Research Assistant")
    st.caption(
        "Ask about the annual reports of NVIDIA, AMD, Intel and Qualcomm. "
        "Answers cite the filing and section they came from, and follow-up "
        "questions understand what came before."
    )

    provider = sidebar()

    if not st.session_state.history:
        st.write("**Try one of these:**")
        for column, example in zip(st.columns(3), EXAMPLE_QUESTIONS):
            if column.button(example, use_container_width=True):
                st.session_state.pending = example
                st.rerun()

    replay_history()

    pending = st.session_state.pop("pending", None)
    typed = st.chat_input("Ask a question, or follow up on the answer above")

    question = pending or typed
    if question:
        handle(question, provider)


if __name__ == "__main__":
    main()
