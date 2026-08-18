"""Streamlit UI for the 10-K research assistant.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src import config, llm, rag, vectorstore

st.set_page_config(page_title="10-K RAG Assistant", page_icon="📊", layout="wide")

EXAMPLE_QUESTIONS = [
    "What risks does NVIDIA cite regarding export controls to China?",
    "Compare how AMD and Intel describe competition in their risk factors.",
    "How does Qualcomm describe its licensing business?",
    "Which of these companies flags dependence on a small number of customers?",
    "How do NVIDIA and AMD each describe their reliance on third-party foundries?",
]


@st.cache_resource(show_spinner=False)
def warm_up() -> dict[str, int]:
    """Load the embedding model once per session and report what is indexed."""
    vectorstore.get_embedding_model()
    return vectorstore.collection_stats()


def render_sources(answer: rag.Answer) -> None:
    st.subheader("Sources")
    st.caption(
        "Every excerpt the model was given, in the order it was cited as [1], [2], ..."
    )

    labels = {
        "semantic": "meaning match",
        "keyword": "keyword match",
        "both": "meaning + keyword",
    }

    for index, source in enumerate(answer.sources, start=1):
        found_by = labels.get(source.match, source.match)
        header = (
            f"[{index}] {source.company} - {source.section} "
            f"(FY{source.fiscal_year}) - {found_by}"
        )
        if source.score:
            header += f", similarity {source.score}"
        with st.expander(header):
            st.write(source.text)
            if source.source_url:
                st.markdown(f"[View the filing on SEC EDGAR]({source.source_url})")


def main() -> None:
    st.title("📊 10-K Research Assistant")
    st.caption(
        "Ask questions across the annual reports of NVIDIA, AMD, Intel and Qualcomm. "
        "Answers are grounded in the filings and cite their sources."
    )

    with st.sidebar:
        st.header("Settings")

        provider = st.selectbox(
            "LLM provider",
            options=["ollama", "claude", "openai"],
            index=["ollama", "claude", "openai"].index(config.LLM_PROVIDER)
            if config.LLM_PROVIDER in ("ollama", "claude", "openai")
            else 0,
            help="Retrieval always runs locally; only the final answer uses this model.",
        )
        st.caption(f"Model: {llm.describe(provider)}")

        st.divider()
        st.header("Indexed filings")

        stats = warm_up()
        if stats:
            for company, count in sorted(stats.items()):
                st.write(f"**{company}** - {count:,} chunks")
        else:
            st.warning("The index is empty. Run `python -m scripts.build_index` first.")

        st.divider()
        st.caption(
            "These are narrative sections (Business, Risk Factors, MD&A). "
            "Exact financial figures live in tables that are not indexed - "
            "ask about strategy, risks and competition instead."
        )

    st.write("**Try one of these:**")
    columns = st.columns(len(EXAMPLE_QUESTIONS[:3]))
    for column, example in zip(columns, EXAMPLE_QUESTIONS[:3]):
        if column.button(example, use_container_width=True):
            st.session_state.question = example

    question = st.text_input(
        "Your question",
        key="question",
        placeholder="e.g. How do AMD and Intel differ on supply chain risk?",
    )

    if not question:
        return

    with st.spinner(f"Searching filings and asking {llm.describe(provider)}..."):
        try:
            answer = rag.ask(question, provider=provider)
        except llm.LLMError as exc:
            st.error(str(exc))
            return

    st.subheader("Answer")
    st.write(answer.answer)

    meta = f"Retrieval strategy: `{answer.strategy}`  |  Model: `{answer.provider}`"
    if answer.companies_cited:
        meta += f"  |  Companies in context: {', '.join(answer.companies_cited)}"
    st.caption(meta)

    if answer.sources:
        render_sources(answer)


if __name__ == "__main__":
    main()
