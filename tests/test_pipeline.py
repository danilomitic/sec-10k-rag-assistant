"""End-to-end behaviour of the pipeline against the real index.

These are the tests that would catch a regression the unit tests cannot: that
a comparison question really does return every company, that a numeric question
really is routed away from the text, that a follow-up really is resolved.

They need the built index and are skipped without it. The handful that need a
language model are marked separately, so the suite stays useful on a machine
with no model installed - which is what CI is.
"""

from __future__ import annotations

import pytest

from src import rag, retrieval
from src.errors import InvalidQuestionError, NoEvidenceError
from tests.conftest import requires_index, requires_llm

pytestmark = requires_index


class TestRoutingReachesTheRightEvidence:
    def test_single_company_question_stays_on_that_company(self) -> None:
        plan = rag.plan("What risks does NVIDIA cite about export controls?")

        assert {chunk.ticker for chunk in plan.chunks} == {"NVDA"}
        assert plan.sufficient

    def test_comparison_returns_both_companies(self) -> None:
        """The failure this project exists to prevent.

        A single pooled search can return five chunks that all belong to one
        company, and the model will then compare that company with itself.
        """
        plan = rag.plan("Compare how AMD and Intel describe competition in their risk factors.")
        companies = {chunk.ticker for chunk in plan.chunks}

        assert companies == {"AMD", "INTC"}
        assert len([c for c in plan.chunks if c.ticker == "AMD"]) >= 2
        assert len([c for c in plan.chunks if c.ticker == "INTC"]) >= 2

    def test_four_company_question_covers_all_four(self) -> None:
        plan = rag.plan("Which companies mention supply shortages or capacity constraints?")

        assert {chunk.ticker for chunk in plan.chunks} == {"NVDA", "AMD", "INTC", "QCOM"}

    def test_risk_question_is_restricted_to_the_risk_section(self) -> None:
        plan = rag.plan("What risks does Qualcomm cite about customer concentration?")
        sections = {chunk.section for chunk in plan.chunks}

        assert sections == {"Item 1A"}

    def test_numeric_question_uses_structured_data(self) -> None:
        plan = rag.plan("What was NVIDIA's revenue and net income?")

        assert "XBRL" in plan.strategy
        assert all(chunk.match == "structured data" for chunk in plan.chunks)

    def test_numeric_answer_carries_exact_figures(self) -> None:
        """Figures come from tagged data, so they can be asserted exactly."""
        plan = rag.plan("What was NVIDIA's revenue?")
        text = " ".join(chunk.text for chunk in plan.chunks)

        assert "$215,938M" in text

    def test_unknown_company_is_not_invented(self) -> None:
        """A company outside the index must not be silently answered from another."""
        assert retrieval.detect_companies("What does Broadcom say about tariffs?") == []


class TestGuardrailsInThePipeline:
    def test_off_topic_question_is_refused_before_the_model(self) -> None:
        with pytest.raises(NoEvidenceError):
            rag.ask("What is the capital of France and how large is its population?")

    def test_empty_question_never_reaches_retrieval(self) -> None:
        with pytest.raises(InvalidQuestionError):
            rag.plan("   ")

    def test_prompt_contains_every_retrieved_excerpt(self) -> None:
        """A chunk shown as a source but missing from the prompt would make the
        citations a lie."""
        plan = rag.plan("How does Qualcomm describe its licensing business?")

        for index, chunk in enumerate(plan.chunks, start=1):
            assert f"[{index}]" in plan.prompt
            assert chunk.text[:60] in plan.prompt

    def test_timings_are_recorded_per_stage(self) -> None:
        plan = rag.plan("What does AMD say about data center demand?")

        assert plan.timings["retrieval"] >= 0
        assert "rerank" in plan.timings


class TestFollowUps:
    @requires_llm
    def test_follow_up_is_rewritten_to_stand_alone(self) -> None:
        """'What about AMD?' carries no topic; the subject is in the last turn."""
        history = [
            {
                "question": "What risks does NVIDIA cite about export controls to China?",
                "answer": "NVIDIA says US export controls reduced its ability to sell "
                "data centre GPUs in China.",
            }
        ]
        plan = rag.plan("What about AMD?", history=history)

        assert plan.was_rewritten
        assert "AMD" in plan.search_question
        assert {chunk.ticker for chunk in plan.chunks} == {"AMD"}

    def test_self_contained_question_is_left_alone(self) -> None:
        plan = rag.plan("How does Qualcomm describe its licensing business?", history=[])

        assert not plan.was_rewritten


class TestGeneration:
    @requires_llm
    def test_answer_is_produced_with_valid_citations(self) -> None:
        answer = rag.ask("What risks does NVIDIA cite about export controls to China?")

        assert answer.answer.strip()
        assert answer.sources
        assert answer.citation_report is not None
        # Every citation must point at a source that was actually supplied.
        assert answer.citation_report.invalid == []

    @requires_llm
    def test_numeric_answer_quotes_the_tagged_figure(self) -> None:
        answer = rag.ask("What was NVIDIA's revenue in the most recent fiscal year?")

        assert "215,938" in answer.answer.replace("$", "")
