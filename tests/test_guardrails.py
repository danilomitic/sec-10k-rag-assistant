"""Guardrails: what is refused before the model, and flagged after it."""

from __future__ import annotations

import pytest

from src import config, guardrails
from src.errors import InvalidQuestionError


class TestQuestionValidation:
    def test_accepts_a_normal_question(self) -> None:
        assert guardrails.validate_question("  What risks does AMD cite?  ") == (
            "What risks does AMD cite?"
        )

    @pytest.mark.parametrize("question", ["", "   ", "\n\t"])
    def test_rejects_empty_input(self, question: str) -> None:
        with pytest.raises(InvalidQuestionError):
            guardrails.validate_question(question)

    def test_rejects_over_long_input(self) -> None:
        """The cap is a prompt-injection control as much as a sanity check.

        A question is a sentence; a 10,000 character 'question' is either a
        paste accident or an attempt to push instructions into a prompt that is
        otherwise built from filings.
        """
        with pytest.raises(InvalidQuestionError) as raised:
            guardrails.validate_question("x" * (config.MAX_QUESTION_CHARS + 1))

        assert str(config.MAX_QUESTION_CHARS) in raised.value.user_message

    def test_accepts_input_exactly_at_the_limit(self) -> None:
        question = "x" * config.MAX_QUESTION_CHARS
        assert guardrails.validate_question(question) == question


class TestRefusalDetection:
    @pytest.mark.parametrize(
        "answer",
        [
            "That figure is not available in the provided excerpts.",
            "The excerpts do not mention tariffs.",
            "I cannot determine this from the filings provided.",
            "There is no relevant information in these passages.",
        ],
    )
    def test_recognises_a_refusal(self, answer: str) -> None:
        assert guardrails.is_refusal(answer) is True

    def test_does_not_mistake_an_answer_for_a_refusal(self) -> None:
        assert guardrails.is_refusal("AMD reports revenue of $34,639M [1].") is False


class TestNegativeClaims:
    @pytest.mark.parametrize(
        "answer",
        [
            "Intel does not mention tariffs [1].",
            "NVIDIA makes no mention of cryptocurrency.",
            "Qualcomm is silent on export controls.",
            "AMD fails to discuss foundry concentration.",
        ],
    )
    def test_flags_claims_of_absence(self, answer: str) -> None:
        """The system reads a few excerpts, not the document.

        The claim may be true, but it rests on absence from what was retrieved,
        and the reader deserves to know that distinction.
        """
        assert guardrails.negative_claims(answer)

    def test_leaves_positive_claims_alone(self) -> None:
        answer = "Intel discusses tariffs at length [1]. AMD does too [2]."
        assert guardrails.negative_claims(answer) == []

    def test_reports_only_the_offending_sentence(self) -> None:
        answer = "AMD discusses tariffs [1]. Intel does not mention them [2]."
        found = guardrails.negative_claims(answer)

        assert len(found) == 1
        assert "Intel" in found[0]


class TestEvidenceSufficiency:
    def test_no_chunks_is_insufficient(self) -> None:
        assert guardrails.has_sufficient_evidence([]) is False

    def test_structured_data_always_counts(self, chunk_factory) -> None:
        """XBRL excerpts are exact lookups, not similarity matches."""
        chunk = chunk_factory(match="structured data", score=1.0)
        assert guardrails.has_sufficient_evidence([chunk]) is True

    def test_weak_similarity_alone_is_insufficient(self, chunk_factory) -> None:
        weak = [chunk_factory(score=0.05), chunk_factory(score=0.1)]
        assert guardrails.has_sufficient_evidence(weak) is False

    def test_one_strong_chunk_is_enough(self, chunk_factory) -> None:
        chunks = [chunk_factory(score=0.05), chunk_factory(score=0.8)]
        assert guardrails.has_sufficient_evidence(chunks) is True

    def test_score_below_the_floor_is_insufficient(self, chunk_factory) -> None:
        """Expressed against the configured floor rather than a literal.

        The floor is calibrated against the evaluation set and has already
        moved once; a test pinned to the old number would have failed for the
        wrong reason.
        """
        chunks = [chunk_factory(score=0.4, rerank_score=config.MIN_RERANK_SCORE - 1)]
        assert guardrails.has_sufficient_evidence(chunks) is False

    def test_score_above_the_floor_is_sufficient(self, chunk_factory) -> None:
        chunks = [chunk_factory(score=0.1, rerank_score=config.MIN_RERANK_SCORE + 1)]
        assert guardrails.has_sufficient_evidence(chunks) is True

    def test_a_strong_rerank_score_is_sufficient(self, chunk_factory) -> None:
        chunks = [chunk_factory(score=0.1, rerank_score=4.5)]
        assert guardrails.has_sufficient_evidence(chunks) is True

    def test_similarity_does_not_override_the_reranker(self, chunk_factory) -> None:
        """The cross-encoder read the pair; the embedding only compared vectors."""
        chunks = [chunk_factory(score=0.95, rerank_score=config.MIN_RERANK_SCORE - 5)]
        assert guardrails.has_sufficient_evidence(chunks) is False
