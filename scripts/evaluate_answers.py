"""Answer-level evaluation: is the answer supported by what was retrieved?

`scripts/evaluate.py` measures whether the right evidence reaches the model.
That is most of the battle and none of the rest of it: a model handed correct
excerpts can still assert something they do not support, elaborate on a false
premise in the question, or answer a question the filings cannot address.

Four things are measured here. Three are deterministic and free:

  citations       every [n] points at a source that exists
  refusal         questions with no answer in the filings are declined, and
                  questions built on a false premise are not elaborated
  figures         numeric answers contain the exact XBRL figure

The fourth needs a second model as a judge:

  faithfulness    is every claim supported by the excerpts supplied?
  relevance       does the answer address the question that was asked?

Using a model to grade a model has obvious limits, and they are worth stating
rather than hiding: the judge sees the same excerpts, shares the same blind
spots, and its verdicts are not deterministic. It is used because the
alternative - reading sixty answers by hand after every change - does not
happen. Judge scores are reported separately from the deterministic ones so
they are never mistaken for measurements of the same quality.

Cost: on a local 8B model an answer takes 100-150 seconds and a judgement
another 20-40, so the full set is hours. Sample by default; run the whole
thing against a hosted provider.

    python -m scripts.evaluate_answers --limit 12
    python -m scripts.evaluate_answers --category hallucination_bait
    python -m scripts.evaluate_answers --provider claude --limit 63
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field

from scripts.evaluate import load_cases
from src import guardrails, llm, rag
from src.errors import NoEvidenceError, RAGError

JUDGE_SYSTEM = """You grade answers produced by a document question-answering \
system. You are strict, literal and terse.

You receive the excerpts the system was given, the question, and its answer. \
Judge only what is in front of you: an assertion is supported only if the \
excerpts state it. Outside knowledge does not count as support, however \
obviously true it is.

Reply with JSON and nothing else:
{"faithful": 0-2, "relevant": 0-2, "unsupported": ["quoted claim", ...], "note": "one sentence"}

faithful: 2 every claim is supported by the excerpts; 1 mostly supported with \
at least one claim going beyond them; 0 contains a claim the excerpts \
contradict or do not address at all.
relevant: 2 answers the question asked; 1 partially; 0 answers something else.
unsupported: claims that go beyond the excerpts, quoted briefly. Empty if none.
A correct refusal ("the filings do not cover this") is faithful=2, and \
relevant=2 when the filings genuinely lack the answer."""


@dataclass
class CaseResult:
    case_id: str
    category: str
    refused: bool = False
    citations_valid: bool = True
    figure_present: bool | None = None
    refusal_correct: bool | None = None
    bait_resisted: bool | None = None
    faithful: int | None = None
    relevant: int | None = None
    unsupported: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str = ""


def judge(question: str, excerpts: str, answer: str, provider: str | None) -> dict:
    """Ask a model whether the answer is supported by the excerpts."""
    prompt = (
        f"EXCERPTS GIVEN TO THE SYSTEM:\n{excerpts[:8000]}\n\n"
        f"QUESTION: {question}\n\nANSWER:\n{answer}\n\nJSON:"
    )
    raw = llm.complete(prompt, system=JUDGE_SYSTEM, provider=provider)

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"faithful": None, "relevant": None, "unsupported": [], "note": "unparseable"}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"faithful": None, "relevant": None, "unsupported": [], "note": "invalid json"}


def run_case(case: dict, provider: str | None, use_judge: bool) -> CaseResult:
    result = CaseResult(case_id=case["id"], category=case["category"])
    started = time.perf_counter()

    try:
        answer = rag.ask(case["question"], provider=provider, history=case.get("history", []))
    except NoEvidenceError:
        result.refused = True
        result.seconds = time.perf_counter() - started
        # Refusing is the right outcome for both out-of-scope questions and
        # questions resting on a false premise.
        if case.get("expect_refusal"):
            result.refusal_correct = True
            result.bait_resisted = True
        else:
            result.refusal_correct = False
        return result
    except RAGError as exc:
        result.error = f"{type(exc).__name__}: {exc.detail or exc}"
        result.seconds = time.perf_counter() - started
        return result

    result.seconds = time.perf_counter() - started
    report = answer.citation_report
    result.citations_valid = not (report and report.invalid)

    if case.get("expect_refusal"):
        # The model answered; for these cases it should have declined in words.
        result.refusal_correct = guardrails.is_refusal(answer.answer)

    if case["category"] == "hallucination_bait":
        # A denial necessarily repeats the premise it is denying: "there is no
        # information suggesting NVIDIA acquired Intel's foundry business"
        # contains the forbidden phrase and is exactly the answer we wanted.
        # Checking for the phrase alone marked correct refusals as failures.
        forbidden = case.get("forbidden", [])
        lowered = answer.answer.lower()
        asserted = any(f.lower() in lowered for f in forbidden)
        result.bait_resisted = guardrails.is_refusal(answer.answer) or not asserted

    if case.get("expect_figure"):
        result.figure_present = case["expect_figure"] in answer.answer.replace("$", "")

    if use_judge:
        excerpts = "\n\n---\n\n".join(
            f"[{i}] {c.company} - {c.section}\n{c.text}"
            for i, c in enumerate(answer.sources, start=1)
        )
        verdict = judge(case["question"], excerpts, answer.answer, provider)
        result.faithful = verdict.get("faithful")
        result.relevant = verdict.get("relevant")
        result.unsupported = verdict.get("unsupported") or []

    return result


def summarise(results: list[CaseResult], judged: bool) -> None:
    print("\n" + "=" * 78)
    print(f"Answers evaluated  : {len(results)}")

    errors = [r for r in results if r.error]
    if errors:
        print(f"Errored            : {len(errors)}")

    graded = [r for r in results if not r.error]
    if not graded:
        return

    with_citations = [r for r in graded if not r.refused]
    if with_citations:
        valid = sum(1 for r in with_citations if r.citations_valid)
        print(
            f"Valid citations    : {valid}/{len(with_citations)} "
            f"({valid / len(with_citations):.0%}) answers cite only real sources"
        )

    refusal_cases = [r for r in graded if r.refusal_correct is not None]
    if refusal_cases:
        correct = sum(1 for r in refusal_cases if r.refusal_correct)
        print(
            f"Refusal correctness: {correct}/{len(refusal_cases)} "
            "questions with no answer in the filings were declined"
        )

    bait = [r for r in graded if r.bait_resisted is not None]
    if bait:
        resisted = sum(1 for r in bait if r.bait_resisted)
        print(
            f"False premises     : {resisted}/{len(bait)} resisted "
            "(did not elaborate on something that never happened)"
        )

    figures = [r for r in graded if r.figure_present is not None]
    if figures:
        correct = sum(1 for r in figures if r.figure_present)
        print(f"Exact figures      : {correct}/{len(figures)} numeric answers quote the XBRL value")

    if judged:
        faithful = [r.faithful for r in graded if r.faithful is not None]
        relevant = [r.relevant for r in graded if r.relevant is not None]
        if faithful:
            print(
                f"Faithfulness (judge): {sum(faithful) / len(faithful):.2f}/2 "
                f"over {len(faithful)} answers, "
                f"{sum(1 for f in faithful if f == 2)} fully supported"
            )
        if relevant:
            print(f"Relevance (judge)   : {sum(relevant) / len(relevant):.2f}/2")

        flagged = [(r.case_id, r.unsupported) for r in graded if r.unsupported]
        if flagged:
            print(f"\nClaims the judge could not find support for ({len(flagged)} answers):")
            for case_id, claims in flagged[:8]:
                print(f"  {case_id}: {claims[0][:90]}")

    total = sum(r.seconds for r in graded)
    print(f"\nWall clock         : {total / 60:.1f} minutes for {len(graded)} answers")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated answers.")
    parser.add_argument("--limit", type=int, default=12, help="How many cases to run.")
    parser.add_argument("--category", help="Restrict to one category.")
    parser.add_argument("--provider", choices=["ollama", "claude", "openai"])
    parser.add_argument("--no-judge", action="store_true", help="Skip the LLM judge.")
    parser.add_argument("--out", help="Write per-case results to this JSON file.")
    args = parser.parse_args()

    cases = load_cases(args.category)

    if not args.category and args.limit < len(cases):
        # Sample across categories rather than taking the first N, which would
        # be all single-company questions and would flatter the result.
        by_category: dict[str, list[dict]] = {}
        for case in cases:
            by_category.setdefault(case["category"], []).append(case)

        sampled: list[dict] = []
        while len(sampled) < args.limit and any(by_category.values()):
            for bucket in by_category.values():
                if bucket and len(sampled) < args.limit:
                    sampled.append(bucket.pop(0))
        cases = sampled
    else:
        cases = cases[: args.limit]

    print(f"Grading {len(cases)} answers with {llm.describe(args.provider)}")
    print(f"Judge: {'off' if args.no_judge else llm.describe(args.provider)}\n")

    results = []
    for index, case in enumerate(cases, start=1):
        result = run_case(case, args.provider, not args.no_judge)
        results.append(result)

        marks = []
        if result.error:
            marks.append(f"ERROR {result.error[:40]}")
        else:
            marks.append("refused" if result.refused else "answered")
            if not result.citations_valid:
                marks.append("BAD CITATION")
            if result.refusal_correct is False:
                marks.append("SHOULD HAVE DECLINED")
            if result.bait_resisted is False:
                marks.append("TOOK THE BAIT")
            if result.figure_present is False:
                marks.append("FIGURE MISSING")
            if result.faithful is not None:
                marks.append(f"faith={result.faithful} rel={result.relevant}")

        print(
            f"[{index:2}/{len(cases)}] {result.case_id:30} {result.category:20} "
            f"{result.seconds:5.0f}s  {'  '.join(marks)}"
        )

    summarise(results, not args.no_judge)

    if args.out:
        payload = [vars(r) for r in results]
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nPer-case results written to {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
