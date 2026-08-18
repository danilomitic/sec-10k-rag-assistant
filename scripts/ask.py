"""Ask a question from the terminal - useful for testing without the UI.

    python -m scripts.ask "What risks does NVIDIA cite around export controls?"
    python -m scripts.ask --provider claude "Compare AMD and Intel on competition"
"""

from __future__ import annotations

import argparse
import sys

from src import llm, rag


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the 10-K assistant a question.")
    parser.add_argument("question", help="Question in plain English.")
    parser.add_argument(
        "--provider",
        choices=["ollama", "claude", "openai"],
        help="Override the LLM provider set in .env.",
    )
    args = parser.parse_args()

    print(f"\nQuestion: {args.question}")

    try:
        answer = rag.ask(args.question, provider=args.provider)
    except llm.LLMError as exc:
        print(f"\nLLM error: {exc}")
        return 1

    print(f"Retrieval: {answer.strategy}   Model: {answer.provider}")
    print("\n" + "=" * 70)
    print(answer.answer)
    print("=" * 70)

    if answer.citation_report:
        report = answer.citation_report
        flag = "WARNING: " if report.has_problems else ""
        print(f"\n{flag}{report.summary()}  ({report.coverage:.0%} of sentences cited)")

    if answer.sources:
        print("\nSOURCES")
        for index, source in enumerate(answer.sources, start=1):
            preview = " ".join(source.text.split())[:110]
            score = f", similarity {source.score}" if source.score else ""
            print(f"  [{index}] {source.citation}  ({source.match}{score})")
            print(f"      {preview}...")

    return 0


if __name__ == "__main__":
    sys.exit(main())
