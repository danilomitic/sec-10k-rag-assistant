"""Tests for citation validation.

Pure string handling, so no vector store, no model, no network.

Run with:  python -m tests.test_citations
"""

from __future__ import annotations

from src import citations

# (answer, source count, expected cited, expected invalid, has problems?)
CASES: list[tuple[str, int, list[int], list[int], bool]] = [
    # Normal, well-behaved answers.
    ("AMD says X [1]. Intel says Y [2].", 3, [1, 2], [], False),
    ("Both mention tariffs [1][3].", 3, [1, 3], [], False),
    ("Grouped citations count too [2, 4].", 4, [2, 4], [], False),
    # The failure worth catching: a citation that cannot exist.
    ("Qualcomm derives revenue from licensing [7].", 5, [], [7], True),
    ("Partly real, partly not [2] and [9].", 4, [2], [9], True),
    # An answer with no citations at all.
    ("All four companies face competition.", 4, [], [], True),
    # A refusal is allowed to cite nothing - it makes no claims to support.
    ("", 0, [], [], False),
]


def main() -> int:
    failures = 0

    for answer, source_count, expect_cited, expect_invalid, expect_problems in CASES:
        report = citations.validate(answer, source_count)

        problems = []
        if report.cited != expect_cited:
            problems.append(f"cited {report.cited} != {expect_cited}")
        if report.invalid != expect_invalid:
            problems.append(f"invalid {report.invalid} != {expect_invalid}")
        if report.has_problems != expect_problems:
            problems.append(f"has_problems {report.has_problems} != {expect_problems}")

        label = answer[:48] or "(empty answer)"
        if problems:
            failures += 1
            print(f"FAIL  {label}")
            for problem in problems:
                print(f"        {problem}")
        else:
            print(f"ok    {label}")

    # Unused sources are reported but are not an error: retrieving more than the
    # answer needed is normal.
    report = citations.validate("Only the first matters [1].", 4)
    if report.unused != [2, 3, 4]:
        failures += 1
        print(f"FAIL  unused sources {report.unused} != [2, 3, 4]")
    else:
        print("ok    unused sources are listed without being treated as errors")

    total = len(CASES) + 1
    print(f"\n{total - failures}/{total} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
