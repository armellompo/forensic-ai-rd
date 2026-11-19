"""Ask the demo's 30 questions and count the right answers.

Fixing one question at a time does not show whether the question page
works in general, so this asks a fixed set of everyday questions about
the three public demo files (a court case, a NIST guide and a photo)
and checks each answer for the words a right answer must contain. The
words were written down before the first run (file_qa_questions.json).

Follow-up questions are asked after their earlier questions, in one
conversation, as on the page. A photo's checks run once and are reused.

The set was written for the demo and is used to improve the page, so it
is a development set, not a held-out test: a high score here says the
everyday questions work, not that any question will.

The model server must be running. Results are saved to
outputs/benchmarks/file_qa and the report is printed.

Example:
    python -m src.evaluation.file_qa_benchmark --files-directory C:/Users/lompo/Documents/demo_files
"""

import argparse
import json
import os
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation.photo_description_eval import wilson_interval


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUESTIONS_PATH = Path(__file__).with_name("file_qa_questions.json")

RESULTS_DIRECTORY = PROJECT_ROOT / "outputs" / "benchmarks" / "file_qa"

DEFAULT_SERVER_URL = "http://127.0.0.1:8081/v1/chat/completions"

DOCUMENT_KINDS = ("pdf", "docx", "pst")

ANSWER_SHOWN = 240

# Wordings that say the file does not cover the question.
DECLINE = re.compile(
    r"\bdo(es)?\s*n[o']t\s+(mention|say|state|contain|provide|include|name|identify|discuss|cover|specify|describe|address)"
    r"|\bno\s+(information|mention|suspect|details|indication|reference|names?|recipe)"
    r"|\bnot\s+(mentioned|named|stated|provided|included|identified|covered|discussed|found|related|relevant|specified|described)"
    r"|\bnothing\s+(about|on|in|to do)"
    r"|\bunrelated\b"
    r"|\bcannot\s+(answer|find|be)",
    re.IGNORECASE,
)


def load_questions(
    path: Path = QUESTIONS_PATH,
) -> list[dict[str, object]]:
    """The questions, in the order they are asked."""

    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def has_word(
    answer: str,
    word: str,
) -> bool:
    """Whether a word appears at the start of a word in the answer."""

    return re.search(r"\b" + re.escape(word), answer, re.IGNORECASE) is not None


def grade(
    item: dict[str, object],
    result: dict[str, object],
) -> tuple[bool, list[str]]:
    """Whether the answer passes, and what it missed."""

    answer = str(result.get("answer", ""))
    missed = []

    if item.get("kind"):
        if result.get("kind") != item["kind"]:
            missed.append(f"expected a {item['kind']} reply, got {result.get('kind')}")

        return not missed, missed

    if result.get("kind") == "chat":
        missed.append("answered as small talk")

    for group in item.get("expect") or []:
        if not any(has_word(answer, word) for word in group):
            missed.append(" or ".join(group))

    at_least = item.get("expect_at_least")

    if at_least:
        found = [word for word in at_least["words"] if has_word(answer, word)]

        if len(found) < at_least["count"]:
            missed.append(
                f"{at_least['count']} of {', '.join(at_least['words'])} (found {len(found)})"
            )

    if item.get("must_decline") and not DECLINE.search(answer):
        missed.append("a statement that the file does not cover it")

    return not missed, missed


def run_benchmark(
    items: list[dict[str, object]],
    files_directory: Path,
    server_url: str,
    asker,
    clock=time.perf_counter,
) -> list[dict[str, object]]:
    """Ask every question; returns each answer with its grade and time."""

    findings = {}
    results = []

    for number, item in enumerate(items, start=1):
        path = Path(files_directory) / str(item["file"])
        history = []

        def asked(
            question: str,
        ) -> dict[str, object]:
            result = asker(
                path,
                question,
                server_url,
                findings=findings.get(item["file"]),
                history=list(history),
            )

            if result.get("findings"):
                findings[item["file"]] = result["findings"]

            return result

        # Earlier questions of a follow-up, in the same conversation.
        for earlier in item.get("history") or []:
            result = asked(earlier)

            if result.get("kind") != "chat":
                history.append({"question": earlier, "answer": str(result.get("answer", ""))})

        started = clock()

        try:
            result = asked(str(item["question"]))

        except Exception as error:
            result = {"kind": "error", "answer": f"Error: {error}", "notes": []}

        seconds = clock() - started
        passed, missed = grade(item, result)

        results.append(
            {
                "id": item["id"],
                "file": item["file"],
                "category": item["category"],
                "question": item["question"],
                "kind": result.get("kind"),
                "answer": str(result.get("answer", "")),
                "notes": list(result.get("notes") or []),
                # Which passages the model was shown, by label only: a miss can then be
                # told apart from a passage never shown (Experiment 59).
                "sources": [
                    {"source": source.get("source"), "location": source.get("location"), "cited": source.get("cited")}
                    for source in result.get("sources") or []
                ],
                "passed": passed,
                "missed": missed,
                "seconds": round(seconds, 1),
            }
        )

        print(
            f"[{number}/{len(items)}] {item['id']}: {'pass' if passed else 'FAIL'} "
            f"({seconds:.0f} s)",
            flush=True,
        )

    return results


def rate(
    count: int,
    total: int,
) -> dict[str, object]:
    """Count, share and 95% Wilson interval."""

    low, high = wilson_interval(count, total)

    return {
        "count": count,
        "total": total,
        "rate": round(count / total, 3) if total else None,
        "interval_95": [round(low, 3), round(high, 3)],
    }


def summarise(
    results: list[dict[str, object]],
) -> dict[str, object]:
    """Pass rate overall and by kind of question, citations and times."""

    passed = sum(result["passed"] for result in results)

    by_category = {}

    for result in results:
        entry = by_category.setdefault(result["category"], {"passed": 0, "total": 0})
        entry["total"] += 1
        entry["passed"] += int(result["passed"])

    documents = [result for result in results if result["kind"] in DOCUMENT_KINDS]
    cited = sum(bool(re.search(r"\[Source \d+\]", result["answer"])) for result in documents)

    rewritten = sum(
        any(note.startswith("Understood as:") for note in result["notes"])
        for result in documents
    )

    times = [result["seconds"] for result in results if result["kind"] != "chat"]

    return {
        "passed": passed,
        "total": len(results),
        "pass_rate": rate(passed, len(results)),
        "by_category": by_category,
        "cited": rate(cited, len(documents)),
        "rewritten": rewritten,
        "median_seconds": round(statistics.median(times), 1) if times else None,
        "longest_seconds": max(times) if times else None,
        "failures": [
            {
                "id": result["id"],
                "question": result["question"],
                "missed": result["missed"],
                "answer": result["answer"][:ANSWER_SHOWN],
            }
            for result in results
            if not result["passed"]
        ],
    }


def print_report(
    report: dict[str, object],
) -> None:
    """The report, short enough to paste back."""

    share = report["pass_rate"]

    print()
    print(
        f"Passed {report['passed']} of {report['total']} "
        f"({share['rate']:.0%}, 95% interval {share['interval_95'][0]:.0%} to "
        f"{share['interval_95'][1]:.0%})"
    )

    for category, entry in report["by_category"].items():
        print(f"  {category}: {entry['passed']} of {entry['total']}")

    cited = report["cited"]

    print(f"Document answers with citations: {cited['count']} of {cited['total']}")
    print(f"Questions rewritten by the reading step: {report['rewritten']}")
    print(
        f"Time per question: median {report['median_seconds']} s, "
        f"longest {report['longest_seconds']} s"
    )

    for failure in report["failures"]:
        print()
        print(f"FAIL {failure['id']}: {failure['question']}")
        print(f"  missed: {'; '.join(failure['missed'])}")
        print(f"  answer: {failure['answer']}")


def main() -> None:
    """Ask the questions against the running model server."""

    # Nothing may reach the internet: use the models already on this computer.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="Ask the demo questions and count the right answers.",
    )

    parser.add_argument("--files-directory", type=Path, required=True)
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument(
        "--only",
        default=None,
        help="Ask only the questions whose id starts with this, e.g. katz.",
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="Print every answer, not only the failed ones.",
    )

    arguments = parser.parse_args()

    # Imported here: it loads the photo and search tools.
    from src.rag.ask_file import ask

    items = load_questions(arguments.questions)

    if arguments.only:
        items = [item for item in items if str(item["id"]).startswith(arguments.only)]

    results = run_benchmark(
        items,
        arguments.files_directory,
        arguments.server_url,
        ask,
    )

    report = summarise(results)

    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIRECTORY / f"file_qa_{stamp}.json"

    path.write_text(
        json.dumps({"report": report, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if arguments.show_answers:
        for result in results:
            print()
            print(f"{result['id']} ({'pass' if result['passed'] else 'FAIL'}): {result['question']}")

            for note in result["notes"]:
                print(f"  ({note})")

            print(f"  {result['answer']}")

    print_report(report)
    print()
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
