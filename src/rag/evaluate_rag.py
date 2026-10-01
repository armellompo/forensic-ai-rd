"""Evaluate the end-to-end local forensic RAG pipeline."""

import re
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from src.search.evaluate_search import (
    load_evaluation_cases,
)

from src.rag.forensic_rag import (
    answer_forensic_question,
    has_valid_source_citation,
)


OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "rag_evaluation"
)

RESULT_FILE = (
    OUTPUT_DIRECTORY
    / "rag_evaluation_results.json"
)


def find_expected_rank(
    results: list[dict[str, object]],
    expected_file: str,
    expected_page: int,
) -> int | None:
    """Find the expected evidence page in retrieved RAG sources."""

    for rank, result in enumerate(
        results,
        start=1,
    ):
        relative_path = result.get(
            "relative_path"
        )

        file_name = result.get(
            "file_name"
        )

        if (
            relative_path == expected_file
            or file_name == expected_file
        ) and (
            result.get(
                "page_number"
            )
            == expected_page
        ):
            return rank

    return None


def ask_manual_rating() -> str:
    """Ask the local reviewer to rate answer accuracy."""

    while True:
        print(
            "\nManual accuracy rating:"
        )

        print(
            "1 = Accurate"
        )

        print(
            "2 = Partially accurate"
        )

        print(
            "3 = Inaccurate"
        )

        print(
            "4 = Skip"
        )

        choice = input(
            "\nRating: "
        ).strip()

        if choice == "1":
            return "accurate"

        if choice == "2":
            return "partially_accurate"

        if choice == "3":
            return "inaccurate"

        if choice == "4":
            return "skipped"

        print(
            "Please enter 1, 2, 3, or 4."
        )


def save_results(
    evaluation_results: list[dict[str, object]],
) -> None:
    """Save private RAG evaluation results locally."""

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "evaluated_at": (
            datetime.now().isoformat(
                timespec="seconds"
            )
        ),
        "case_count": len(
            evaluation_results
        ),
        "results": (
            evaluation_results
        ),
    }

    RESULT_FILE.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )


def print_source_map(
    results: list[dict[str, object]],
    answer: str,
) -> None:
    """Display retrieved sources and whether the final answer cited them."""

    cited_source_numbers = {
        int(source_number)
        for source_number in re.findall(
            r"\[Source\s+(\d+)\]",
            answer,
        )
    }

    print(
        "\nSource map:"
    )

    for source_number, result in enumerate(
        results,
        start=1,
    ):
        relative_path = result.get(
            "relative_path"
        )

        if not relative_path:
            relative_path = result.get(
                "file_name",
                "Unknown source",
            )

        print(
            f"\n[Source {source_number}]"
        )

        print(
            f"File: {relative_path}"
        )

        print(
            f"Page: "
            f"{result.get('page_number')}"
        )

        print(
            "Provided to LLM: Yes"
        )

        print(
            f"Cited in final answer: "
            f"{'Yes' if source_number in cited_source_numbers else 'No'}"
        )

        print(
            f"Retrieved by: "
            f"{', '.join(result.get('retrieval_sources', []))}"
        )

        semantic_similarity = result.get(
            "semantic_similarity"
        )

        if isinstance(
            semantic_similarity,
            float,
        ):
            print(
                f"Semantic similarity: "
                f"{semantic_similarity:.4f}"
            )

        reranker_score = result.get(
            "reranker_score"
        )

        if isinstance(
            reranker_score,
            float,
        ):
            print(
                f"Reranker score: "
                f"{reranker_score:.4f}"
            )


def print_summary(
    evaluation_results: list[dict[str, object]],
) -> None:
    """Print aggregate RAG evaluation metrics."""

    total_cases = len(
        evaluation_results
    )

    if total_cases == 0:
        print(
            "\nNo cases were evaluated."
        )
        return

    rag_completed = sum(
        1
        for result in evaluation_results
        if result[
            "rag_completed"
        ]
    )

    expected_reached_llm = sum(
        1
        for result in evaluation_results
        if result[
            "expected_evidence_reached_llm"
        ]
    )

    valid_citations = sum(
        1
        for result in evaluation_results
        if result[
            "valid_source_citation"
        ]
    )

    reranker_present = sum(
        1
        for result in evaluation_results
        if result[
            "reranker_metadata_present"
        ]
    )

    manual_ratings = [
        result[
            "manual_accuracy"
        ]
        for result in evaluation_results
        if result[
            "manual_accuracy"
        ] != "skipped"
    ]

    accurate_count = (
        manual_ratings.count(
            "accurate"
        )
    )

    partially_accurate_count = (
        manual_ratings.count(
            "partially_accurate"
        )
    )

    inaccurate_count = (
        manual_ratings.count(
            "inaccurate"
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "RAG EVALUATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        f"\nCases evaluated: "
        f"{total_cases}"
    )

    print(
        f"RAG completed: "
        f"{rag_completed}/{total_cases} "
        f"({rag_completed / total_cases * 100:.1f}%)"
    )

    print(
        f"Expected evidence reached LLM: "
        f"{expected_reached_llm}/{total_cases} "
        f"({expected_reached_llm / total_cases * 100:.1f}%)"
    )

    print(
        f"Valid source citation: "
        f"{valid_citations}/{total_cases} "
        f"({valid_citations / total_cases * 100:.1f}%)"
    )

    print(
        f"Reranker metadata present: "
        f"{reranker_present}/{total_cases} "
        f"({reranker_present / total_cases * 100:.1f}%)"
    )

    print(
        "\nManual accuracy:"
    )

    print(
        f"Accurate: "
        f"{accurate_count}"
    )

    print(
        f"Partially accurate: "
        f"{partially_accurate_count}"
    )

    print(
        f"Inaccurate: "
        f"{inaccurate_count}"
    )

    print(
        f"Skipped: "
        f"{total_cases - len(manual_ratings)}"
    )

    print(
        f"\nPrivate results saved to:\n"
        f"{RESULT_FILE}"
    )


def evaluate_rag() -> None:
    """Run private end-to-end RAG evaluation."""

    evaluation_cases = (
        load_evaluation_cases()
    )

    if not evaluation_cases:
        raise ValueError(
            "RAG evaluation set cannot be empty."
        )

    evaluation_results = []

    print(
        "\nForensic RAG Evaluation"
    )

    print(
        "=" * 80
    )

    print(
        f"Cases: "
        f"{len(evaluation_cases)}"
    )

    print(
        "\nAnswers will be displayed locally "
        "for manual review."
    )

    for case_number, case in enumerate(
        evaluation_cases,
        start=1,
    ):
        retrieval_query = str(
            case["query"]
        )

        rag_question_value = (
            case.get(
                "rag_question"
            )
        )

        if (
            isinstance(
                rag_question_value,
                str,
            )
            and rag_question_value.strip()
        ):
            question = (
                rag_question_value.strip()
            )
        else:
            question = (
                retrieval_query
            )

        expected_file = str(
            case["expected_file"]
        )

        expected_page = int(
            case["expected_page"]
        )

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"CASE {case_number}"
        )

        print(
            "=" * 80
        )

        print(
            f"\nRetrieval query:\n"
            f"{retrieval_query}"
        )

        print(
            f"\nRAG question:\n"
            f"{question}"
        )

        try:
            answer, results = (
                answer_forensic_question(
                question=question,
                retrieval_query=retrieval_query,
    )
)
                
            

            rag_completed = bool(
                answer
            )

        except Exception as error:
            print(
                f"\nRAG ERROR:\n"
                f"{error}"
            )

            evaluation_results.append(
                {
                    "case_number": (
                        case_number
                    ),
                    "query_type": (
                        case.get(
                            "type"
                        )
                    ),
                    "rag_completed": False,
                    "retrieved_sources": 0,
                    "expected_evidence_rank": None,
                    "expected_evidence_reached_llm": False,
                    "valid_source_citation": False,
                    "reranker_metadata_present": False,
                    "answer_characters": 0,
                    "manual_accuracy": "skipped",
                }
            )

            save_results(
                evaluation_results
            )

            continue

        expected_rank = (
            find_expected_rank(
                results=results,
                expected_file=expected_file,
                expected_page=expected_page,
            )
        )

        expected_reached_llm = (
            expected_rank is not None
        )

        valid_citation = (
            has_valid_source_citation(
                answer=answer,
                source_count=len(
                    results
                ),
            )
        )

        reranker_metadata_present = any(
            isinstance(
                result.get(
                    "reranker_score"
                ),
                float,
            )
            for result in results
        )

        print(
            "\nGenerated answer:"
        )

        print(
            "-" * 80
        )

        print(
            answer
        )

        print(
            "-" * 80
        )

        print_source_map(
            results=results,
            answer=answer,
        )

        print(
            f"\nRetrieved sources: "
            f"{len(results)}"
        )

        print(
            f"Expected evidence rank: "
            f"{expected_rank}"
        )

        print(
            f"Expected evidence reached LLM: "
            f"{expected_reached_llm}"
        )

        print(
            f"Valid citation: "
            f"{valid_citation}"
        )

        print(
            f"Reranker metadata present: "
            f"{reranker_metadata_present}"
        )

        print(
            f"Answer characters: "
            f"{len(answer)}"
        )

        manual_accuracy = (
            ask_manual_rating()
        )

        evaluation_results.append(
            {
                "case_number": (
                    case_number
                ),
                "query_type": (
                    case.get(
                        "type"
                    )
                ),
                "rag_completed": (
                    rag_completed
                ),
                "retrieved_sources": (
                    len(results)
                ),
                "expected_evidence_rank": (
                    expected_rank
                ),
                "expected_evidence_reached_llm": (
                    expected_reached_llm
                ),
                "valid_source_citation": (
                    valid_citation
                ),
                "reranker_metadata_present": (
                    reranker_metadata_present
                ),
                "answer_characters": (
                    len(answer)
                ),
                "manual_accuracy": (
                    manual_accuracy
                ),
            }
        )

        save_results(
            evaluation_results
        )

    print_summary(
        evaluation_results
    )


def main() -> None:
    """Run the private forensic RAG evaluation."""

    evaluate_rag()


if __name__ == "__main__":
    main()