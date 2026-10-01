"""Resume a partially completed forensic RAG evaluation."""

import json
from pathlib import Path

from src.search.evaluate_search import (
    load_evaluation_cases,
)

from src.rag.forensic_rag import (
    answer_forensic_question,
    has_valid_source_citation,
)

from src.rag.evaluate_rag import (
    find_expected_rank,
    print_source_map,
    ask_manual_rating,
    save_results,
    print_summary,
)


PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

RESULT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "rag_evaluation"
    / "rag_evaluation_results.json"
)


def load_saved_results() -> list[dict[str, object]]:
    """Load previously completed RAG evaluation cases."""

    if not RESULT_FILE.exists():
        return []

    data = json.loads(
        RESULT_FILE.read_text(
            encoding="utf-8"
        )
    )

    results = data.get(
        "results",
        []
    )

    if not isinstance(
        results,
        list,
    ):
        raise ValueError(
            "Saved RAG evaluation results are invalid."
        )

    return results


def resume_evaluation() -> None:
    """Continue evaluation from the first unfinished case."""

    evaluation_cases = (
        load_evaluation_cases()
    )

    evaluation_results = (
        load_saved_results()
    )

    start_index = len(
        evaluation_results
    )

    if start_index >= len(
        evaluation_cases
    ):
        print(
            "\nAll evaluation cases "
            "are already complete."
        )

        print_summary(
            evaluation_results
        )

        return

    print(
        f"\nSaved cases: "
        f"{start_index}"
    )

    print(
        f"Resuming from Case "
        f"{start_index + 1}"
    )

    for case_number, case in enumerate(
        evaluation_cases[start_index:],
        start=start_index + 1,
    ):
        retrieval_query = str(
            case["query"]
        )

        rag_question = case.get(
            "rag_question"
        )

        if (
            isinstance(
                rag_question,
                str,
            )
            and rag_question.strip()
        ):
            question = (
                rag_question.strip()
            )

        else:
            question = (
                retrieval_query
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
                    retrieval_query=(
                        retrieval_query
                    ),
                )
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
                expected_file=case[
                    "expected_file"
                ],
                expected_page=case[
                    "expected_page"
                ],
            )
        )

        valid_citation = (
            has_valid_source_citation(
                answer,
                len(results),
            )
        )

        reranker_present = any(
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
            "\nDIAGNOSTICS:"
        )

        print(
            "RAG completed:",
            bool(answer),
        )

        print(
            "Sources retrieved:",
            len(results),
        )

        print(
            "Expected evidence rank:",
            expected_rank,
        )

        print(
            "Expected evidence reached LLM:",
            expected_rank is not None,
        )

        print(
            "Valid citation:",
            valid_citation,
        )

        print(
            "Reranker metadata present:",
            reranker_present,
        )

        print(
            "Answer characters:",
            len(answer),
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
                    bool(answer)
                ),
                "retrieved_sources": (
                    len(results)
                ),
                "expected_evidence_rank": (
                    expected_rank
                ),
                "expected_evidence_reached_llm": (
                    expected_rank
                    is not None
                ),
                "valid_source_citation": (
                    valid_citation
                ),
                "reranker_metadata_present": (
                    reranker_present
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
    """Resume the RAG evaluation."""

    resume_evaluation()


if __name__ == "__main__":
    main()