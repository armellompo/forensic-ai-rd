"""Evaluate keyword, semantic, and hybrid forensic evidence retrieval."""
import json

from pathlib import Path

try:
    from .corpus_search import (
        DEFAULT_CORPUS_DIRECTORY,
        load_document_records,
        search_corpus,
    )
    from .semantic_search import (
        DEFAULT_INDEX_DIRECTORY,
        semantic_search,
    )
    from .hybrid_search import hybrid_search

except ImportError:
    from corpus_search import (
        DEFAULT_CORPUS_DIRECTORY,
        load_document_records,
        search_corpus,
    )
    from semantic_search import (
        DEFAULT_INDEX_DIRECTORY,
        semantic_search,
    )
    from hybrid_search import hybrid_search


DEFAULT_LIMIT = 5


PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

SOURCE_CORPUS_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_documents"
)

SOURCE_INDEX_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "search"
    / "source_semantic"
)


PRIVATE_EVALUATION_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "search"
    / "source_evaluation_cases.json"
)


def load_evaluation_cases(
    evaluation_file: Path = PRIVATE_EVALUATION_FILE,
) -> list[dict[str, object]]:
    """Load private retrieval evaluation cases from local JSON."""

    if not evaluation_file.is_file():
        raise FileNotFoundError(
            f"Evaluation file not found: {evaluation_file}"
        )

    with evaluation_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        cases = json.load(
            file
        )

    if not isinstance(
        cases,
        list,
    ):
        raise ValueError(
            "Evaluation file must contain a JSON list."
        )

    return cases

EVALUATION_CASES = [
    {
        "query": "Joe Epps",
        "type": "exact",
        "expected_file": "November 2010 - Company Profile.PDF",
        "expected_page": 1,
    },
    {
        "query": "evidence recovered from mobile devices",
        "type": "conceptual",
        "expected_file": "Dec 2012 - Karl Epps.PDF",
        "expected_page": 1,
    },
    {
        "query": "deleted data can still be found on old computers",
        "type": "conceptual",
        "expected_file": "Epps Digi 0322 ADVERTORIALPRF1.pdf",
        "expected_page": 4,
    },
    {
        "query": "recovery of WhatsApp and iCloud data from locked devices",
        "type": "conceptual",
        "expected_file": "Epps Digi 0323 ADVERTORIALPRF2.pdf",
        "expected_page": 1,
    },
    {
        "query": "forensic technology includes cloud email cell phones tablets",
        "type": "conceptual",
        "expected_file": "EPPS Forensic Consulting 1012 FP COMP 2.pdf",
        "expected_page": 1,
    },
]


def find_expected_rank(
    results: list[dict[str, object]],
    expected_file: str,
    expected_page: int,
) -> int | None:
    """Return the rank of the expected evidence page."""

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


def format_rank(
    rank: int | None,
) -> str:
    """Format a retrieval rank for terminal output."""

    if rank is None:
        return "MISS"

    return f"#{rank}"


def reciprocal_rank(
    rank: int | None,
) -> float:
    """Calculate reciprocal rank for one retrieval result."""

    if rank is None:
        return 0.0

    return 1.0 / rank


def evaluate_search(
    corpus_directory: Path = SOURCE_CORPUS_DIRECTORY,
    index_directory: Path = SOURCE_INDEX_DIRECTORY,
    maximum_results: int = DEFAULT_LIMIT,
) -> None:
    """Evaluate all three retrieval approaches."""

    evaluation_cases = load_evaluation_cases()

    if not evaluation_cases:
        raise ValueError(
            "Evaluation set cannot be empty."
        )

    records = load_document_records(
        corpus_directory
    )

    metrics = {
        "keyword": {
            "hit_at_1": 0,
            "hit_at_k": 0,
            "reciprocal_rank_total": 0.0,
        },
        "semantic": {
            "hit_at_1": 0,
            "hit_at_k": 0,
            "reciprocal_rank_total": 0.0,
        },
        "hybrid": {
            "hit_at_1": 0,
            "hit_at_k": 0,
            "reciprocal_rank_total": 0.0,
        },
    }

    print(
        "\nForensic Search Evaluation"
    )

    print(
        "=" * 80
    )

    print(
        f"Evaluation cases: "
        f"{len(evaluation_cases)}"
    )

    print(
        f"Retrieval cutoff: "
        f"Top {maximum_results}"
    )

    for case_number, case in enumerate(
        evaluation_cases,
        start=1,
    ):
        query = str(
            case["query"]
        )

        query_type = str(
            case["type"]
        )

        expected_file = str(
            case["expected_file"]
        )

        expected_page = int(
            case["expected_page"]
        )

        keyword_results = search_corpus(
            query=query,
            records=records,
            maximum_results=maximum_results,
        )

        semantic_results = semantic_search(
            query=query,
            maximum_results=maximum_results,
            index_directory=index_directory,
        )

        hybrid_results = hybrid_search(
            query=query,
            maximum_results=maximum_results,
            corpus_directory=corpus_directory,
            index_directory=index_directory,
        )

        ranks = {
            "keyword": find_expected_rank(
                keyword_results,
                expected_file,
                expected_page,
            ),
            "semantic": find_expected_rank(
                semantic_results,
                expected_file,
                expected_page,
            ),
            "hybrid": find_expected_rank(
                hybrid_results,
                expected_file,
                expected_page,
            ),
        }

        for search_type, rank in ranks.items():
            if rank == 1:
                metrics[
                    search_type
                ][
                    "hit_at_1"
                ] += 1

            if rank is not None:
                metrics[
                    search_type
                ][
                    "hit_at_k"
                ] += 1

            metrics[
                search_type
            ][
                "reciprocal_rank_total"
            ] += reciprocal_rank(
                rank
            )

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"CASE {case_number}"
        )

        print(
            f"Query: {query}"
        )

        print(
            f"Type: {query_type}"
        )

        print(
            f"Expected: "
            f"{expected_file}, "
            f"page {expected_page}"
        )

        print(
            "\nRanks:"
        )

        print(
            f"Keyword: "
            f"{format_rank(ranks['keyword'])}"
        )

        print(
            f"Semantic: "
            f"{format_rank(ranks['semantic'])}"
        )

        print(
            f"Hybrid: "
            f"{format_rank(ranks['hybrid'])}"
        )

    total_cases = len(
        evaluation_cases
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "SUMMARY"
    )

    print(
        "=" * 80
    )

    for search_type in (
        "keyword",
        "semantic",
        "hybrid",
    ):
        hit_at_1 = metrics[
            search_type
        ][
            "hit_at_1"
        ]

        hit_at_k = metrics[
            search_type
        ][
            "hit_at_k"
        ]

        reciprocal_rank_total = metrics[
            search_type
        ][
            "reciprocal_rank_total"
        ]

        hit_at_1_percentage = (
            hit_at_1
            / total_cases
            * 100
        )

        hit_at_k_percentage = (
            hit_at_k
            / total_cases
            * 100
        )

        mean_reciprocal_rank = (
            reciprocal_rank_total
            / total_cases
        )

        print(
            f"\n{search_type.capitalize()}"
        )

        print(
            f"Hit@1: "
            f"{hit_at_1}/{total_cases} "
            f"({hit_at_1_percentage:.1f}%)"
        )

        print(
            f"Hit@{maximum_results}: "
            f"{hit_at_k}/{total_cases} "
            f"({hit_at_k_percentage:.1f}%)"
        )

        print(
            f"MRR: "
            f"{mean_reciprocal_rank:.3f}"
        )

def main() -> None:
    """Run the retrieval evaluation."""

    evaluate_search()


if __name__ == "__main__":
    main()