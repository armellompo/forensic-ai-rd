"""Search extracted forensic document records across the local corpus."""

import argparse
import json
import re
from pathlib import Path


DEFAULT_CORPUS_DIRECTORY = Path("outputs/documents")


def load_document_records(
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
) -> list[dict[str, object]]:
    """Load structured document records from JSON files."""

    if not corpus_directory.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {corpus_directory}"
        )

    records: list[dict[str, object]] = []

    for json_path in sorted(corpus_directory.glob("*.json")):
        try:
            record = json.loads(
                json_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            print(
                f"Warning: unable to load {json_path.name}: {error}"
            )
            continue

        if isinstance(record, dict):
            records.append(record)

    return records


def tokenize_query(query: str) -> list[str]:
    """Convert a search query into normalized search terms."""

    return re.findall(
        r"[A-Za-z0-9'-]+",
        query.lower(),
    )


def create_snippet(
    text: str,
    match_position: int,
    context_characters: int = 220,
) -> str:
    """Create a readable text snippet around a search match."""

    start = max(
        0,
        match_position - context_characters,
    )

    end = min(
        len(text),
        match_position + context_characters,
    )

    snippet = text[start:end]

    snippet = re.sub(
        r"\s+",
        " ",
        snippet,
    ).strip()

    if start > 0:
        snippet = "... " + snippet

    if end < len(text):
        snippet += " ..."

    return snippet


def search_corpus(
    query: str,
    records: list[dict[str, object]],
    maximum_results: int = 10,
) -> list[dict[str, object]]:
    """Search normalized page text across all document records."""

    query_terms = tokenize_query(
        query
    )

    if not query_terms:
        raise ValueError(
            "Search query must contain at least one searchable term."
        )

    normalized_query = " ".join(
        query_terms
    )

    results: list[
        dict[str, object]
    ] = []

    for record in records:
        file_name = record.get(
            "file_name",
            "Unknown document",
        )

        relative_path = record.get(
            "relative_path",
            file_name,
        )

        sha256 = record.get(
            "sha256",
            "",
        )

        pages = record.get(
            "pages",
            [],
        )

        if not isinstance(
            pages,
            list,
        ):
            continue

        for page in pages:
            if not isinstance(
                page,
                dict,
            ):
                continue

            text = page.get(
                "normalized_text",
                "",
            )

            if (
                not isinstance(
                    text,
                    str,
                )
                or not text
            ):
                continue

            lowercase_text = (
                text.lower()
            )

            term_counts = {
                term: (
                    lowercase_text.count(
                        term
                    )
                )
                for term in query_terms
            }

            matched_terms = [
                term
                for term, count
                in term_counts.items()
                if count > 0
            ]

            if not matched_terms:
                continue

            total_occurrences = sum(
                term_counts.values()
            )

            all_terms_present = (
                len(matched_terms)
                == len(query_terms)
            )

            phrase_occurrences = (
                lowercase_text.count(
                    normalized_query
                )
                if len(query_terms) > 1
                else term_counts[
                    query_terms[0]
                ]
            )

            score = (
                total_occurrences
            )

            if all_terms_present:
                score += (
                    len(query_terms)
                    * 5
                )

            if phrase_occurrences > 0:
                score += (
                    phrase_occurrences
                    * 20
                )

            if phrase_occurrences > 0:
                match_position = (
                    lowercase_text.find(
                        normalized_query
                    )
                )
            else:
                first_positions = [
                    lowercase_text.find(
                        term
                    )
                    for term
                    in matched_terms
                ]

                match_position = min(
                    position
                    for position
                    in first_positions
                    if position >= 0
                )

            results.append(
                {
                    "file_name": (
                        file_name
                    ),
                    "relative_path": (
                        relative_path
                    ),
                    "sha256": (
                        sha256
                    ),
                    "page_number": page.get(
                        "page_number"
                    ),
                    "extraction_method": page.get(
                        "extraction_method"
                    ),
                    "page_status": page.get(
                        "page_status"
                    ),
                    "route": page.get(
                        "route"
                    ),
                    "visual_review": page.get(
                        "visual_review",
                        False,
                    ),
                    "advanced_ocr_candidate": page.get(
                        "advanced_ocr_candidate",
                        False,
                    ),
                    "matched_terms": (
                        matched_terms
                    ),
                    "phrase_occurrences": (
                        phrase_occurrences
                    ),
                    "total_occurrences": (
                        total_occurrences
                    ),
                    "all_terms_present": (
                        all_terms_present
                    ),
                    "score": (
                        score
                    ),
                    "snippet": (
                        create_snippet(
                            text,
                            match_position,
                        )
                    ),
                }
            )

    results.sort(
        key=lambda result: (
            result[
                "phrase_occurrences"
            ],
            result[
                "score"
            ],
            result[
                "total_occurrences"
            ],
        ),
        reverse=True,
    )

    return results[
        :maximum_results
    ]


def print_search_results(
    query: str,
    results: list[dict[str, object]],
) -> None:
    """Print corpus search results in a readable terminal format."""

    print(f"\nSearch query: {query}")
    print(f"Results found: {len(results)}")

    if not results:
        print("\nNo matching content found.")
        return

    for index, result in enumerate(
        results,
        start=1,
    ):
        print("\n" + "=" * 80)

        print(
            f"RESULT {index}"
        )

        print(
            f"File: {result['file_name']}"
        )

        print(
            f"Page: {result['page_number']}"
        )

        print(
            f"Extraction: "
            f"{result['extraction_method']}"
        )

        print(
            "Matched terms: "
            + ", ".join(
                result["matched_terms"]
            )
        )

        print(
            f"Occurrences: "
            f"{result['total_occurrences']}"
        )

        print(
            "\nSnippet:\n"
            f"{result['snippet']}"
        )


def main() -> None:
    """Run local command-line corpus search."""

    parser = argparse.ArgumentParser(
        description=(
            "Search extracted forensic document records."
        )
    )

    parser.add_argument(
        "query",
        help="Words or phrase to search for.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of results to display.",
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIRECTORY,
        help="Directory containing extracted JSON records.",
    )

    arguments = parser.parse_args()

    records = load_document_records(
        arguments.corpus
    )

    results = search_corpus(
        query=arguments.query,
        records=records,
        maximum_results=arguments.limit,
    )

    print_search_results(
        query=arguments.query,
        results=results,
    )


if __name__ == "__main__":
    main()