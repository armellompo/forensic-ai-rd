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



def count_ordered_matches(
    text_tokens: list[str],
    query_terms: list[str],
    maximum_gap: int = 2,
) -> int:
    """Count ordered query matches while allowing small token gaps."""

    if not text_tokens or not query_terms:
        return 0

    match_count = 0

    for start_index, token in enumerate(
        text_tokens
    ):
        if token != query_terms[0]:
            continue

        text_index = start_index + 1
        matched = True

        for query_term in query_terms[1:]:
            found = False

            search_end = min(
                len(text_tokens),
                text_index + maximum_gap + 1,
            )

            for candidate_index in range(
                text_index,
                search_end,
            ):
                if (
                    text_tokens[candidate_index]
                    == query_term
                ):
                    text_index = (
                        candidate_index + 1
                    )
                    found = True
                    break

            if not found:
                matched = False
                break

        if matched:
            match_count += 1

    return match_count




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
    """Search normalized PDF pages and document blocks."""

    stripped_query = query.strip()

    query_terms = tokenize_query(
        stripped_query
    )

    if not query_terms:
        raise ValueError(
            "Search query must contain at least one searchable term."
        )

    quoted_query = (
        len(stripped_query) >= 2
        and stripped_query[0] == '"'
        and stripped_query[-1] == '"'
    )

    normalized_query = " ".join(
        query_terms
    ).lower()

    results: list[
        dict[str, object]
    ] = []

    def add_location_result(
        *,
        record: dict[str, object],
        text: str,
        location_metadata: dict[str, object],
    ) -> None:
        """Score one searchable evidence location."""

        if not text.strip():
            return

        lowercase_text = (
            text.lower()
        )

        text_tokens = tokenize_query(
            text
        )

        normalized_text = " ".join(
            text_tokens
        ).lower()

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
            return

        total_occurrences = sum(
            term_counts.values()
        )

        all_terms_present = (
            len(matched_terms)
            == len(query_terms)
        )

        exact_phrase_occurrences = 0

        if quoted_query:
            exact_phrase_occurrences = (
                normalized_text.count(
                    normalized_query
                )
            )

            # Quoted forensic searches are strict.
            # If the exact phrase is not present,
            # this location is not a match.
            if exact_phrase_occurrences == 0:
                return

        if len(query_terms) > 1:
            phrase_occurrences = (
                count_ordered_matches(
                    text_tokens=text_tokens,
                    query_terms=query_terms,
                    maximum_gap=2,
                )
            )

        else:
            phrase_occurrences = (
                term_counts[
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

        if exact_phrase_occurrences > 0:
            score += (
                exact_phrase_occurrences
                * 100
            )

        first_positions = [
            lowercase_text.find(
                term
            )
            for term in matched_terms
        ]

        match_position = min(
            position
            for position
            in first_positions
            if position >= 0
        )

        file_name = record.get(
            "file_name",
            "Unknown document",
        )

        relative_path = record.get(
            "relative_path",
            file_name,
        )

        file_type = record.get(
            "file_type"
        )

        if not file_type:
            suffix = Path(
                str(file_name)
            ).suffix.lower()

            if suffix == ".pdf":
                file_type = "pdf"

            elif suffix == ".docx":
                file_type = "docx"

        results.append(
            {
                "file_name": (
                    file_name
                ),
                "file_type": (
                    file_type
                ),
                "relative_path": (
                    relative_path
                ),
                "sha256": (
                    record.get(
                        "sha256",
                        "",
                    )
                ),
                **location_metadata,
                "matched_terms": (
                    matched_terms
                ),
                "exact_phrase_occurrences": (
                    exact_phrase_occurrences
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

    for record in records:
        pages = record.get(
            "pages"
        )

        if isinstance(
            pages,
            list,
        ):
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

                if not isinstance(
                    text,
                    str,
                ):
                    continue

                page_number = (
                    page.get(
                        "page_number"
                    )
                )

                add_location_result(
                    record=record,
                    text=text,
                    location_metadata={
                        "location_type": (
                            "page"
                        ),
                        "location_label": (
                            f"Page {page_number}"
                            if page_number is not None
                            else "Page"
                        ),
                        "page_number": (
                            page_number
                        ),
                        "block_number": None,
                        "block_type": None,
                        "paragraph_number": None,
                        "table_number": None,
                        "row_number": None,
                        "style": None,
                        "extraction_method": (
                            page.get(
                                "extraction_method"
                            )
                        ),
                        "page_status": (
                            page.get(
                                "page_status"
                            )
                        ),
                        "route": (
                            page.get(
                                "route"
                            )
                        ),
                        "visual_review": (
                            page.get(
                                "visual_review",
                                False,
                            )
                        ),
                        "advanced_ocr_candidate": (
                            page.get(
                                "advanced_ocr_candidate",
                                False,
                            )
                        ),
                    },
                )

        blocks = record.get(
            "blocks"
        )

        if isinstance(
            blocks,
            list,
        ):
            for block in blocks:
                if not isinstance(
                    block,
                    dict,
                ):
                    continue

                text = block.get(
                    "normalized_text",
                    "",
                )

                if not isinstance(
                    text,
                    str,
                ):
                    continue

                block_type = block.get(
                    "block_type",
                    "block",
                )

                block_number = (
                    block.get(
                        "block_number"
                    )
                )

                paragraph_number = (
                    block.get(
                        "paragraph_number"
                    )
                )

                table_number = (
                    block.get(
                        "table_number"
                    )
                )

                row_number = (
                    block.get(
                        "row_number"
                    )
                )

                if (
                    block_type == "paragraph"
                    and paragraph_number
                    is not None
                ):
                    location_label = (
                        f"Paragraph "
                        f"{paragraph_number}"
                    )

                elif (
                    block_type
                    == "table_row"
                ):
                    location_label = (
                        f"Table "
                        f"{table_number}, "
                        f"Row "
                        f"{row_number}"
                    )

                else:
                    location_label = (
                        f"Block "
                        f"{block_number}"
                    )

                add_location_result(
                    record=record,
                    text=text,
                    location_metadata={
                        "location_type": (
                            block_type
                        ),
                        "location_label": (
                            location_label
                        ),
                        "page_number": None,
                        "block_number": (
                            block_number
                        ),
                        "block_type": (
                            block_type
                        ),
                        "paragraph_number": (
                            paragraph_number
                        ),
                        "table_number": (
                            table_number
                        ),
                        "row_number": (
                            row_number
                        ),
                        "style": (
                            block.get(
                                "style"
                            )
                        ),
                        "extraction_method": (
                            block.get(
                                "extraction_method",
                                record.get(
                                    "extraction_method"
                                ),
                            )
                        ),
                        "page_status": None,
                        "route": None,
                        "visual_review": False,
                        "advanced_ocr_candidate": False,
                    },
                )

    results.sort(
        key=lambda result: (
            result[
                "exact_phrase_occurrences"
            ],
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