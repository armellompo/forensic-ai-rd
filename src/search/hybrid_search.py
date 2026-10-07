"""Combine keyword and semantic retrieval for forensic evidence search."""

import argparse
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
    from .reranker import rerank_results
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
    from reranker import rerank_results
    

DEFAULT_RRF_CONSTANT = 60
DEFAULT_RETRIEVAL_DEPTH = 20


def result_key(
    result: dict[str, object],
) -> tuple[object, ...]:
    """Create a stable key for one forensic evidence location."""

    relative_path = result.get(
        "relative_path"
    )

    if not relative_path:
        relative_path = result.get(
            "file_name"
        )

    page_number = result.get(
        "page_number"
    )

    if page_number is not None:
        return (
            relative_path,
            "page",
            page_number,
        )

    paragraph_number = result.get(
        "paragraph_number"
    )

    if paragraph_number is not None:
        return (
            relative_path,
            "paragraph",
            paragraph_number,
        )

    block_type = result.get(
        "block_type"
    )

    if block_type == "table_row":
        return (
            relative_path,
            "table_row",
            result.get(
                "table_number"
            ),
            result.get(
                "row_number"
            ),
        )

    return (
        relative_path,
        result.get(
            "location_type",
            block_type,
        ),
        result.get(
            "block_number"
        ),
    )


def reciprocal_rank_score(
    rank: int,
    constant: int = DEFAULT_RRF_CONSTANT,
) -> float:
    """Calculate the Reciprocal Rank Fusion contribution for one rank."""

    if rank <= 0:
        raise ValueError(
            "Rank must be greater than zero."
        )

    if constant < 0:
        raise ValueError(
            "RRF constant cannot be negative."
        )

    return 1.0 / (
        constant + rank
    )


def classify_query(query: str) -> str:
    """Classify a query as exact/entity-oriented or conceptual."""

    stripped_query = query.strip()

    if not stripped_query:
        raise ValueError(
            "Search query cannot be empty."
        )

    words = stripped_query.split()

    contains_digit = any(
        character.isdigit()
        for character in stripped_query
    )

    looks_quoted = (
        len(stripped_query) >= 2
        and stripped_query[0] == '"'
        and stripped_query[-1] == '"'
    )

    looks_like_short_named_entity = (
        1 <= len(words) <= 4
        and all(
            word[:1].isupper()
            for word in words
            if word
        )
    )

    looks_like_short_identifier = (
        contains_digit
        and len(words) <= 6
    )

    if (
        looks_quoted
        or looks_like_short_named_entity
        or looks_like_short_identifier
    ):
        return "exact"

    return "conceptual"


def hybrid_search(
    query: str,
    maximum_results: int = 5,
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
    retrieval_depth: int = DEFAULT_RETRIEVAL_DEPTH,
    rrf_constant: int = DEFAULT_RRF_CONSTANT,
) -> list[dict[str, object]]:
    """Combine keyword and semantic retrieval across forensic evidence."""

    if not query.strip():
        raise ValueError(
            "Search query cannot be empty."
        )

    if maximum_results <= 0:
        raise ValueError(
            "maximum_results must be greater than zero."
        )

    if retrieval_depth < maximum_results:
        retrieval_depth = (
            maximum_results
        )

    query_type = classify_query(
        query
    )

    if query_type == "exact":
        keyword_weight = 2.0
        semantic_weight = 1.0

    else:
        keyword_weight = 0.0
        semantic_weight = 1.0

    records = load_document_records(
        corpus_directory
    )

    keyword_results = search_corpus(
        query=query,
        records=records,
        maximum_results=retrieval_depth,
    )

    semantic_candidates = (
        semantic_search(
            query=query,
            maximum_results=(
                retrieval_depth
            ),
            index_directory=(
                index_directory
            ),
        )
    )

    if (
        query_type == "conceptual"
        and semantic_candidates
    ):
        top_semantic_result = (
            semantic_candidates[0]
        )

        remaining_candidates = (
            semantic_candidates[1:]
        )

        reranked_remaining = (
            rerank_results(
                query=query,
                results=(
                    remaining_candidates
                ),
                maximum_results=(
                    retrieval_depth - 1
                ),
            )
        )

        semantic_results = [
            top_semantic_result,
            *reranked_remaining,
        ]

    else:
        semantic_results = (
            semantic_candidates
        )

    fused_results: dict[
        tuple[object, ...],
        dict[str, object],
    ] = {}

    def create_fused_result(
        result: dict[str, object],
    ) -> dict[str, object]:
        """Create common hybrid metadata for one evidence location."""

        relative_path = result.get(
            "relative_path"
        )

        if not relative_path:
            relative_path = (
                result.get(
                    "file_name"
                )
            )

        return {
            "file_name": (
                result.get(
                    "file_name"
                )
            ),
            "file_type": (
                result.get(
                    "file_type"
                )
            ),
            "relative_path": (
                relative_path
            ),
            "sha256": (
                result.get(
                    "sha256"
                )
            ),

            "location_type": (
                result.get(
                    "location_type"
                )
            ),
            "location_label": (
                result.get(
                    "location_label"
                )
            ),

            "page_number": (
                result.get(
                    "page_number"
                )
            ),
            "block_number": (
                result.get(
                    "block_number"
                )
            ),
            "block_type": (
                result.get(
                    "block_type"
                )
            ),
            "paragraph_number": (
                result.get(
                    "paragraph_number"
                )
            ),
            "table_number": (
                result.get(
                    "table_number"
                )
            ),
            "row_number": (
                result.get(
                    "row_number"
                )
            ),
            "style": (
                result.get(
                    "style"
                )
            ),

            "extraction_method": (
                result.get(
                    "extraction_method"
                )
            ),
            "page_status": (
                result.get(
                    "page_status"
                )
            ),
            "route": (
                result.get(
                    "route"
                )
            ),
            "visual_review": (
                result.get(
                    "visual_review",
                    False,
                )
            ),
            "advanced_ocr_candidate": (
                result.get(
                    "advanced_ocr_candidate",
                    False,
                )
            ),

            "query_type": (
                query_type
            ),
            "keyword_weight": (
                keyword_weight
            ),
            "semantic_weight": (
                semantic_weight
            ),

            "rrf_score": 0.0,

            "keyword_rank": None,
            "semantic_rank": None,

            "keyword_score": None,
            "semantic_similarity": None,
            "reranker_score": None,

            "keyword_snippet": None,
            "semantic_text": None,
        }

    for rank, result in enumerate(
        keyword_results,
        start=1,
    ):
        key = result_key(
            result
        )

        fused = (
            fused_results.setdefault(
                key,
                create_fused_result(
                    result
                ),
            )
        )

        fused[
            "rrf_score"
        ] += (
            keyword_weight
            * reciprocal_rank_score(
                rank=rank,
                constant=rrf_constant,
            )
        )

        fused[
            "keyword_rank"
        ] = rank

        fused[
            "keyword_score"
        ] = result.get(
            "score"
        )

        fused[
            "keyword_snippet"
        ] = result.get(
            "snippet"
        )

    for rank, result in enumerate(
        semantic_results,
        start=1,
    ):
        key = result_key(
            result
        )

        fused = (
            fused_results.setdefault(
                key,
                create_fused_result(
                    result
                ),
            )
        )

        fused[
            "rrf_score"
        ] += (
            semantic_weight
            * reciprocal_rank_score(
                rank=rank,
                constant=rrf_constant,
            )
        )

        fused[
            "semantic_rank"
        ] = rank

        fused[
            "semantic_similarity"
        ] = result.get(
            "semantic_similarity"
        )

        fused[
            "reranker_score"
        ] = result.get(
            "reranker_score"
        )

        fused[
            "semantic_text"
        ] = result.get(
            "text"
        )

        metadata_fields = (
            "file_name",
            "file_type",
            "relative_path",
            "sha256",
            "location_type",
            "location_label",
            "page_number",
            "block_number",
            "block_type",
            "paragraph_number",
            "table_number",
            "row_number",
            "style",
            "extraction_method",
            "page_status",
            "route",
        )

        for field in metadata_fields:
            if (
                fused.get(
                    field
                )
                is None
            ):
                value = result.get(
                    field
                )

                if value is not None:
                    fused[
                        field
                    ] = value

        fused[
            "visual_review"
        ] = bool(
            fused.get(
                "visual_review"
            )
            or result.get(
                "visual_review",
                False,
            )
        )

        fused[
            "advanced_ocr_candidate"
        ] = bool(
            fused.get(
                "advanced_ocr_candidate"
            )
            or result.get(
                "advanced_ocr_candidate",
                False,
            )
        )

    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: (
            result[
                "rrf_score"
            ],
            (
                result[
                    "semantic_similarity"
                ]
                if isinstance(
                    result[
                        "semantic_similarity"
                    ],
                    float,
                )
                else -1.0
            ),
        ),
        reverse=True,
    )

    for result in ranked_results:
        keyword_rank = result.get(
            "keyword_rank"
        )

        semantic_rank = result.get(
            "semantic_rank"
        )

        if (
            keyword_rank is not None
            and semantic_rank is not None
        ):
            result[
                "retrieval_sources"
            ] = [
                "keyword",
                "semantic",
            ]

        elif keyword_rank is not None:
            result[
                "retrieval_sources"
            ] = [
                "keyword"
            ]

        else:
            result[
                "retrieval_sources"
            ] = [
                "semantic"
            ]

        semantic_text = result.get(
            "semantic_text"
        )

        keyword_snippet = result.get(
            "keyword_snippet"
        )

        if (
            query_type == "exact"
            and isinstance(
                keyword_snippet,
                str,
            )
            and keyword_snippet
        ):
            result[
                "evidence"
            ] = keyword_snippet

        elif (
            isinstance(
                semantic_text,
                str,
            )
            and semantic_text
        ):
            result[
                "evidence"
            ] = semantic_text

        elif (
            isinstance(
                keyword_snippet,
                str,
            )
            and keyword_snippet
        ):
            result[
                "evidence"
            ] = keyword_snippet

        else:
            result[
                "evidence"
            ] = ""

    return ranked_results[
        :maximum_results
    ]
    

def print_hybrid_results(
    query: str,
    results: list[dict[str, object]],
) -> None:
    """Print hybrid retrieval results in readable form."""

    print(
        f"\nHybrid query: {query}"
    )

    print(
        f"Query type: {classify_query(query)}"
    )

    print(
        f"Results found: {len(results)}"
    )

    if not results:
        print(
            "\nNo matching evidence found."
        )
        return

    for result_number, result in enumerate(
        results,
        start=1,
    ):
        print(
            "\n"
            + "=" * 80
        )

        print(
            f"RESULT {result_number}"
        )

        print(
            f"File: "
            f"{result['file_name']}"
        )

        print(
            f"Page: "
            f"{result['page_number']}"
        )

        print(
            f"Extraction: "
            f"{result['extraction_method']}"
        )

        print(
            "Retrieved by: "
            + ", ".join(
                result[
                    "retrieval_sources"
                ]
            )
        )

        print(
            f"RRF score: "
            f"{result['rrf_score']:.6f}"
        )

        keyword_rank = result.get(
            "keyword_rank"
        )

        semantic_rank = result.get(
            "semantic_rank"
        )

        if keyword_rank is not None:
            print(
                f"Keyword rank: "
                f"{keyword_rank}"
            )

        if semantic_rank is not None:
            print(
                f"Semantic rank: "
                f"{semantic_rank}"
            )

        semantic_similarity = (
            result.get(
                "semantic_similarity"
            )
        )

        if isinstance(
            semantic_similarity,
            float,
        ):
            print(
                f"Semantic similarity: "
                f"{semantic_similarity:.4f}"
            )

        print(
            "\nEvidence:\n"
            f"{result['evidence']}"
        )


def main() -> None:
    """Run hybrid forensic evidence search."""

    parser = argparse.ArgumentParser(
        description=(
            "Search forensic document evidence "
            "using keyword and semantic retrieval."
        )
    )

    parser.add_argument(
        "query",
        help="Search query.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum results to display.",
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_RETRIEVAL_DEPTH,
        help=(
            "Number of results retrieved from "
            "each underlying search system."
        ),
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIRECTORY,
        help=(
            "Directory containing extracted "
            "document records."
        ),
    )

    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_DIRECTORY,
        help=(
            "Directory containing the semantic index."
        ),
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_CONSTANT,
        help=(
            "Reciprocal Rank Fusion constant."
        ),
    )

    arguments = parser.parse_args()

    results = hybrid_search(
        query=arguments.query,
        maximum_results=arguments.limit,
        corpus_directory=arguments.corpus,
        index_directory=arguments.index,
        retrieval_depth=arguments.depth,
        rrf_constant=arguments.rrf_k,
    )

    print_hybrid_results(
        query=arguments.query,
        results=results,
    )


if __name__ == "__main__":
    main()