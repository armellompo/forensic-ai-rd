"""Build and query a local semantic index for forensic evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CORPUS_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_documents"
)

DEFAULT_INDEX_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "search"
    / "source_semantic"
)

DEFAULT_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_CHUNK_WORDS = 140
DEFAULT_CHUNK_OVERLAP_WORDS = 30


def load_document_records(
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
) -> list[dict[str, object]]:
    """Load valid PDF and DOCX forensic records from JSON."""

    if not corpus_directory.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {corpus_directory}"
        )

    records: list[dict[str, object]] = []

    for json_path in sorted(
        corpus_directory.rglob("*.json")
    ):
        try:
            record = json.loads(
                json_path.read_text(
                    encoding="utf-8"
                )
            )

        except (
            OSError,
            json.JSONDecodeError,
        ) as error:
            print(
                f"Warning: unable to load "
                f"{json_path}: {error}"
            )
            continue

        if not isinstance(
            record,
            dict,
        ):
            continue

        file_name = record.get(
            "file_name"
        )

        sha256 = record.get(
            "sha256"
        )

        if (
            not isinstance(
                file_name,
                str,
            )
            or not file_name
        ):
            continue

        if (
            not isinstance(
                sha256,
                str,
            )
            or not sha256
        ):
            continue

        pages = record.get(
            "pages"
        )

        blocks = record.get(
            "blocks"
        )

        has_pages = (
            isinstance(
                pages,
                list,
            )
            and len(pages) > 0
        )

        has_blocks = (
            isinstance(
                blocks,
                list,
            )
            and len(blocks) > 0
        )

        if not (
            has_pages
            or has_blocks
        ):
            continue

        records.append(
            record
        )

    return records


def chunk_text(
    text: str,
    maximum_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split text into overlapping word-based retrieval chunks."""

    if maximum_words <= 0:
        raise ValueError(
            "maximum_words must be greater than zero."
        )

    if overlap_words < 0:
        raise ValueError(
            "overlap_words cannot be negative."
        )

    if overlap_words >= maximum_words:
        raise ValueError(
            "overlap_words must be smaller than maximum_words."
        )

    words = text.split()

    if not words:
        return []

    chunks: list[str] = []

    step = (
        maximum_words
        - overlap_words
    )

    for start in range(
        0,
        len(words),
        step,
    ):
        end = min(
            start + maximum_words,
            len(words),
        )

        chunk = " ".join(
            words[start:end]
        ).strip()

        if chunk:
            chunks.append(
                chunk
            )

        if end == len(words):
            break

    return chunks


def build_chunks(
    records: list[dict[str, object]],
    maximum_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[dict[str, object]]:
    """Convert PDF pages and DOCX blocks into traceable chunks."""

    chunks: list[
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

        file_type = record.get(
            "file_type"
        )

        pages = record.get(
            "pages"
        )

        blocks = record.get(
            "blocks"
        )

        # -------------------------------------------------
        # PDF PAGE CONTENT
        # -------------------------------------------------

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

                if (
                    not isinstance(
                        text,
                        str,
                    )
                    or not text.strip()
                ):
                    continue

                page_number = page.get(
                    "page_number"
                )

                page_chunks = chunk_text(
                    text=text,
                    maximum_words=maximum_words,
                    overlap_words=overlap_words,
                )

                for chunk_index, chunk in enumerate(
                    page_chunks,
                    start=1,
                ):
                    chunks.append(
                        {
                            "file_name": (
                                file_name
                            ),
                            "file_type": (
                                file_type
                                or "pdf"
                            ),
                            "relative_path": (
                                relative_path
                            ),
                            "sha256": (
                                sha256
                            ),

                            "location_type": (
                                "page"
                            ),
                            "location_label": (
                                f"Page {page_number}"
                                if page_number
                                is not None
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

                            "chunk_index": (
                                chunk_index
                            ),

                            "text": (
                                chunk
                            ),
                        }
                    )

        # -------------------------------------------------
        # DOCX BLOCK CONTENT
        # -------------------------------------------------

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

                if (
                    not isinstance(
                        text,
                        str,
                    )
                    or not text.strip()
                ):
                    continue

                block_type = block.get(
                    "block_type",
                    "block",
                )

                block_number = block.get(
                    "block_number"
                )

                paragraph_number = block.get(
                    "paragraph_number"
                )

                table_number = block.get(
                    "table_number"
                )

                row_number = block.get(
                    "row_number"
                )

                # A block may carry its own label, e.g. which e-mail it is from.
                if block.get("location_label"):
                    location_label = block["location_label"]

                elif (
                    block_type
                    == "paragraph"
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

                block_chunks = chunk_text(
                    text=text,
                    maximum_words=maximum_words,
                    overlap_words=overlap_words,
                )

                for chunk_index, chunk in enumerate(
                    block_chunks,
                    start=1,
                ):
                    chunks.append(
                        {
                            "file_name": (
                                file_name
                            ),
                            "file_type": (
                                file_type
                                or "docx"
                            ),
                            "relative_path": (
                                relative_path
                            ),
                            "sha256": (
                                sha256
                            ),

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

                            "chunk_index": (
                                chunk_index
                            ),

                            "text": (
                                chunk
                            ),
                        }
                    )

    return chunks


def build_semantic_index(
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
    model_name: str = DEFAULT_MODEL_NAME,
    maximum_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> dict[str, object]:
    """Build and persist embeddings for the forensic corpus."""

    records = load_document_records(
        corpus_directory
    )

    chunks = build_chunks(
        records=records,
        maximum_words=maximum_words,
        overlap_words=overlap_words,
    )

    if not chunks:
        raise RuntimeError(
            "No searchable text chunks were created."
        )

    model = SentenceTransformer(
        model_name
    )

    texts = [
        str(
            chunk["text"]
        )
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = embeddings.astype(
        np.float32
    )

    index_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    embeddings_path = (
        index_directory
        / "embeddings.npy"
    )

    metadata_path = (
        index_directory
        / "index.json"
    )

    np.save(
        embeddings_path,
        embeddings,
    )

    metadata = {
        "model_name": (
            model_name
        ),
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "document_count": (
            len(records)
        ),
        "chunk_count": (
            len(chunks)
        ),
        "chunk_words": (
            maximum_words
        ),
        "chunk_overlap_words": (
            overlap_words
        ),
        "chunks": (
            chunks
        ),
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "document_count": (
            len(records)
        ),
        "chunk_count": (
            len(chunks)
        ),
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "embeddings_path": str(
            embeddings_path
        ),
        "metadata_path": str(
            metadata_path
        ),
    }


def load_semantic_index(
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
) -> tuple[
    np.ndarray,
    dict[str, object],
]:
    """Load persisted semantic embeddings and metadata."""

    embeddings_path = (
        index_directory
        / "embeddings.npy"
    )

    metadata_path = (
        index_directory
        / "index.json"
    )

    if not embeddings_path.is_file():
        raise FileNotFoundError(
            f"Semantic embeddings not found: "
            f"{embeddings_path}"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Semantic index metadata not found: "
            f"{metadata_path}"
        )

    embeddings = np.load(
        embeddings_path
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        metadata,
        dict,
    ):
        raise ValueError(
            "Semantic index metadata is invalid."
        )

    chunks = metadata.get(
        "chunks"
    )

    if not isinstance(
        chunks,
        list,
    ):
        raise ValueError(
            "Semantic index does not contain valid chunks."
        )

    if len(chunks) != len(
        embeddings
    ):
        raise ValueError(
            "Semantic index embeddings and metadata "
            "have different lengths."
        )

    return (
        embeddings,
        metadata,
    )


def result_location_key(
    result: dict[str, object],
) -> tuple[object, ...]:
    """Create a unique forensic evidence-location key."""

    relative_path = result.get(
        "relative_path",
        result.get(
            "file_name"
        ),
    )

    location_type = result.get(
        "location_type"
    )

    if (
        location_type == "page"
        or result.get(
            "page_number"
        )
        is not None
    ):
        return (
            relative_path,
            "page",
            result.get(
                "page_number"
            ),
        )

    if (
        location_type == "paragraph"
        or result.get(
            "paragraph_number"
        )
        is not None
    ):
        return (
            relative_path,
            "paragraph",
            result.get(
                "paragraph_number"
            ),
        )

    if (
        location_type == "table_row"
    ):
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
        location_type,
        result.get(
            "block_number"
        ),
    )


def semantic_search(
    query: str,
    maximum_results: int = 10,
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
) -> list[dict[str, object]]:
    """Search the forensic corpus using semantic similarity."""

    query = query.strip()

    if not query:
        raise ValueError(
            "Search query cannot be empty."
        )

    if maximum_results <= 0:
        raise ValueError(
            "maximum_results must be greater than zero."
        )

    embeddings, metadata = (
        load_semantic_index(
            index_directory
        )
    )

    chunks = metadata.get(
        "chunks",
        [],
    )

    if not isinstance(
        chunks,
        list,
    ):
        raise ValueError(
            "Semantic index chunks are invalid."
        )

    model_name = metadata.get(
        "model_name",
        DEFAULT_MODEL_NAME,
    )

    if not isinstance(
        model_name,
        str,
    ):
        model_name = (
            DEFAULT_MODEL_NAME
        )

    model = SentenceTransformer(
        model_name
    )

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    query_embedding = (
        query_embedding.astype(
            np.float32
        )
    )

    similarities = (
        embeddings
        @ query_embedding
    )

    ranked_indices = np.argsort(
        similarities
    )[::-1]

    results: list[
        dict[str, object]
    ] = []

    seen_locations: set[
        tuple[object, ...]
    ] = set()

    for index in ranked_indices:
        chunk = chunks[
            int(index)
        ]

        if not isinstance(
            chunk,
            dict,
        ):
            continue

        result = dict(
            chunk
        )

        result[
            "semantic_similarity"
        ] = float(
            similarities[
                int(index)
            ]
        )

        location_key = (
            result_location_key(
                result
            )
        )

        if (
            location_key
            in seen_locations
        ):
            continue

        seen_locations.add(
            location_key
        )

        results.append(
            result
        )

        if len(
            results
        ) >= maximum_results:
            break

    return results


def parse_arguments() -> argparse.Namespace:
    """Parse semantic search command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Build or query the local forensic "
            "semantic search index."
        )
    )

    parser.add_argument(
        "--build",
        action="store_true",
        help=(
            "Build or rebuild the semantic index."
        ),
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help=(
            "Run a semantic search query."
        ),
    )

    parser.add_argument(
        "--maximum-results",
        type=int,
        default=10,
        help=(
            "Maximum number of search results."
        ),
    )

    parser.add_argument(
        "--corpus-directory",
        type=Path,
        default=DEFAULT_CORPUS_DIRECTORY,
    )

    parser.add_argument(
        "--index-directory",
        type=Path,
        default=DEFAULT_INDEX_DIRECTORY,
    )

    return parser.parse_args()


def main() -> None:
    """Build or query the semantic evidence index."""

    args = parse_arguments()

    if args.build:
        summary = build_semantic_index(
            corpus_directory=(
                args.corpus_directory
            ),
            index_directory=(
                args.index_directory
            ),
        )

        print(
            "\nSEMANTIC INDEX SUMMARY"
        )

        print(
            "=" * 80
        )

        print(
            f"Documents: "
            f"{summary['document_count']}"
        )

        print(
            f"Chunks: "
            f"{summary['chunk_count']}"
        )

        print(
            f"Embedding dimension: "
            f"{summary['embedding_dimension']}"
        )

    if args.query:
        results = semantic_search(
            query=args.query,
            maximum_results=(
                args.maximum_results
            ),
            index_directory=(
                args.index_directory
            ),
        )

        print(
            "\nSEMANTIC SEARCH RESULTS"
        )

        print(
            "=" * 80
        )

        for rank, result in enumerate(
            results,
            start=1,
        ):
            print(
                f"\nResult {rank}"
            )

            print(
                f"File: "
                f"{result.get('relative_path')}"
            )

            print(
                f"Location: "
                f"{result.get('location_label')}"
            )

            print(
                f"Similarity: "
                f"{result.get('semantic_similarity'):.4f}"
            )

            print(
                f"Text: "
                f"{result.get('text')}"
            )

    if (
        not args.build
        and not args.query
    ):
        raise SystemExit(
            "Use --build, --query, or both."
        )


if __name__ == "__main__":
    main()