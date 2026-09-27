"""Build and search a local semantic index of forensic document content."""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_CORPUS_DIRECTORY = Path("outputs/documents")
DEFAULT_INDEX_DIRECTORY = Path("outputs/search/semantic")

DEFAULT_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_CHUNK_WORDS = 140
DEFAULT_CHUNK_OVERLAP_WORDS = 30


def load_document_records(
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
) -> list[dict[str, object]]:
    """Load valid extracted forensic document records from JSON."""

    if not corpus_directory.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {corpus_directory}"
        )

    records: list[
        dict[str, object]
    ] = []

    for json_path in sorted(
        corpus_directory.glob(
            "*.json"
        )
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
                f"{json_path.name}: {error}"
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

        pages = record.get(
            "pages"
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

        if not isinstance(
            pages,
            list,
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

    step = maximum_words - overlap_words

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
            chunks.append(chunk)

        if end == len(words):
            break

    return chunks


def build_chunks(
    records: list[dict[str, object]],
    maximum_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[dict[str, object]]:
    """Convert document pages into traceable retrieval chunks."""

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

            if not isinstance(
                text,
                str,
            ):
                continue

            if not text.strip():
                continue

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
    """Build and persist embeddings for the extracted corpus."""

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
        chunk["text"]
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
        "model_name": model_name,
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "document_count": len(records),
        "chunk_count": len(chunks),
        "chunk_words": maximum_words,
        "chunk_overlap_words": overlap_words,
        "chunks": chunks,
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
        "document_count": len(records),
        "chunk_count": len(chunks),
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
            f"Embeddings not found: {embeddings_path}"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Semantic metadata not found: {metadata_path}"
        )

    embeddings = np.load(
        embeddings_path
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    chunks = metadata.get(
        "chunks",
        [],
    )

    if len(chunks) != len(embeddings):
        raise RuntimeError(
            "Semantic index metadata does not match "
            "the embeddings matrix."
        )

    return embeddings, metadata


def semantic_search(
    query: str,
    maximum_results: int = 5,
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
) -> list[dict[str, object]]:
    """Retrieve semantically similar evidence chunks."""

    if not query.strip():
        raise ValueError(
            "Search query cannot be empty."
        )

    embeddings, metadata = (
        load_semantic_index(
            index_directory
        )
    )

    model_name = metadata.get(
        "model_name"
    )

    if not isinstance(
        model_name,
        str,
    ):
        raise RuntimeError(
            "Semantic index is missing its model name."
        )

    chunks = metadata.get(
        "chunks",
        [],
    )

    if not isinstance(
        chunks,
        list,
    ):
        raise RuntimeError(
            "Semantic index contains invalid chunk metadata."
        )

    model = SentenceTransformer(
        model_name
    )

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    similarity_scores = (
        embeddings
        @ query_embedding
    )

    ranked_indices = np.argsort(
        similarity_scores
    )[::-1]

    results: list[
        dict[str, object]
    ] = []

    seen_pages: set[
        tuple[object, object]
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

        relative_path = chunk.get(
            "relative_path"
        )

        if not relative_path:
            relative_path = chunk.get(
                "file_name"
            )

        page_key = (
            relative_path,
            chunk.get(
                "page_number"
            ),
        )

        if page_key in seen_pages:
            continue

        seen_pages.add(
            page_key
        )

        results.append(
            {
                "file_name": chunk.get(
                    "file_name"
                ),
                "relative_path": (
                    relative_path
                ),
                "sha256": chunk.get(
                    "sha256"
                ),
                "page_number": chunk.get(
                    "page_number"
                ),
                "extraction_method": chunk.get(
                    "extraction_method"
                ),
                "page_status": chunk.get(
                    "page_status"
                ),
                "route": chunk.get(
                    "route"
                ),
                "visual_review": chunk.get(
                    "visual_review",
                    False,
                ),
                "advanced_ocr_candidate": chunk.get(
                    "advanced_ocr_candidate",
                    False,
                ),
                "chunk_index": chunk.get(
                    "chunk_index"
                ),
                "similarity": float(
                    similarity_scores[
                        int(index)
                    ]
                ),
                "text": chunk.get(
                    "text",
                    "",
                ),
            }
        )

        if len(
            results
        ) >= maximum_results:
            break

    return results


def print_semantic_results(
    query: str,
    results: list[dict[str, object]],
) -> None:
    """Print semantic search results in readable form."""

    print(
        f"\nSemantic query: {query}"
    )

    print(
        f"Results found: {len(results)}"
    )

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
            f"Similarity: "
            f"{result['similarity']:.4f}"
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
            f"Chunk: "
            f"{result['chunk_index']}"
        )

        print(
            f"Extraction: "
            f"{result['extraction_method']}"
        )

        print(
            "\nEvidence:\n"
            f"{result['text']}"
        )


def main() -> None:
    """Run semantic index building or searching."""

    parser = argparse.ArgumentParser(
        description=(
            "Build and search a local semantic "
            "forensic document index."
        )
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    build_parser = subparsers.add_parser(
        "build",
        help="Build the semantic index.",
    )

    build_parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIRECTORY,
    )

    build_parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_DIRECTORY,
    )

    build_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
    )

    build_parser.add_argument(
        "--chunk-words",
        type=int,
        default=DEFAULT_CHUNK_WORDS,
    )

    build_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP_WORDS,
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Search the semantic index.",
    )

    search_parser.add_argument(
        "query",
    )

    search_parser.add_argument(
        "--limit",
        type=int,
        default=5,
    )

    search_parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_DIRECTORY,
    )

    arguments = parser.parse_args()

    if arguments.command == "build":
        summary = build_semantic_index(
            corpus_directory=arguments.corpus,
            index_directory=arguments.index,
            model_name=arguments.model,
            maximum_words=arguments.chunk_words,
            overlap_words=arguments.overlap,
        )

        print(
            "\nSemantic index built successfully."
        )

        for key, value in summary.items():
            print(
                f"{key}: {value}"
            )

    elif arguments.command == "search":
        results = semantic_search(
            query=arguments.query,
            maximum_results=arguments.limit,
            index_directory=arguments.index,
        )

        print_semantic_results(
            query=arguments.query,
            results=results,
        )


if __name__ == "__main__":
    main()