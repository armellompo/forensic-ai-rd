"""Local retrieval-augmented generation for forensic evidence analysis."""

import argparse
import json
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


SEARCH_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "search"
)

if str(SEARCH_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(SEARCH_DIRECTORY),
    )

from hybrid_search import hybrid_search


PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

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

DEFAULT_SERVER_URL = (
    "http://127.0.0.1:8080"
    "/v1/chat/completions"
)

DEFAULT_MODEL = "local-model"
DEFAULT_RESULT_LIMIT = 3
DEFAULT_MAX_TOKENS = 350


def build_evidence_context(
    results: list[dict[str, object]],
) -> str:
    """Convert retrieved evidence into labeled source blocks."""

    source_blocks = []

    for source_number, result in enumerate(
        results,
        start=1,
    ):
        file_name = result.get(
            "file_name",
            "Unknown file",
        )

        relative_path = result.get(
            "relative_path"
        )

        if not relative_path:
            relative_path = file_name

        page_number = result.get(
            "page_number",
            "Unknown page",
        )

        sha256 = result.get(
            "sha256",
            "Unknown SHA-256",
        )

        extraction_method = result.get(
            "extraction_method",
            "Unknown",
        )

        page_status = result.get(
            "page_status",
            "Unknown",
        )

        route = result.get(
            "route",
            "Unknown",
        )

        visual_review = result.get(
            "visual_review",
            False,
        )

        advanced_ocr_candidate = result.get(
            "advanced_ocr_candidate",
            False,
        )

        evidence = str(
            result.get(
                "evidence",
                "",
            )
        ).strip()

        source_block = (
            f"[Source {source_number}]\n"
            f"Source path: {relative_path}\n"
            f"Page: {page_number}\n"
            f"SHA-256: {sha256}\n"
            f"Extraction: {extraction_method}\n"
            f"Page status: {page_status}\n"
            f"Route: {route}\n"
            f"Visual review: {visual_review}\n"
            f"Advanced OCR candidate: "
            f"{advanced_ocr_candidate}\n"
            f"Evidence:\n{evidence}"
        )

        source_blocks.append(
            source_block
        )

    return "\n\n".join(
        source_blocks
    )

def build_messages(
    question: str,
    results: list[dict[str, object]],
) -> list[dict[str, str]]:
    """Build a grounded prompt from retrieved forensic evidence."""

    evidence_context = (
        build_evidence_context(
            results
        )
    )

    system_message = (
        "You are a forensic evidence analysis assistant. "
        "Answer the user's question using only the retrieved "
        "evidence provided to you. "
        "Do not use outside knowledge to fill missing information. "
        "Do not invent facts, names, dates, files, page numbers, "
        "or conclusions. "
        "If the evidence is insufficient, say: "
        "\"The retrieved evidence does not provide enough "
        "information to answer this question.\" "
        "Cite factual statements using [Source 1], [Source 2], "
        "and so on. "
        "The source text may contain OCR errors. "
        "Do not silently reinterpret uncertain OCR text as fact. "
        "Keep the answer clear and concise."
    )

    user_message = (
        f"Question:\n{question}\n\n"
        f"Retrieved forensic evidence:\n\n"
        f"{evidence_context}\n\n"
        "Answer the question using only the evidence above."
    )

    return [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


def call_local_llm(
    messages: list[dict[str, str]],
    server_url: str = DEFAULT_SERVER_URL,
    model: str = DEFAULT_MODEL,
    maximum_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Send a grounded prompt to the local llama.cpp server."""

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": maximum_tokens,
    }

    encoded_payload = json.dumps(
        payload
    ).encode(
        "utf-8"
    )

    request = Request(
        server_url,
        data=encoded_payload,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=180,
        ) as response:
            response_data = json.loads(
                response.read().decode(
                    "utf-8"
                )
            )

    except URLError as error:
        raise RuntimeError(
            "Unable to connect to the local "
            "llama.cpp server. Make sure "
            "llama-server is running on "
            "127.0.0.1:8080."
        ) from error

    choices = response_data.get(
        "choices",
        []
    )

    if not choices:
        raise RuntimeError(
            "The local model returned no response."
        )

    message = choices[0].get(
        "message",
        {}
    )

    content = message.get(
        "content",
        "",
    )

    if not isinstance(
        content,
        str,
    ):
        raise RuntimeError(
            "The local model returned an "
            "unexpected response format."
        )

    return content.strip()


def answer_forensic_question(
    question: str,
    result_limit: int = DEFAULT_RESULT_LIMIT,
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
) -> tuple[
    str,
    list[dict[str, object]],
]:
    """Retrieve evidence and generate a grounded local answer."""

    if not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    results = hybrid_search(
        query=question,
        maximum_results=result_limit,
        corpus_directory=corpus_directory,
        index_directory=index_directory,
    )

    if not results:
        return (
            "No relevant evidence was retrieved.",
            [],
        )

    messages = build_messages(
        question=question,
        results=results,
    )

    answer = call_local_llm(
        messages=messages,
    )

    return (
        answer,
        results,
    )

def print_answer(
    question: str,
    answer: str,
    results: list[dict[str, object]],
) -> None:
    """Print the generated answer and its retrieved sources."""

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FORENSIC RAG"
    )

    print(
        "=" * 80
    )

    print(
        f"\nQuestion:\n{question}"
    )

    print(
        f"\nAnswer:\n{answer}"
    )

    print(
        "\nSources:"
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
                "file_name"
            )

        print(
            f"\n[Source {source_number}]"
        )

        print(
            f"Source path: "
            f"{relative_path}"
        )

        print(
            f"Page: "
            f"{result.get('page_number')}"
        )

        print(
            f"SHA-256: "
            f"{result.get('sha256')}"
        )

        print(
            f"Extraction: "
            f"{result.get('extraction_method')}"
        )

        print(
            f"Page status: "
            f"{result.get('page_status')}"
        )

        print(
            f"Route: "
            f"{result.get('route')}"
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


def main() -> None:
    """Run local forensic retrieval-augmented generation."""

    parser = argparse.ArgumentParser(
        description=(
            "Ask questions about forensic "
            "document evidence using hybrid "
            "retrieval and a local LLM."
        )
    )

    parser.add_argument(
        "question",
        help=(
            "Question to ask about the "
            "forensic evidence corpus."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_RESULT_LIMIT,
        help=(
            "Number of retrieved evidence "
            "results supplied to the model."
        ),
    )

    arguments = parser.parse_args()

    answer, results = (
        answer_forensic_question(
            question=arguments.question,
            result_limit=arguments.limit,
        )
    )

    print_answer(
        question=arguments.question,
        answer=answer,
        results=results,
    )


if __name__ == "__main__":
    main()