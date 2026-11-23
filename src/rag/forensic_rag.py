"""Local retrieval-augmented generation for forensic evidence analysis."""
import re
import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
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
            relative_path = (
                file_name
            )

        file_type = result.get(
            "file_type",
            "Unknown",
        )

        location = (
            get_source_location(
                result
            )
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
            "page_status"
        )

        route = result.get(
            "route"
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

        metadata_lines = [
            f"[Source {source_number}]",
            f"Source path: {relative_path}",
            f"File type: {file_type}",
            f"Location: {location}",
            f"SHA-256: {sha256}",
            f"Extraction: {extraction_method}",
        ]

        if page_status is not None:
            metadata_lines.append(
                f"Page status: "
                f"{page_status}"
            )

        if route is not None:
            metadata_lines.append(
                f"Route: {route}"
            )

        if visual_review:
            metadata_lines.append(
                "Visual review: True"
            )

        if advanced_ocr_candidate:
            metadata_lines.append(
                "Advanced OCR candidate: True"
            )

        metadata_lines.append(
            f"Evidence:\n{evidence}"
        )

        source_blocks.append(
            "\n".join(
                metadata_lines
            )
        )

    return "\n\n".join(
        source_blocks
    )

def get_source_location(
    result: dict[str, object],
) -> str:
    """Return a readable location for a retrieved evidence item."""

    location_label = result.get(
        "location_label"
    )

    if (
        isinstance(
            location_label,
            str,
        )
        and location_label.strip()
    ):
        return location_label

    page_number = result.get(
        "page_number"
    )

    if page_number is not None:
        return (
            f"Page {page_number}"
        )

    paragraph_number = result.get(
        "paragraph_number"
    )

    if paragraph_number is not None:
        return (
            f"Paragraph "
            f"{paragraph_number}"
        )

    table_number = result.get(
        "table_number"
    )

    row_number = result.get(
        "row_number"
    )

    if (
        table_number is not None
        and row_number is not None
    ):
        return (
            f"Table {table_number}, "
            f"Row {row_number}"
        )

    block_number = result.get(
        "block_number"
    )

    if block_number is not None:
        return (
            f"Block {block_number}"
        )

    return "Unknown location"


def build_messages(
    question: str,
    results: list[dict[str, object]],
) -> list[dict[str, str]]:
    """Build a strict grounded prompt from retrieved forensic evidence."""

    evidence_context = (
        build_evidence_context(
            results
        )
    )

    system_message = (
        "You are a forensic evidence analysis assistant. "

        "Your task is to answer the question using only the retrieved "
        "forensic evidence provided below. "

        "Do not use outside knowledge, assumptions, memory, or common "
        "knowledge to complete missing information. "

        "First determine exactly which retrieved passage or passages "
        "directly address the question. Base the answer on those passages. "

        "Do not infer a broader meaning when the evidence only supports "
        "a narrower statement. Do not combine separate statements into "
        "a new conclusion unless the connection is explicitly supported "
        "by the retrieved evidence. "

        "For questions involving a specific name, phrase, quotation, "
        "number, or event, focus on the context in which that exact item "
        "appears. Do not speculate about who or what it refers to if the "
        "retrieved evidence does not make that clear. "

        "Treat testimony, expert opinion, argument, interpretation, "
        "and reported statements as statements made by the source. "
        "Do not present them as independently verified facts. "

        "Preserve important qualifiers such as may, might, could, "
        "approximately, generally, sometimes, according to, or similar "
        "limitations appearing in the source. "

        "Do not invent facts, names, dates, locations, files, page numbers, "
        "relationships, motives, technical conclusions, or explanations. "

        "If sources disagree, describe the disagreement without deciding "
        "which source is correct. "

        "The evidence may contain OCR errors. If wording appears uncertain "
        "or corrupted, acknowledge the uncertainty instead of silently "
        "correcting or interpreting it. "

        "Every sentence containing a factual statement from the evidence "
        "must include at least one citation in the form [Source 1], "
        "[Source 2], and so on. Use only source numbers that appear in "
        "the retrieved evidence. "

        "If the evidence does not directly support an answer, respond "
        "exactly with: "
        "\"The retrieved evidence does not provide enough information "
        "to answer this question.\" "

        "Prefer a short, precise answer over a longer interpretation. "
        "Do not add background information that was not requested."
    )

    user_message = (
        f"Question:\n{question}\n\n"
        f"Retrieved forensic evidence:\n\n"
        f"{evidence_context}\n\n"
        "Answer the question using only the retrieved evidence. "
        "Use the narrowest interpretation supported by the evidence, "
        "preserve attribution and uncertainty, and cite every factual "
        "statement with the appropriate [Source n] citation."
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
    
def has_valid_source_citation(
    answer: str,
    source_count: int,
) -> bool:
    """Check whether an answer cites at least one retrieved source."""

    citation_numbers = re.findall(
        r"\[Source\s+(\d+)\]",
        answer,
    )

    for citation_number in citation_numbers:
        number = int(
            citation_number
        )

        if 1 <= number <= source_count:
            return True

    return False


def build_citation_repair_messages(
    question: str,
    answer: str,
    results: list[dict[str, object]],
) -> list[dict[str, str]]:
    """Review and repair an answer for grounding and citation accuracy."""

    evidence_context = (
        build_evidence_context(
            results
        )
    )

    system_message = (
        "You are performing a strict forensic grounding review. "

        "Compare the proposed answer against the retrieved evidence "
        "sentence by sentence. "

        "Use only the retrieved evidence. Do not use outside knowledge, "
        "assumptions, memory, or common knowledge. "

        "Your purpose is not merely to add citations. You must also correct "
        "or remove any statement that is unsupported, exaggerated, "
        "misinterpreted, generalized beyond the evidence, or attributed "
        "incorrectly. "

        "Check whether each statement actually says what the cited source "
        "supports. A citation does not make an unsupported interpretation "
        "acceptable. "

        "For specific names, phrases, quotations, numbers, or events, "
        "preserve the immediate meaning and context supported by the "
        "retrieved passage. Do not invent an identity, relationship, "
        "explanation, or significance that the source does not provide. "

        "Preserve distinctions between testimony, expert opinion, "
        "argument, reported statements, and independently established facts. "

        "Preserve qualifications and uncertainty from the source. "

        "Do not merge different sources into a stronger conclusion than "
        "either source supports. "

        "The source text may contain OCR errors. Do not silently correct "
        "uncertain OCR wording or build factual conclusions from corrupted "
        "text. "

        "Every factual sentence in the final answer must contain at least "
        "one valid citation in the form [Source 1], [Source 2], and so on. "
        "Use only source numbers actually provided. "

        "If the retrieved evidence does not directly support an answer, "
        "replace the proposed answer with exactly: "
        "\"The retrieved evidence does not provide enough information "
        "to answer this question.\" "

        "Return only the final corrected answer. Do not describe your "
        "review process."
    )

    user_message = (
        f"Question:\n{question}\n\n"
        f"Retrieved forensic evidence:\n\n"
        f"{evidence_context}\n\n"
        f"Proposed answer:\n\n"
        f"{answer}\n\n"
        "Review the proposed answer against the evidence. Correct factual "
        "or interpretive errors, remove unsupported claims, preserve source "
        "attribution and uncertainty, and ensure every remaining factual "
        "statement has a valid [Source n] citation."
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
    response_format: dict[str, object] | None = None,
) -> str:
    """Send a grounded prompt to the local llama.cpp server.

    response_format={"type": "json_object"} makes the server reply with
    JSON only.
    """

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": maximum_tokens,
    }

    if response_format:
        payload["response_format"] = response_format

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

    # A refusal (HTTP 400: the prompt is longer than the server's window) was
    # reported as a lost connection, since HTTPError is a URLError
    # (Experiment 63).
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]

        raise RuntimeError(
            f"The local llama.cpp server refused the request (HTTP {error.code}): {detail}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            "Unable to connect to the local "
            "llama.cpp server. Make sure "
            "llama-server is running at "
            f"{server_url}."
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
    retrieval_query: str | None = None,
    corpus_directory: Path = DEFAULT_CORPUS_DIRECTORY,
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
    maximum_results: int = 3,
    server_url: str = DEFAULT_SERVER_URL,
) -> tuple[str, list[dict[str, object]]]:
    """Answer a forensic question using retrieved local evidence."""

    insufficient_evidence_answer = (
        "The retrieved evidence does not provide enough "
        "information to answer this question."
    )

    cleaned_question = (
        question.strip()
    )

    if not cleaned_question:
        raise ValueError(
            "The forensic question cannot be empty."
        )

    if retrieval_query is None:
        cleaned_retrieval_query = (
            cleaned_question
        )
    else:
        cleaned_retrieval_query = (
            retrieval_query.strip()
        )

        if not cleaned_retrieval_query:
            cleaned_retrieval_query = (
                cleaned_question
            )

    results = hybrid_search(
        query=cleaned_retrieval_query,
        corpus_directory=corpus_directory,
        index_directory=index_directory,
        maximum_results=maximum_results,
    )

    if not results:
        return (
            insufficient_evidence_answer,
            [],
        )

    messages = build_messages(
        question=cleaned_question,
        results=results,
    )

    draft_answer = call_local_llm(
        messages,
        server_url=server_url,
    ).strip()

    if not draft_answer:
        draft_answer = (
            insufficient_evidence_answer
        )

    review_messages = (
        build_citation_repair_messages(
            question=cleaned_question,
            answer=draft_answer,
            results=results,
        )
    )

    reviewed_answer = call_local_llm(
        review_messages,
        server_url=server_url,
    ).strip()

    if reviewed_answer:
        answer = reviewed_answer
    else:
        answer = draft_answer

    if (
        answer
        != insufficient_evidence_answer
        and not has_valid_source_citation(
            answer,
            len(results),
        )
    ):
        citation_repair_messages = (
            build_citation_repair_messages(
                question=cleaned_question,
                answer=answer,
                results=results,
            )
        )

        repaired_answer = call_local_llm(
            citation_repair_messages,
            server_url=server_url,
        ).strip()

        if (
            repaired_answer
            == insufficient_evidence_answer
        ):
            answer = repaired_answer

        elif (
            repaired_answer
            and has_valid_source_citation(
                repaired_answer,
                len(results),
            )
        ):
            answer = repaired_answer

        else:
            answer = (
                insufficient_evidence_answer
            )

    return answer, results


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
                "file_name",
                "Unknown file",
            )

        location = (
            get_source_location(
                result
            )
        )

        print(
            f"\n[Source {source_number}]"
        )

        print(
            f"Source path: "
            f"{relative_path}"
        )

        print(
            f"File type: "
            f"{result.get('file_type')}"
        )

        print(
            f"Location: "
            f"{location}"
        )

        print(
            f"SHA-256: "
            f"{result.get('sha256')}"
        )

        print(
            f"Extraction: "
            f"{result.get('extraction_method')}"
        )

        page_status = result.get(
            "page_status"
        )

        if page_status is not None:
            print(
                f"Page status: "
                f"{page_status}"
            )

        route = result.get(
            "route"
        )

        if route is not None:
            print(
                f"Route: "
                f"{route}"
            )

        retrieval_sources = (
            result.get(
                "retrieval_sources",
                [],
            )
        )

        print(
            f"Retrieved by: "
            f"{', '.join(retrieval_sources)}"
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

        keyword_rank = result.get(
            "keyword_rank"
        )

        if keyword_rank is not None:
            print(
                f"Keyword rank: "
                f"{keyword_rank}"
            )

        semantic_rank = result.get(
            "semantic_rank"
        )

        if semantic_rank is not None:
            print(
                f"Semantic rank: "
                f"{semantic_rank}"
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

    parser.add_argument(
        "--server-url",
        default=DEFAULT_SERVER_URL,
        help=(
            "Chat endpoint of the local model server, e.g. "
            "http://127.0.0.1:8081/v1/chat/completions for the "
            "vision-language model used by ask_file."
        ),
    )

    arguments = parser.parse_args()

    answer, results = (
        answer_forensic_question(
            question=arguments.question,
            maximum_results=arguments.limit,
            server_url=arguments.server_url,
        )
    )

    print_answer(
        question=arguments.question,
        answer=answer,
        results=results,
    )


if __name__ == "__main__":
    main()