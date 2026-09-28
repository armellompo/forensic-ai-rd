"""Rerank retrieved forensic evidence using a local cross-encoder."""

from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


_reranker: CrossEncoder | None = None


def load_reranker(
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> CrossEncoder:
    """Load and cache the local cross-encoder reranker."""

    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            model_name
        )

    return _reranker


def rerank_results(
    query: str,
    results: list[dict[str, object]],
    maximum_results: int | None = None,
) -> list[dict[str, object]]:
    """Rerank retrieved evidence according to query relevance."""

    if not query.strip():
        raise ValueError(
            "Reranking query cannot be empty."
        )

    if not results:
        return []

    candidates = []

    for result in results:
        text = result.get(
            "text"
        )

        if not isinstance(
            text,
            str,
        ) or not text.strip():
            continue

        candidates.append(
            result
        )

    if not candidates:
        return []

    reranker = load_reranker()

    pairs = [
        (
            query,
            str(
                result["text"]
            ),
        )
        for result in candidates
    ]

    scores = reranker.predict(
        pairs,
        show_progress_bar=False,
    )

    reranked_results = []

    for result, score in zip(
        candidates,
        scores,
    ):
        reranked_result = dict(
            result
        )

        reranked_result[
            "reranker_score"
        ] = float(
            score
        )

        reranked_results.append(
            reranked_result
        )

    reranked_results.sort(
        key=lambda result: result[
            "reranker_score"
        ],
        reverse=True,
    )

    if maximum_results is None:
        return reranked_results

    return reranked_results[
        :maximum_results
    ]