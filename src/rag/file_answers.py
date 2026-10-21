"""Answer a question about one file from its own passages, with citations.

The corpus RAG (forensic_rag) is tuned to refuse unless a passage
directly states the answer. Over a single file, with the
vision-language model that also answers photo questions, that refused
almost everything, so single-file questions use their own steps:

- Passages depend on the kind of question. Specific questions get the
  five best search matches. Overview questions ("summarise", "what is
  this about") get the document's opening passages, a spread through it
  and the best matches. People questions ("who is mentioned") also get
  the names found across the whole document by spaCy, with their pages.
- A short prompt asks for three to five sentences, each ending with the
  passage it comes from, and a partial answer rather than a refusal
  when the passages cover part of the question.
- If the model gives no citations anyway, each sentence is matched to
  its closest passage with the search model; citations are added only
  for close matches, and the answer says they were matched.

The corpus RAG and its evaluation are unchanged.
"""

import json
import re
from collections import defaultdict
from difflib import get_close_matches
from pathlib import Path

import numpy as np


ANSWER_TOKENS = 400

# Cosine similarity a sentence needs with a passage to be cited to it.
CITATION_MATCH = 0.45

MAXIMUM_NAMES = 25

# Questions about everyone named in the document.
NAMES_PATTERN = re.compile(
    r"\bwho (is|are|was|were) (mentioned|named|involved|in it|in this)"
    r"|\bwho appears"
    r"|\b(which|what) (people|persons|names|parties|individuals)"
    r"|\bpeople (mentioned|named|involved)"
    r"|\bnames? (mentioned|in)",
    re.IGNORECASE,
)

# Questions about one role: the perpetrator, a suspect, a victim.
ROLE_PATTERN = re.compile(
    r"\b(perpetrator|suspect|accused|defendant|offender|culprit|criminal|victim|witness)s?\b"
    r"|\bwho (did it|committed|was (convicted|charged|arrested|accused|sued))",
    re.IGNORECASE,
)

# Added to the search for people questions: documents name parties by
# their role ("the petitioner was convicted"), rarely as "perpetrator".
ROLE_WORDS = (
    "petitioner defendant accused suspect convicted charged arrested "
    "victim witness plaintiff respondent"
)

OVERVIEW_PATTERN = re.compile(
    r"summar|overview|main points|key points|\bgist\b|in short"
    r"|\bwhat\b[^?]*\babout\s*\??\s*$"
    r"|\b(describe|explain|tell me about) (this|the|that) (document|file|report|case|text)\b"
    r"|\bwhat (kind|type|sort) of (document|file|report|text)\b"
    r"|\bwhat does (this|the|it)( document| file| report)? (say|cover|contain)\b",
    re.IGNORECASE,
)

# Close misspellings count too ("perpetror", "sumarize"): a word at least
# this similar to one of these is taken as meaning it. 0.8 accepts one or
# two letters wrong and rejects lookalikes such as "summer" or "defending".
TYPO_MATCH = 0.8

PEOPLE_WORDS = [
    "perpetrator", "suspect", "accused", "defendant", "offender",
    "culprit", "criminal", "victim", "witness",
]

OVERVIEW_WORDS = ["summarise", "summarize", "summary", "overview"]


def close_word(
    question: str,
    words: list[str],
) -> bool:
    """Whether the question contains one of the words, or a near misspelling."""

    return any(
        get_close_matches(word, words, n=1, cutoff=TYPO_MATCH)
        for word in re.findall(r"[a-z]+", question.lower())
        if len(word) >= 5
    )

PROMPT = (
    "You help an investigator read one document. Answer the question from the "
    "numbered passages below, which come from that document. "
    "Write three to five sentences. End every sentence with the passage it comes "
    "from, for example: \"The petitioner was convicted in California [Source 2].\" "
    "Use only what the passages say, keep their qualifiers (may, according to, "
    "alleged), and add no outside knowledge. "
    "Most questions can be at least partly answered: give what the passages show, "
    "then say in one sentence what they leave out. Only if the passages have "
    "nothing to do with the question, say so in one sentence."
)

MATCHED_NOTE = "Citations were matched to the passages automatically."

# Added to people questions: asked "is there a perpetrator?", the model
# otherwise answers no whenever the word itself does not appear.
ROLE_HINT = (
    "Documents rarely use words such as \"perpetrator\" or \"suspect\": a "
    "person who is charged, accused, convicted, arrested or sued, or named as "
    "defendant or petitioner, is the person in that role. Say who that is and "
    "what the passages say they did, and how the document refers to them."
)

ENTITY_KINDS = {
    "PERSON": "person",
    "ORG": "organisation",
}


def asks_about_role(
    question: str,
) -> bool:
    """Whether the question is about a perpetrator, suspect, victim and so on."""

    return bool(ROLE_PATTERN.search(question)) or close_word(question, PEOPLE_WORDS)


def question_mode(
    question: str,
) -> str:
    """'people', 'overview' or 'search'."""

    if NAMES_PATTERN.search(question) or asks_about_role(question):
        return "people"

    if OVERVIEW_PATTERN.search(question) or close_word(question, OVERVIEW_WORDS):
        return "overview"

    return "search"


def location(
    passage: dict[str, object],
) -> str:
    """Where a passage comes from, e.g. 'Page 3' or 'Paragraph 12'."""

    label = passage.get("location_label")

    if isinstance(label, str) and label.strip():
        return label

    def present(
        key: str,
    ) -> object | None:
        value = passage.get(key)

        return None if value in (None, "None", "") else value

    if present("page_number"):
        return f"Page {present('page_number')}"

    if present("paragraph_number"):
        return f"Paragraph {present('paragraph_number')}"

    if present("table_number") and present("row_number"):
        return f"Table {present('table_number')}, Row {present('row_number')}"

    if present("block_number"):
        return f"Block {present('block_number')}"

    return "Unknown location"


def load_chunks(
    index_directory: Path,
) -> list[dict[str, object]]:
    """The file's passages in document order, as stored in its index."""

    metadata = json.loads(
        (index_directory / "index.json").read_text(
            encoding="utf-8"
        )
    )

    return metadata["chunks"]


def as_passage(
    chunk: dict[str, object],
) -> dict[str, object]:
    """An indexed chunk in the shape search results have."""

    return {
        **chunk,
        "evidence": chunk.get("text", ""),
    }


def select_passages(
    mode: str,
    question: str,
    chunks: list[dict[str, object]],
    search,
) -> list[dict[str, object]]:
    """The passages to answer from; search(question, count) gives matches."""

    if mode == "search":
        return list(search(question, 5))

    if mode == "overview":
        opening, spread_count, matches, limit = 3, 2, 3, 7
    else:
        opening, spread_count, matches, limit = 2, 0, 4, 6

    passages = [as_passage(chunk) for chunk in chunks[:opening]]

    rest = chunks[opening:]

    if spread_count and rest:
        step = max(1, len(rest) // (spread_count + 1))
        passages += [
            as_passage(chunk)
            for chunk in rest[step - 1 :: step][:spread_count]
        ]

    seen = {str(passage["evidence"]) for passage in passages}

    query = f"{question} {ROLE_WORDS}" if mode == "people" else question

    for hit in search(query, matches):
        if str(hit.get("evidence", "")) not in seen and len(passages) < limit:
            passages.append(hit)
            seen.add(str(hit.get("evidence", "")))

    return passages


def spacy_names(
    text: str,
) -> list[tuple[str, str]]:
    """People and organisations spaCy finds in a text."""

    global SPACY_MODEL

    if SPACY_MODEL is None:
        import spacy

        SPACY_MODEL = spacy.load("en_core_web_sm")

    return [
        (entity.text, entity.label_)
        for entity in SPACY_MODEL(text).ents
        if entity.label_ in ENTITY_KINDS
    ]


SPACY_MODEL = None


def where_text(
    labels: list[str],
) -> str:
    """'page 2', 'pages 1, 2' or 'Paragraph 3, Paragraph 7'."""

    pages = [label[5:] for label in labels if label.startswith("Page ")]

    if len(pages) == len(labels):
        shown = ", ".join(pages[:6]) + (", ..." if len(pages) > 6 else "")

        return f"page {shown}" if len(pages) == 1 else f"pages {shown}"

    return ", ".join(labels[:6]) + (", ..." if len(labels) > 6 else "")


def names_passage(
    chunks: list[dict[str, object]],
    finder=spacy_names,
) -> dict[str, object]:
    """One extra passage: the names found across the document, with pages."""

    places = defaultdict(list)
    kinds = {}
    counts = defaultdict(int)

    for chunk in chunks:
        label = location(chunk)

        for name, kind in finder(str(chunk.get("text", ""))):
            name = " ".join(name.split())

            if len(name) < 3 or name.isdigit():
                continue

            counts[name] += 1
            kinds.setdefault(name, ENTITY_KINDS.get(kind, kind.lower()))

            if label not in places[name]:
                places[name].append(label)

    ranked = sorted(
        counts,
        key=lambda name: (-counts[name], name),
    )[:MAXIMUM_NAMES]

    listed = "; ".join(
        f"{name} ({kinds[name]}, {where_text(places[name])})"
        for name in ranked
    )

    return {
        "evidence": (
            "Names found by the entity extractor across the whole document, "
            "with where they appear: " + (listed or "none found") + "."
        ),
        "location_label": "Names found across the document",
    }


def build_messages(
    question: str,
    passages: list[dict[str, object]],
    hint: str | None = None,
) -> list[dict[str, str]]:
    """The prompt: numbered passages with their locations, then the question."""

    context = "\n\n".join(
        f"[Source {number}] ({location(passage)})\n"
        f"{str(passage.get('evidence', '')).strip()}"
        for number, passage in enumerate(passages, start=1)
    )

    question_text = f"Question: {question}"

    if hint:
        question_text = f"{hint}\n\n{question_text}"

    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"Passages:\n\n{context}\n\n{question_text}"},
    ]


# Words ending in a full stop that do not end a sentence: "Katz v. United
# States", "Mr. Smith", initials such as "J." and "U. S.".
ABBREVIATION = re.compile(
    r"^(v|vs|mr|mrs|ms|dr|no|nos|inc|co|corp|ltd|jr|sr|st|gen|sec|art|fig|vol|ch|cf)\.$"
    r"|^[A-Z]\.$"
    r"|^([A-Z]\.){2,}$",
    re.IGNORECASE,
)


def split_sentences(
    text: str,
) -> list[str]:
    """Sentences of an answer, not split after abbreviations or initials."""

    sentences = []

    for piece in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sentences and ABBREVIATION.match(sentences[-1].split()[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"

        else:
            sentences.append(piece)

    return sentences


def attribute_citations(
    answer: str,
    passages: list[dict[str, object]],
    embedder,
    threshold: float = CITATION_MATCH,
) -> tuple[str, bool]:
    """Cite each sentence to its closest passage if the model did not.

    Returns the answer and whether any citation was added. Sentences
    with no close passage are left without a citation.
    """

    # "as indicated in Source 2" becomes "[Source 2]", so the page can link it.
    answer = re.sub(r"(?<!\[)\bSource (\d+)\b(?!\])", r"[Source \1]", answer)

    if re.search(r"\[Source \d+\]", answer) or not passages:
        return answer, False

    sentences = split_sentences(answer)

    vectors = np.asarray(
        embedder(sentences + [str(passage.get("evidence", "")) for passage in passages]),
        dtype=float,
    )

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    similarity = vectors[: len(sentences)] @ vectors[len(sentences) :].T

    cited = []
    added = False

    for sentence, scores in zip(sentences, similarity):
        best = int(np.argmax(scores))

        if scores[best] >= threshold:
            marker = f" [Source {best + 1}]"
            match = re.search(r"([.!?]+[\"'”’)]*)$", sentence)

            sentence = (
                sentence[: match.start()] + marker + match.group(1)
                if match
                else sentence + marker
            )
            added = True

        cited.append(sentence)

    return " ".join(cited), added


def search_embedder():
    """The corpus search model as embedder(texts) -> vectors."""

    from sentence_transformers import SentenceTransformer

    from src.search.semantic_search import DEFAULT_MODEL_NAME

    global SEARCH_MODEL

    if SEARCH_MODEL is None:
        SEARCH_MODEL = SentenceTransformer(DEFAULT_MODEL_NAME)

    return lambda texts: SEARCH_MODEL.encode(texts, normalize_embeddings=True)


SEARCH_MODEL = None


def answer_file_question(
    question: str,
    corpus_directory: Path,
    index_directory: Path,
    server_url: str,
    caller=None,
    searcher=None,
    embedder=None,
    name_finder=spacy_names,
) -> tuple[str, list[dict[str, object]], list[str]]:
    """Answer from the file's passages; returns answer, passages and notes."""

    if caller is None or searcher is None:
        # Imported here: they load the search models, which tests replace.
        from src.rag.forensic_rag import call_local_llm, hybrid_search

        caller = caller or call_local_llm
        searcher = searcher or hybrid_search

    def search(
        query: str,
        count: int,
    ) -> list[dict[str, object]]:
        return searcher(
            query=query,
            corpus_directory=corpus_directory,
            index_directory=index_directory,
            maximum_results=count,
        )

    chunks = load_chunks(index_directory)
    mode = question_mode(question)
    passages = select_passages(mode, question, chunks, search)
    notes = []

    if mode == "people":
        # A missing language model only drops the names list.
        try:
            passages.append(names_passage(chunks, name_finder))

        except Exception as error:
            notes.append(f"Names across the document not listed ({error}).")

    answer = caller(
        build_messages(
            question,
            passages,
            ROLE_HINT if asks_about_role(question) else None,
        ),
        server_url=server_url,
        maximum_tokens=ANSWER_TOKENS,
    ).strip()

    answer, matched = attribute_citations(
        answer,
        passages,
        embedder or search_embedder(),
    )

    if matched:
        notes.append(MATCHED_NOTE)

    return answer, passages, notes
