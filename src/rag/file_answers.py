"""Answer a question about one file from its own passages, with citations.

The corpus RAG (forensic_rag) is tuned to refuse unless a passage
directly states the answer. Over a single file, with the
vision-language model that also answers photo questions, that refused
almost everything, so single-file questions use their own steps:

- The question is first read by the model itself, with the last two
  questions and answers and the file's document card: it says what kind
  of question it is, rewrites it as one standalone question (spelling
  fixed, "he" or "it" replaced by what they refer to) and gives search
  words worded as a document would word them. If that reply is unusable,
  word rules decide instead, so a question is always answered.
- Passages depend on the kind of question. Specific questions get the
  five best search matches. Overview questions ("summarise", "what is
  this about") get the document's opening passages, a spread through it
  and the best matches. People questions ("who is mentioned") get the
  opening and matches found with role words added.
- Every answer also gets the document card, built once per file and
  saved next to its index: what the file is, how it opens, and the
  names and dates spaCy finds across the whole of it, with their pages.
- A short prompt asks for three to five sentences, each ending with the
  passage it comes from, and a partial answer rather than a refusal
  when the passages cover part of the question.
- If the model gives no citations anyway, each sentence is matched to
  its closest passage with the search model; citations are added only
  for close matches, and the answer says they were matched.
- "How many times is X mentioned?" is not left to the model, which sees
  only a few passages: the code counts X in every page or paragraph of
  the file and lists where it appears, each place with a quote.

The corpus RAG and its evaluation are unchanged.
"""

import json
import re
from collections import Counter, defaultdict
from difflib import get_close_matches
from pathlib import Path

import numpy as np

from src.rag.timelines import TIMELINE_ASKED, TIMELINE_HINT, tidy_timeline, timeline_answer, timeline_events, timeline_passages


ANSWER_TOKENS = 400

# Cosine similarity a sentence needs with a passage to be cited to it.
CITATION_MATCH = 0.45

# The document card: at most this many names and dates, and the first
# characters of the document.
MAXIMUM_NAMES = 20
MAXIMUM_DATES = 10
OPENING_CHARACTERS = 500
CARD_FILE = "card.json"

# Raised whenever the card's rules change, so saved cards are rebuilt.
# 2: dates need a year or a month; names in case titles listed apart.
CARD_VERSION = 2

# A date must name a year or a month: spaCy also tags "57", "4" and
# "277 U. S." (a law-report citation) as dates.
DATE_WORDS = re.compile(
    r"\b(1[5-9]\d\d|20\d\d)\b"
    r"|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b",
    re.IGNORECASE,
)

# The question reading: a short JSON reply, and how much of the
# conversation it sees.
READING_TOKENS = 150
HISTORY_TURNS = 2
HISTORY_ANSWER_CHARACTERS = 300

INTENTS = ("overview", "people", "role", "specific", "count", "small_talk")

# Counting questions: "How many times is Katz mentioned?", "How often does
# the word 'warrant' appear?", "How many mentions of the FBI are there?"
COUNT_PATTERN = re.compile(
    r"\bhow (many times|often)\b"
    r"|\bhow many (mentions|references|occurrences)\b"
    r"|\b(count|number of) (the )?(mentions|references|occurrences|times)\b",
    re.IGNORECASE,
)

COUNT_LEAD = r"(?:the (?:word|name|term|phrase) )?"

# Where the counted term sits in those wordings; a quoted term comes first.
COUNT_TERMS = [
    re.compile(r"[\"“'‘]([^\"”'’]{1,60})[\"”'’]"),
    re.compile(
        rf"\bhow (?:many times|often) (?:is|was|are|were|does|did|do|has|have) {COUNT_LEAD}(.+?) "
        r"(?:been )?(?:mentioned|named|cited|used|written|said|referred to|referenced|"
        r"appear|appears|appeared|occur|occurs|show up|shows up|come up|comes up)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bhow many times {COUNT_LEAD}(.+?) "
        r"(?:appears|occurs|shows up|comes up|is mentioned|was mentioned|is named|was named)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bhow many (?:mentions|references|occurrences) (?:of|to) {COUNT_LEAD}(.+?)"
        r"(?: are there| in (?:this|the) (?:document|file|report|text))?\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:count|number of) (?:the )?(?:mentions|references|occurrences|times) (?:of|to) {COUNT_LEAD}(.+?)"
        r"(?: in (?:this|the) (?:document|file|report|text))?\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
]

# Words that stand for someone named earlier: the reading step resolves them.
PRONOUNS = {"he", "she", "it", "they", "him", "her", "them", "this", "that", "this person", "that person"}

MAXIMUM_COUNT_WORDS = 6
COUNT_PLACES_LISTED = 12
QUOTE_CHARACTERS = 150

COUNT_NOTE = (
    "Counted exactly in the file's text, not by the model: whole words, any "
    "capitals; other forms such as plurals are not included."
)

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
    "defendant or petitioner, is the person in that role. Say who that is, by "
    "name if the passages or the document card give one, and what the "
    "passages say they did. Do not say the document uses a word that it "
    "does not use."
)

# Added to who-is-named questions: asked "who is mentioned?", the model
# listed the names in case titles as people and added every date.
# A mailbox overview tended to describe the card (dates, counts, folders)
# and name no topic (Experiment 41).
MAILBOX_OVERVIEW_HINT = (
    "This file is a mailbox. Say what its messages are about: the matters, organisations and projects they discuss, "
    "from the messages and the mailbox card's names and terms, not only how many messages or folders it has."
)

# The model often missed who wrote what: "the document does not specify who
# drafted it" when the drafter was the sender (Experiments 39, 41 and 42).
MAILBOX_READING_HINT = (
    "The passages are e-mails. Each label says who sent the message, to whom and when. A message's first lines are "
    "its sender's own words; a line “[Earlier message from X, sent ...]” starts words that X wrote earlier. "
    "When the question asks who did or said something, the sender of the message that shows it is the answer. "
    "The mailbox card names the mailbox's most likely owner; a question about “the suspect” or “the user” without a "
    "name is usually about that owner. "
    "A later message can replace an earlier one: where messages on the same matter give different figures, dates or "
    "plans, answer with the latest, give its date, and say what earlier figure or plan it replaced."
)

# "he", "his", "they": a follow-up that names no one.
PERSON_PRONOUN = re.compile(r"\b(he|she|him|her|his|hers|they|them|their)\b", re.IGNORECASE)

NAMES_HINT = (
    "List the people named in the passages and the document card, each with "
    "their role in this document where the passages show it (for example "
    "party, judge, lawyer, witness or officer). Names in case titles such as "
    "\"Smith v. Jones\" are other cases cited, not people in this one. Leave "
    "out dates unless the question asks for them."
)

ENTITY_KINDS = {
    "PERSON": "person",
    "ORG": "organisation",
}

READING_PROMPT = (
    "You prepare an investigator's question about one document for a search "
    "of that document. Reply with JSON only, with four keys. "
    "\"intent\": one of \"overview\" (what the document is or says overall, a "
    "summary), \"people\" (who is named or involved), \"role\" (who did "
    "something or is in a role: perpetrator, suspect, accused, victim, "
    "witness, who was charged or convicted), \"specific\" (any other "
    "question about the content), \"count\" (how many times or how often "
    "something is mentioned) or \"small_talk\" (thanks or greetings, "
    "nothing to look up). "
    "\"question\": the question as one standalone question, with spelling "
    "corrected and words such as he, she, it or that replaced by what they "
    "refer to in the conversation. "
    "\"search\": 5 to 12 words likely to appear in the passages that answer "
    "it, worded as the document would word them. "
    "\"term\": for a count, the word or name to count as the document would "
    "write it, with he, she or it replaced by who or what they refer to; "
    "otherwise an empty string."
)

SMALL_TALK_ANSWER = "Glad to help. Ask me anything else about this file."

# A message with any of these words is a request, whatever the reading
# says: "Summarise this document" must never get the small-talk reply.
REQUEST_WORDS = re.compile(
    r"\?|\b(who|whom|whose|what|when|where|why|how|which|is|are|was|were|do|does|"
    r"did|can|could|would|should|will|has|have|any|summar\w*|describe|list|tell|"
    r"explain|show|give|find|name)\b",
    re.IGNORECASE,
)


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


def rule_intent(
    question: str,
) -> str:
    """The intent the word rules give, used when the model's reading fails."""

    if COUNT_PATTERN.search(question):
        return "count"

    if asks_about_role(question):
        return "role"

    return {"people": "people", "overview": "overview"}.get(
        question_mode(question),
        "specific",
    )


def conversation_text(
    history: list[dict[str, str]] | None,
) -> str:
    """The last questions and the start of their answers."""

    turns = (history or [])[-HISTORY_TURNS:]

    if not turns:
        return "Conversation so far: none."

    lines = []

    for turn in turns:
        answer = " ".join(str(turn.get("answer", "")).split())

        if len(answer) > HISTORY_ANSWER_CHARACTERS:
            answer = answer[:HISTORY_ANSWER_CHARACTERS].rsplit(" ", 1)[0] + " ..."

        lines.append(f"Q: {turn.get('question', '')}\nA: {answer}")

    return "Conversation so far:\n" + "\n".join(lines)


def read_reply(
    reply: str,
) -> dict[str, object] | None:
    """The JSON object in the model's reply, or None."""

    match = re.search(r"\{.*\}", reply or "", re.DOTALL)

    if match is None:
        return None

    try:
        data = json.loads(match.group(0))

    except json.JSONDecodeError:
        return None

    return data if isinstance(data, dict) else None


def interpret_question(
    question: str,
    history: list[dict[str, str]] | None,
    card: dict[str, object],
    caller,
    server_url: str,
) -> dict[str, object]:
    """What the question asks: intent, a standalone rewrite and search words.

    The model reads the question with the document card and the last
    turns of the conversation. Whatever it gets wrong falls back to the
    word rules and the question as typed, so the answer step always has
    something to work with.
    """

    fallback = {
        "intent": rule_intent(question),
        "question": question,
        "search": question,
        "term": "",
        "interpreted": False,
    }

    messages = [
        {"role": "system", "content": READING_PROMPT},
        {
            "role": "user",
            "content": (
                f"Document card:\n{card_passage(card)['evidence']}\n\n"
                f"{conversation_text(history)}\n\n"
                f"New question: {question}"
            ),
        },
    ]

    try:
        reply = caller(
            messages,
            server_url=server_url,
            maximum_tokens=READING_TOKENS,
            response_format={"type": "json_object"},
        )

    except Exception:
        return fallback

    data = read_reply(reply)

    if data is None:
        return fallback

    rewrite = " ".join(str(data.get("question") or "").split()) or question
    search = " ".join(str(data.get("search") or "").split()) or rewrite
    intent = str(data.get("intent") or "").strip().lower()

    return {
        "intent": intent if intent in INTENTS else rule_intent(rewrite),
        "question": rewrite,
        "search": search,
        "term": " ".join(str(data.get("term") or "").split()),
        "interpreted": True,
    }


def same_question(
    first: str,
    second: str,
) -> bool:
    """Whether two wordings differ only in case, spacing or punctuation."""

    def words(
        text: str,
    ) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    return words(first) == words(second)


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

    if mode == "timeline":
        return timeline_passages(question, chunks, search)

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


def spacy_entities(
    text: str,
) -> list[tuple[str, str]]:
    """People, organisations and dates spaCy finds in a text."""

    global SPACY_MODEL

    if SPACY_MODEL is None:
        import spacy

        SPACY_MODEL = spacy.load("en_core_web_sm")

    return [
        (entity.text, entity.label_)
        for entity in SPACY_MODEL(text).ents
        if entity.label_ in ENTITY_KINDS or entity.label_ == "DATE"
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


def collect_entities(
    chunks: list[dict[str, object]],
    finder,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Names and dates across the document, most often found first."""

    places = defaultdict(list)
    kinds = {}
    counts = defaultdict(int)
    order = {}
    mentions = defaultdict(int)
    in_case_titles = defaultdict(int)

    for chunk in chunks:
        label = location(chunk)
        chunk_text = " ".join(str(chunk.get("text", "")).split())
        seen_here = set()

        for text, kind in finder(str(chunk.get("text", ""))):
            text = " ".join(text.split())

            if kind == "DATE" and not DATE_WORDS.search(text):
                continue

            # How often the name stands in a case title ("Olmstead v. United
            # States"), counted once per passage.
            if kind != "DATE" and text not in seen_here:
                seen_here.add(text)
                name = re.escape(text)
                mentions[text] += len(re.findall(rf"\b{name}\b", chunk_text))
                in_case_titles[text] += len(
                    re.findall(rf"\b{name}\s+v\.|\bv\.\s+{name}\b", chunk_text)
                )

            if kind != "DATE" and (len(text) < 3 or text.isdigit()):
                continue

            counts[text] += 1
            kinds.setdefault(text, kind)
            order.setdefault(text, len(order))

            if label not in places[text]:
                places[text].append(label)

    ranked = sorted(counts, key=lambda text: (-counts[text], order[text]))

    def case_name(
        text: str,
    ) -> bool:
        """Mostly seen in case titles: another case cited, not a person here."""

        return in_case_titles[text] > 0 and 2 * in_case_titles[text] >= mentions[text]

    names = [
        {
            "name": text,
            "kind": ENTITY_KINDS.get(kinds[text], kinds[text].lower()),
            "where": places[text],
        }
        for text in ranked
        if kinds[text] != "DATE" and not case_name(text)
    ][:MAXIMUM_NAMES]

    cases = [
        {"name": text, "where": places[text]}
        for text in ranked
        if kinds[text] != "DATE" and case_name(text)
    ][:MAXIMUM_NAMES]

    dates = [
        {"date": text, "where": places[text]}
        for text in ranked
        if kinds[text] == "DATE"
    ][:MAXIMUM_DATES]

    return names, cases, dates


def size_text(
    chunks: list[dict[str, object]],
) -> str:
    """'20 pages' when every passage has a page, otherwise its passages."""

    labels = [location(chunk) for chunk in chunks]

    if labels and all(label.startswith("Page ") for label in labels):
        pages = len(set(labels))

        return "1 page" if pages == 1 else f"{pages} pages"

    return f"{len(chunks)} passages"


def build_document_card(
    chunks: list[dict[str, object]],
    file_name: str,
    finder=spacy_entities,
) -> dict[str, object]:
    """What the file is, how it opens, and its names and dates with pages."""

    opening = " ".join(
        " ".join(str(chunk.get("text", "")).split())
        for chunk in chunks[:4]
    )

    if len(opening) > OPENING_CHARACTERS:
        opening = opening[:OPENING_CHARACTERS].rsplit(" ", 1)[0] + " ..."

    names, cases, dates = collect_entities(chunks, finder)

    return {
        "version": CARD_VERSION,
        "file_name": file_name,
        "size": size_text(chunks),
        "opening": opening,
        "names": names,
        "cases": cases,
        "dates": dates,
    }


def card_passage(
    card: dict[str, object],
    opening: bool = True,
) -> dict[str, object]:
    """The card as one extra passage the model can read and cite."""

    # A mailbox brings its own card (src/rag/mailbox).
    if card.get("kind") == "mailbox":
        return {"evidence": card["passage"], "location_label": "Mailbox card"}

    names = "; ".join(
        f"{item['name']} ({item['kind']}, {where_text(item['where'])})"
        for item in card["names"]
    )

    dates = "; ".join(
        f"{item['date']} ({where_text(item['where'])})"
        for item in card["dates"]
    )

    text = f"{card['file_name']}, {card['size']}."

    if opening:
        text += f" It opens: \"{card['opening']}\""

    text += (
        " Names found across the whole document, with where they appear: "
        f"{names or 'none found'}."
    )

    if card.get("cases"):
        cases = "; ".join(
            f"{item['name']} ({where_text(item['where'])})"
            for item in card["cases"]
        )
        text += f" Case names cited: {cases}."

    text += f" Dates found: {dates or 'none found'}."

    return {
        "evidence": text,
        "location_label": "Document card",
    }


def load_or_build_card(
    index_directory: Path,
    chunks: list[dict[str, object]],
    file_name: str,
    finder=spacy_entities,
) -> dict[str, object]:
    """The saved card for this index, built and saved the first time."""

    path = Path(index_directory) / CARD_FILE

    if path.is_file():
        card = json.loads(path.read_text(encoding="utf-8"))

        if card.get("version") == CARD_VERSION:
            return card

    card = build_document_card(chunks, file_name, finder)

    path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    return card


# The model server's window (llama-server -c 4096): the prompt and the answer
# must fit in it together. One question's prompt was 5,394 tokens, and the
# server refused it (Experiment 63).
CONTEXT_TOKENS = 4096
WINDOW_MARGIN = 64
# Codes, numbers and capitals took 2.3 characters per token, prose about 3.5;
# without the server's count, the lower figure is used.
CHARACTERS_PER_TOKEN = 2.0
SHORTEN_SHARE = 0.85
CARD_LABELS = ("Mailbox card", "Document card")


def server_root(
    server_url: str,
) -> str:
    """http://127.0.0.1:8081/v1/chat/completions -> http://127.0.0.1:8081"""

    return server_url.split("/v1/", 1)[0].rstrip("/")


def server_json(
    url: str,
    body: dict[str, object] | None = None,
) -> dict[str, object]:
    from urllib.request import Request, urlopen

    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")

    with urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def window_size(
    server_url: str,
) -> int:
    """The server's window in tokens, from its settings, or CONTEXT_TOKENS."""

    try:
        size = server_json(f"{server_root(server_url)}/props").get("default_generation_settings", {}).get("n_ctx")

        return int(size) if size else CONTEXT_TOKENS

    except Exception:
        return CONTEXT_TOKENS


def prompt_tokens(
    messages: list[dict[str, str]],
    server_url: str,
) -> int:
    """The prompt's length in the model's own tokens, chat template included; an estimate if the server cannot say."""

    try:
        root = server_root(server_url)
        templated = server_json(f"{root}/apply-template", {"messages": messages})["prompt"]

        return len(server_json(f"{root}/tokenize", {"content": templated})["tokens"])

    except Exception:
        return int(sum(len(message["content"]) for message in messages) / CHARACTERS_PER_TOKEN) + 1


def fit_to_window(
    passages: list[dict[str, object]],
    build,
    server_url: str,
    answer_tokens: int,
) -> tuple[list[dict[str, object]], str | None]:
    """Shorten the longest passages from their end until the prompt and the answer fit the model's window.

    build(passages) gives the prompt. The cards are never shortened. A
    message's window starts with its sender's own words, so its end, cut
    first, is earlier messages and attachments.
    """

    messages = build(passages)
    characters = sum(len(message["content"]) for message in messages)

    # Short prompts fit even at the lowest characters per token: no need to ask the server.
    if characters / CHARACTERS_PER_TOKEN + answer_tokens + WINDOW_MARGIN <= CONTEXT_TOKENS:
        return passages, None

    room = window_size(server_url) - answer_tokens - WINDOW_MARGIN
    first = tokens = prompt_tokens(messages, server_url)

    while tokens > room:
        cuttable = [index for index, passage in enumerate(passages) if passage.get("location_label") not in CARD_LABELS]

        if not cuttable:
            break

        longest = max(cuttable, key=lambda index: len(str(passages[index]["evidence"])))
        evidence = str(passages[longest]["evidence"]).rstrip()
        keep = int(len(evidence) * SHORTEN_SHARE)

        if keep < 200:
            break

        end = evidence.rfind("\n", 0, keep)
        end = end if end > keep // 2 else keep
        passages = passages[:longest] + [{**passages[longest], "evidence": evidence[:end].rstrip() + "\n[…]"}] + passages[longest + 1:]
        messages = build(passages)
        tokens = prompt_tokens(messages, server_url)

    if tokens == first:
        return passages, None

    return passages, f"Passages were shortened from their end to fit the model's window ({first} tokens to {tokens}, of {room + answer_tokens + WINDOW_MARGIN} with room for the answer)."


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


REPEATED_ANSWER = (
    "The model could not give a usable answer to this question: it repeated the same words until it was stopped. "
    "Try a narrower question, for example about one part or one period of the document."
)


def repeats_itself(
    answer: str,
) -> bool:
    """True when one word is most of a long answer, or nearly every word is a repeat."""

    words = re.findall(r"\w+", answer.lower())

    if len(words) < 30:
        return False

    top = Counter(words).most_common(1)[0][1]

    return top / len(words) > 0.4 or len(set(words)) / len(words) < 0.1


def cite(
    sentence: str,
    number: int,
) -> str:
    """The sentence with " [Source n]" before its closing punctuation."""

    marker = f" [Source {number}]"
    match = re.search(r"([.!?]+[\"'”’)]*)$", sentence)

    return sentence[: match.start()] + marker + match.group(1) if match else sentence + marker


def fix_unknown_citations(
    answer: str,
    passages: list[dict[str, object]],
    embedder,
    threshold: float = CITATION_MATCH,
) -> tuple[str, list[int]]:
    """Remove citations to passages that were not given, and cite those sentences again where a passage is close.

    With 9 passages the model once cited "[Source 10]": the sixth passage's
    label was "Paragraph 10" (Experiment 54). Returns the answer and the
    numbers removed; lines are kept, so a timeline stays one event per line.
    """

    count = len(passages)
    unknown = sorted({int(number) for number in re.findall(r"\[Source (\d+)\]", answer) if not 1 <= int(number) <= count})

    if not unknown:
        return answer, []

    def known_only(match):
        return match.group(0) if 1 <= int(match.group(1)) <= count else ""

    lines = answer.split("\n")
    pending = []

    for line_number, line in enumerate(lines):
        if not any(f"[Source {number}]" in line for number in unknown):
            continue

        sentences = split_sentences(line)

        for sentence_number, sentence in enumerate(sentences):
            stripped = re.sub(r"\s*\[Source (\d+)\]", known_only, sentence)
            sentences[sentence_number] = stripped

            if stripped != sentence and not re.search(r"\[Source \d+\]", stripped):
                pending.append((line_number, sentence_number))

        lines[line_number] = sentences

    if pending and passages:
        texts = [lines[line_number][sentence_number] for line_number, sentence_number in pending]
        vectors = np.asarray(embedder(texts + [str(passage.get("evidence", "")) for passage in passages]), dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        similarity = vectors[: len(texts)] @ vectors[len(texts) :].T

        for (line_number, sentence_number), scores in zip(pending, similarity):
            best = int(np.argmax(scores))

            if scores[best] >= threshold:
                lines[line_number][sentence_number] = cite(lines[line_number][sentence_number], best + 1)

    return "\n".join(" ".join(line) if isinstance(line, list) else line for line in lines), unknown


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
            sentence = cite(sentence, best + 1)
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


def count_term(
    question: str,
) -> str | None:
    """What a counting question asks to count, or None."""

    if not COUNT_PATTERN.search(question):
        return None

    for pattern in COUNT_TERMS:
        match = pattern.search(question)

        if match is None:
            continue

        term = match.group(1).strip(" ?.!,;:\"'“”‘’")
        term = re.sub(r"^(the|a|an) (?=\S)", "", term, flags=re.IGNORECASE)

        if term and len(term.split()) <= MAXIMUM_COUNT_WORDS:
            return term

    return None


def load_units(
    corpus_directory: Path,
) -> list[dict[str, object]]:
    """The file's pages (PDF), paragraphs and table rows (DOCX) or messages (PST), in order.

    Counting uses these rather than the search chunks, which overlap and
    would count some mentions twice.
    """

    units = []

    for path in sorted(Path(corpus_directory).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))

        # One unit per e-mail, headers included, labelled with its message.
        if record.get("file_type") == "email" and record.get("blocks"):
            text = " ".join(str(block.get("normalized_text") or "") for block in record["blocks"])
            units.append(
                {
                    "location_label": record.get("message_label") or record["blocks"][0].get("location_label"),
                    "unit_kind": "message",
                    "text": " ".join(text.split()),
                }
            )
            continue

        for item in record.get("pages") or record.get("blocks") or []:
            text = item.get("normalized_text") or item.get("raw_text") or item.get("text") or ""
            units.append({**item, "text": " ".join(str(text).split())})

    return units


def count_answer(
    term: str,
    units: list[dict[str, object]],
    file_name: str,
) -> tuple[str, list[dict[str, object]], list[str]]:
    """How often a term appears in the whole file, and where, with quotes."""

    words = term.split()
    pattern = re.compile(
        r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)",
        re.IGNORECASE,
    )

    name = "this file" if file_name == "The document" else file_name
    pages = bool(units) and all(unit.get("page_number") for unit in units)
    messages = bool(units) and all(unit.get("unit_kind") == "message" for unit in units)
    place = "message" if messages else "place"
    notes = [COUNT_NOTE + (" On PDF pages, running headers and footers are counted too." if pages else "")]
    places = []

    for unit in units:
        found = list(pattern.finditer(unit["text"]))

        if found:
            places.append((location(unit), len(found), unit["text"], found[0]))

    total = sum(count for _, count, _, _ in places)

    if not total:
        kind = "pages" if pages else "messages" if messages else "paragraphs and table rows"

        return (
            f"“{term}” does not appear in {name}. It was looked for as a whole "
            f"word, ignoring capitals, in all {len(units)} {kind}.",
            [],
            notes,
        )

    passages = []
    listed = []

    for number, (label, count, text, match) in enumerate(places[:COUNT_PLACES_LISTED], start=1):
        start = max(0, match.start() - QUOTE_CHARACTERS)
        end = min(len(text), match.end() + QUOTE_CHARACTERS)
        quote = ("… " if start else "") + text[start:end] + (" …" if end < len(text) else "")

        passages.append({"evidence": quote, "location_label": label})
        listed.append(
            # "page 3" reads in a sentence; message labels keep their names' capitals.
            (label if messages else label.lower())
            + (f" ({count} times)" if count > 1 else "")
            + f" [Source {number}]"
        )

    more = len(places) - len(listed)
    where = ", ".join(listed) + (f", and {more} more {place}s" if more else "")

    answer = (
        f"“{term}” appears {total} {'time' if total == 1 else 'times'} in {name}, "
        f"in {len(places)} {place if len(places) == 1 else place + 's'}: {where}."
    )

    return answer, passages, notes


def answer_file_question(
    question: str,
    corpus_directory: Path,
    index_directory: Path,
    server_url: str,
    caller=None,
    searcher=None,
    embedder=None,
    entity_finder=spacy_entities,
    history: list[dict[str, str]] | None = None,
    file_name: str = "The document",
    mailbox_card: dict[str, object] | None = None,
    extras: dict[str, object] | None = None,
) -> tuple[str, list[dict[str, object]], list[str]]:
    """Answer from the file's passages; returns answer, passages and notes.

    history holds the earlier turns about this file, as
    {"question": ..., "answer": ...}, oldest first. For a mailbox,
    mailbox_card replaces the document card (src/rag/mailbox). extras, if
    given, receives what the page draws besides the text: "timeline"
    (events in time order) and "table" (columns and rows).
    """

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

    # Messages from or to someone are counted, listed and put on a timeline
    # from the headers; the rows also go to extras, for the page and for
    # exported files.
    if mailbox_card:
        from src.rag.mailbox import count_messages, list_messages, mention_term, timeline_messages

        counted = count_messages(question, corpus_directory, file_name)

        if counted:
            return counted

        for builder in (timeline_messages, list_messages):
            built = builder(question, corpus_directory, file_name, mailbox_card)

            if built:
                if extras is not None:
                    extras.update(built[3])

                return built[0], built[1], built[2]

        mentioned = mention_term(question)

        if mentioned:
            return count_answer(mentioned, load_units(corpus_directory), file_name)

    # Counting is exact and needs no model, unless "he" or "she" must be
    # resolved from the conversation first.
    term = count_term(question)

    if term and term.lower() not in PRONOUNS:
        return count_answer(term, load_units(corpus_directory), file_name)

    # Imported only here: loading the search libraries takes 10 to 20 s, and
    # counts, lists and timelines answered by code above need none of it.
    if caller is None or searcher is None:
        from src.rag.forensic_rag import call_local_llm, hybrid_search

        caller = caller or call_local_llm
        searcher = searcher or hybrid_search

    chunks = load_chunks(index_directory)
    notes = []

    # A missing language model only drops the names and dates.
    try:
        card = mailbox_card or load_or_build_card(index_directory, chunks, file_name, entity_finder)

    except Exception as error:
        card = build_document_card(chunks, file_name, lambda text: [])
        notes.append(f"Names and dates across the document not listed ({error}).")

    reading = interpret_question(question, history, card, caller, server_url)
    standalone = reading["question"]

    if reading["term"] and (reading["intent"] == "count" or COUNT_PATTERN.search(question)):
        return count_answer(reading["term"], load_units(corpus_directory), file_name)

    if reading["intent"] == "small_talk" and not REQUEST_WORDS.search(question):
        return SMALL_TALK_ANSWER, [], notes

    # Clear wording decides by the rules; anything else by the reading.
    mode = question_mode(question)

    # The rules also take "summary" in a report's name for a request ("How many
    # active financial deals are listed in the daily summary of risk data?").
    # In a mailbox an overview gives two of the four places to the openers of
    # the biggest threads, so it takes the question's words and the reading
    # step together (Experiment 60).
    if mailbox_card and mode == "overview" and reading["interpreted"] and reading["intent"] == "specific":
        mode = "search"

    # A summary request needs nothing resolved, and rewrites such as "what
    # is the main purpose?" asked for less, so it is answered as typed.
    if mode == "overview":
        standalone = question

    if reading["interpreted"] and not same_question(question, standalone):
        notes.append(f"Understood as: {standalone}")

    if mode == "search":
        mode = {
            "overview": "overview",
            "people": "people",
            "role": "people",
        }.get(reading["intent"], "search")

        # In a mailbox, an overview shows the openers of the biggest threads
        # first. The reading step called precise questions overviews (45 of the
        # 102 earlier mail questions whose words did not), and two of the four
        # places went to unrelated threads (Experiment 60), so the reading step
        # alone does not make a mailbox question an overview.
        if mailbox_card and mode == "overview":
            mode = "search"

    timeline = bool(TIMELINE_ASKED.search(question))

    # A document's timeline reads the passages that give dates.
    if timeline and not mailbox_card:
        mode = "timeline"

    role = (
        reading["intent"] == "role"
        or asks_about_role(question)
        or asks_about_role(standalone)
    )

    search_query = reading["search"]

    # The reading step often leaves "he" or "his" unresolved (Experiments 39
    # and 41), so a follow-up that names no one is searched and answered with
    # the previous question and the start of its answer.
    if history and PERSON_PRONOUN.search(standalone):
        earlier = history[-1]
        earlier_answer = " ".join(re.sub(r"\[Source \d+\]", "", str(earlier.get("answer", ""))).split())

        if len(earlier_answer) > HISTORY_ANSWER_CHARACTERS:
            earlier_answer = earlier_answer[:HISTORY_ANSWER_CHARACTERS].rsplit(" ", 1)[0] + " ..."

        search_query = f"{search_query} {earlier.get('question', '')} {earlier_answer}"
        standalone = (
            f"{standalone}\n(This follows the earlier question “{earlier.get('question', '')}”, "
            f"which was answered: “{earlier_answer}”)"
        )
        notes.append("Read with the previous question, which it refers back to.")

    if mailbox_card:
        from src.rag.mailbox import message_passages

        passages = message_passages(mode, search_query, corpus_directory, search, card, question=question)

    else:
        passages = select_passages(mode, search_query, chunks, search)

    if timeline:
        hint = TIMELINE_HINT
    elif role:
        hint = ROLE_HINT
    elif mode == "people":
        hint = NAMES_HINT
    elif mailbox_card and mode == "overview":
        hint = MAILBOX_OVERVIEW_HINT
    else:
        hint = None

    if mailbox_card:
        hint = f"{hint}\n\n{MAILBOX_READING_HINT}" if hint else MAILBOX_READING_HINT

    # Overview and people passages already start with the opening.
    passages.append(card_passage(card, opening=mode == "search"))

    passages, shortened = fit_to_window(passages, lambda chosen: build_messages(standalone, chosen, hint), server_url, ANSWER_TOKENS)

    if shortened:
        notes.append(shortened)

    answer = caller(
        build_messages(
            standalone,
            passages,
            hint,
        ),
        server_url=server_url,
        maximum_tokens=ANSWER_TOKENS,
    ).strip()

    # Asked for a timeline of a court opinion, the model once wrote "1928,
    # 1942, 1967, 1967, ..." until it was stopped (Experiment 54); such an
    # answer is not shown as one.
    if repeats_itself(answer):
        notes.append("The model's answer repeated the same words over and over, so it was set aside.")

        return REPEATED_ANSWER, passages, notes

    embedder = embedder or search_embedder()
    answer, unknown = fix_unknown_citations(answer, passages, embedder)

    if unknown:
        notes.append(
            "The answer cited "
            + ", ".join(f"Source {number}" for number in unknown)
            + f", but only {len(passages)} passages were given; that citation was removed, and the sentence cited again where a passage was close."
        )

    answer, matched = attribute_citations(
        answer,
        passages,
        embedder,
    )

    if matched:
        notes.append(MATCHED_NOTE)

    if timeline:
        events, tidied = tidy_timeline(timeline_events(answer), passages)

        if len(events) >= 2:
            answer = timeline_answer(events, answer)
            notes.append(
                "The timeline was read from the passages by the language model; check each event in its source."
                + (f" {tidied}" if tidied else "")
            )

            for event in events:
                event["found"] = "no" if event["check"] else "yes"

            if extras is not None:
                extras["timeline"] = events
                extras["table"] = {
                    "title": f"Timeline of {file_name}",
                    "columns": ["Date", "What happened", "Source", "Date found in the source"],
                    "keys": ["time", "said", "source", "found"],
                    "rows": events,
                }

    return answer, passages, notes
