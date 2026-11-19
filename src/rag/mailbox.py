"""Questions about an Outlook mailbox (PST), one message at a time.

The PST reader (src/ingestion/emails/pst_ingest) writes one record per
message. Here those records become the file's corpus for the question page:

- every passage is labelled with its message, e.g. "Message 12: from
  Centilli, James to Harris Steven, 29 Oct 2001, “FW: Sun Devil Mtg.”",
  so a citation points at an e-mail, not at "Block 7";
- messages are numbered in time order, and each says which thread it is
  in. Real mailboxes almost never keep reply headers (1 of 2,782 public
  messages did, Experiment 38), so threads are rebuilt from Outlook's
  conversation topic, or from the subject without "RE:" and "FW:";
- a date of 1 January 1980 is a placeholder for a missing date (145 of
  2,175 items in one public mailbox), and is shown as "date not recorded";
- a mailbox card (period, folders, main senders and recipients, biggest
  threads) goes with every question, as the document card does for a
  document;
- "how many e-mails did X send?" is counted from the headers, by code.
"""

import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.rag.timelines import MONTH_NAMES, MONTHS


CARD_VERSION = 6
# The corpus format: 2 added attachment text (src/ingestion/emails/attachment_text), 3 image attachments,
# 4 descriptions of image attachments by the vision model, 5 table rows with their headings.
MAILBOX_VERSION = 7
CARD_FILE = "mailbox.json"

SUBJECT_CHARACTERS = 70
TOP_PEOPLE = 10
TOP_THREADS = 8
SUBJECT_WORDS = 12
TOPIC_TERMS = 12
MESSAGES_LISTED = 8

REPLY_PREFIX = re.compile(r"^\s*((re|fw|fwd|tr)\s*(\[\d+\])?\s*:\s*)+", re.IGNORECASE)

MESSAGE_WORDS = r"(?:e-?mails?|messages?|mails?)"

# "How many e-mails did X send?", "how many messages are from X", "... to X".
SENT_BY = [
    re.compile(rf"\bhow many {MESSAGE_WORDS} (?:did|does|has|have) (.+?) (?:send|sent|write|wrote|written)\b", re.IGNORECASE),
    re.compile(rf"\bhow many {MESSAGE_WORDS} (?:are |were |came )?(?:sent )?(?:from|by) (.+?)[?.!]*$", re.IGNORECASE),
]
SENT_TO = [
    re.compile(rf"\bhow many {MESSAGE_WORDS} (?:did|does|has|have) (.+?) (?:receive|received|get|got)\b", re.IGNORECASE),
    re.compile(rf"\bhow many {MESSAGE_WORDS} (?:are |were )?(?:sent )?to (.+?)[?.!]*$", re.IGNORECASE),
]


def is_placeholder(
    date: str | None,
) -> bool:
    """Whether a stored date is the 1980 stand-in for a missing one.

    Stored as midnight UTC, it reads as 31 December 1979 in a time zone
    west of Greenwich, so anything before 2 January 1980 counts.
    """

    return not date or str(date)[:10] < "1980-01-02"


def message_date(
    email: dict[str, object],
) -> str | None:
    """The date to show: as sent, in the sender's time, else when received."""

    for key in ("sent_time", "submitted_time_utc", "received_time_utc"):
        value = email.get(key)

        if value and not is_placeholder(str(value)):
            return str(value)

    return None


def time_order(
    email: dict[str, object],
) -> str | None:
    """A UTC time to sort by, or None for a message without a real date."""

    for key in ("received_time_utc", "submitted_time_utc"):
        value = email.get(key)

        if value and not is_placeholder(str(value)):
            return str(value)

    return message_date(email)


def short_date(
    date: str | None,
) -> str:
    """'29 Oct 2001', or that the date was not recorded."""

    if not date:
        return "date not recorded"

    try:
        return datetime.fromisoformat(date).strftime("%d %b %Y").lstrip("0")

    except ValueError:
        return date[:10]


def person(
    entry: dict[str, object] | None,
) -> str:
    """A name, or the address when there is no name."""

    if not entry:
        return "unknown"

    name = " ".join(str(entry.get("name") or "").split())

    return name or str(entry.get("email") or "unknown")


def thread_key(
    email: dict[str, object],
) -> str:
    """Messages of one conversation share this: the topic without RE: and FW:."""

    topic = email.get("conversation_topic") or email.get("subject") or ""

    return " ".join(REPLY_PREFIX.sub("", str(topic)).lower().split())


def message_label(
    number: int,
    email: dict[str, object],
) -> str:
    """'Message 12: from X to Y, 29 Oct 2001, “subject”'."""

    recipients = [person(entry) for entry in email.get("to") or []]
    to = recipients[0] + (f" and {len(recipients) - 1} more" if len(recipients) > 1 else "") if recipients else "no recipient listed"
    subject = " ".join(str(email.get("subject") or "").split()) or "no subject"

    if len(subject) > SUBJECT_CHARACTERS:
        subject = subject[:SUBJECT_CHARACTERS].rsplit(" ", 1)[0] + " ..."

    return f"Message {number}: from {person(email.get('sender'))} to {to}, {short_date(message_date(email))}, “{subject}”"


def load_email_records(
    records_directory: Path,
) -> list[dict[str, object]]:
    """Every message record the PST reader wrote, in any folder."""

    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(records_directory).rglob("*.email.json"))
    ]


def prepare_mailbox(
    records_directory: Path,
    corpus_directory: Path,
    file_name: str,
) -> dict[str, object]:
    """Write one corpus record per message, labelled and threaded; return the mailbox card."""

    records = load_email_records(records_directory)

    # Time order; messages without a real date go last.
    records.sort(key=lambda record: (time_order(record["email"]) is None, time_order(record["email"]) or ""))

    threads = Counter(thread_key(record["email"]) for record in records)
    position = Counter()

    corpus_directory = Path(corpus_directory)
    corpus_directory.mkdir(parents=True, exist_ok=True)

    for number, record in enumerate(records, start=1):
        email = record["email"]
        key = thread_key(email)
        position[key] += 1
        label = message_label(number, email)

        notes = [f"Folder: {email.get('folder') or 'unknown'}"]

        if threads[key] > 1:
            notes.append(f"Thread: {key or 'no subject'} (message {position[key]} of {threads[key]} in this mailbox)")

        if message_date(email) is None:
            notes.append("Date: not recorded (the mailbox stores a placeholder, 1 January 1980)")

        attachment_texts = record.get("attachment_texts") or []

        if attachment_texts:
            notes.append(
                "Attachments: "
                + ", ".join(
                    f"{entry['name']} (text read)" if entry.get("status") == "read" else f"{entry['name']} (not read: {entry.get('reason')})"
                    for entry in attachment_texts
                )
            )

        elif record.get("attachments"):
            notes.append("Attachments: " + ", ".join(str(item.get("name") or item.get("file_name") or "unnamed") for item in record["attachments"]))

        blocks = []

        for block in record.get("blocks") or []:
            text = block.get("normalized_text") or block.get("raw_text") or ""

            if block.get("block_type") == "email_header":
                text = text.rstrip() + "\n" + "\n".join(notes)

            blocks.append({**block, "normalized_text": text, "location_label": label})

        # Each read attachment's text follows the message, labelled with its name (and page).
        next_number = max((int(block.get("block_number") or 0) for block in blocks), default=0)

        for entry in attachment_texts:
            for part in entry.get("parts") or []:
                next_number += 1
                where = f"{label} · attachment “{entry['name']}”" + (f", {part['label']}" if part.get("label") else "")
                blocks.append(
                    {
                        "block_number": next_number,
                        "block_type": "attachment",
                        "attachment_name": entry["name"],
                        "normalized_text": part["text"],
                        "location_label": where,
                    }
                )

        message = {
            **record,
            "blocks": blocks,
            "message_number": number,
            "message_label": label,
            "thread": key,
            "thread_size": threads[key],
        }

        (corpus_directory / f"message_{number:05d}.json").write_text(
            json.dumps(message, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return build_mailbox_card(records, file_name)


ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
SENT_FOLDER = re.compile(r"^'?sent( items| mail)?$", re.IGNORECASE)
OWNER_SHARE = 0.3


def is_sent_folder(
    email: dict[str, object],
) -> bool:
    return bool(SENT_FOLDER.match(str(email.get("folder") or "").rsplit("/", 1)[-1].strip()))


def mailbox_owner(
    records: list[dict[str, object]],
    file_name: str,
) -> dict[str, object]:
    """Whose mailbox it most likely is, from what, and how its own sent mail names the sender.

    In order: an address in the file's name (Outlook names offline files
    after their account); else the person who receives at least 30% of the
    messages with recipients outside the sent folders; else the sender of
    the sent folders. Nothing is claimed when none of these holds
    (Experiment 49: asked who "the suspect" wrote to, the model named the
    suspect, since nothing said whose mailbox it was).
    """

    received = Counter()
    sent_as = Counter()
    with_recipients = 0

    for record in records:
        email = record["email"]

        if is_sent_folder(email):
            sent_as[person(email.get("sender"))] += 1
            continue

        entries = [person(entry) for entry in email.get("to") or []]

        if entries:
            with_recipients += 1
            received.update(set(entries))

    sent_as.pop("unknown", None)
    received.pop("unknown", None)
    # The address in an offline file's name, without the file's extension (.ost, .pst).
    found = ADDRESS.search(Path(file_name).stem)

    if found:
        owner, evidence = found.group(0), "the file's name"

    elif received and received.most_common(1)[0][1] >= OWNER_SHARE * with_recipients:
        owner, count = received.most_common(1)[0]
        evidence = f"it receives {count} of the {with_recipients} messages with recipients outside the sent folders"

    elif sent_as:
        owner, evidence = sent_as.most_common(1)[0][0], "the sender of the sent folders"

    else:
        return {"owner": None, "evidence": None, "sent_as": []}

    return {"owner": owner, "evidence": evidence, "sent_as": [name for name, _ in sent_as.most_common(3)]}


def owner_sentence(
    owner: dict[str, object],
) -> str:
    if not owner.get("owner"):
        return ""

    sentence = f"The mailbox most likely belongs to {owner['owner']} (from {owner['evidence']})"

    if owner.get("sent_as"):
        sentence += "; in its sent folders the sender appears as " + ", ".join(f"“{name}”" for name in owner["sent_as"])

    return sentence + ". "


def build_mailbox_card(
    records: list[dict[str, object]],
    file_name: str,
) -> dict[str, object]:
    """What the mailbox holds: its period, folders, main correspondents and threads."""

    dates = sorted(date for date in (time_order(record["email"]) for record in records) if date)
    senders = Counter(person(record["email"].get("sender")) for record in records)
    recipients = Counter(person(entry) for record in records for entry in record["email"].get("to") or [])

    # Items with no sender (calendar entries, notes) are not one big sender
    # called "unknown" (Experiment 41).
    no_sender = senders.pop("unknown", 0)
    recipients.pop("unknown", None)
    folders = Counter(str(record["email"].get("folder") or "unknown").rsplit("/", 1)[-1] for record in records)
    threads = Counter(thread_key(record["email"]) for record in records)
    attachments = sum(len(record.get("attachments") or []) for record in records)
    attachments_read = sum(entry.get("status") == "read" for record in records for entry in record.get("attachment_texts") or [])
    placeholders = sum(message_date(record["email"]) is None for record in records)

    # A series of calendar entries or notes with no sender is not a
    # conversation: in one mailbox the "biggest threads" were 88 copies of a
    # weekly meeting entry and 66 of another (Experiment 60).
    unsent = Counter(thread_key(record["email"]) for record in records if person(record["email"].get("sender")) == "unknown")
    biggest = [(key, count) for key, count in threads.most_common() if count > 1 and key and 2 * unsent[key] < count][:TOP_THREADS]
    topics = topic_terms(records)
    owner = mailbox_owner(records, file_name)

    # What the mailbox is about: words in many threads' subjects.
    subject_words = Counter(
        word
        for key in threads
        for word in set(re.findall(r"[a-z][a-z0-9'-]{2,}", key))
        if word not in STOP_WORDS
    )
    common_subject_words = [(word, count) for word, count in subject_words.most_common(SUBJECT_WORDS) if count > 1]

    def listed(
        counter: Counter,
    ) -> str:
        return "; ".join(f"{name} ({count})" for name, count in counter.most_common(TOP_PEOPLE)) or "none"

    period = f"from {short_date(dates[0])} to {short_date(dates[-1])}" if dates else "with no recorded dates"
    passage = (
        f"{file_name}, an Outlook mailbox of {len(records)} messages {period}"
        + (f" ({placeholders} more have no recorded date)" if placeholders else "")
        + f", with {attachments} attachments"
        + (f" ({attachments_read} read for their text)" if attachments_read else "")
        + ". "
        + owner_sentence(owner)
        + f"Folders: {listed(folders)}. "
        f"Main senders, with messages sent: {listed(senders)}. "
        + (f"{no_sender} items have no sender recorded (calendar entries and notes often have none). " if no_sender else "")
        + "Names and terms used in the most messages: "
        + ("; ".join(f"{term} ({count})" for term, count in topics) or "none")
        + ". "
        f"Main recipients, with messages received: {listed(recipients)}. "
        "Biggest threads, with messages: "
        + ("; ".join(f"“{key}” ({count})" for key, count in biggest) or "none with more than one message")
        + ". "
        "Frequent words in subjects, with the threads using them: "
        + ("; ".join(f"{word} ({count})" for word, count in common_subject_words) or "none")
        + "."
    )

    return {
        "version": CARD_VERSION,
        "kind": "mailbox",
        "file_name": file_name,
        "size": f"{len(records)} messages",
        "messages": len(records),
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "placeholder_dates": placeholders,
        "attachments": attachments,
        "attachments_read": attachments_read,
        "folders": dict(folders.most_common()),
        "senders": dict(senders.most_common(TOP_PEOPLE)),
        "recipients": dict(recipients.most_common(TOP_PEOPLE)),
        "threads": dict(biggest),
        "no_sender": no_sender,
        "topic_terms": dict(topics),
        "owner": owner,
        "subject_words": dict(common_subject_words),
        # The document card's fields, so the question reader can use it as one.
        "opening": "",
        "names": [{"name": name, "kind": "person", "where": [f"sent {count}"]} for name, count in senders.most_common(TOP_PEOPLE)],
        "cases": [],
        "dates": [],
        "passage": passage,
    }


# What a mailbox is about: capitalised names and acronyms (organisations,
# projects, legal terms) counted by the messages using them. A capitalised
# word counts only after a lowercase word or a comma, not at the start of a
# sentence. People's names (from the headers), dates and the words of
# e-mail, web pages and signatures are left out.
TOPIC_TERM = re.compile(r"(?<=[a-z,;] )([A-Z][A-Za-z0-9&-]{2,})|\b([A-Z]{2,6})\b")
NOT_TOPICS = frozenset(
    "january february march april may june july august september october november december jan feb mar apr jun jul "
    "aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday mon tue wed thu fri sat sun "
    "from sent subject original message thanks thank regards please cc re fw fwd am pm hi dear best cordially attached "
    "i'm i'll i've we're you're it's we'll let's ok yes http https www com cst cdt est pst edt "
    "click image internet url copyright web online email inc company new use time day questions note fyi now order "
    "one street suite phone fax senior specialist department forgot category area office".split()
)


def topic_terms(
    records: list[dict[str, object]],
) -> list[tuple[str, int]]:
    """The names and acronyms used in the most messages, with how many messages use each."""

    boilerplate = boilerplate_blocks(records)
    names = set()

    for record in records:
        email = record["email"]

        for entry in [email.get("sender")] + list(email.get("to") or []) + list(email.get("cc") or []):
            if entry:
                names |= name_words(entry)

    counts = Counter()

    for record in records:
        text = " ".join(
            block_text(block)
            for block in record.get("blocks") or []
            if block.get("block_type") == "email_body"
            and block_text(block) not in boilerplate
            and not QUOTED_HEADER.match(block_text(block))
        )
        found = {first or second for first, second in TOPIC_TERM.findall(text)}
        counts.update(
            term
            for term in found
            if term.lower() not in STOP_WORDS and term.lower() not in NOT_TOPICS and term.lower() not in names and not term.endswith("-")
        )

    return [(term, count) for term, count in counts.most_common(TOPIC_TERMS) if count >= 3]


def current_card(
    card_path: Path,
    records_directory: Path,
    file_name: str,
) -> dict[str, object]:
    """The saved mailbox card, rebuilt from the records if an older version made it."""

    card = json.loads(Path(card_path).read_text(encoding="utf-8"))

    if card.get("version") != CARD_VERSION:
        card = build_mailbox_card(load_email_records(records_directory), file_name)
        Path(card_path).write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

    return card


def name_words(
    entry: dict[str, object],
) -> set[str]:
    """The words of a header entry: its name and the part of its address before @."""

    local = str(entry.get("email") or "").split("@", 1)[0]
    text = f"{entry.get('name') or ''} {local}".lower()

    return {word for word in re.split(r"[^a-z0-9]+", text) if len(word) > 1}


def match_strength(
    entry: dict[str, object] | None,
    wanted: str,
) -> str | None:
    """'full', 'part' or None: how a header entry matches the person asked about.

    'full': every word asked about is in the entry ("Alice Smith" matches
    "Smith, Alice <alice.smith@...>"). 'part': the entry holds only some of
    them, such as "harris" for "Steven Harris" (how one mailbox stores its
    owner) or "stephanie" for "Stephanie Panus". A part match may be the
    same person or not, so counts keep the two apart (Experiment 41).
    """

    if not entry:
        return None

    have = name_words(entry)
    asked = {word for word in re.split(r"[^a-z0-9]+", wanted.lower()) if len(word) > 1}

    if not asked or not have:
        return None

    def covered(
        words: set[str],
        among: set[str],
    ) -> bool:
        # "Kim" stands for "Kimberly" and "Steve" for "Steven": a short form of 3+ letters counts.
        return all(
            any(word == other or (min(len(word), len(other)) >= 3 and (word.startswith(other) or other.startswith(word))) for other in among)
            for word in words
        )

    if covered(asked, have):
        return "full"

    if covered(have, asked):
        return "part"

    return None


def matches_person(
    entry: dict[str, object] | None,
    wanted: str,
) -> bool:
    """Whether a header entry may be the person asked about, fully or in part."""

    return match_strength(entry, wanted) is not None


MENTIONS = re.compile(
    rf"\bhow many {MESSAGE_WORDS} (?:mention|mentions|contain|contains|refer to|talk about|are about|say) (.+?)[?.!]*$",
    re.IGNORECASE,
)


def mention_term(
    question: str,
) -> str | None:
    """The term in 'how many messages mention X?', else None."""

    match = MENTIONS.search(question)

    if not match:
        return None

    term = re.sub(r"^(the|a|an) ", "", match.group(1).strip(" ?.!,;:\"'“”"), flags=re.IGNORECASE)

    return term if term and len(term.split()) <= 4 else None


def count_question(
    question: str,
) -> tuple[str, str] | None:
    """('sender' or 'recipient', name) for a counting question about messages, else None."""

    for field, patterns in (("sender", SENT_BY), ("recipient", SENT_TO)):
        for pattern in patterns:
            match = pattern.search(question)

            if match:
                name = match.group(1).strip(" ?.!,;:\"'“”")
                name = re.sub(r"^(the|a|an) ", "", name, flags=re.IGNORECASE)

                if name and len(name.split()) <= 4:
                    return field, name

    return None


def count_messages(
    question: str,
    corpus_directory: Path,
    file_name: str,
) -> tuple[str, list[dict[str, object]], list[str]] | None:
    """Count messages from or to a person, from the headers; None if not such a question."""

    asked = count_question(question)

    if asked is None:
        return None

    field, name = asked
    messages = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(corpus_directory).glob("message_*.json"))]

    def entries(
        message: dict[str, object],
    ) -> list[dict[str, object]]:
        email = message["email"]

        if field == "sender":
            return [email.get("sender")] if email.get("sender") else []

        return (email.get("to") or []) + (email.get("cc") or [])

    # Each message counts once, by its best match: the full name, else part of it.
    full, part = [], []
    forms = {"full": Counter(), "part": Counter()}

    for message in messages:
        strengths = {entry_key(entry): match_strength(entry, name) for entry in entries(message)}
        best = "full" if "full" in strengths.values() else "part" if "part" in strengths.values() else None

        if best is None:
            continue

        (full if best == "full" else part).append(message)

        # Which header forms were counted, so a wrong match can be seen.
        for form, strength in strengths.items():
            if strength == best:
                forms[best][form] += 1

    def listed_forms(
        counter: Counter,
    ) -> str:
        return "; ".join(f"{form} ({count})" for form, count in counter.most_common(6))

    notes = ["Counted by code from the message headers, not by the language model."]

    if forms["full"]:
        notes.append(f"With the full name: {listed_forms(forms['full'])}.")

    if forms["part"]:
        notes.append(f"With only part of the name, which may or may not be the same person: {listed_forms(forms['part'])}.")

    if not full and not part:
        return (
            f"No message in {file_name} was {'sent by' if field == 'sender' else 'sent to'} “{name}”. "
            f"All {len(messages)} messages were checked.",
            [],
            notes,
        )

    # Sources: the full matches first, and at least two part matches when there are some.
    shown_full = full[: MESSAGES_LISTED - min(2, len(part))]
    shown_part = part[: MESSAGES_LISTED - len(shown_full)]
    passages = [
        {"evidence": " ".join(str(message["blocks"][0]["normalized_text"]).split())[:400], "location_label": message["message_label"]}
        for message in shown_full + shown_part
    ]

    def cited(
        start: int,
        shown: int,
        total: int,
    ) -> str:
        sources = ", ".join(f"[Source {number}]" for number in range(start, start + shown))
        return sources + (f", and {total - shown} more" if total > shown else "")

    verb = "sent" if field == "sender" else "received (as To or Cc)"
    by = "sent by" if field == "sender" else "sent to"
    parts = "; ".join(f"“{form}” ({count})" for form, count in forms["part"].most_common(4))

    if full:
        answer = (
            f"“{name}” {verb} {len(full)} of the {len(messages)} messages in {file_name}, "
            f"with the name in full: {cited(1, len(shown_full), len(full))}."
        )

        if part:
            answer += (
                f" {len(part)} more {'was' if len(part) == 1 else 'were'} {by} only part of the name, {parts}, which may or may not be "
                f"the same person: {cited(len(shown_full) + 1, len(shown_part), len(part))}."
            )

    else:
        answer = (
            f"No header in {file_name} gives “{name}” in full. {len(part)} of the {len(messages)} messages {'was' if len(part) == 1 else 'were'} "
            f"{by} only part of the name, {parts}, which may be the same person: {cited(1, len(shown_part), len(part))}."
        )

    return answer, passages, notes


# "List the e-mails between X and Y", "which messages are in the Deleted
# Items folder": questions about the headers, answered by code like counts
# (Experiment 49: four messages shown to the model cannot list eleven).
# Plural only: "which e-mail program" or "show the e-mail address" is not a
# request for a list (Experiment 50's development check).
MESSAGES_PLURAL = r"(?:e-?mails|messages|mails)"
LIST_START = re.compile(rf"^\s*(?:please\s+)?(?:list|show(?: me)?|give me)\b.*\b{MESSAGES_PLURAL}\b", re.IGNORECASE)
LIST_WHICH = re.compile(rf"\bwhich (?:of [^?]*?)?{MESSAGES_PLURAL}\b", re.IGNORECASE)
FOLDER_ASKED = re.compile(r"\bin (?:the |his |her |their )?[\"'“]?([A-Za-z][A-Za-z' ]{1,40}?)[\"'”]? folder\b", re.IGNORECASE)
BETWEEN = re.compile(r"\bbetween (.+?) and (.+?)(?:,| with\b| in\b| from\b| on\b|[?.!]|$)", re.IGNORECASE)
FROM_PERSON = re.compile(rf"\b{MESSAGE_WORDS} (?:sent )?(?:from|by) (.+?)(?:,| with\b| in\b| to\b| on\b|[?.!]|$)", re.IGNORECASE)
TO_PERSON = re.compile(rf"\b{MESSAGE_WORDS} (?:sent )?to (.+?)(?:,| with\b| in\b| from\b| on\b|[?.!]|$)", re.IGNORECASE)
CONTENT_WORDS = re.compile(r"\b(mention|mentions|mentioned|about|contain|contains|say|says|said|discuss|discusses|talk)\b", re.IGNORECASE)
OWNER_WORDS = re.compile(r"^(?:the )?(?:suspect|owner|mailbox owner|user|account holder|him|her|he|she)$", re.IGNORECASE)
LISTED_IN_ANSWER = 30


def parse_filters(
    question: str,
) -> dict[str, object]:
    """The folder and people a question names: "in the Deleted Items folder", "between A and B", "from X", "to X"."""

    request = {}
    folder = FOLDER_ASKED.search(question)

    if folder:
        request["folder"] = folder.group(1).strip()

    between = BETWEEN.search(question)

    if between:
        request["between"] = [between.group(1).strip(" \"'“”"), between.group(2).strip(" \"'“”")]

    else:
        sender = FROM_PERSON.search(question)
        recipient = TO_PERSON.search(question)

        if sender:
            request["sender"] = sender.group(1).strip(" \"'“”")

        if recipient:
            request["recipient"] = recipient.group(1).strip(" \"'“”")

    return request


def list_request(
    question: str,
) -> dict[str, object] | None:
    """The filters of a listing question (folder, people), or None if it is not one."""

    if not (LIST_START.search(question) or LIST_WHICH.search(question)):
        return None

    # "Which e-mails mention X?" is about what messages say, not their headers.
    if CONTENT_WORDS.search(question):
        return None

    return parse_filters(question)


# "A timeline of the discussion between A and B", "the chronology of the
# messages from X": answered by code from the headers, with each sender's
# own first words, so it shows what was said when.
TIMELINE_WORDS = re.compile(
    r"\b(?:time ?line|chronolog\w*|sequence of (?:events|messages|e-?mails)|in (?:chronological|time) order|what happened when)\b",
    re.IGNORECASE,
)
WITH_PERSON = re.compile(r"\b(?:conversation|discussion|exchange|correspondence|messages|e-?mails)s? with (.+?)(?:,| in\b| from\b|[?.!]|$)", re.IGNORECASE)
TIMELINE_ASKED = re.compile(r"\b(?:give|make|create|build|show|draw|produce|generate|provide|prepare|put|export|need|want)\b", re.IGNORECASE)
MESSAGE_SUBJECT = re.compile(r"\b(?:e-?mails?|messages?|mails?|mailbox|discussions?|conversations?|exchanges?|correspondence|communications?|threads?)\b", re.IGNORECASE)
OWN_WORDS = 30


def timeline_request(
    question: str,
) -> dict[str, object] | None:
    """The filters of a timeline question, or None if it is not one.

    "What is the timeline for the pipeline repairs?" asks what a message
    says, so it goes to the model; a timeline is built when one is asked
    for, or when the question is about messages or people.
    """

    if not TIMELINE_WORDS.search(question):
        return None

    request = parse_filters(question)

    if not (request or TIMELINE_ASKED.search(question) or MESSAGE_SUBJECT.search(question) or WITH_PERSON.search(question)):
        return None

    if not request.get("between"):
        partner = WITH_PERSON.search(question)

        if partner:
            request["between"] = ["the owner", partner.group(1).strip(" \"'“”")]

    return request


def precise_time(
    email: dict[str, object],
) -> str:
    """'23 Mar 2015 17:29 UTC', or that the date was not recorded."""

    when = time_order(email)

    if not when:
        return "date not recorded"

    try:
        moment = datetime.fromisoformat(when)

        return moment.strftime("%d %b %Y %H:%M").lstrip("0") + (" UTC" if moment.utcoffset() is not None and moment.utcoffset().total_seconds() == 0 else "")

    except ValueError:
        return when[:16]


# Where a reply starts quoting: "-----Original Message-----", Outlook's
# inline "From: X Sent: ... To: ...", or "On ... X wrote:".
QUOTE_START = re.compile(
    r"-{2,}\s*(?:Original Message|Forwarded by)|"
    r"\bFrom:\s*(?P<sender>[^:]{1,120}?)\s+Sent:\s*(?P<sent>[^:]{4,60}?\d{1,2}:\d{2}(?:\s*[AP]M)?)|"
    r"\bOn\s+(?P<on>[^:]{4,60}?),\s*(?P<writer>[^,:]{1,80}?)\s+wrote:",
    re.IGNORECASE,
)


def own_words(
    message: dict[str, object],
    words: int = OWN_WORDS,
) -> tuple[str, str]:
    """(the start of what the sender wrote, whose earlier message it quotes, if any).

    A reply's own words stop where the quoted earlier message starts, so
    a timeline shows who said what (Experiment 53).
    """

    kept = []
    quoted = ""

    for block in message["blocks"]:
        if block.get("block_type") != "email_body":
            continue

        text = block_text(block)
        found = QUOTE_START.search(text)

        if found:
            kept.append(text[: found.start()])

            if found.group("sender"):
                quoted = f"{found.group('sender').strip()}, sent {found.group('sent').strip()}"

            elif found.group("writer"):
                quoted = f"{found.group('writer').strip()}, on {found.group('on').strip()}"

            break

        kept.append(text)

        if sum(len(part.split()) for part in kept) >= words:
            break

    all_words = " ".join(kept).split()
    said = " ".join(all_words[:words])

    return said + (" …" if len(all_words) > words else ""), quoted


def select_messages(
    request: dict[str, object],
    messages: list[dict[str, object]],
    card: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]], Counter]:
    """(full matches, partial matches, partial forms) for a request's folder and people, in time order.

    As with counts (Decision 46), a message where a person matches only in
    part ("harris" for the owner Steven Harris, "spy" for Spy Conspirator)
    is kept apart, with the forms found, not merged in or left out
    (Experiment 51).
    """

    owner = card.get("owner") or {}
    owner_forms = [form for form in [owner.get("owner")] + list(owner.get("sent_as") or []) if form]
    rank = {"full": 2, "part": 1, None: 0}

    def strength(entry, wanted: str) -> str | None:
        if not entry:
            return None

        if OWNER_WORDS.match(wanted.strip()):
            if any(match_strength(entry, form) == "full" or entry_key(entry).lower() == form.lower() for form in owner_forms):
                return "full"

            return "part" if any(match_strength(entry, form) == "part" for form in owner_forms) else None

        return match_strength(entry, wanted)

    def involved(email, wanted: str, role: str) -> tuple[str | None, list[str]]:
        entries = [email.get("sender")] if role == "sender" else list(email.get("to") or []) + list(email.get("cc") or [])
        found = [(strength(entry, wanted), entry) for entry in entries if entry]
        best = max((value for value, _ in found), key=lambda value: rank[value], default=None)
        partial = [entry_key(entry) for value, entry in found if value == "part"] if best == "part" else []

        return best, partial

    def weakest(*results) -> tuple[str | None, list[str]]:
        values = [value for value, _ in results]

        if None in values:
            return None, []

        return ("part" if "part" in values else "full"), [form for _, forms in results for form in forms]

    def kept(message) -> tuple[str | None, list[str]]:
        email = message["email"]

        if "folder" in request:
            name = str(email.get("folder") or "").rsplit("/", 1)[-1].strip().lower()

            if name != str(request["folder"]).lower():
                return None, []

        result = ("full", [])

        if "between" in request:
            first, second = request["between"]
            options = [
                weakest(involved(email, first, "sender"), involved(email, second, "recipient")),
                weakest(involved(email, second, "sender"), involved(email, first, "recipient")),
            ]
            result = weakest(result, max(options, key=lambda option: rank[option[0]]))

        if "sender" in request:
            result = weakest(result, involved(email, request["sender"], "sender"))

        if "recipient" in request:
            result = weakest(result, involved(email, request["recipient"], "recipient"))

        return result

    full, part = [], []
    forms = Counter()

    for message in messages:
        value, partial = kept(message)

        if value == "full":
            full.append(message)

        elif value == "part":
            part.append(message)
            forms.update(set(partial))

    def in_time(found):
        return sorted(found, key=lambda message: (time_order(message["email"]) is None, time_order(message["email"]) or ""))

    return in_time(full), in_time(part), forms


def describe_request(
    request: dict[str, object],
) -> str:
    described = []

    if "folder" in request:
        described.append(f"in the folder “{request['folder']}”")

    if "between" in request:
        described.append(f"between “{request['between'][0]}” and “{request['between'][1]}”")

    if "sender" in request:
        described.append(f"sent by “{request['sender']}”")

    if "recipient" in request:
        described.append(f"sent to “{request['recipient']}”")

    return " " + " ".join(described) if described else ""


def request_notes(
    request: dict[str, object],
    card: dict[str, object],
    forms: Counter,
    how: str,
) -> list[str]:
    owner = card.get("owner") or {}
    notes = [f"{how} by code from the message headers, not by the language model."]
    named = list(request.get("between") or []) + [request.get("sender", ""), request.get("recipient", "")]

    if any(OWNER_WORDS.match(value.strip()) for value in named if value):
        notes.append(f"“The suspect” or “the owner” was read as the mailbox's most likely owner: {owner.get('owner')} (from {owner.get('evidence')}).")

    if forms:
        notes.append("With only part of a name, which may or may not be the same person: " + "; ".join(f"{form} ({count})" for form, count in forms.most_common(6)) + ".")

    return notes


def message_row(
    message: dict[str, object],
    partial: bool,
    said: bool = False,
) -> dict[str, object]:
    """One message as a row for tables, timelines and exported files."""

    email = message["email"]
    row = {
        "message": message["message_number"],
        "time": precise_time(email),
        "time_utc": time_order(email),
        "sortable": (time_order(email) or "")[:16].replace("T", " "),
        "from": person(email.get("sender")),
        "to": ", ".join(person(entry) for entry in email.get("to") or []) or "no recipient listed",
        "subject": " ".join(str(email.get("subject") or "").split()) or "no subject",
        "folder": str(email.get("folder") or "unknown").rsplit("/", 1)[-1],
        "match": "only part of a name" if partial else "full names",
    }

    if said:
        row["said"], row["quotes"] = own_words(message)

    return row


def selection_passages(
    full: list[dict[str, object]],
    part: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Sources: the full matches first, and at least two partial ones when there are some."""

    shown_full = full[: MESSAGES_LISTED - min(2, len(part))]
    shown_part = part[: MESSAGES_LISTED - len(shown_full)]
    passages = [
        {"evidence": " ".join(str(message["blocks"][0]["normalized_text"]).split())[:400], "location_label": message["message_label"]}
        for message in shown_full + shown_part
    ]

    return passages, shown_full, shown_part


def list_messages(
    question: str,
    corpus_directory: Path,
    file_name: str,
    card: dict[str, object],
) -> tuple[str, list[dict[str, object]], list[str], dict[str, object]] | None:
    """List messages by folder and people, from the headers; None if not a listing question.

    Returns the answer, its sources, notes, and the rows as a table (for
    exported files).
    """

    request = list_request(question)

    if request is None:
        return None

    messages = load_messages(corpus_directory)
    full, part, forms = select_messages(request, messages, card)
    scope = describe_request(request)
    notes = request_notes(request, card, forms, "Listed")

    if not full and not part:
        return f"No message in {file_name}{scope} was found. All {len(messages)} messages were checked.", [], notes, {}

    passages, shown_full, shown_part = selection_passages(full, part)

    def lines(found, shown, first_source, limit):
        result = []

        for number, message in enumerate(found[:limit], start=1):
            row = message_row(message, False)
            source = f" [Source {first_source + number - 1}]" if number <= len(shown) else ""
            result.append(f"{number}. {row['time']}, from {row['from']} to {row['to']}, “{row['subject']}” ({row['folder']}){source}")

        if len(found) > limit:
            result.append(f"…and {len(found) - limit} more.")

        return result

    partial_limit = min(len(part), 10)
    found_forms = "; ".join(f"“{form}” ({count})" for form, count in forms.most_common(4))

    if full:
        answer = f"{len(full)} of the {len(messages)} messages in {file_name}{scope}, in time order:\n" + "\n".join(lines(full, shown_full, 1, LISTED_IN_ANSWER - partial_limit))

        if part:
            answer += (
                f"\n\n{len(part)} more {'was' if len(part) == 1 else 'were'} found where a name matches only in part, "
                f"{found_forms}, which may or may not be the same person:\n"
                + "\n".join(lines(part, shown_part, len(shown_full) + 1, partial_limit))
            )

    else:
        answer = (
            f"No message in {file_name}{scope} matches every name in full. {len(part)} of the {len(messages)} messages match "
            f"where a name matches only in part, {found_forms}, which may or may not be the same person:\n"
            + "\n".join(lines(part, shown_part, 1, LISTED_IN_ANSWER))
        )

    table = {
        "title": f"Messages in {file_name}{scope}",
        "columns": ["Message", "Date and time", "From", "To", "Subject", "Folder", "Names matched"],
        "keys": ["message", "sortable", "from", "to", "subject", "folder", "match"],
        "rows": [message_row(message, False) for message in full] + [message_row(message, True) for message in part],
    }

    return answer, passages, notes, {"table": table}


TIMELINE_IN_ANSWER = 25


def timeline_messages(
    question: str,
    corpus_directory: Path,
    file_name: str,
    card: dict[str, object],
) -> tuple[str, list[dict[str, object]], list[str], dict[str, object]] | None:
    """A timeline of messages (who wrote to whom, when, and what they said first); None if not a timeline question."""

    request = timeline_request(question)

    if request is None:
        return None

    messages = load_messages(corpus_directory)
    full, part, forms = select_messages(request, messages, card)
    scope = describe_request(request)
    notes = request_notes(request, card, forms, "Built")

    if not full and not part:
        return f"No message in {file_name}{scope} was found for a timeline. All {len(messages)} messages were checked.", [], notes, {}

    # One timeline, in time order; partial matches stay marked.
    partial_numbers = {message["message_number"] for message in part}
    events = sorted(full + part, key=lambda message: (time_order(message["email"]) is None, time_order(message["email"]) or ""))
    passages, shown_full, shown_part = selection_passages(full, part)
    source_of = {message["message_number"]: number for number, message in enumerate(shown_full + shown_part, start=1)}
    rows = [message_row(message, message["message_number"] in partial_numbers, said=True) for message in events]

    for row in rows:
        row["source"] = source_of.get(row["message"])

    dated = [row for row in rows if row["time_utc"]]
    span = f", from {dated[0]['time']} to {dated[-1]['time']}" if dated else ""
    lines = []

    for row in rows[:TIMELINE_IN_ANSWER]:
        source = f" [Source {row['source']}]" if row["source"] else ""
        flag = " (a name matches only in part)" if row["match"] != "full names" else ""
        said = f" — {row['said']}" if row["said"] else ""
        said += f" (quoting {row['quotes']})" if row["quotes"] else ""
        lines.append(f"{row['time']}: from {row['from']} to {row['to']}, “{row['subject']}”{said}{flag}{source}")

    if len(rows) > TIMELINE_IN_ANSWER:
        lines.append(f"…and {len(rows) - TIMELINE_IN_ANSWER} more.")

    answer = f"Timeline of {len(rows)} messages in {file_name}{scope}{span}:\n" + "\n".join(lines)
    table = {
        "title": f"Timeline of messages in {file_name}{scope}",
        "columns": ["Date and time", "From", "To", "Subject", "What the sender wrote", "Quotes a message from", "Folder", "Names matched", "Message"],
        "keys": ["sortable", "from", "to", "subject", "said", "quotes", "folder", "match", "message"],
        "rows": rows,
    }

    return answer, passages, notes, {"timeline": rows, "table": table}


def entry_key(
    entry: dict[str, object],
) -> str:
    """A header entry as shown in a count's notes: its name, else its address."""

    return " ".join(str(entry.get("name") or entry.get("email") or "").split())


# Passages for the model are whole messages, not paragraph-sized pieces:
# split into paragraphs, a reply's "-----Original Message----- From: X"
# line lands in one passage and X's words in another, and one quoted
# paragraph fills several of the five places (Experiment 39, first run).
MESSAGES_SHOWN = 4
MESSAGE_WORDS_SHOWN = 280
OPENING_WORDS = 60
OVERVIEW_WORDS = 150
OVERVIEW_THREADS = 2
MESSAGE_SEARCH_DEPTH = 30
FUSION_CONSTANT = 60
DUPLICATE_SHARE = 0.8
BOILERPLATE_SHARE = 0.3
BOILERPLATE_MINIMUM = 10

QUOTED_HEADER = re.compile(
    r"^-{2,}\s*Original Message\s*-{2,}\s*From:\s*(?P<sender>.+?)\s+Sent:\s*(?P<sent>.+?)\s+To:.*$",
    re.IGNORECASE | re.DOTALL,
)

HEADER_NOTES = ("Thread:", "Date: not recorded", "Attachments:")

STOP_WORDS = frozenset(
    "a about after again all also am an and any are as at be been before being between both but by can "
    "could did do does done each few for from had has have he her here him his how i if in into is it its "
    "just me more most my no not of on once only or other our out over own same she should so some such "
    "than that the their them then there these they this those through to too under until up very was we "
    "were what when where which while who whom why will with would you your according mailbox message "
    "messages email emails mail say said says tell".split()
)


def load_messages(
    corpus_directory: Path,
) -> list[dict[str, object]]:
    """The corpus records, in message order."""

    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(corpus_directory).glob("message_*.json"))]


def block_text(
    block: dict[str, object],
) -> str:
    return " ".join(str(block.get("normalized_text") or "").split())


def boilerplate_blocks(
    messages: list[dict[str, object]],
) -> set[str]:
    """Body paragraphs repeated across much of the mailbox: legal footers, disclaimers."""

    seen = Counter()

    for message in messages:
        seen.update({block_text(block) for block in message["blocks"] if block.get("block_type") == "email_body"})

    limit = max(BOILERPLATE_MINIMUM, BOILERPLATE_SHARE * len(messages))

    return {text for text, count in seen.items() if text and count >= limit}


def shown_text(
    block: dict[str, object],
) -> str:
    """A paragraph as shown; a quoted reply header shrinks to who wrote and when."""

    text = block_text(block)
    quoted = QUOTED_HEADER.match(text)

    if quoted:
        return f"[Earlier message from {quoted['sender'].strip()}, sent {quoted['sent'].strip()}]"

    return text


def stem(
    word: str,
) -> str:
    """'contracted' and 'contracts' both become 'contract'; 'increase', 'increasing' and 'increased' all become 'increas'.

    Without the final "e", a question's "increase" never met a paragraph's
    "increasing" (Experiment 56).
    """

    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break

    if word.endswith("e") and len(word) >= 5:
        word = word[:-1]

    return word


# Dates written differently ("March 2001", "Mar-01", "3/2001", "3/15/01",
# "2001-03-15") become the same search terms: "ym200103" for the month and
# "ymd20010315" for the day. In Experiment 52 a question about "March 2001"
# never reached the spreadsheet row labelled "Mar-01".
MONTH_WORD = rf"(?P<month>{MONTH_NAMES})\.?"
DATE_FORMS = (
    # March 15, 2001 / Mar 15 2001
    re.compile(rf"\b{MONTH_WORD}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>(?:19|20)\d\d)\b", re.IGNORECASE),
    # 15 March 2001
    re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH_WORD},?\s+(?P<year>(?:19|20)\d\d)\b", re.IGNORECASE),
    # 15-Mar-01, 15-Mar-2001
    re.compile(rf"\b(?P<day>\d{{1,2}})-{MONTH_WORD}-(?P<year>\d\d(?:\d\d)?)\b", re.IGNORECASE),
    # Mar-01, Mar '01 (spreadsheet months); "Mar 01" is left alone, it may be a day
    re.compile(rf"\b{MONTH_WORD}(?:-|\s?['’])(?P<year>\d\d)\b", re.IGNORECASE),
    # March 2001, Mar. 2001
    re.compile(rf"\b{MONTH_WORD},?\s+(?P<year>(?:19|20)\d\d)\b", re.IGNORECASE),
    # 3/15/2001, 3/15/01 (month first, as in the US mail of these mailboxes)
    re.compile(r"\b(?P<month_number>\d{1,2})/(?P<day>\d{1,2})/(?P<year>(?:19|20)?\d\d)\b"),
    # 3/2001
    re.compile(r"\b(?P<month_number>\d{1,2})/(?P<year>(?:19|20)\d\d)\b"),
    # 2001-03-15, 2001-03
    re.compile(r"\b(?P<year>(?:19|20)\d\d)-(?P<month_number>\d\d)(?:-(?P<day>\d\d))?\b"),
)


def date_terms(
    text: str,
) -> set[str]:
    """Search terms for the dates a text gives, whatever form they are written in."""

    terms = set()

    for form in DATE_FORMS:
        for found in form.finditer(text):
            parts = found.groupdict()
            month = MONTHS[parts["month"][:3].lower()] if parts.get("month") else int(parts["month_number"])
            day = int(parts["day"]) if parts.get("day") else 0
            year = int(parts["year"])

            if year < 100:
                year += 2000 if year < 50 else 1900

            # "13/2/2001" is day first.
            if month > 12 and day and day <= 12:
                month, day = day, month

            if not 1 <= month <= 12 or day > 31:
                continue

            terms.add(f"ym{year}{month:02d}")

            if day:
                terms.add(f"ymd{year}{month:02d}{day:02d}")

    return terms


def search_terms(
    text: str,
) -> list[str]:
    words = [stem(word) for word in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower()) if word not in STOP_WORDS]

    return words + sorted(date_terms(text))


def body_blocks(
    message: dict[str, object],
    boilerplate: set[str],
) -> list[dict[str, object]]:
    return [
        block
        for block in message["blocks"]
        if block.get("block_type") != "email_header" and block_text(block) and block_text(block) not in boilerplate
    ]


def keyword_ranking(
    query: str,
    messages: list[dict[str, object]],
    boilerplate: set[str],
) -> list[int]:
    """Positions of the messages that share words with the query, best first (BM25).

    The header counts too, so a name asked about finds the messages that
    person sent or received; the sender's name counts three times, so
    "according to X" finds what X wrote before what X was sent.
    """

    wanted = set(search_terms(query))

    if not wanted or not messages:
        return []

    documents = []

    for message in messages:
        header = " ".join(block_text(block) for block in message["blocks"] if block.get("block_type") == "email_header")
        body = " ".join(block_text(block) for block in body_blocks(message, boilerplate))
        sender = " ".join(name_words((message.get("email") or {}).get("sender") or {}))
        documents.append(Counter(search_terms(f"{header} {body} {sender} {sender} {sender}")))

    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths) or 1
    frequency = {term: sum(term in document for document in documents) for term in wanted}
    scores = []

    for position, document in enumerate(documents):
        score = 0.0

        for term in wanted:
            count = document.get(term, 0)

            if count:
                weight = math.log(1 + (len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += weight * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * lengths[position] / average))

        if score > 0:
            scores.append((-score, position))

    return [position for _, position in sorted(scores)]


def opening_positions(
    sizes: list[int],
) -> list[int]:
    """The first paragraphs of a message, up to OPENING_WORDS: always shown."""

    positions, words = [], 0

    for position, size in enumerate(sizes):
        if words >= OPENING_WORDS:
            break

        positions.append(position)
        words += size

    return positions


def message_window(
    message: dict[str, object],
    focus: list[int],
    boilerplate: set[str],
    words: int = MESSAGE_WORDS_SHOWN,
) -> str:
    """The message's own notes and text: its top, then the paragraphs search found.

    A reply's newest words sit at the top; the paragraph a search found
    comes with the "[Earlier message from X ...]" line above it, so the
    model can tell who wrote it.
    """

    blocks = body_blocks(message, boilerplate)
    texts = [shown_text(block) for block in blocks]
    sizes = [len(text.split()) for text in texts]
    order = opening_positions(sizes)

    # Each paragraph found comes with the line above it when that line says
    # who wrote it. Every paragraph found is placed before any paragraph
    # after one: a first paragraph's neighbour once used the room meant for
    # the second paragraph found, which was cut off before the answer
    # (Experiments 46, 49 and 56).
    found = [
        position
        for number in focus
        for position in [next((index for index, block in enumerate(blocks) if block.get("block_number") == number), None)]
        if position is not None
    ]

    for position in found:
        if position > 0 and texts[position - 1].startswith("[Earlier message from"):
            order.append(position - 1)

        order.append(position)

    order.extend(position + 1 for position in found if position + 1 < len(blocks))
    order.extend(range(len(blocks)))

    chosen = {}
    used = 0

    for position in order:
        if position in chosen:
            continue

        room = words - used

        if sizes[position] <= room:
            chosen[position] = texts[position]
            used += sizes[position]

        elif room >= 30:
            chosen[position] = " ".join(texts[position].split()[:room]) + " …"
            used = words

    lines = []
    previous = -1
    attachment = None

    for position in sorted(chosen):
        if position > previous + 1 and lines:
            lines.append("[…]")

        # Text from an attachment is introduced by the attachment's name.
        name = blocks[position].get("attachment_name")

        if name and name != attachment:
            lines.append(f"[Attachment “{name}”]")

        attachment = name
        lines.append(chosen[position])
        previous = position

    if previous < len(blocks) - 1 and lines:
        lines.append("[…]")

    header = next((block for block in message["blocks"] if block.get("block_type") == "email_header"), None)
    notes = [
        line.strip()
        for line in str(header.get("normalized_text") or "").splitlines()
        if line.strip().startswith(HEADER_NOTES)
    ] if header else []

    return "\n".join(notes + lines) or "(no text)"


KEYWORD_FOCUS = 2
# A date in the question names one row or one event, so it counts double.
DATE_WEIGHT = 2
KEYWORD_FOCUS_TERMS = 2


def keyword_focus(
    message: dict[str, object],
    query: str,
    boilerplate: set[str],
) -> list[int]:
    """The message's paragraphs (attachments included) that best share the query's words, best first.

    A word counts by how rare it is among the message's own paragraphs
    (the inverse document frequency of BM25, within one message): in a
    67-paragraph agreement, its title words are in many paragraphs and say
    little, while "British Thermal Unit" points at one (Experiment 52). A
    paragraph needs two shared words, or one shared date.
    """

    wanted = set(search_terms(query))
    blocks = body_blocks(message, boilerplate)
    found = [wanted & set(search_terms(block_text(block))) for block in blocks]
    count = len(blocks)
    frequency = Counter(term for shared in found for term in shared)

    def weight(term: str) -> float:
        rarity = math.log(1 + (count - frequency[term] + 0.5) / (frequency[term] + 0.5))

        return rarity * (DATE_WEIGHT if term.startswith("ym") else 1)

    # The message's opening is shown anyway; a paragraph earns its place by
    # the question's words that are not shown yet. A date names the row or
    # the event asked about, while words such as "estimated cost" name a
    # column, so the best paragraph sharing the question's date comes first
    # (Experiment 56: the column headings of a table took both places from
    # the row the question named by its date).
    opening = set(opening_positions([len(block_text(block).split()) for block in blocks]))
    covered = set().union(*(found[position] for position in opening)) if opening else set()
    dated = {position for position, shared in enumerate(found) if position not in opening and any(term.startswith("ym") for term in shared)}
    chosen = []

    for turn in range(KEYWORD_FOCUS):
        best = None

        for position, (block, shared) in enumerate(zip(blocks, found)):
            if position in opening or block.get("block_number") in chosen:
                continue

            if turn == 0 and dated and position not in dated:
                continue

            if not (len(shared) >= KEYWORD_FOCUS_TERMS or any(term.startswith("ym") for term in shared)):
                continue

            score = sum(weight(term) for term in shared - covered)

            if score > 0 and (best is None or score > best[0]):
                best = (score, position)

        if best is None:
            break

        chosen.append(blocks[best[1]].get("block_number"))
        covered |= found[best[1]]

    return chosen


def as_message_passage(
    message: dict[str, object],
    text: str,
) -> dict[str, object]:
    return {
        "evidence": text,
        "location_label": message["message_label"],
        "message_number": message["message_number"],
        "file_name": message.get("file_name"),
        "relative_path": message.get("relative_path"),
        "block_type": "email_message",
    }


def overlap(
    first: str,
    second: str,
) -> float:
    a, b = set(first.lower().split()), set(second.lower().split())

    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


# Where a window stops being its sender's own words.
OWN_WORDS_END = ("[Earlier message from", "[Attachment “")
NEW_WORDS = 5


def window_own_words(
    window: str,
) -> str:
    """A message window's own words: before any earlier message or attachment, without the header notes."""

    end = min((window.find(marker) for marker in OWN_WORDS_END if marker in window), default=len(window))

    return " ".join(line for line in window[:end].splitlines() if not line.startswith(HEADER_NOTES))


def adds_own_words(
    window: str,
    other: str,
) -> bool:
    """Whether the sender of one window wrote at least NEW_WORDS words the other window lacks."""

    return len(set(window_own_words(window).lower().split()) - set(other.lower().split())) >= NEW_WORDS


CARRIED_MINIMUM = 20


def carried_text(
    window: str,
) -> str:
    """What a message window carries from before: its earlier messages and attachments, after the sender's own words."""

    end = min((window.find(marker) for marker in OWN_WORDS_END if marker in window), default=len(window))

    return window[end:]


def same_text(
    window: str,
    other: str,
) -> bool:
    """Whether two message windows are mostly one text: as a whole, or in what they carry from before.

    Two forwards of one list, one with a paragraph of its own, shared
    only 77% of their words once the paragraphs the question found were
    shown, but nearly all of the list they carried (Experiment 62).
    """

    if overlap(window, other) >= DUPLICATE_SHARE:
        return True

    carried, other_carried = carried_text(window), carried_text(other)

    return min(len(carried.split()), len(other_carried.split())) >= CARRIED_MINIMUM and overlap(carried, other_carried) >= DUPLICATE_SHARE


def message_passages(
    mode: str,
    query: str,
    corpus_directory: Path,
    search,
    card: dict[str, object],
    question: str = "",
) -> list[dict[str, object]]:
    """Up to four messages to answer from; search(query, count) gives indexed matches.

    Messages are ranked by fusing two rankings (reciprocal rank): where
    their paragraphs come in the file's own search, and how many of the
    query's words they share (BM25 over each whole message, headers
    included). A copy of a message already chosen (a forward, an earlier
    reply quoted in full) is passed over.
    """

    messages = load_messages(corpus_directory)

    if not messages:
        return []

    boilerplate = boilerplate_blocks(messages)
    by_number = {message["message_number"]: message for message in messages}
    # Keyword hits are labelled by block, not by message; their path says which.
    by_path = {message.get("relative_path"): message["message_number"] for message in messages if message.get("relative_path")}

    passages = []

    # Ranked by the reading step's search words and the question as typed: the
    # search words alone lost the words that pointed to the message asked about
    # ("McMichael", "demand letters"), which the question had (Experiment 61).
    ranking = query if " ".join(question.split()).lower() in " ".join(query.split()).lower() else f"{query} {question}".strip()

    if mode == "overview":
        # The first message of the biggest threads, and the rest from the
        # search: the reading step sometimes calls a precise question an
        # overview (Experiment 39, second run).
        for thread in list(card.get("threads") or {})[:OVERVIEW_THREADS]:
            first = next((message for message in messages if message.get("thread") == thread), None)

            if first:
                passages.append(as_message_passage(first, message_window(first, [], boilerplate, OVERVIEW_WORDS)))

        if not passages:
            step = max(1, len(messages) // OVERVIEW_THREADS)
            passages = [as_message_passage(message, message_window(message, [], boilerplate, OVERVIEW_WORDS)) for message in messages[::step][:OVERVIEW_THREADS]]

    scores = Counter()
    focus = {}

    for hit in search(ranking, MESSAGE_SEARCH_DEPTH):
        match = re.match(r"Message (\d+):", str(hit.get("location_label") or ""))
        number = int(match.group(1)) if match else by_path.get(hit.get("relative_path"))

        if number not in by_number:
            continue

        if number not in focus:
            focus[number] = []
            scores[number] += 1 / (FUSION_CONSTANT + len(focus))

        if hit.get("block_number") is not None and hit["block_number"] not in focus[number]:
            focus[number].append(hit["block_number"])

    for rank, position in enumerate(keyword_ranking(ranking, messages, boilerplate)[:MESSAGE_SEARCH_DEPTH], start=1):
        scores[messages[position]["message_number"]] += 1 / (FUSION_CONSTANT + rank)

    # Several issues of one report (a weekly report, a list sent again) push
    # the model toward the older value they share: only the latest issue
    # found is shown, and says which earlier ones were left out (Experiment
    # 58). A question naming a date may be about an older issue, so then
    # nothing is left out.
    collapse = not any(term.startswith("ym") for term in search_terms(f"{query} {question}"))
    earlier_issues = {}

    for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        message = by_number[number]

        # The paragraphs the search found, then those sharing the most words with the query.
        wanted = focus.get(number, [])[:2] + [
            block for block in keyword_focus(message, f"{query} {question}".strip(), boilerplate) if block not in focus.get(number, [])[:2]
        ]
        text = message_window(message, wanted, boilerplate)
        issue = next(
            (
                position
                for position, passage in enumerate(passages)
                if collapse and same_series(message, by_number.get(passage.get("message_number")))
            ),
            None,
        )

        # Another issue of a report already chosen: the later issue takes its place.
        if issue is not None:
            kept = by_number[passages[issue]["message_number"]]

            if (time_order(message["email"]) or "") > (time_order(kept["email"]) or ""):
                earlier_issues[message["message_number"]] = earlier_issues.pop(kept["message_number"], []) + [kept]
                passages[issue] = as_message_passage(message, text)
            else:
                earlier_issues.setdefault(kept["message_number"], []).append(message)

            continue

        copy = next((position for position, passage in enumerate(passages) if same_text(text, passage["evidence"])), None)

        # A message that shares most of its words with one already chosen (a
        # forward, a reply quoting it) is a copy only if its sender adds
        # nothing: two forwards of one list, one of them with a paragraph of
        # its own, overlapped by 82%, and the paragraph held the answer
        # (Experiment 62). Of the two, the one that adds is kept; when both
        # add, both are.
        if copy is not None:
            kept = passages[copy]["evidence"]

            if not adds_own_words(text, kept):
                continue

            if not adds_own_words(kept, text):
                passages[copy] = as_message_passage(message, text)

                continue

        passages.append(as_message_passage(message, text))

        if len(passages) >= MESSAGES_SHOWN:
            break

    for position, passage in enumerate(passages):
        older = earlier_issues.get(passage.get("message_number"))

        if older:
            dates = ", ".join(sorted({short_date(time_order(item["email"])) for item in older}, key=lambda day: datetime.strptime(day, "%d %b %Y")))
            passages[position] = {
                **passage,
                "evidence": f"[The latest issue found of this report or notice; earlier issues found, not shown: {dates}.]\n" + passage["evidence"],
            }

    return link_same_matter(passages, by_number, f"{query} {question}".strip())


SERIES_DIGITS = re.compile(r"[\d/.\-_]+")
REPLY_ONLY = re.compile(r"^\s*(?:re|aw|sv)\s*(?:\[\d+\])?\s*:", re.IGNORECASE)


def series_keys(
    message: dict[str, object] | None,
) -> set[str]:
    """What makes messages issues of one report: an attachment's name without its digits, else the subject without dates."""

    if not message:
        return set()

    names = {
        " ".join(SERIES_DIGITS.sub(" ", str(block.get("attachment_name"))).lower().split())
        for block in message["blocks"]
        if block.get("attachment_name")
    }

    if names:
        return {f"file:{name}" for name in names if len(name) >= 6}

    # A reply keeps its conversation's subject: replies are a discussion, not
    # issues of a report, and an earlier message may hold the answer.
    if REPLY_ONLY.match(str(message["email"].get("subject") or "")):
        return set()

    subject = REPLY_PREFIX.sub("", str(message["email"].get("subject") or "")).lower()
    subject = " ".join(word.rstrip("s") for word in SERIES_DIGITS.sub(" ", subject).replace("w/e", " ").split())

    return {f"subject:{subject}"} if len(subject) >= 8 else set()


def same_series(
    message: dict[str, object],
    other: dict[str, object] | None,
) -> bool:
    """True for two issues of one report, sent on different days."""

    if not other or message is other:
        return False

    days = {str(time_order(item["email"]) or "")[:10] for item in (message, other)}

    return len(days) == 2 and bool(series_keys(message) & series_keys(other))


# Two messages shown for a question are on the same matter when they share
# at least this many of the question's words.
SAME_MATTER_TERMS = 3


def link_same_matter(
    passages: list[dict[str, object]],
    by_number: dict[int, dict[str, object]],
    query: str,
) -> list[dict[str, object]]:
    """Tell the model which messages shown are on the same matter, and which of them is later.

    A notice of 20 April gave Kingsgate's capacity during maintenance as
    2,310 MMcf/d; one of 26 April, from another sender under another
    subject, lowered it to 2,220. Both were shown, and the answer gave the
    earlier figure (Experiment 43). No thread links such notices, but both
    share the question's words, so each now says which other message shown
    is earlier or later on the same matter.
    """

    wanted = set(search_terms(query))
    shown = []

    for passage in passages:
        message = by_number.get(passage.get("message_number"))

        if not message:
            shown.append(None)
            continue

        email = message["email"]
        terms = wanted & set(search_terms(f"{email.get('subject') or ''} {passage['evidence']}"))
        shown.append((time_order(email), terms, email))

    # Messages sharing the question's words are grouped; only the most recent
    # of each group says so. Notes on every pair (two or three per message,
    # when four messages share a topic) told the model nothing (Experiment 58).
    group = list(range(len(passages)))

    def root(index):
        while group[index] != index:
            index = group[index]

        return index

    for first, one in enumerate(shown):
        for second, other in enumerate(shown):
            if first < second and one and other and one[0] and other[0] and one[0] != other[0] and len(one[1] & other[1]) >= SAME_MATTER_TERMS:
                group[root(second)] = root(first)

    notes = [[] for _ in passages]
    members = {}

    for index, info in enumerate(shown):
        if info and info[0]:
            members.setdefault(root(index), []).append(index)

    for indexes in members.values():
        if len(indexes) < 2:
            continue

        latest = max(indexes, key=lambda index: shown[index][0])
        others = sorted(index + 1 for index in indexes if index != latest)
        names = ", ".join(f"Source {number}" for number in others[:-1]) + (" and " if len(others) > 1 else "") + f"Source {others[-1]}"
        notes[latest].append(
            f"[Sent {precise_time(shown[latest][2])}, after {names} on the same matter: where they differ, this message is the most recent.]"
        )

    return [
        {**passage, "evidence": "\n".join(found + [passage["evidence"]])} if found else passage
        for passage, found in zip(passages, notes)
    ]
