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
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


CARD_VERSION = 1
CARD_FILE = "mailbox.json"

SUBJECT_CHARACTERS = 70
TOP_PEOPLE = 10
TOP_THREADS = 8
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

        if record.get("attachments"):
            notes.append("Attachments: " + ", ".join(str(item.get("file_name") or "unnamed") for item in record["attachments"]))

        blocks = []

        for block in record.get("blocks") or []:
            text = block.get("normalized_text") or block.get("raw_text") or ""

            if block.get("block_type") == "email_header":
                text = text.rstrip() + "\n" + "\n".join(notes)

            blocks.append({**block, "normalized_text": text, "location_label": label})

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


def build_mailbox_card(
    records: list[dict[str, object]],
    file_name: str,
) -> dict[str, object]:
    """What the mailbox holds: its period, folders, main correspondents and threads."""

    dates = sorted(date for date in (time_order(record["email"]) for record in records) if date)
    senders = Counter(person(record["email"].get("sender")) for record in records)
    recipients = Counter(person(entry) for record in records for entry in record["email"].get("to") or [])
    folders = Counter(str(record["email"].get("folder") or "unknown").rsplit("/", 1)[-1] for record in records)
    threads = Counter(thread_key(record["email"]) for record in records)
    attachments = sum(len(record.get("attachments") or []) for record in records)
    placeholders = sum(message_date(record["email"]) is None for record in records)

    biggest = [(key, count) for key, count in threads.most_common() if count > 1 and key][:TOP_THREADS]

    def listed(
        counter: Counter,
    ) -> str:
        return "; ".join(f"{name} ({count})" for name, count in counter.most_common(TOP_PEOPLE)) or "none"

    period = f"from {short_date(dates[0])} to {short_date(dates[-1])}" if dates else "with no recorded dates"
    passage = (
        f"{file_name}, an Outlook mailbox of {len(records)} messages {period}"
        + (f" ({placeholders} more have no recorded date)" if placeholders else "")
        + f", with {attachments} attachments. "
        f"Folders: {listed(folders)}. "
        f"Main senders, with messages sent: {listed(senders)}. "
        f"Main recipients, with messages received: {listed(recipients)}. "
        "Biggest threads, with messages: "
        + ("; ".join(f"“{key}” ({count})" for key, count in biggest) or "none with more than one message")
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
        "folders": dict(folders.most_common()),
        "senders": dict(senders.most_common(TOP_PEOPLE)),
        "recipients": dict(recipients.most_common(TOP_PEOPLE)),
        "threads": dict(biggest),
        # The document card's fields, so the question reader can use it as one.
        "opening": "",
        "names": [{"name": name, "kind": "person", "where": [f"sent {count}"]} for name, count in senders.most_common(TOP_PEOPLE)],
        "cases": [],
        "dates": [],
        "passage": passage,
    }


def name_words(
    entry: dict[str, object],
) -> set[str]:
    """The words of a header entry: its name and the part of its address before @."""

    local = str(entry.get("email") or "").split("@", 1)[0]
    text = f"{entry.get('name') or ''} {local}".lower()

    return {word for word in re.split(r"[^a-z0-9]+", text) if len(word) > 1}


def matches_person(
    entry: dict[str, object] | None,
    wanted: str,
) -> bool:
    """Whether a header entry is the person asked about.

    Either every word asked about is in the entry ("Alice Smith" matches
    "Smith, Alice <alice.smith@...>"), or every word of a short entry is in
    what was asked: a mailbox may store its owner's own messages as just
    "harris", which must still count for "Steven Harris".
    """

    if not entry:
        return False

    have = name_words(entry)
    asked = {word for word in re.split(r"[^a-z0-9]+", wanted.lower()) if len(word) > 1}

    def covered(
        words: set[str],
        among: set[str],
    ) -> bool:
        # "Kim" stands for "Kimberly" and "Steve" for "Steven": a short form of 3+ letters counts.
        return all(
            any(word == other or (min(len(word), len(other)) >= 3 and (word.startswith(other) or other.startswith(word))) for other in among)
            for word in words
        )

    return bool(asked) and bool(have) and (covered(asked, have) or covered(have, asked))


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

    def involved(
        message: dict[str, object],
    ) -> bool:
        email = message["email"]

        if field == "sender":
            return matches_person(email.get("sender"), name)

        return any(matches_person(entry, name) for entry in (email.get("to") or []) + (email.get("cc") or []))

    found = [message for message in messages if involved(message)]
    verb = "sent" if field == "sender" else "received (as To or Cc)"

    # Which header forms were counted, so a wrong match can be seen.
    forms = Counter()

    for message in found:
        email = message["email"]
        entries = [email.get("sender")] if field == "sender" else (email.get("to") or []) + (email.get("cc") or [])

        for entry in entries:
            if matches_person(entry, name):
                forms[" ".join(str(entry.get("name") or entry.get("email") or "").split())] += 1

    notes = [
        "Counted by code from the message headers, not by the language model. Matched in the headers as: "
        + "; ".join(f"{form} ({count})" for form, count in forms.most_common(6))
        + "."
        if forms
        else "Counted by code from the message headers, not by the language model."
    ]

    if not found:
        return (
            f"No message in {file_name} was {'sent by' if field == 'sender' else 'sent to'} “{name}”. "
            f"All {len(messages)} messages were checked.",
            [],
            notes,
        )

    passages = [
        {"evidence": " ".join(str(message["blocks"][0]["normalized_text"]).split())[:400], "location_label": message["message_label"]}
        for message in found[:MESSAGES_LISTED]
    ]
    listed = ", ".join(f"[Source {number}]" for number in range(1, len(passages) + 1))
    more = f", and {len(found) - len(passages)} more" if len(found) > len(passages) else ""

    return (
        f"“{name}” {verb} {len(found)} of the {len(messages)} messages in {file_name}: {listed}{more}.",
        passages,
        notes,
    )
