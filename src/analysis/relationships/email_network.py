"""Who wrote to whom, and when, from the headers of the e-mail records.

The PST reader's records (outputs/source_documents/emails) give each
message's sender, recipients (To and Cc) and time. From them:

- communications: one entry per sender and recipient pair, with how many
  messages went from one to the other, the first and last of them, and the
  records they come from, so every link can be checked in the mail;
- a message timeline: one event per message, in time order, with its
  sender, number of recipients, subject and record. A message dated
  1 January 1980 carries a placeholder, not a real date (Experiment 38),
  and is listed apart.

People are keyed by e-mail address when there is one, else by name, so
"Rapp, Bill" and "bill.rapp@enron.com" in different messages are joined
only through an entry that holds both. Nothing is merged on names alone
(Decision 46).

Prints counts only.

    python -m src.analysis.relationships.email_network
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECORDS_DIRECTORY = PROJECT_ROOT / "outputs" / "source_documents" / "emails"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "email_network"
EXAMPLES_KEPT = 5


def is_placeholder(
    date: str | None,
) -> bool:
    return not date or str(date)[:10] < "1980-01-02"


def message_time(
    email: dict[str, object],
) -> str | None:
    """The message's time (UTC first), or None when it holds only a placeholder."""

    for key in ("received_time_utc", "submitted_time_utc", "sent_time"):
        value = email.get(key)

        if value and not is_placeholder(str(value)):
            return str(value)

    return None


def person_key(
    entry: dict[str, object] | None,
) -> tuple[str, str] | None:
    """(key, display name): the address when there is one, else the name."""

    if not entry:
        return None

    name = " ".join(str(entry.get("name") or "").split())
    address = str(entry.get("email") or "").strip().lower()

    if "@" in address:
        return address, name or address

    if name or address:
        return (name or address).lower(), name or address

    return None


def build_network(
    records: list[tuple[str, dict[str, object]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, int]]:
    """(communications, timeline, counts) from (record path, record) pairs."""

    names = {}
    pairs = defaultdict(lambda: {"messages": 0, "first": None, "last": None, "records": []})
    timeline = []
    counts = {"messages": 0, "without_sender": 0, "without_recipients": 0, "placeholder_dates": 0}

    for path, record in records:
        email = record.get("email") or {}
        counts["messages"] += 1
        when = message_time(email)
        sender = person_key(email.get("sender"))
        recipients = [key for key in (person_key(entry) for entry in list(email.get("to") or []) + list(email.get("cc") or [])) if key]

        counts["without_sender"] += sender is None
        counts["without_recipients"] += not recipients
        counts["placeholder_dates"] += when is None

        for key, name in ([sender] if sender else []) + recipients:
            names.setdefault(key, name)

        timeline.append(
            {
                "time": when,
                "date_recorded": when is not None,
                "sender": sender[1] if sender else None,
                "recipients": len(recipients),
                "subject": " ".join(str(email.get("subject") or "").split()),
                "folder": email.get("folder"),
                "record": path,
            }
        )

        if not sender:
            continue

        for key, _ in dict(recipients).items():
            pair = pairs[(sender[0], key)]
            pair["messages"] += 1

            if when:
                pair["first"] = min(filter(None, [pair["first"], when]))
                pair["last"] = max(filter(None, [pair["last"], when]))

            if len(pair["records"]) < EXAMPLES_KEPT:
                pair["records"].append(path)

    communications = [
        {
            "sender": names[sender],
            "sender_key": sender,
            "recipient": names[recipient],
            "recipient_key": recipient,
            **values,
        }
        for (sender, recipient), values in pairs.items()
    ]
    communications.sort(key=lambda item: (-item["messages"], item["sender_key"], item["recipient_key"]))
    timeline.sort(key=lambda event: (event["time"] is None, event["time"] or "", event["record"]))

    counts.update(people=len(names), pairs=len(communications))

    return communications, timeline, counts


def load_records(
    records_directory: Path,
) -> list[tuple[str, dict[str, object]]]:
    root = Path(records_directory)

    return [
        (str(path.relative_to(root)).replace("\\", "/"), json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(root.rglob("*.email.json"))
    ]


def save(
    communications: list[dict[str, object]],
    timeline: list[dict[str, object]],
    counts: dict[str, int],
    output_directory: Path,
) -> None:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    (output_directory / "communications.json").write_text(json.dumps(communications, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_directory / "message_timeline.json").write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_directory / "email_network_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    for name, rows, fields in (
        ("communications.csv", communications, ["sender", "recipient", "messages", "first", "last", "sender_key", "recipient_key"]),
        ("message_timeline.csv", timeline, ["time", "date_recorded", "sender", "recipients", "subject", "folder", "record"]),
    ):
        with open(output_directory / name, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    """Build the communications and message timeline, printing counts only."""

    parser = argparse.ArgumentParser(description="Who wrote to whom, and when, from the e-mail records.")
    parser.add_argument("--records-directory", type=Path, default=DEFAULT_RECORDS_DIRECTORY)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    arguments = parser.parse_args()

    communications, timeline, counts = build_network(load_records(arguments.records_directory))
    save(communications, timeline, counts, arguments.output_directory)

    print("Messages:                    ", counts["messages"])
    print("People (by address or name): ", counts["people"])
    print("Sender-recipient pairs:      ", counts["pairs"])
    print("Messages without a sender:   ", counts["without_sender"])
    print("Messages without recipients: ", counts["without_recipients"])
    print("Placeholder dates (listed last):", counts["placeholder_dates"])


if __name__ == "__main__":
    main()
