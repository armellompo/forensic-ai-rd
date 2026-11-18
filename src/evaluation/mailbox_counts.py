"""Counts only, for mailboxes that may be confidential.

Reads every PST in a folder with the PST reader, prepares it for questions
the way the question page does (src/rag/mailbox.py) and splits it into
search passages, then prints numbers only: no names, addresses, subjects,
folder names, dates or file names. The output can be shared about a case
mailbox, and says whether the reader and the question page will cope with it.

    python -m src.evaluation.mailbox_counts evidence\\pst_files

The records and passages are written under --work-directory (default
outputs\\mailbox_counts) and stay there.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.rag.mailbox import load_email_records, message_date, person, prepare_mailbox
from src.search.semantic_search import build_chunks


DEFAULT_WORK_DIRECTORY = Path("outputs") / "mailbox_counts"


def count_mailbox(
    pst_path: Path,
    folder: Path,
    reader=None,
    converter=None,
    describer=None,
) -> dict[str, object]:
    """Read one PST into folder; return its counts, never its content."""

    if reader is None:
        from src.ingestion.emails.pst_ingest import ingest_pst as reader

    folder = Path(folder)
    summary = reader(
        Path(pst_path),
        source_root=Path(pst_path).parent,
        output_directory=folder / "messages",
        attachment_directory=folder / "attachments",
    )

    from src.ingestion.emails.attachment_text import read_attachments

    read_attachments(
        folder / "messages",
        folder / "attachments",
        folder / "attachment_work",
        describer=describer,
        **({"converter": converter} if converter else {}),
    )
    card = prepare_mailbox(folder / "messages", folder / "corpus", "mailbox.pst")
    records = load_email_records(folder / "messages")
    messages = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((folder / "corpus").glob("message_*.json"))]

    threads = Counter(message["thread"] for message in messages if message["thread"])
    emails = [record["email"] for record in records]
    recipients = {person(entry) for email in emails for entry in (email.get("to") or []) + (email.get("cc") or [])}

    def body_words(
        record: dict[str, object],
    ) -> int:
        return sum(
            len(str(block.get("normalized_text") or "").split())
            for block in record.get("blocks") or []
            if block.get("block_type") == "email_body"
        )

    return {
        "messages": summary["messages"],
        "unreadable": summary["failed_messages"],
        "attachments": summary["attachments"],
        "message_classes": dict(summary.get("message_classes") or {}),
        "body_sources": dict(Counter(str(email.get("body_source") or "unknown") for email in emails).most_common()),
        "attachments_by_type": attachment_types(records),
        "images": image_counts(records),
        "reading_dates": {
            "marked": sum(entry.get("dates_marked", 0) for record in records for entry in record.get("attachment_texts") or []),
            "restored": sum(entry.get("dates_restored", 0) for record in records for entry in record.get("attachment_texts") or []),
            "attachments": sum(
                bool(entry.get("dates_marked") or entry.get("dates_restored")) for record in records for entry in record.get("attachment_texts") or []
            ),
        },
        "without_internet_headers": summary["messages_without_internet_headers"],
        "folders": len(card["folders"]),
        "with_a_date": sum(message_date(email) is not None for email in emails),
        "placeholder_dates": card["placeholder_dates"],
        "with_reply_header": sum(bool(email.get("in_reply_to")) for email in emails),
        "with_conversation_topic": sum(bool(email.get("conversation_topic")) for email in emails),
        "threads_of_two_or_more": sum(count > 1 for count in threads.values()),
        "largest_thread": max(threads.values(), default=0),
        "senders": len({person(email.get("sender")) for email in emails}),
        "recipients": len(recipients),
        "empty_bodies": sum(body_words(record) == 0 for record in records),
        "body_words": sum(body_words(record) for record in records),
        "passages": len(build_chunks(messages)),
    }


def attachment_types(
    records: list[dict[str, object]],
) -> dict[str, dict[str, int]]:
    """Per attachment type (file extension): how many there are and how many had text read."""

    types = {}

    for record in records:
        for entry in record.get("attachment_texts") or []:
            counts = types.setdefault(str(entry.get("type") or "none"), {"attachments": 0, "read": 0})
            counts["attachments"] += 1
            counts["read"] += entry.get("status") == "read"

    return dict(sorted(types.items(), key=lambda item: -item[1]["attachments"]))


def image_counts(
    records: list[dict[str, object]],
) -> dict[str, int]:
    """How many image attachments are small (logos, icons), have photo metadata, GPS, or text."""

    counts = {"images": 0, "small": 0, "with_exif": 0, "with_gps": 0, "with_text": 0, "described": 0}

    for record in records:
        for entry in record.get("attachment_texts") or []:
            image = entry.get("image")

            if not image:
                continue

            counts["images"] += 1
            counts["small"] += min(image["width"], image["height"]) < 120
            counts["with_exif"] += image["has_exif"]
            counts["with_gps"] += image["has_gps"]
            counts["with_text"] += bool(image.get("ocr_kept"))
            counts["described"] += bool(image.get("described"))

    return counts


def report_lines(
    number: int,
    total: int,
    counts: dict[str, object],
) -> list[str]:
    """The printed counts for one mailbox (numbers and Outlook item types only)."""

    lines = [
        f"Mailbox {number} of {total}",
        f"  Messages read:                {counts['messages']}",
        f"  Unreadable messages:          {counts['unreadable']}",
        f"  Attachments:                  {counts['attachments']}",
        f"  Folders:                      {counts['folders']}",
        f"  With a real date:             {counts['with_a_date']}",
        f"  Placeholder dates (1980):     {counts['placeholder_dates']}",
        f"  Without internet headers:     {counts['without_internet_headers']}",
        f"  With a reply header:          {counts['with_reply_header']}",
        f"  With a conversation topic:    {counts['with_conversation_topic']}",
        f"  Threads of 2+ messages:       {counts['threads_of_two_or_more']}",
        f"  Largest thread:               {counts['largest_thread']}",
        f"  Different senders:            {counts['senders']}",
        f"  Different recipients:         {counts['recipients']}",
        f"  Empty message bodies:         {counts['empty_bodies']}",
        f"  Words in bodies:              {counts['body_words']}",
        f"  Search passages:              {counts['passages']}",
        "  Outlook item types:",
    ]

    for kind, count in counts["message_classes"].items():
        lines.append(f"    {kind}: {count}")

    lines.append("  Attachments, by type (text read / all):")

    for kind, numbers in counts["attachments_by_type"].items():
        lines.append(f"    {kind}: {numbers['read']} / {numbers['attachments']}")

    # Dates a converter computed on opening the file (Issue 40), counts only.
    dates = counts["reading_dates"]
    lines += [
        f"  Dates shown only because a file was opened: {dates['marked'] + dates['restored']} in {dates['attachments']} attachments",
        f"    stored value put back:      {dates['restored']}",
        f"    marked as the day of reading: {dates['marked']}",
    ]

    images = counts["images"]
    lines += [
        f"  Image attachments:            {images['images']}",
        f"    small (logos, icons):       {images['small']}",
        f"    with photo metadata (EXIF): {images['with_exif']}",
        f"    with a GPS position:        {images['with_gps']}",
        f"    with text found by OCR:     {images['with_text']}",
        f"    described by the model:     {images['described']}",
    ]

    lines.append("  Body text read from:")

    for source, count in counts["body_sources"].items():
        lines.append(f"    {source}: {count}")

    return lines


def main() -> None:
    """Count every PST in a folder, printing numbers only."""

    parser = argparse.ArgumentParser(description="Counts only for the PST files in a folder.")
    parser.add_argument("pst_directory", type=Path)
    parser.add_argument("--work-directory", type=Path, default=DEFAULT_WORK_DIRECTORY)
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Also describe image attachments with the vision model (its server must be running; about 50 s per image).",
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8081/v1/chat/completions")
    arguments = parser.parse_args()

    describer = None

    if arguments.describe:
        from src.ingestion.emails.attachment_text import server_is_up, vision_describer

        if not server_is_up(arguments.server_url):
            raise SystemExit("The vision model's server is not running; start llama-server first.")

        describer = vision_describer(arguments.server_url)

    paths = sorted(path for path in arguments.pst_directory.rglob("*") if path.suffix.lower() in (".pst", ".ost"))
    print(f"PST files: {len(paths)}")

    for number, path in enumerate(paths, start=1):
        counts = count_mailbox(path, arguments.work_directory / f"mailbox_{number:02d}", describer=describer)
        print()
        print("\n".join(report_lines(number, len(paths), counts)))


if __name__ == "__main__":
    main()
