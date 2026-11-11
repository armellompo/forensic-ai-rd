"""Read every Outlook mailbox (PST) in the evidence folder for the pipeline.

Each PST under the source root is read with the PST reader into
outputs/source_documents/emails, one record per message, so the entity,
search and timeline stages read e-mails like any other document. The text
of each message's attachments (src/ingestion/emails/attachment_text) is
added to its record as "attachment" blocks, labelled with the attachment's
name. Descriptions by the vision model are left to the question page.

Prints counts only, never names, subjects or text.

    python -m src.ingestion.emails.pst_collection
"""

import argparse
import json
from pathlib import Path

from src.ingestion.emails.pst_ingest import (
    DEFAULT_ATTACHMENT_DIRECTORY,
    DEFAULT_OUTPUT_DIRECTORY,
    DEFAULT_SOURCE_ROOT,
    ingest_pst,
    safe_name,
)


DEFAULT_WORK_DIRECTORY = DEFAULT_ATTACHMENT_DIRECTORY.parent / "email_attachment_work"


def add_attachment_blocks(
    records_directory: Path,
) -> int:
    """Append each read attachment's text to its record's blocks; return how many blocks were added."""

    added = 0

    for path in sorted(Path(records_directory).rglob("*.email.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        blocks = [block for block in record.get("blocks") or [] if block.get("block_type") != "attachment"]
        number = max((int(block.get("block_number") or 0) for block in blocks), default=0)

        for entry in record.get("attachment_texts") or []:
            for part in entry.get("parts") or []:
                number += 1
                added += 1
                blocks.append(
                    {
                        "block_number": number,
                        "block_type": "attachment",
                        "attachment_name": entry["name"],
                        "attachment_part": part.get("label") or "",
                        "raw_text": part["text"],
                        "normalized_text": part["text"],
                        "extraction_method": "attachment-text",
                    }
                )

        record["blocks"] = blocks
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    return added


def collect_mailboxes(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    attachment_directory: Path = DEFAULT_ATTACHMENT_DIRECTORY,
    work_directory: Path = DEFAULT_WORK_DIRECTORY,
    reader=ingest_pst,
    attachment_reader=None,
) -> dict[str, int]:
    """Read every PST under source_root; return counts."""

    if attachment_reader is None:
        from src.ingestion.emails.attachment_text import read_attachments as attachment_reader

    paths = sorted(path for path in Path(source_root).rglob("*") if path.suffix.lower() in (".pst", ".ost"))
    totals = {"mailboxes": len(paths), "not_opened": 0, "messages": 0, "unreadable": 0, "attachments": 0, "attachments_read": 0, "attachment_blocks": 0}

    for path in paths:
        # A file named .pst that is not a mailbox (a test file, a damaged copy)
        # is counted and passed over, so it does not stop the others.
        try:
            summary = reader(path, source_root=source_root, output_directory=output_directory, attachment_directory=attachment_directory)

        except (ValueError, OSError):
            totals["not_opened"] += 1
            continue
        records = Path(output_directory) / safe_name(path.stem)
        counts = attachment_reader(records, attachment_directory, Path(work_directory) / safe_name(path.stem))

        totals["messages"] += summary["messages"]
        totals["unreadable"] += summary["failed_messages"]
        totals["attachments"] += summary["attachments"]
        totals["attachments_read"] += counts["read"]
        totals["attachment_blocks"] += add_attachment_blocks(records)

    return totals


def main() -> None:
    """Read every PST in the evidence folder, printing counts only."""

    parser = argparse.ArgumentParser(description="Read every Outlook mailbox (PST) in the evidence folder.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--attachment-directory", type=Path, default=DEFAULT_ATTACHMENT_DIRECTORY)
    arguments = parser.parse_args()

    totals = collect_mailboxes(arguments.source_root, arguments.output_directory, arguments.attachment_directory)

    print("PST files found:         ", totals["mailboxes"])
    print("Could not be opened:     ", totals["not_opened"])
    print("Messages:                ", totals["messages"])
    print("Unreadable messages:     ", totals["unreadable"])
    print("Attachments:             ", totals["attachments"])
    print("Attachments with text:   ", totals["attachments_read"])
    print("Attachment text blocks:  ", totals["attachment_blocks"])


if __name__ == "__main__":
    main()
