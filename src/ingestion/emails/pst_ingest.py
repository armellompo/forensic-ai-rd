"""Turn an Outlook PST into one evidence record per email message.

Each record carries the sender, recipients, subject, message ids, times,
folder and body text (plain, HTML or, failing both, RTF), plus its
attachments (saved with SHA-256 hashes, never opened), in the same
text-block format the entity, search and timeline stages already read. Every record keeps the PST's own hash.

Recipients come from the internet headers when the message has them
(received mail); otherwise from Outlook's display lists (sent mail),
which hold names, not addresses. Each record says which source it used.

The PST is opened read-only. Paths are passed to pypff in full Windows
form, since its long-path handling rejects forward slashes.

Example:
    python -m src.ingestion.emails.pst_ingest evidence\\mailbox.pst
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from email.parser import HeaderParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path

from src.ingestion.emails.rtf_text import rtf_to_text


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "evidence"

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_documents"
    / "emails"
)

DEFAULT_ATTACHMENT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "email_attachments"
)

EXTRACTION_METHOD = "pypff"

# MAPI property ids, as pypff's record_entry.entry_type reports them.
PR_DISPLAY_BCC = 0x0E02
PR_DISPLAY_CC = 0x0E03
PR_DISPLAY_TO = 0x0E04
PR_SENDER_EMAIL_ADDRESS = 0x0C1F
PR_SENT_REPRESENTING_EMAIL_ADDRESS = 0x0065
PR_MESSAGE_CLASS = 0x001A
PR_DISPLAY_NAME = 0x3001
PR_ATTACH_FILENAME = 0x3704
PR_ATTACH_LONG_FILENAME = 0x3707

# FILETIME zero (1601) means "not set".
EARLIEST_REAL_YEAR = 1970

MAXIMUM_NAME_LENGTH = 120


def as_text(
    value: object,
) -> str | None:
    """A body or property as text; bytes are decoded leniently."""

    if value is None:
        return None

    if isinstance(value, bytes):
        for encoding in ("utf-8", "cp1252"):
            try:
                return value.decode(encoding)

            except UnicodeDecodeError:
                continue

        return value.decode("utf-8", errors="replace")

    return str(value)


def read_property(
    item,
    property_id: int,
) -> str | int | None:
    """Value of a MAPI property from an item's record sets, or None."""

    for record_set in getattr(item, "record_sets", None) or []:
        for entry in record_set.entries:
            if entry.entry_type != property_id:
                continue

            for reader in ("data_as_string", "data_as_integer"):
                try:
                    return getattr(entry, reader)

                except (OSError, TypeError, ValueError, UnicodeDecodeError):
                    continue

    return None


def safe_attribute(
    item,
    name: str,
):
    """An attribute that pypff may refuse to read for some messages."""

    try:
        return getattr(item, name, None)

    except OSError:
        return None


def parse_addresses(
    values: list[str],
) -> list[dict[str, str | None]]:
    """Split header address lists into names and lower-case emails."""

    people = []

    for name, address in getaddresses(values):
        if not name and not address:
            continue

        people.append(
            {
                "name": name or None,
                "email": address.lower() if address else None,
            }
        )

    return people


def split_display_names(
    value: str | None,
) -> list[dict[str, str | None]]:
    """Outlook's semicolon-separated display list (names, not addresses)."""

    people = []

    for part in (value or "").split(";"):
        part = part.strip()

        if not part:
            continue

        people.append(
            {
                "name": None if "@" in part else part,
                "email": part.lower() if "@" in part else None,
            }
        )

    return people


class _TextExtractor(HTMLParser):
    """Collects visible text, with line breaks for block elements."""

    BLOCKS = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"}
    HIDDEN = {"script", "style", "head", "title"}

    def __init__(
        self,
    ):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden_depth = 0

    def handle_starttag(
        self,
        tag,
        attrs,
    ):
        if tag in self.HIDDEN:
            self.hidden_depth += 1

        elif tag == "br":
            self.parts.append("\n")

        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(
        self,
        tag,
    ):
        if tag in self.HIDDEN:
            self.hidden_depth = max(0, self.hidden_depth - 1)

        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_data(
        self,
        data,
    ):
        if not self.hidden_depth:
            self.parts.append(data)


def html_to_text(
    html: str,
) -> str:
    """Readable text from an HTML email body."""

    extractor = _TextExtractor()
    extractor.feed(html)
    extractor.close()

    text = "".join(extractor.parts).replace("\xa0", " ")

    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.splitlines()
    ]

    return re.sub(
        r"\n{3,}",
        "\n\n",
        "\n".join(lines),
    ).strip()


def header_date(
    value: str | None,
) -> str | None:
    """The sender's own Date header as ISO 8601, keeping its offset."""

    if not value:
        return None

    try:
        return parsedate_to_datetime(value).isoformat()

    except (TypeError, ValueError, IndexError):
        return None


def utc_time(
    value: object,
) -> str | None:
    """A pypff time (UTC, naive) as ISO 8601, or None if unset."""

    if not isinstance(value, datetime) or value.year < EARLIEST_REAL_YEAR:
        return None

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc).isoformat()


def format_person(
    person: dict[str, str | None],
) -> str:
    """'Name <email>', or whichever of the two is known."""

    if person["name"] and person["email"]:
        return f"{person['name']} <{person['email']}>"

    return person["name"] or person["email"] or ""


def safe_name(
    name: str,
) -> str:
    """A file name that cannot leave its folder or break Windows."""

    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")

    return base[:MAXIMUM_NAME_LENGTH] or "attachment"


def read_attachments(
    message,
    attachment_directory: Path,
    folder_name: str,
) -> list[dict[str, object]]:
    """Save each attachment's bytes and record its name, size and hash."""

    attachments = []

    for number, attachment in enumerate(
        safe_attribute(message, "attachments") or [],
        start=1,
    ):
        name = as_text(
            read_property(attachment, PR_ATTACH_LONG_FILENAME)
            or read_property(attachment, PR_ATTACH_FILENAME)
            or read_property(attachment, PR_DISPLAY_NAME)
        ) or f"attachment-{number}"

        entry = {
            "number": number,
            "name": name,
            "size": safe_attribute(attachment, "size"),
            "sha256": None,
            "saved_as": None,
        }

        try:
            if hasattr(attachment, "seek_offset"):
                attachment.seek_offset(0)

            data = attachment.read_buffer(
                attachment.size
            )

        except OSError as error:
            # Embedded messages and OLE objects have no plain bytes.
            entry["error"] = str(error)
            attachments.append(entry)
            continue

        saved_as = f"{folder_name}/{number:02d}-{safe_name(name)}"
        target = attachment_directory / saved_as

        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        target.write_bytes(
            data
        )

        entry["sha256"] = hashlib.sha256(data).hexdigest()
        entry["saved_as"] = saved_as
        entry["size"] = len(data)

        attachments.append(entry)

    return attachments


def build_message_record(
    message,
    folder_path: str,
    pst_relative_path: str,
    pst_sha256: str,
    attachment_directory: Path,
) -> dict[str, object]:
    """One evidence record for one email message."""

    identifier = safe_attribute(message, "identifier")
    raw_headers = as_text(safe_attribute(message, "transport_headers"))
    headers = (
        HeaderParser().parsestr(raw_headers)
        if raw_headers and raw_headers.strip()
        else None
    )

    sender_name = as_text(safe_attribute(message, "sender_name"))

    if headers is not None and headers.get("From"):
        sender = parse_addresses([headers["From"]])[0]
    else:
        address = as_text(
            read_property(message, PR_SENDER_EMAIL_ADDRESS)
            or read_property(message, PR_SENT_REPRESENTING_EMAIL_ADDRESS)
        )
        sender = {
            "name": sender_name,
            "email": address.lower() if address and "@" in address else address,
        }

    if headers is not None and headers.get("To"):
        recipients = {
            field: parse_addresses(headers.get_all(field.capitalize(), []))
            for field in ("to", "cc", "bcc")
        }
        recipient_source = "internet headers"
    else:
        recipients = {
            "to": split_display_names(as_text(read_property(message, PR_DISPLAY_TO))),
            "cc": split_display_names(as_text(read_property(message, PR_DISPLAY_CC))),
            "bcc": split_display_names(as_text(read_property(message, PR_DISPLAY_BCC))),
        }
        recipient_source = "outlook display names"

    plain = as_text(safe_attribute(message, "plain_text_body"))
    html = as_text(safe_attribute(message, "html_body"))

    if plain and plain.strip():
        body = plain.replace("\r\n", "\n").strip()
        body_source = "plain"
    elif html and html.strip():
        body = html_to_text(html)
        body_source = "html"
    else:
        # Some messages keep only a (compressed) RTF body.
        rtf = as_text(safe_attribute(message, "rtf_body"))

        if rtf and rtf.strip():
            body, body_source = rtf_to_text(rtf, html_to_text)
        else:
            body = ""
            body_source = "none"

    subject = as_text(safe_attribute(message, "subject")) or ""

    email = {
        "message_id": headers.get("Message-ID") if headers else None,
        "in_reply_to": headers.get("In-Reply-To") if headers else None,
        "references": (
            (headers.get("References") or "").split()
            if headers
            else []
        ),
        "subject": subject,
        "conversation_topic": as_text(safe_attribute(message, "conversation_topic")),
        "message_class": as_text(read_property(message, PR_MESSAGE_CLASS)),
        "folder": folder_path,
        "sender": sender,
        **recipients,
        "recipient_source": recipient_source,
        "sent_time": header_date(headers.get("Date")) if headers else None,
        "submitted_time_utc": utc_time(safe_attribute(message, "client_submit_time")),
        "received_time_utc": utc_time(safe_attribute(message, "delivery_time")),
        "created_time_utc": utc_time(safe_attribute(message, "creation_time")),
        "has_internet_headers": headers is not None,
        "body_source": body_source,
    }

    folder_name = f"{safe_name(Path(pst_relative_path).stem)}/{identifier}"

    attachments = read_attachments(
        message,
        attachment_directory,
        folder_name,
    )

    header_lines = [
        f"From: {format_person(sender)}",
        *(
            f"{label}: {', '.join(format_person(person) for person in recipients[field])}"
            for label, field in (("To", "to"), ("Cc", "cc"), ("Bcc", "bcc"))
            if recipients[field]
        ),
        f"Subject: {subject}",
        f"Date: {email['sent_time'] or email['submitted_time_utc'] or email['received_time_utc'] or 'unknown'}",
    ]

    texts = [
        ("email_header", "\n".join(header_lines)),
        *(
            ("email_body", paragraph.strip())
            for paragraph in re.split(r"\n\s*\n", body)
            if paragraph.strip()
        ),
    ]

    blocks = [
        {
            "block_number": number,
            "block_type": block_type,
            "raw_text": text,
            "normalized_text": text,
            "extraction_method": EXTRACTION_METHOD,
        }
        for number, (block_type, text) in enumerate(texts, start=1)
    ]

    # Fingerprint of the message's content, for duplicates and integrity.
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "headers": raw_headers,
                "email": {
                    key: value
                    for key, value in email.items()
                    if key != "folder"
                },
                "body": body,
                "attachments": [entry["sha256"] for entry in attachments],
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "file_name": f"message-{identifier}",
        "relative_path": f"{pst_relative_path}/{folder_path}/message-{identifier}",
        "file_type": "email",
        "sha256": fingerprint,
        "source_file": pst_relative_path,
        "source_sha256": pst_sha256,
        "pst_identifier": identifier,
        "extraction_method": EXTRACTION_METHOD,
        "email": email,
        "attachments": attachments,
        "blocks": blocks,
    }


def calculate_sha256(
    file_path: Path,
) -> str:
    """SHA-256 of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def open_pst_read_only(
    pst_path: Path,
):
    """Open a PST with pypff, read-only, after checking its signature."""

    import pypff

    windows_path = str(
        pst_path.resolve()
    )

    if not pypff.check_file_signature(windows_path):
        raise ValueError(
            f"Not a valid PST/OST file: {pst_path}"
        )

    pst = pypff.file()
    pst.open(windows_path, "r")

    return pst


def walk_folders(
    folder,
    path: tuple[str, ...] = (),
):
    """Every folder in the PST with its path from the top."""

    name = as_text(safe_attribute(folder, "name")) or ""
    here = path + ((name,) if name else ())

    yield folder, here

    for index in range(folder.number_of_sub_folders):
        yield from walk_folders(
            folder.get_sub_folder(index),
            here,
        )


def ingest_pst(
    pst_path: Path,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    attachment_directory: Path = DEFAULT_ATTACHMENT_DIRECTORY,
    opener=open_pst_read_only,
) -> dict[str, object]:
    """Write one record per message; return counts only, never content."""

    try:
        relative = str(
            pst_path.resolve().relative_to(source_root.resolve())
        ).replace("\\", "/")

    except ValueError:
        relative = pst_path.name

    pst_sha256 = calculate_sha256(
        pst_path
    )

    pst_output = output_directory / safe_name(pst_path.stem)

    messages = 0
    attachments = 0
    without_headers = 0
    per_folder = Counter()
    message_classes = Counter()
    received_times = []
    failures = []

    pst = opener(
        pst_path
    )

    try:
        for folder, folder_parts in walk_folders(pst.get_root_folder()):
            folder_path = "/".join(folder_parts)

            for index in range(folder.number_of_sub_messages):
                try:
                    record = build_message_record(
                        folder.get_sub_message(index),
                        folder_path=folder_path,
                        pst_relative_path=relative,
                        pst_sha256=pst_sha256,
                        attachment_directory=attachment_directory,
                    )

                except Exception as error:
                    failures.append(
                        {
                            "folder": folder_path,
                            "index": index,
                            "error": str(error),
                        }
                    )
                    continue

                target = (
                    pst_output
                    / Path(*(safe_name(part) for part in folder_parts))
                    / f"{record['file_name']}.email.json"
                )

                target.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                target.write_text(
                    json.dumps(
                        record,
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                messages += 1
                attachments += len(record["attachments"])
                without_headers += not record["email"]["has_internet_headers"]
                per_folder[folder_path] += 1
                message_classes[record["email"]["message_class"] or "unknown"] += 1

                if record["email"]["received_time_utc"]:
                    received_times.append(record["email"]["received_time_utc"])

    finally:
        pst.close()

    summary = {
        "pst": relative,
        "pst_sha256": pst_sha256,
        "messages": messages,
        "attachments": attachments,
        "failed_messages": len(failures),
        "failures": failures,
        "messages_per_folder": dict(sorted(per_folder.items())),
        "message_classes": dict(message_classes.most_common()),
        "messages_without_internet_headers": without_headers,
        "first_received_utc": min(received_times) if received_times else None,
        "last_received_utc": max(received_times) if received_times else None,
    }

    pst_output.mkdir(
        parents=True,
        exist_ok=True,
    )
    (pst_output / "pst_ingestion_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    """Ingest a PST from the command line, printing counts only."""

    parser = argparse.ArgumentParser(
        description="Turn an Outlook PST into email evidence records.",
    )

    parser.add_argument("pst_path", type=Path)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--attachment-directory", type=Path, default=DEFAULT_ATTACHMENT_DIRECTORY)

    arguments = parser.parse_args()

    summary = ingest_pst(
        arguments.pst_path,
        source_root=arguments.source_root,
        output_directory=arguments.output_directory,
        attachment_directory=arguments.attachment_directory,
    )

    # Counts and folder names only: no subjects, names or bodies.
    print()
    print("=" * 80)
    print("PST INGESTION SUMMARY")
    print("=" * 80)
    print(f"PST:                         {summary['pst']}")
    print(f"SHA-256:                     {summary['pst_sha256']}")
    print(f"Messages:                    {summary['messages']}")
    print(f"Attachments:                 {summary['attachments']}")
    print(f"Failed messages:             {summary['failed_messages']}")
    print(f"Without internet headers:    {summary['messages_without_internet_headers']}")
    print(f"Received between (UTC):      {summary['first_received_utc']} and {summary['last_received_utc']}")
    print()
    print("Messages per folder:")

    for folder, count in summary["messages_per_folder"].items():
        print(f"  {folder}: {count}")

    print()
    print("Message classes:")

    for message_class, count in summary["message_classes"].items():
        print(f"  {message_class}: {count}")


if __name__ == "__main__":
    main()
