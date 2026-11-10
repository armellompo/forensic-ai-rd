"""Text from e-mail attachments, so questions about a mailbox can reach them.

The PST reader saves each attachment with its hash and never opens it.
Here a copy of each one is read for its text:

- PDF: each page's text layer (scanned pages without one are not OCR'd here);
- Word (.docx): its paragraphs and table rows;
- old Word (.doc), Excel (.xls, .xlsx) and PowerPoint (.ppt, .pps, .pptx):
  converted by LibreOffice, headless and with its own profile, to .docx,
  HTML (every sheet) or PDF, then read as above;
- RTF with src/ingestion/emails/rtf_text, HTML as an HTML body, and plain
  text, CSV and vCard files as text;
- Internet shortcuts (.url): the address they point to.

Anything else (images, archives, unknown types) is listed as not read, with
the reason. Conversions work on copies in their own folder, checked against
the attachment's hash, so the saved attachment is never opened by another
program or changed.
"""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


MAXIMUM_BYTES = 25 * 1024 * 1024
MAXIMUM_WORDS = 20000
PART_WORDS = 150
CONVERSION_TIMEOUT_SECONDS = 120
CONVERSION_SECONDS_PER_FILE = 10
CONVERSION_BATCH = 40

TEXT_KINDS = {".txt": "text", ".csv": "text", ".vcf": "text", ".htm": "html", ".html": "html", ".rtf": "rtf", ".url": "link"}
DIRECT_KINDS = {".pdf": "pdf", ".docx": "docx"}
# LibreOffice target for each old Office format, and how the result is read.
CONVERTED = {
    ".doc": ("docx", "docx"),
    ".xls": ("html", "html"),
    ".xlsx": ("html", "html"),
    ".ppt": ("pdf", "pdf"),
    ".pps": ("pdf", "pdf"),
    ".pptx": ("pdf", "pdf"),
}
NOT_READ = {
    ".gif": "image", ".jpg": "image", ".jpeg": "image", ".png": "image", ".bmp": "image", ".tif": "image",
    ".tiff": "image", ".zip": "archive", ".rar": "archive", ".7z": "archive", ".exe": "program", ".dll": "program",
}


def sha256_of(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def decode(
    data: bytes,
) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)

        except UnicodeDecodeError:
            continue

    return data.decode("utf-8", errors="replace")


def split_parts(
    text: str,
    label: str = "",
) -> list[dict[str, str]]:
    """Paragraphs of a text, long ones cut into pieces of about PART_WORDS words."""

    parts = []

    for paragraph in re.split(r"\n\s*\n", text):
        words = paragraph.split()

        for start in range(0, len(words), PART_WORDS):
            parts.append({"label": label, "text": " ".join(words[start : start + PART_WORDS])})

    return parts


def pdf_parts(
    path: Path,
) -> list[dict[str, str]]:
    import pymupdf

    parts = []

    with pymupdf.open(path) as document:
        for number, page in enumerate(document, start=1):
            parts += split_parts(page.get_text(), f"page {number}")

    return parts


def docx_parts(
    path: Path,
) -> list[dict[str, str]]:
    from src.ingestion.documents.docx_reader import extract_docx_record

    record = extract_docx_record(path, source_root=path.parent)
    text = "\n\n".join(str(block.get("normalized_text") or "") for block in record.get("blocks") or [])

    return split_parts(text)


def html_parts(
    path: Path,
) -> list[dict[str, str]]:
    from src.ingestion.emails.pst_ingest import html_to_text

    # Table cells end with a tab, so a spreadsheet's rows keep their columns apart.
    html = re.sub(r"</t[dh]>", "\t", decode(path.read_bytes()), flags=re.IGNORECASE)

    return split_parts(html_to_text(html))


def text_parts(
    path: Path,
    kind: str,
) -> list[dict[str, str]]:
    text = decode(path.read_bytes())

    if kind == "html":
        return html_parts(path)

    if kind == "rtf":
        from src.ingestion.emails.pst_ingest import html_to_text
        from src.ingestion.emails.rtf_text import rtf_to_text

        return split_parts(rtf_to_text(text, html_to_text)[0])

    if kind == "link":
        found = re.search(r"^URL=(.+)$", text, flags=re.MULTILINE)

        return [{"label": "", "text": f"Link to {found.group(1).strip()}"}] if found else []

    return split_parts(text)


def read_file(
    path: Path,
    kind: str,
) -> list[dict[str, str]]:
    if kind == "pdf":
        return pdf_parts(path)

    if kind == "docx":
        return docx_parts(path)

    return text_parts(path, kind)


def limit_words(
    parts: list[dict[str, str]],
) -> tuple[list[dict[str, str]], bool]:
    """The parts up to MAXIMUM_WORDS words, and whether the text was cut."""

    kept, total = [], 0

    for part in parts:
        if not part["text"].strip():
            continue

        total += len(part["text"].split())

        if total > MAXIMUM_WORDS:
            return kept, True

        kept.append(part)

    return kept, False


def libreoffice_converter(
    paths: list[Path],
    target: str,
    output_directory: Path,
    profile_directory: Path | None = None,
) -> None:
    """Convert copies with headless LibreOffice, in batches, with a profile of its own.

    LibreOffice crashes (Windows error 0xC0000409) when its profile path is
    long, as in a deep work folder, so each batch is converted in a short
    temporary folder and the results are moved to output_directory.
    """

    from src.ingestion.documents.legacy_document_reader import find_soffice

    soffice = find_soffice()

    if soffice is None:
        raise RuntimeError("LibreOffice is not installed")

    output_directory.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(paths), CONVERSION_BATCH):
        batch = paths[start : start + CONVERSION_BATCH]

        with tempfile.TemporaryDirectory(prefix="fai") as short:
            short = Path(short)
            (short / "in").mkdir()
            inputs = [shutil.copyfile(path, short / "in" / path.name) for path in batch]
            subprocess.run(
                [
                    str(soffice),
                    f"-env:UserInstallation={(short / 'p').as_uri()}",
                    "--headless",
                    "--norestore",
                    "--convert-to",
                    target,
                    "--outdir",
                    str(short / "out"),
                    *(str(path) for path in inputs),
                ],
                capture_output=True,
                timeout=CONVERSION_TIMEOUT_SECONDS + CONVERSION_SECONDS_PER_FILE * len(batch),
            )

            for converted in (short / "out").glob(f"*.{target}") if (short / "out").is_dir() else []:
                shutil.move(str(converted), str(output_directory / converted.name))


def read_attachments(
    records_directory: Path,
    attachment_directory: Path,
    work_directory: Path,
    converter=libreoffice_converter,
) -> dict[str, int]:
    """Add each message's attachment text to its record as "attachment_texts"; return counts."""

    record_paths = sorted(Path(records_directory).rglob("*.email.json"))
    records = {path: json.loads(path.read_text(encoding="utf-8")) for path in record_paths}
    work_directory = Path(work_directory)
    pending = {}
    results = {}

    for path, record in records.items():
        for attachment in record.get("attachments") or []:
            name = str(attachment.get("name") or "unnamed")
            suffix = Path(name).suffix.lower()
            entry = {"number": attachment.get("number"), "name": name, "type": suffix.lstrip(".") or "none", "parts": []}
            results[(path, attachment.get("number"), name)] = entry
            saved = Path(attachment_directory) / str(attachment.get("saved_as") or "")

            if not attachment.get("saved_as") or not saved.is_file():
                entry.update(status="not read", reason="not saved by the PST reader")
                continue

            if saved.stat().st_size > MAXIMUM_BYTES:
                entry.update(status="not read", reason="larger than 25 MB")
                continue

            if suffix in NOT_READ:
                entry.update(status="not read", reason=NOT_READ[suffix])
                continue

            if suffix not in TEXT_KINDS and suffix not in DIRECT_KINDS and suffix not in CONVERTED:
                entry.update(status="not read", reason="type not supported")
                continue

            # Work on a copy, checked against the hash the PST reader recorded.
            copy_directory = work_directory / "copies"
            copy_directory.mkdir(parents=True, exist_ok=True)
            copy = copy_directory / f"a{len(results):05d}{suffix}"
            shutil.copyfile(saved, copy)

            if attachment.get("sha256") and sha256_of(copy) != attachment["sha256"]:
                entry.update(status="not read", reason="copy does not match the recorded hash")
                continue

            if suffix in CONVERTED:
                target, kind = CONVERTED[suffix]
                pending.setdefault(target, []).append((entry, copy, kind))
                continue

            kind = TEXT_KINDS.get(suffix) or DIRECT_KINDS[suffix]
            read_into(entry, copy, kind)

    for target, items in pending.items():
        output = work_directory / "converted" / target

        try:
            converter([copy for _, copy, _ in items], target, output, work_directory / "profile")

        except Exception as error:
            for entry, _, _ in items:
                entry.update(status="not read", reason=f"conversion failed: {error}")
            continue

        for entry, copy, kind in items:
            converted = output / f"{copy.stem}.{target}"

            if converted.is_file():
                read_into(entry, converted, kind)
            else:
                entry.update(status="not read", reason="conversion failed")

    counts = {"attachments": len(results), "read": 0, "not_read": 0, "cut": 0}

    for path, record in records.items():
        texts = [entry for (record_path, _, _), entry in results.items() if record_path == path]

        for entry in texts:
            counts["read" if entry["status"] == "read" else "not_read"] += 1
            counts["cut"] += bool(entry.get("cut"))

        if texts:
            record["attachment_texts"] = texts
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    return counts


def read_into(
    entry: dict[str, object],
    path: Path,
    kind: str,
) -> None:
    """Fill an attachment entry with its text, or with why it could not be read."""

    try:
        parts, cut = limit_words(read_file(path, kind))

    except Exception as error:
        entry.update(status="not read", reason=f"could not be read: {type(error).__name__}")
        return

    if not parts:
        entry.update(status="not read", reason="no text found")
        return

    entry.update(status="read", parts=parts, cut=cut)
