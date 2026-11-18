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
- Internet shortcuts (.url): the address they point to;
- images (PNG, JPEG, GIF, BMP, TIFF): their size, their photo metadata
  (camera, time taken, GPS position, editing software; src/ingestion/images/
  photo_reader) and any text Tesseract OCR finds in them, such as a
  screenshot of a document. Images under 120 pixels on a side are logos
  or icons in almost every mailbox and are not read. When the local vision
  model's server is running, each image is also described by it (src/
  ingestion/images/photo_describer), and the description is marked as the
  model's, not as text from the evidence.

Anything else (archives, programs, unknown types) is listed as not read,
with the reason. Conversions work on copies in their own folder, checked against
the attachment's hash, so the saved attachment is never opened by another
program or changed.
"""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from datetime import date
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
IMAGE_KINDS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff"}
SMALL_IMAGE_SIDE = 120
MINIMUM_OCR_WORDS = 3
# OCR on a photograph turns its texture into short nonsense ("Rae ie: phn :
# tee. ne"); text is kept only if most of its words look like real words or
# numbers (Experiment 45).
MINIMUM_READABLE_SHARE = 0.5
OCR_LARGEST_SIDE = 3000
# About 50 s per image on a laptop: a mailbox with hundreds of photos is
# described only up to this many, and says so.
MAXIMUM_DESCRIBED = 50
DESCRIPTION_LABEL = "description by the vision model"
NOT_READ = {".zip": "archive", ".rar": "archive", ".7z": "archive", ".exe": "program", ".dll": "program"}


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


# A table row read as plain text loses its column headings ("San Juan
# Lateral 95% 95% 93% 90% 76%"), so a question about one column cannot be
# answered (Experiment 46). Each row is written with its headings instead:
# "San Juan Lateral: 2002 95%; 2003 95%; ...".
def table_lines(
    rows: list[list[str]],
) -> list[str]:
    """Rows of one table as lines, each value paired with its column heading where there is one."""

    rows = [[" ".join(str(cell).split()) for cell in row] for row in rows]
    rows = [row for row in rows if any(row)]

    if len(rows) < 2:
        return [" | ".join(cell for cell in row if cell) for row in rows]

    width = max(len(row) for row in rows)

    # A heading row names columns: a row that is mostly numbers is data. In
    # one spreadsheet the real headings spanned three columns each, so the
    # first data row ("Oct-01 | 945 | 1,090 | 87% ...") was taken as the
    # headings and every value was paired with a number (Experiment 56).
    def names_columns(row: list[str]) -> bool:
        filled = [cell for cell in row if cell]
        values = sum(bool(VALUE_LIKE.match(cell)) and not YEAR_LIKE.match(cell) for cell in filled)

        return len(filled) >= max(2, width // 2) and values <= len(filled) / 3

    header_index = next((index for index, row in enumerate(rows) if names_columns(row)), None)

    if header_index is None:
        return [" | ".join(cell for cell in row if cell) for row in rows]

    header = rows[header_index] + [""] * (width - len(rows[header_index]))
    lines = [" | ".join(cell for cell in row if cell) for row in rows[: header_index + 1]]

    # Only a data table, where most rows fill most columns, is paired; a form
    # laid out in a grid ("DEAL DATE: ... ADDRESS: ...") would be scrambled.
    filled = [sum(bool(cell) for cell in row) for row in rows[header_index + 1 :]]
    columns = sum(bool(cell) for cell in header)

    if sum(count >= 0.6 * columns for count in filled) < 0.6 * len(filled):
        return [" | ".join(cell for cell in row if cell) for row in rows]

    for row in rows[header_index + 1 :]:
        row = row + [""] * (width - len(row))
        label = row[0] if row[0] and not header[0] else ""
        cells = row[1:] if label else row
        names = header[1:] if label else header
        pairs = [f"{name} {value}" if name else value for name, value in zip(names, cells) if value]

        if pairs:
            lines.append((f"{label}: " if label else "") + "; ".join(pairs))

    return lines


YEAR_LIKE = re.compile(r"^(?:(?:19|20)\d{2}|Q[1-4]|FY\d{2,4})$", re.IGNORECASE)
VALUE_LIKE = re.compile(r"^[-+$(]?\d[\d,.]*%?\)?$")


def pair_text_tables(
    lines: list[str],
) -> list[str]:
    """A table typed as text under a row of years ("2002 2003 2004"): each value paired with its year.

    Rows are lines that end with as many numbers as there are years; the
    first line that does not ends the table.
    """

    result, header = [], None

    for line in lines:
        tokens = line.split()

        if len(tokens) >= 3 and all(YEAR_LIKE.match(token) for token in tokens):
            header = tokens
            result.append(line)
            continue

        if header and len(tokens) > len(header) and all(VALUE_LIKE.match(token) for token in tokens[-len(header) :]):
            label = " ".join(tokens[: -len(header)])
            result.append(f"{label}: " + "; ".join(f"{year} {value}" for year, value in zip(header, tokens[-len(header) :])))
            continue

        header = None
        result.append(line)

    return result


def docx_parts(
    path: Path,
) -> list[dict[str, str]]:
    from src.ingestion.documents.docx_reader import extract_docx_record

    record = extract_docx_record(path, source_root=path.parent)
    paragraphs = []
    table, rows = None, []

    def flush():
        if rows:
            paragraphs.extend(table_lines(rows))
            rows.clear()

    for block in record.get("blocks") or []:
        if block.get("block_type") == "table_row":
            if block.get("table_number") != table:
                flush()
                table = block.get("table_number")

            rows.append(str(block.get("raw_text") or block.get("normalized_text") or "").split(" | "))
            continue

        flush()
        table = None
        paragraphs.append(str(block.get("normalized_text") or ""))

    flush()

    return split_parts("\n\n".join(pair_text_tables(paragraphs)))


def html_tables(
    html: str,
) -> list[list[list[str]]]:
    """Every table in an HTML page as rows of cell texts."""

    from html.parser import HTMLParser

    class Tables(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.tables, self.row, self.cell = [], None, None

        def handle_starttag(self, tag, attrs):
            if tag == "table":
                self.tables.append([])
            elif tag == "tr" and self.tables:
                self.row = []
            elif tag in ("td", "th") and self.row is not None:
                self.cell = []

        def handle_endtag(self, tag):
            if tag in ("td", "th") and self.cell is not None and self.row is not None:
                self.row.append(" ".join("".join(self.cell).split()))
                self.cell = None
            elif tag == "tr" and self.row is not None and self.tables:
                self.tables[-1].append(self.row)
                self.row = None

        def handle_data(self, data):
            if self.cell is not None:
                self.cell.append(data)

    parser = Tables()
    parser.feed(html)
    parser.close()

    return [table for table in parser.tables if table]


def html_parts(
    path: Path,
) -> list[dict[str, str]]:
    from src.ingestion.emails.pst_ingest import html_to_text

    html = decode(path.read_bytes())
    tables = html_tables(html)

    # A spreadsheet saved as HTML: each sheet's table, rows paired with their headings.
    if tables:
        return split_parts("\n\n".join(line for table in tables for line in table_lines(table)))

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


def default_ocr(
    path: Path,
) -> str:
    """Tesseract OCR; images larger than OCR_LARGEST_SIDE are shrunk first, on a copy."""

    from PIL import Image

    from src.ingestion.documents.image_text_reader import ocr_image

    with Image.open(path) as image:
        if max(image.size) <= OCR_LARGEST_SIDE:
            return ocr_image(path)

        smaller = image.copy()
        smaller.thumbnail((OCR_LARGEST_SIDE, OCR_LARGEST_SIDE))

    with tempfile.TemporaryDirectory(prefix="fai") as directory:
        copy = Path(directory) / "ocr.png"
        smaller.save(copy)
        return ocr_image(copy)


def server_is_up(
    server_url: str,
    timeout: float = 3.0,
) -> bool:
    """Whether llama-server answers its health check (the URL is its chat endpoint)."""

    from urllib.request import urlopen

    base = server_url.split("/v1/", 1)[0]

    try:
        with urlopen(f"{base}/health", timeout=timeout) as response:
            return response.status == 200

    except Exception:
        return False


def vision_describer(
    server_url: str,
):
    """describe(path) -> the vision model's parsed reply (description, visible_text, objects, ...)."""

    from src.ingestion.images.photo_describer import build_chat_request, parse_model_response, prepare_image_payload, send_chat_request

    def describe(path: Path) -> dict[str, object]:
        response = send_chat_request(build_chat_request(prepare_image_payload(path)), server_url=server_url)

        return parse_model_response(str(response["choices"][0]["message"]["content"]))

    return describe


def description_text(
    parsed: dict[str, object],
) -> str:
    """The model's description as one passage, marked as the model's."""

    text = f"Described by the vision model (not text from the evidence): {' '.join(str(parsed.get('description') or '').split())}"
    objects = [str(item) for item in parsed.get("objects") or []]

    if objects:
        text += f" Objects: {', '.join(objects)}."

    if parsed.get("people_count"):
        text += f" People visible: {parsed['people_count']}."

    if parsed.get("visible_text"):
        text += f" Text the model saw: “{' '.join(str(parsed['visible_text']).split())}”."

    return text


def readable_share(
    text: str,
) -> float:
    """The share of words with 4 or more letters, or with digits: low for OCR noise."""

    words = text.split()

    if not words:
        return 0.0

    def readable(word: str) -> bool:
        core = word.strip(".,;:!?()[]{}\"'“”‘’$%*-—")
        return (core.isalpha() and len(core) >= 4) or (any(character.isdigit() for character in core) and len(core) >= 2)

    return sum(readable(word) for word in words) / len(words)


def image_parts(
    path: Path,
    entry: dict[str, object],
    ocr=default_ocr,
    describer=None,
) -> list[dict[str, str]]:
    """An image's metadata line and the text OCR finds in it; small images give nothing."""

    from PIL import Image

    from src.ingestion.images.photo_reader import extract_exif_metadata

    with Image.open(path) as image:
        width, height = image.size
        metadata = extract_exif_metadata(image)

    entry["image"] = {"width": width, "height": height, "has_exif": bool(metadata.get("has_exif")), "has_gps": bool(metadata.get("gps"))}

    if min(width, height) < SMALL_IMAGE_SIDE:
        entry["reason"] = "small image (likely a logo or icon)"
        return []

    facts = [f"Image, {width} × {height} pixels"]
    camera = " ".join(str(metadata.get(key) or "") for key in ("camera_make", "camera_model")).strip()

    if metadata.get("capture_time"):
        facts.append(f"taken {metadata['capture_time']}")

    if camera:
        facts.append(f"with {camera}")

    gps = metadata.get("gps") or {}

    if gps.get("latitude") is not None and gps.get("longitude") is not None:
        facts.append(f"at GPS {gps['latitude']:.5f}, {gps['longitude']:.5f}")

    if metadata.get("software"):
        facts.append(f"software: {metadata['software']}")

    parts = [{"label": "metadata", "text": "; ".join(facts)}]
    text = " ".join(str(ocr(path) or "").split())
    entry["image"]["ocr_words"] = len(text.split())
    entry["image"]["ocr_kept"] = len(text.split()) >= MINIMUM_OCR_WORDS and readable_share(text) >= MINIMUM_READABLE_SHARE

    if entry["image"]["ocr_kept"]:
        parts += split_parts(text, "text in the image")

    if describer is not None:
        try:
            parts.append({"label": DESCRIPTION_LABEL, "text": description_text(describer(path))})
            entry["image"]["described"] = True

        except Exception as error:
            entry["image"]["described"] = False
            entry["image"]["description_error"] = type(error).__name__

    return parts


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
    ocr=default_ocr,
    describer=None,
) -> dict[str, int]:
    """Add each message's attachment text to its record as "attachment_texts"; return counts.

    describer(path), when given, describes image attachments (vision_describer).
    """

    described = [0]

    def limited_describer(path: Path):
        if described[0] >= MAXIMUM_DESCRIBED:
            raise RuntimeError("description limit reached")

        described[0] += 1
        return describer(path)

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

            if suffix not in TEXT_KINDS and suffix not in DIRECT_KINDS and suffix not in CONVERTED and suffix not in IMAGE_KINDS:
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

            if suffix in IMAGE_KINDS:
                read_image_into(entry, copy, ocr, limited_describer if describer else None)
                continue

            kind = TEXT_KINDS.get(suffix) or DIRECT_KINDS[suffix]
            read_into(entry, copy, kind)

    # LibreOffice computes date formulas and fields on the day it converts a
    # file (Issue 40); the days of reading are kept to recognise them.
    reading_days = {date.today()}

    for target, items in pending.items():
        output = work_directory / "converted" / target

        try:
            converter([copy for _, copy, _ in items], target, output, work_directory / "profile")

        except Exception as error:
            for entry, _, _ in items:
                entry.update(status="not read", reason=f"conversion failed: {error}")
            continue

        reading_days.add(date.today())

        for entry, copy, kind in items:
            converted = output / f"{copy.stem}.{target}"

            if converted.is_file():
                read_into(entry, converted, kind)

                if entry.get("status") == "read":
                    from src.ingestion.emails.stored_dates import fix_reading_dates, volatile_cells

                    entry["parts"], fixed = fix_reading_dates(entry["parts"], reading_days, volatile_cells(copy))
                    entry.update(dates_marked=fixed["marked"], dates_restored=fixed["restored"])
            else:
                entry.update(status="not read", reason="conversion failed")

    counts = {"attachments": len(results), "read": 0, "not_read": 0, "cut": 0, "described": 0, "reading_dates_marked": 0, "stored_dates_restored": 0}

    for path, record in records.items():
        texts = [entry for (record_path, _, _), entry in results.items() if record_path == path]

        for entry in texts:
            counts["read" if entry["status"] == "read" else "not_read"] += 1
            counts["cut"] += bool(entry.get("cut"))
            counts["described"] += bool((entry.get("image") or {}).get("described"))
            counts["reading_dates_marked"] += entry.get("dates_marked", 0)
            counts["stored_dates_restored"] += entry.get("dates_restored", 0)

        if texts:
            record["attachment_texts"] = texts
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    return counts


def read_image_into(
    entry: dict[str, object],
    path: Path,
    ocr,
    describer=None,
) -> None:
    """Fill an image attachment's entry with its metadata, text and description, or why not."""

    try:
        parts = image_parts(path, entry, ocr, describer)

    except Exception as error:
        entry.update(status="not read", reason=f"could not be read: {type(error).__name__}")
        return

    if not parts:
        entry.update(status="not read", reason=entry.get("reason") or "no text found")
        return

    entry.update(status="read", parts=parts, cut=False)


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
