"""Add PDF annotations (comments, highlights, notes) to PDF records.

Page text extraction does not see annotations, so reviewer notes and
highlights would otherwise be invisible to search and entity analysis.

Each PDF record gets the full annotation list. Written comments also
become text blocks, so they are searched and analysed. Highlighted
words are kept with their annotation but not added as text, because
they are already part of the page text.

Annotation authors and dates are whatever the PDF software recorded.
They can be edited, so treat them as claims, not verified facts.
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pymupdf

from src.ingestion.documents.docx_reader import (
    DEFAULT_OUTPUT_DIRECTORY,
    DEFAULT_SOURCE_ROOT,
)
from src.ingestion.documents.document_reader import (
    calculate_sha256,
    normalize_extracted_text,
)


SUMMARY_FILE_NAME = "pdf_annotation_summary.json"

ANNOTATION_BLOCK_TYPE = "pdf_annotation"

EXTRACTION_METHOD = "pymupdf-annotations"

# Stamped on every page by software (court reporters, "confidential"),
# not added by a reviewer. Kept in the annotation list but not counted.
PAGE_STAMP_TYPES = {
    "Watermark",
}

# Annotations that mark existing words on the page.
TEXT_MARKUP_TYPES = {
    "Highlight",
    "Underline",
    "StrikeOut",
    "Squiggly",
}

PDF_DATE_PATTERN = re.compile(
    r"^(?:D:)?(\d{4})(\d{2})(\d{2})"
    r"(?:(\d{2})(\d{2})(\d{2})?)?"
    r"(?:(Z)|([+-])(\d{2})'?(\d{2})?'?)?$"
)


def parse_pdf_date(
    value: object,
) -> str | None:
    """Convert a PDF date such as D:20231129103000-07'00' to ISO 8601."""

    if not isinstance(value, str):
        return None

    match = PDF_DATE_PATTERN.match(
        value.strip()
    )

    if match is None:
        return None

    (
        year,
        month,
        day,
        hour,
        minute,
        second,
        utc,
        sign,
        offset_hours,
        offset_minutes,
    ) = match.groups()

    try:
        parsed = datetime(
            int(year),
            int(month),
            int(day),
            int(hour or 0),
            int(minute or 0),
            int(second or 0),
        )

    except ValueError:
        return None

    if hour is None:
        return parsed.date().isoformat()

    iso_value = parsed.isoformat()

    if utc:
        iso_value += "+00:00"

    elif sign:
        iso_value += f"{sign}{offset_hours}:{offset_minutes or '00'}"

    return iso_value


def extract_marked_text(
    page: pymupdf.Page,
    annotation: pymupdf.Annot,
) -> str | None:
    """Return the page words covered by a highlight-style annotation."""

    vertices = annotation.vertices

    if not vertices:
        return None

    marked_rectangles = [
        pymupdf.Quad(
            vertices[index:index + 4]
        ).rect
        for index in range(0, len(vertices) - 3, 4)
    ]

    words = [
        word[4]
        for word in page.get_text("words")
        if any(
            rectangle.contains(
                pymupdf.Point(
                    (word[0] + word[2]) / 2,
                    (word[1] + word[3]) / 2,
                )
            )
            for rectangle in marked_rectangles
        )
    ]

    return " ".join(words) or None


def extract_pdf_annotations(
    file_path: Path,
) -> list[dict[str, object]]:
    """Read every annotation in a PDF, in page order."""

    annotations = []

    document = pymupdf.open(
        file_path
    )

    try:
        for page in document:
            for annotation in page.annots():
                annotation_type = annotation.type[1]
                info = annotation.info

                annotations.append(
                    {
                        "annotation_number": len(annotations) + 1,
                        "page_number": page.number + 1,
                        "type": annotation_type,
                        "author": info.get("title") or None,
                        "subject": info.get("subject") or None,
                        "content": (
                            info.get("content") or ""
                        ).strip(),
                        "created": parse_pdf_date(
                            info.get("creationDate")
                        ),
                        "modified": parse_pdf_date(
                            info.get("modDate")
                        ),
                        "marked_text": (
                            extract_marked_text(
                                page,
                                annotation,
                            )
                            if annotation_type in TEXT_MARKUP_TYPES
                            else None
                        ),
                    }
                )

    finally:
        document.close()

    return annotations


def build_annotation_blocks(
    annotations: list[dict[str, object]],
    first_block_number: int = 1,
) -> list[dict[str, object]]:
    """Turn annotation comments into text blocks for analysis."""

    commented = [
        annotation
        for annotation in annotations
        if annotation["content"]
    ]

    return [
        {
            "block_number": block_number,
            "block_type": ANNOTATION_BLOCK_TYPE,
            "raw_text": annotation["content"],
            "normalized_text": normalize_extracted_text(
                annotation["content"]
            ),
            "extraction_method": EXTRACTION_METHOD,
            "page_number": annotation["page_number"],
            "annotation_number": annotation["annotation_number"],
            "annotation_type": annotation["type"],
            "author": annotation["author"],
            "created": annotation["created"],
        }
        for block_number, annotation in enumerate(
            commented,
            start=first_block_number,
        )
    ]


def add_annotations_to_record(
    record: dict[str, object],
    annotations: list[dict[str, object]],
) -> dict[str, object]:
    """Return a copy of a record with its annotations replaced."""

    updated = dict(
        record
    )

    other_blocks = [
        block
        for block in record.get("blocks") or []
        if block.get("block_type") != ANNOTATION_BLOCK_TYPE
    ]

    next_block_number = max(
        (
            int(block.get("block_number") or 0)
            for block in other_blocks
        ),
        default=0,
    ) + 1

    reviewer_annotations = [
        annotation
        for annotation in annotations
        if annotation["type"] not in PAGE_STAMP_TYPES
    ]

    updated["blocks"] = other_blocks + build_annotation_blocks(
        reviewer_annotations,
        first_block_number=next_block_number,
    )

    updated["annotations"] = annotations
    updated["annotation_count"] = len(reviewer_annotations)
    updated["annotation_types"] = dict(
        sorted(
            Counter(
                annotation["type"]
                for annotation in reviewer_annotations
            ).items()
        )
    )
    updated["page_stamp_count"] = (
        len(annotations)
        - len(reviewer_annotations)
    )
    updated["annotation_extraction_method"] = EXTRACTION_METHOD

    return updated


def is_pdf_record(
    record: object,
) -> bool:
    """Return whether a loaded JSON file is a PDF evidence record."""

    if not (
        isinstance(record, dict)
        and isinstance(record.get("sha256"), str)
        and isinstance(record.get("relative_path"), str)
        and isinstance(record.get("pages"), list)
    ):
        return False

    return (
        record.get("file_extension") == ".pdf"
        or Path(record["relative_path"]).suffix.lower() == ".pdf"
    )


def process_pdf_annotations(
    record_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    source_root: Path = DEFAULT_SOURCE_ROOT,
) -> dict[str, object]:
    """Add annotations to every PDF record under the record folder."""

    pdfs_checked = 0
    pdfs_with_annotations = []
    failures = []
    type_counts = Counter()
    comment_blocks = 0
    page_stamps = 0
    pdfs_with_page_stamps = 0

    for record_path in sorted(
        record_directory.rglob("*.json")
    ):
        try:
            record = json.loads(
                record_path.read_text(
                    encoding="utf-8"
                )
            )

        except (OSError, json.JSONDecodeError):
            continue

        if not is_pdf_record(record):
            continue

        pdfs_checked += 1
        relative_path = record["relative_path"]

        try:
            source_path = (
                source_root
                / relative_path
            )

            if calculate_sha256(source_path) != record["sha256"]:
                raise ValueError(
                    "Source PDF has changed since ingestion; "
                    "re-ingest it before reading annotations."
                )

            annotations = extract_pdf_annotations(
                source_path
            )

        except Exception as error:
            failures.append(
                {
                    "relative_path": relative_path,
                    "error": str(error),
                }
            )

            print(
                f"FAILED: {relative_path}: {error}"
            )

            continue

        updated = add_annotations_to_record(
            record,
            annotations,
        )

        record_path.write_text(
            json.dumps(
                updated,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if updated["page_stamp_count"]:
            page_stamps += updated["page_stamp_count"]
            pdfs_with_page_stamps += 1

        if not updated["annotation_count"]:
            continue

        record_comment_blocks = sum(
            1
            for block in updated["blocks"]
            if block.get("block_type") == ANNOTATION_BLOCK_TYPE
        )

        comment_blocks += record_comment_blocks
        type_counts.update(
            updated["annotation_types"]
        )

        pdfs_with_annotations.append(
            {
                "relative_path": relative_path,
                "annotation_count": updated["annotation_count"],
                "annotation_types": updated["annotation_types"],
                "comment_blocks": record_comment_blocks,
            }
        )

        print(
            f"{relative_path}: {updated['annotation_count']} "
            f"annotations {updated['annotation_types']}"
        )

    summary = {
        "record_directory": str(record_directory),
        "source_root": str(source_root),
        "pdfs_checked": pdfs_checked,
        "pdfs_with_annotations": pdfs_with_annotations,
        "annotation_type_counts": dict(
            sorted(type_counts.items())
        ),
        "comment_blocks": comment_blocks,
        "page_stamps": page_stamps,
        "pdfs_with_page_stamps": pdfs_with_page_stamps,
        "failed_files": len(failures),
        "failures": failures,
    }

    record_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    (record_directory / SUMMARY_FILE_NAME).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    """Add PDF annotations to the corpus records from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Add PDF annotations to PDF evidence records."
        )
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
    )

    arguments = parser.parse_args()

    summary = process_pdf_annotations(
        record_directory=arguments.record_directory,
        source_root=arguments.source_root,
    )

    print()
    print("=" * 80)
    print("PDF ANNOTATION SUMMARY")
    print("=" * 80)
    print(f"PDFs checked:            {summary['pdfs_checked']}")
    print(f"PDFs with annotations:   {len(summary['pdfs_with_annotations'])}")
    print(f"Comment blocks added:    {summary['comment_blocks']}")
    print(
        f"Page stamps (not counted): {summary['page_stamps']} "
        f"in {summary['pdfs_with_page_stamps']} PDFs"
    )
    print(f"Failed files:            {summary['failed_files']}")
    print()
    print("Reviewer annotation types:")

    for annotation_type, count in summary["annotation_type_counts"].items():
        print(f"  {annotation_type}: {count}")


if __name__ == "__main__":
    main()
