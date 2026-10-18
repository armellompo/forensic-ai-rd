"""Extract forensic text records from DOCX files."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentObject
from docx.table import Table
from docx.text.paragraph import Paragraph


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_SOURCE_ROOT = (
    PROJECT_ROOT
    / "evidence"
    / "source_files"
)

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_documents"
)


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def normalize_text(text: str) -> str:
    """Normalize extracted text while preserving the raw version separately."""

    text = text.replace(
        "\u00a0",
        " ",
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def validate_docx_file(
    file_path: Path,
) -> None:
    """Validate that the input path is an existing DOCX file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"DOCX file does not exist: "
            f"{file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Path is not a file: "
            f"{file_path}"
        )

    if file_path.suffix.lower() != ".docx":
        raise ValueError(
            f"Expected a .docx file, received: "
            f"{file_path.suffix}"
        )


def iter_document_blocks(
    document: DocumentObject,
):
    """Yield paragraphs and tables in their original document order."""

    for child in (
        document.element.body.iterchildren()
    ):
        if child.tag.endswith(
            "}p"
        ):
            yield Paragraph(
                child,
                document,
            )

        elif child.tag.endswith(
            "}tbl"
        ):
            yield Table(
                child,
                document,
            )


def extract_paragraph_record(
    paragraph: Paragraph,
    block_number: int,
    paragraph_number: int,
) -> dict[str, object] | None:
    """Convert a DOCX paragraph into an evidence record."""

    raw_text = paragraph.text

    normalized_text = (
        normalize_text(
            raw_text
        )
    )

    if not normalized_text:
        return None

    style_name = None

    if paragraph.style is not None:
        style_name = (
            paragraph.style.name
        )

    return {
        "block_number": block_number,
        "block_type": "paragraph",
        "paragraph_number": (
            paragraph_number
        ),
        "style": style_name,
        "raw_text": raw_text,
        "normalized_text": (
            normalized_text
        ),
        "extraction_method": (
            "python-docx"
        ),
    }


def extract_table_records(
    table: Table,
    block_number: int,
    table_number: int,
) -> list[dict[str, object]]:
    """Convert DOCX table rows into evidence records."""

    records = []

    for row_number, row in enumerate(
        table.rows,
        start=1,
    ):
        cell_texts = []

        for cell in row.cells:
            cell_text = normalize_text(
                cell.text
            )

            cell_texts.append(
                cell_text
            )

        raw_text = " | ".join(
            cell_texts
        )

        normalized_text = (
            normalize_text(
                raw_text
            )
        )

        if not normalized_text:
            continue

        records.append(
            {
                "block_number": (
                    block_number
                ),
                "block_type": (
                    "table_row"
                ),
                "table_number": (
                    table_number
                ),
                "row_number": (
                    row_number
                ),
                "cell_count": len(
                    row.cells
                ),
                "raw_text": (
                    raw_text
                ),
                "normalized_text": (
                    normalized_text
                ),
                "extraction_method": (
                    "python-docx"
                ),
            }
        )

    return records


def get_relative_path(
    file_path: Path,
    source_root: Path,
) -> str:
    """Create a stable relative source path."""

    try:
        relative_path = (
            file_path.resolve().relative_to(
                source_root.resolve()
            )
        )

        return str(
            relative_path
        )

    except ValueError:
        return file_path.name


def extract_docx_record(
    file_path: Path,
    source_root: Path = DEFAULT_SOURCE_ROOT,
) -> dict[str, object]:
    """Extract a structured forensic evidence record from a DOCX file."""

    validate_docx_file(
        file_path
    )

    sha256 = calculate_sha256(
        file_path
    )

    document = Document(
        file_path
    )

    blocks = []

    paragraph_number = 0
    table_number = 0
    block_number = 0

    for block in iter_document_blocks(
        document
    ):
        block_number += 1

        if isinstance(
            block,
            Paragraph,
        ):
            paragraph_number += 1

            record = (
                extract_paragraph_record(
                    paragraph=block,
                    block_number=(
                        block_number
                    ),
                    paragraph_number=(
                        paragraph_number
                    ),
                )
            )

            if record is not None:
                blocks.append(
                    record
                )

        elif isinstance(
            block,
            Table,
        ):
            table_number += 1

            table_records = (
                extract_table_records(
                    table=block,
                    block_number=(
                        block_number
                    ),
                    table_number=(
                        table_number
                    ),
                )
            )

            blocks.extend(
                table_records
            )

    combined_raw_text = "\n\n".join(
        str(
            block["raw_text"]
        )
        for block in blocks
    )

    combined_normalized_text = (
        "\n\n".join(
            str(
                block[
                    "normalized_text"
                ]
            )
            for block in blocks
        )
    )

    return {
        "file_name": file_path.name,
        "relative_path": (
            get_relative_path(
                file_path=file_path,
                source_root=source_root,
            )
        ),
        "file_type": "docx",
        "sha256": sha256,
        "extraction_method": (
            "python-docx"
        ),
        "paragraph_count": (
            paragraph_number
        ),
        "table_count": (
            table_number
        ),
        "content_block_count": (
            len(blocks)
        ),
        "raw_text": (
            combined_raw_text
        ),
        "normalized_text": (
            combined_normalized_text
        ),
        "blocks": blocks,
    }


def build_output_path(
    record: dict[str, object],
    output_directory: Path,
) -> Path:
    """Build an output JSON path while preserving source-folder identity."""

    relative_path = Path(
        str(
            record["relative_path"]
        )
    )

    output_path = (
        output_directory
        / relative_path
    )

    output_path = (
        output_path.with_suffix(
            ".docx.json"
        )
    )

    return output_path


def save_docx_record(
    record: dict[str, object],
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> Path:
    """Save a DOCX evidence record as JSON."""

    output_path = build_output_path(
        record=record,
        output_directory=(
            output_directory
        ),
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return output_path


DOCX_SUMMARY_FILE_NAME = "docx_ingestion_summary.json"


def find_docx_files(
    source_root: Path,
) -> list[Path]:
    """Find every DOCX file under the source root.

    Word's temporary "~$" lock files are skipped; they are not documents.
    """

    return sorted(
        (
            file_path
            for file_path in source_root.rglob("*")
            if (
                file_path.is_file()
                and file_path.suffix.lower() == ".docx"
                and not file_path.name.startswith("~$")
            )
        ),
        key=lambda file_path: str(
            file_path.relative_to(
                source_root
            )
        ).lower(),
    )


def process_docx_directory(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, object]:
    """Extract and save records for every DOCX under a folder."""

    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Evidence source directory not found: {source_root}"
        )

    docx_files = find_docx_files(
        source_root
    )

    results = []
    successful_files = 0

    for index, file_path in enumerate(
        docx_files,
        start=1,
    ):
        relative_path = get_relative_path(
            file_path=file_path,
            source_root=source_root,
        )

        print(
            f"[{index}/{len(docx_files)}] {relative_path}"
        )

        try:
            record = extract_docx_record(
                file_path=file_path,
                source_root=source_root,
            )

            output_path = save_docx_record(
                record=record,
                output_directory=output_directory,
            )

        except Exception as error:
            results.append(
                {
                    "relative_path": relative_path,
                    "status": "failed",
                    "error": str(error),
                }
            )

            print(
                f"  FAILED: {error}"
            )

            continue

        successful_files += 1

        results.append(
            {
                "relative_path": relative_path,
                "sha256": record["sha256"],
                "status": "success",
                "content_block_count": record["content_block_count"],
                "output_path": str(output_path),
            }
        )

    summary = {
        "source_root": str(source_root),
        "output_directory": str(output_directory),
        "files_selected": len(docx_files),
        "successful_files": successful_files,
        "failed_files": len(docx_files) - successful_files,
        "results": results,
    }

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output_directory / DOCX_SUMMARY_FILE_NAME).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    """Run DOCX extraction from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Extract forensic text and "
            "metadata from a DOCX file."
        )
    )

    parser.add_argument(
        "docx_path",
        type=Path,
        nargs="?",
        default=None,
        help=(
            "Path to the DOCX file. "
            "Omit to process every DOCX "
            "under the source root."
        ),
    )

    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help=(
            "Root directory used to "
            "calculate the relative "
            "evidence path."
        ),
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help=(
            "Directory where the "
            "JSON evidence record "
            "will be saved."
        ),
    )

    args = parser.parse_args()

    if args.docx_path is None:
        summary = process_docx_directory(
            source_root=args.source_root,
            output_directory=args.output_directory,
        )

        print(
            f"DOCX files: {summary['files_selected']}, "
            f"successful: {summary['successful_files']}, "
            f"failed: {summary['failed_files']}"
        )

        return

    record = extract_docx_record(
        file_path=args.docx_path,
        source_root=args.source_root,
    )

    output_path = save_docx_record(
        record=record,
        output_directory=(
            args.output_directory
        ),
    )

    print(
        f"File: "
        f"{record['file_name']}"
    )

    print(
        f"Relative path: "
        f"{record['relative_path']}"
    )

    print(
        f"SHA-256: "
        f"{record['sha256']}"
    )

    print(
        f"Paragraphs: "
        f"{record['paragraph_count']}"
    )

    print(
        f"Tables: "
        f"{record['table_count']}"
    )

    print(
        f"Content blocks: "
        f"{record['content_block_count']}"
    )

    print(
        f"Output: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()