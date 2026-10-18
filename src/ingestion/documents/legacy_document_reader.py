"""Extract forensic text records from legacy .doc and .rtf files.

LibreOffice converts a working copy of each file to DOCX, then the
existing DOCX reader extracts the text. The evidence file is never
opened by LibreOffice, and the record keeps the original file's hash.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from src.ingestion.documents.docx_reader import (
    DEFAULT_OUTPUT_DIRECTORY,
    DEFAULT_SOURCE_ROOT,
    calculate_sha256,
    extract_docx_record,
    get_relative_path,
)


LEGACY_EXTENSIONS = {
    ".doc",
    ".rtf",
}

SUMMARY_FILE_NAME = "legacy_conversion_summary.json"

SOFFICE_CANDIDATES = (
    Path("C:/Program Files/LibreOffice/program/soffice.exe"),
    Path("C:/Program Files (x86)/LibreOffice/program/soffice.exe"),
)

INSTALL_COMMAND = (
    "winget install --id TheDocumentFoundation.LibreOffice -e"
)

CONVERSION_TIMEOUT_SECONDS = 180


def find_soffice() -> Path | None:
    """Locate the LibreOffice command-line program, or None."""

    on_path = shutil.which(
        "soffice"
    )

    if on_path is not None:
        return Path(
            on_path
        )

    for candidate in SOFFICE_CANDIDATES:
        if candidate.is_file():
            return candidate

    return None


def find_legacy_documents(
    source_root: Path,
) -> list[Path]:
    """Find every .doc and .rtf file recursively under the source root."""

    return sorted(
        (
            file_path
            for file_path in source_root.rglob("*")
            if (
                file_path.is_file()
                and file_path.suffix.lower()
                in LEGACY_EXTENSIONS
            )
        ),
        key=lambda file_path: str(
            file_path.relative_to(
                source_root
            )
        ).lower(),
    )


def build_soffice_command(
    soffice_path: Path,
    input_path: Path,
    output_directory: Path,
    profile_directory: Path,
) -> list[str]:
    """Build a headless LibreOffice DOCX conversion command.

    A separate profile lets conversion run even while LibreOffice is
    open elsewhere, and keeps the user's own settings untouched.
    """

    return [
        str(soffice_path),
        f"-env:UserInstallation={profile_directory.resolve().as_uri()}",
        "--headless",
        "--norestore",
        "--convert-to",
        "docx",
        "--outdir",
        str(output_directory),
        str(input_path),
    ]


def convert_to_docx(
    source_path: Path,
    work_directory: Path,
    soffice_path: Path,
    expected_sha256: str,
) -> Path:
    """Convert a working copy of a legacy document to DOCX.

    The evidence file is copied first, so LibreOffice never opens it
    and cannot leave lock files next to it.
    """

    input_directory = work_directory / "input"
    output_directory = work_directory / "output"
    profile_directory = work_directory / "profile"

    for directory in (
        input_directory,
        output_directory,
        profile_directory,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    working_copy = (
        input_directory
        / source_path.name
    )

    shutil.copy2(
        source_path,
        working_copy,
    )

    if calculate_sha256(working_copy) != expected_sha256:
        raise RuntimeError(
            f"Working copy of {source_path.name} does not match "
            "the evidence file hash."
        )

    completed = subprocess.run(
        build_soffice_command(
            soffice_path=soffice_path,
            input_path=working_copy,
            output_directory=output_directory,
            profile_directory=profile_directory,
        ),
        capture_output=True,
        text=True,
        timeout=CONVERSION_TIMEOUT_SECONDS,
    )

    converted_path = (
        output_directory
        / f"{working_copy.stem}.docx"
    )

    if not converted_path.is_file():
        details = (
            completed.stderr
            or completed.stdout
            or f"exit code {completed.returncode}"
        ).strip()

        raise RuntimeError(
            f"LibreOffice could not convert {source_path.name}: "
            f"{details}"
        )

    return converted_path


def extract_legacy_document_record(
    file_path: Path,
    source_root: Path,
    soffice_path: Path,
) -> dict[str, object]:
    """Extract a structured forensic evidence record from a .doc or .rtf."""

    sha256 = calculate_sha256(
        file_path
    )

    # Conversion files can stay locked briefly on Windows.
    with tempfile.TemporaryDirectory(
        ignore_cleanup_errors=True,
    ) as work_directory:
        converted_path = convert_to_docx(
            source_path=file_path,
            work_directory=Path(work_directory),
            soffice_path=soffice_path,
            expected_sha256=sha256,
        )

        intermediate_sha256 = calculate_sha256(
            converted_path
        )

        record = extract_docx_record(
            converted_path,
            source_root=converted_path.parent,
        )

    if calculate_sha256(file_path) != sha256:
        raise RuntimeError(
            f"Evidence file changed during conversion: {file_path.name}"
        )

    record.update(
        {
            "file_name": file_path.name,
            "relative_path": get_relative_path(
                file_path=file_path,
                source_root=source_root,
            ),
            "file_type": file_path.suffix.lower().lstrip("."),
            "sha256": sha256,
            "extraction_method": "libreoffice-docx+python-docx",
            "conversion": {
                "tool": "LibreOffice",
                "intermediate_format": "docx",
                "intermediate_sha256": intermediate_sha256,
            },
        }
    )

    return record


def build_output_path(
    record: dict[str, object],
    output_directory: Path,
) -> Path:
    """Build an output path that keeps the source extension.

    letter.doc gets letter.doc.json, so it never overwrites the
    letter.docx.json written by the DOCX reader.
    """

    relative_path = Path(
        str(record["relative_path"])
    )

    return (
        output_directory
        / relative_path.parent
        / f"{relative_path.name}.json"
    )


def save_legacy_document_record(
    record: dict[str, object],
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> Path:
    """Save a legacy document evidence record as JSON."""

    output_path = build_output_path(
        record=record,
        output_directory=output_directory,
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


def process_legacy_documents(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    soffice_path: Path | None = None,
) -> dict[str, object]:
    """Extract and save records for every .doc and .rtf under a folder."""

    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Evidence source directory not found: {source_root}"
        )

    if soffice_path is None:
        soffice_path = find_soffice()

    if soffice_path is None:
        raise RuntimeError(
            "LibreOffice was not found. Install it with:\n"
            f"  {INSTALL_COMMAND}"
        )

    legacy_files = find_legacy_documents(
        source_root
    )

    results = []
    successful_files = 0

    for index, file_path in enumerate(
        legacy_files,
        start=1,
    ):
        relative_path = get_relative_path(
            file_path=file_path,
            source_root=source_root,
        )

        print(
            f"[{index}/{len(legacy_files)}] {relative_path}"
        )

        try:
            record = extract_legacy_document_record(
                file_path=file_path,
                source_root=source_root,
                soffice_path=soffice_path,
            )

            output_path = save_legacy_document_record(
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

        print(
            f"  Success: {record['content_block_count']} blocks"
        )

    summary = {
        "source_root": str(source_root),
        "output_directory": str(output_directory),
        "soffice_path": str(soffice_path),
        "files_selected": len(legacy_files),
        "successful_files": successful_files,
        "failed_files": len(legacy_files) - successful_files,
        "results": results,
    }

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output_directory / SUMMARY_FILE_NAME).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    """Run legacy document extraction from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Extract forensic records from .doc and .rtf evidence."
        )
    )

    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    arguments = parser.parse_args()

    summary = process_legacy_documents(
        source_root=arguments.source_root,
        output_directory=arguments.output_directory,
    )

    print()
    print("=" * 80)
    print("LEGACY DOCUMENT SUMMARY")
    print("=" * 80)
    print(f"Files selected:     {summary['files_selected']}")
    print(f"Successful files:   {summary['successful_files']}")
    print(f"Failed files:       {summary['failed_files']}")
    print()
    print(
        "Summary: "
        f"{Path(summary['output_directory']) / SUMMARY_FILE_NAME}"
    )


if __name__ == "__main__":
    main()
