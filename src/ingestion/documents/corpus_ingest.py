"""Batch ingestion workflow for the routed forensic PDF corpus."""

import argparse
import json
from pathlib import Path

from src.ingestion.documents.document_reader import (
    extract_document_record,
    load_extraction_routing_plan,
    save_document_record,
)


SOURCE_ROOT = Path(
    "evidence/source_files"
)

ROUTING_FILE = Path(
    "outputs/corpus_inventory/extraction_routing_plan.csv"
)

OUTPUT_DIRECTORY = Path(
    "outputs/source_documents"
)

SUMMARY_FILE = Path(
    "outputs/source_documents/ingestion_summary.json"
)


def find_pdf_files(
    source_root: Path,
) -> list[Path]:
    """Find every PDF recursively under the evidence source root."""

    return sorted(
        (
            file_path
            for file_path in source_root.rglob("*")
            if (
                file_path.is_file()
                and file_path.suffix.lower() == ".pdf"
            )
        ),
        key=lambda file_path: str(
            file_path.relative_to(
                source_root
            )
        ).lower(),
    )


def ingest_corpus(
    maximum_files: int | None = None,
) -> dict[str, object]:
    """Ingest routed PDF evidence into structured JSON records."""

    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(
            f"Evidence source directory not found: {SOURCE_ROOT}"
        )

    routing_plan = load_extraction_routing_plan(
        ROUTING_FILE
    )

    pdf_files = find_pdf_files(
        SOURCE_ROOT
    )

    if maximum_files is not None:
        pdf_files = pdf_files[
            :maximum_files
        ]

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: list[
        dict[str, object]
    ] = []

    successful_files = 0
    failed_files = 0
    total_pages = 0

    print(
        "=" * 80
    )
    print(
        "ROUTED FORENSIC PDF INGESTION"
    )
    print(
        "=" * 80
    )
    print(
        f"PDF files selected: {len(pdf_files)}"
    )
    print()

    for index, file_path in enumerate(
        pdf_files,
        start=1,
    ):
        relative_path = str(
            file_path.relative_to(
                SOURCE_ROOT
            )
        )

        print(
            f"[{index}/{len(pdf_files)}] "
            f"{relative_path}"
        )

        try:
            record = extract_document_record(
                file_path=file_path,
                source_root=SOURCE_ROOT,
                routing_plan=routing_plan,
            )

            output_path = save_document_record(
                record=record,
                output_directory=OUTPUT_DIRECTORY,
            )

            page_count = int(
                record["page_count"]
            )

            total_pages += page_count
            successful_files += 1

            results.append(
                {
                    "relative_path": (
                        relative_path
                    ),
                    "file_name": (
                        file_path.name
                    ),
                    "sha256": (
                        record["sha256"]
                    ),
                    "page_count": (
                        page_count
                    ),
                    "status": (
                        "success"
                    ),
                    "output_path": str(
                        output_path
                    ),
                }
            )

            print(
                f"  Success: {page_count} pages"
            )

        except Exception as error:
            failed_files += 1

            results.append(
                {
                    "relative_path": (
                        relative_path
                    ),
                    "file_name": (
                        file_path.name
                    ),
                    "status": (
                        "failed"
                    ),
                    "error": str(
                        error
                    ),
                }
            )

            print(
                f"  FAILED: {error}"
            )

        print()

    summary = {
        "source_root": str(
            SOURCE_ROOT
        ),
        "routing_file": str(
            ROUTING_FILE
        ),
        "output_directory": str(
            OUTPUT_DIRECTORY
        ),
        "files_selected": len(
            pdf_files
        ),
        "successful_files": (
            successful_files
        ),
        "failed_files": (
            failed_files
        ),
        "pages_processed": (
            total_pages
        ),
        "results": (
            results
        ),
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "=" * 80
    )
    print(
        "INGESTION SUMMARY"
    )
    print(
        "=" * 80
    )
    print(
        f"Files selected:     {len(pdf_files)}"
    )
    print(
        f"Successful files:   {successful_files}"
    )
    print(
        f"Failed files:       {failed_files}"
    )
    print(
        f"Pages processed:    {total_pages}"
    )
    print()
    print(
        f"Summary: {SUMMARY_FILE}"
    )

    return summary


def main() -> None:
    """Run corpus ingestion from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Ingest the routed forensic PDF corpus."
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only the first N PDFs. "
            "Useful for testing."
        ),
    )

    arguments = parser.parse_args()

    if (
        arguments.limit is not None
        and arguments.limit < 1
    ):
        parser.error(
            "--limit must be at least 1."
        )

    ingest_corpus(
        maximum_files=arguments.limit
    )


if __name__ == "__main__":
    main()