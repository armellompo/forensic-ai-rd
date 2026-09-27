"""Backfill page classification metadata into existing corpus JSON records."""

import json
from collections import Counter
from pathlib import Path

from src.ingestion.documents.document_reader import (
    classify_page_status,
    load_extraction_routing_plan,
)


DOCUMENT_DIRECTORY = Path(
    "outputs/source_documents"
)

ROUTING_FILE = Path(
    "outputs/corpus_inventory/extraction_routing_plan.csv"
)

SUMMARY_FILE = Path(
    "outputs/corpus_inventory/page_metadata_backfill_summary.json"
)


def find_document_records() -> list[Path]:
    """Find corpus document JSON files without including summary files."""

    return sorted(
        file_path
        for file_path in DOCUMENT_DIRECTORY.glob("*.json")
        if file_path.name != "ingestion_summary.json"
    )


def backfill_document(
    json_path: Path,
    routing_plan: dict[
        tuple[str, int],
        dict[str, object],
    ],
) -> dict[str, object]:
    """Add current routing and page-status metadata to one JSON record."""

    with json_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        record = json.load(
            file
        )

    relative_path = str(
        record["relative_path"]
    )

    routing_relative_path = (
        relative_path.replace(
            "\\",
            "/",
        )
    )

    pages = record.get(
        "pages",
        [],
    )

    if not isinstance(
        pages,
        list,
    ):
        raise ValueError(
            f"Invalid pages field in {json_path}"
        )

    status_counts: Counter[str] = Counter()

    for page in pages:
        if not isinstance(
            page,
            dict,
        ):
            raise ValueError(
                f"Invalid page record in {json_path}"
            )

        page_number = int(
            page["page_number"]
        )

        routing_info = routing_plan.get(
            (
                routing_relative_path,
                page_number,
            )
        )

        if routing_info is None:
            raise KeyError(
                "No routing entry found for "
                f"'{relative_path}', "
                f"page {page_number}."
            )

        normalized_text = str(
            page.get(
                "normalized_text",
                "",
            )
        )

        page_status = (
            classify_page_status(
                normalized_text,
                routing_info,
            )
        )

        page[
            "extracted_character_count"
        ] = len(
            normalized_text.strip()
        )

        page[
            "page_status"
        ] = page_status

        page[
            "route"
        ] = routing_info[
            "route"
        ]

        page[
            "primary_extractor"
        ] = routing_info[
            "primary_extractor"
        ]

        page[
            "fallback_extractor"
        ] = routing_info[
            "fallback_extractor"
        ]

        page[
            "visual_review"
        ] = routing_info[
            "visual_review"
        ]

        page[
            "advanced_ocr_candidate"
        ] = routing_info[
            "advanced_ocr_candidate"
        ]

        page[
            "embedded_images"
        ] = routing_info[
            "embedded_images"
        ]

        page[
            "image_coverage"
        ] = routing_info[
            "image_coverage"
        ]

        page[
            "inventory_category"
        ] = routing_info[
            "inventory_category"
        ]

        page[
            "routing_reason"
        ] = routing_info[
            "routing_reason"
        ]

        status_counts[
            page_status
        ] += 1

    temporary_path = (
        json_path.with_suffix(
            ".json.tmp"
        )
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        json.dump(
            record,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_path.replace(
        json_path
    )

    return {
        "relative_path": (
            relative_path
        ),
        "page_count": len(
            pages
        ),
        "status_counts": dict(
            status_counts
        ),
    }


def backfill_corpus() -> dict[str, object]:
    """Backfill metadata across all existing PDF document records."""

    if not DOCUMENT_DIRECTORY.is_dir():
        raise FileNotFoundError(
            "Document output directory not found: "
            f"{DOCUMENT_DIRECTORY}"
        )

    routing_plan = (
        load_extraction_routing_plan(
            ROUTING_FILE
        )
    )

    document_files = (
        find_document_records()
    )

    successful_documents = 0
    failed_documents = 0
    pages_updated = 0

    status_counts: Counter[str] = Counter()

    results: list[
        dict[str, object]
    ] = []

    print(
        "=" * 80
    )
    print(
        "PAGE METADATA BACKFILL"
    )
    print(
        "=" * 80
    )
    print(
        f"Document records: {len(document_files)}"
    )
    print()

    for index, json_path in enumerate(
        document_files,
        start=1,
    ):
        print(
            f"[{index}/{len(document_files)}] "
            f"{json_path.name}"
        )

        try:
            result = backfill_document(
                json_path,
                routing_plan,
            )

            successful_documents += 1
            pages_updated += int(
                result["page_count"]
            )

            document_status_counts = (
                result[
                    "status_counts"
                ]
            )

            for (
                status,
                count,
            ) in document_status_counts.items():
                status_counts[
                    status
                ] += count

            results.append(
                {
                    "status": (
                        "success"
                    ),
                    **result,
                }
            )

            print(
                f"  Updated: "
                f"{result['page_count']} pages"
            )

        except Exception as error:
            failed_documents += 1

            results.append(
                {
                    "status": (
                        "failed"
                    ),
                    "json_file": str(
                        json_path
                    ),
                    "error": str(
                        error
                    ),
                }
            )

            print(
                f"  FAILED: {error}"
            )

    summary = {
        "document_records": len(
            document_files
        ),
        "successful_documents": (
            successful_documents
        ),
        "failed_documents": (
            failed_documents
        ),
        "pages_updated": (
            pages_updated
        ),
        "page_status_counts": dict(
            status_counts
        ),
        "results": (
            results
        ),
    }

    SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    print()
    print(
        "=" * 80
    )
    print(
        "BACKFILL SUMMARY"
    )
    print(
        "=" * 80
    )
    print(
        f"Successful documents: "
        f"{successful_documents}"
    )
    print(
        f"Failed documents:     "
        f"{failed_documents}"
    )
    print(
        f"Pages updated:        "
        f"{pages_updated}"
    )

    print()
    print(
        "Page statuses:"
    )

    for (
        status,
        count,
    ) in sorted(
        status_counts.items()
    ):
        print(
            f"  {status}: {count}"
        )

    print()
    print(
        f"Summary: {SUMMARY_FILE}"
    )

    return summary


def main() -> None:
    """Run metadata backfill."""

    backfill_corpus()


if __name__ == "__main__":
    main()