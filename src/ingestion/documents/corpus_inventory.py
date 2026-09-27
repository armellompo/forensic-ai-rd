"""Inventory PDF evidence using inexpensive page-level signals."""

import csv
import json
from collections import Counter
from pathlib import Path

import pymupdf


SOURCE_DIRECTORY = Path(
    "evidence/source_files"
)

OUTPUT_DIRECTORY = Path(
    "outputs/corpus_inventory"
)

CSV_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "pdf_page_inventory.csv"
)

SUMMARY_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "pdf_inventory_summary.json"
)


def count_native_characters(
    page: pymupdf.Page,
) -> int:
    """Count extractable native-text characters on one PDF page."""

    text = page.get_text(
        "text"
    ).strip()

    return len(text)


def get_image_information(
    page: pymupdf.Page,
) -> tuple[int, float]:
    """Count embedded images and estimate how much page area they occupy."""

    images = page.get_images(
        full=True
    )

    unique_xrefs = {
        image[0]
        for image in images
        if image
    }

    page_area = (
        page.rect.width
        * page.rect.height
    )

    if page_area <= 0:
        return (
            len(unique_xrefs),
            0.0,
        )

    image_area = 0.0

    for xref in unique_xrefs:
        try:
            rectangles = (
                page.get_image_rects(
                    xref
                )
            )

            for rectangle in rectangles:
                clipped = (
                    rectangle
                    & page.rect
                )

                if (
                    clipped.width > 0
                    and clipped.height > 0
                ):
                    image_area += (
                        clipped.width
                        * clipped.height
                    )

        except Exception:
            continue

    image_coverage = min(
        image_area / page_area,
        1.0,
    )

    return (
        len(unique_xrefs),
        image_coverage,
    )


def classify_page(
    native_characters: int,
    image_count: int,
    image_coverage: float,
) -> str:
    """Assign a preliminary page category for later extraction routing."""

    if (
        native_characters >= 1000
        and image_coverage < 0.25
    ):
        return "native_text"

    if (
        native_characters >= 1000
        and image_coverage >= 0.25
    ):
        return "native_text_with_visuals"

    if (
        native_characters >= 50
        and image_count > 0
    ):
        return "mixed_or_visual"

    if (
        native_characters >= 50
        and image_count == 0
    ):
        return "native_text_light"

    if (
        native_characters < 50
        and image_count > 0
    ):
        return "ocr_or_visual"

    return "sparse_or_vector"


def inspect_pdf(
    file_path: Path,
    source_directory: Path,
) -> list[dict[str, object]]:
    """Inspect every page in one PDF."""

    records: list[
        dict[str, object]
    ] = []

    document = pymupdf.open(
        file_path
    )

    try:
        relative_path = (
            file_path.relative_to(
                source_directory
            )
        )

        for page_index in range(
            document.page_count
        ):
            page = document[
                page_index
            ]

            native_characters = (
                count_native_characters(
                    page
                )
            )

            (
                image_count,
                image_coverage,
            ) = get_image_information(
                page
            )

            category = classify_page(
                native_characters=(
                    native_characters
                ),
                image_count=(
                    image_count
                ),
                image_coverage=(
                    image_coverage
                ),
            )

            records.append(
                {
                    "relative_path": str(
                        relative_path
                    ),
                    "file_name": (
                        file_path.name
                    ),
                    "page_number": (
                        page_index + 1
                    ),
                    "native_characters": (
                        native_characters
                    ),
                    "embedded_images": (
                        image_count
                    ),
                    "image_coverage": round(
                        image_coverage,
                        4,
                    ),
                    "category": category,
                }
            )

    finally:
        document.close()

    return records


def inventory_pdf_corpus(
    source_directory: Path = (
        SOURCE_DIRECTORY
    ),
) -> tuple[
    list[dict[str, object]],
    list[dict[str, str]],
]:
    """Recursively inspect all PDFs in the source corpus."""

    pdf_files = sorted(
        (
            path
            for path
            in source_directory.rglob(
                "*"
            )
            if (
                path.is_file()
                and path.suffix.lower()
                == ".pdf"
            )
        ),
        key=lambda path: str(
            path
        ).lower(),
    )

    page_records: list[
        dict[str, object]
    ] = []

    errors: list[
        dict[str, str]
    ] = []

    print(
        f"PDF files found: "
        f"{len(pdf_files)}"
    )

    for file_number, file_path in enumerate(
        pdf_files,
        start=1,
    ):
        print(
            f"[{file_number}/"
            f"{len(pdf_files)}] "
            f"{file_path}"
        )

        try:
            records = inspect_pdf(
                file_path=file_path,
                source_directory=(
                    source_directory
                ),
            )

            page_records.extend(
                records
            )

        except Exception as error:
            errors.append(
                {
                    "file": str(
                        file_path
                    ),
                    "error": str(
                        error
                    ),
                }
            )

            print(
                f"  FAILED: {error}"
            )

    return (
        page_records,
        errors,
    )


def save_page_inventory(
    page_records: list[
        dict[str, object]
    ],
    output_path: Path = (
        CSV_OUTPUT_PATH
    ),
) -> None:
    """Save page-level inventory information as CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    field_names = [
        "relative_path",
        "file_name",
        "page_number",
        "native_characters",
        "embedded_images",
        "image_coverage",
        "category",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=field_names,
        )

        writer.writeheader()

        writer.writerows(
            page_records
        )


def build_summary(
    page_records: list[
        dict[str, object]
    ],
    errors: list[
        dict[str, str]
    ],
) -> dict[str, object]:
    """Build summary statistics for the PDF corpus."""

    categories = Counter(
        str(
            record["category"]
        )
        for record in page_records
    )

    unique_files = {
        str(
            record["relative_path"]
        )
        for record in page_records
    }

    pages_with_images = sum(
        1
        for record in page_records
        if int(
            record[
                "embedded_images"
            ]
        ) > 0
    )

    pages_with_low_native_text = sum(
        1
        for record in page_records
        if int(
            record[
                "native_characters"
            ]
        ) < 50
    )

    pages_with_large_visual_regions = (
        sum(
            1
            for record in page_records
            if float(
                record[
                    "image_coverage"
                ]
            ) >= 0.25
        )
    )

    return {
        "pdf_files_processed": (
            len(unique_files)
        ),
        "pages_processed": (
            len(page_records)
        ),
        "failed_files": (
            len(errors)
        ),
        "pages_with_embedded_images": (
            pages_with_images
        ),
        "pages_under_50_native_characters": (
            pages_with_low_native_text
        ),
        "pages_with_image_coverage_25_percent_or_more": (
            pages_with_large_visual_regions
        ),
        "categories": dict(
            sorted(
                categories.items()
            )
        ),
        "errors": errors,
    }


def save_summary(
    summary: dict[str, object],
    output_path: Path = (
        SUMMARY_OUTPUT_PATH
    ),
) -> None:
    """Save corpus inventory summary as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print corpus inventory statistics."""

    print(
        "\n"
        + "=" * 80
    )

    print(
        "PDF CORPUS INVENTORY"
    )

    print(
        "=" * 80
    )

    print(
        "PDF files processed: "
        f"{summary['pdf_files_processed']}"
    )

    print(
        "Pages processed: "
        f"{summary['pages_processed']}"
    )

    print(
        "Failed files: "
        f"{summary['failed_files']}"
    )

    print(
        "Pages with embedded images: "
        f"{summary['pages_with_embedded_images']}"
    )

    print(
        "Pages under 50 native characters: "
        f"{summary['pages_under_50_native_characters']}"
    )

    print(
        "Pages with >=25% image coverage: "
        f"{summary['pages_with_image_coverage_25_percent_or_more']}"
    )

    print(
        "\nPreliminary page categories:"
    )

    categories = summary[
        "categories"
    ]

    if isinstance(
        categories,
        dict,
    ):
        for (
            category,
            count,
        ) in categories.items():
            print(
                f"  {category}: "
                f"{count}"
            )

    print(
        "\nInventory CSV:"
    )

    print(
        CSV_OUTPUT_PATH
    )

    print(
        "\nSummary JSON:"
    )

    print(
        SUMMARY_OUTPUT_PATH
    )


def main() -> None:
    """Inventory the complete PDF evidence corpus."""

    if not SOURCE_DIRECTORY.exists():
        raise FileNotFoundError(
            "Source directory does not exist: "
            f"{SOURCE_DIRECTORY}"
        )

    (
        page_records,
        errors,
    ) = inventory_pdf_corpus(
        source_directory=(
            SOURCE_DIRECTORY
        )
    )

    save_page_inventory(
        page_records
    )

    summary = build_summary(
        page_records=page_records,
        errors=errors,
    )

    save_summary(
        summary
    )

    print_summary(
        summary
    )


if __name__ == "__main__":
    main()