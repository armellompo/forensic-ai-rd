"""Create an extraction-routing plan for the forensic PDF corpus."""

import csv
import json
from collections import Counter
from pathlib import Path


INVENTORY_PATH = Path(
    "outputs/corpus_inventory/pdf_page_inventory.csv"
)

OUTPUT_DIRECTORY = Path(
    "outputs/corpus_inventory"
)

ROUTING_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "extraction_routing_plan.csv"
)

SUMMARY_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "extraction_routing_summary.json"
)


def parse_inventory_row(
    row: dict[str, str],
) -> dict[str, object]:
    """Convert CSV inventory values into useful Python types."""

    return {
        "relative_path": row[
            "relative_path"
        ],
        "file_name": row[
            "file_name"
        ],
        "page_number": int(
            row["page_number"]
        ),
        "native_characters": int(
            row[
                "native_characters"
            ]
        ),
        "embedded_images": int(
            row[
                "embedded_images"
            ]
        ),
        "image_coverage": float(
            row[
                "image_coverage"
            ]
        ),
        "inventory_category": row[
            "category"
        ],
    }


def load_inventory(
    inventory_path: Path = INVENTORY_PATH,
) -> list[dict[str, object]]:
    """Load the previously generated PDF page inventory."""

    if not inventory_path.exists():
        raise FileNotFoundError(
            "Inventory file does not exist: "
            f"{inventory_path}"
        )

    records: list[
        dict[str, object]
    ] = []

    with inventory_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(
            file
        )

        for row in reader:
            records.append(
                parse_inventory_row(
                    row
                )
            )

    return records


def route_page(
    record: dict[str, object],
) -> dict[str, object]:
    """Choose a preliminary extraction route for one PDF page."""

    native_characters = int(
        record[
            "native_characters"
        ]
    )

    embedded_images = int(
        record[
            "embedded_images"
        ]
    )

    image_coverage = float(
        record[
            "image_coverage"
        ]
    )

    category = str(
        record[
            "inventory_category"
        ]
    )

    route = ""
    primary_extractor = ""
    fallback_extractor = ""
    visual_review = False
    advanced_ocr_candidate = False
    reason = ""

    if category == "native_text":
        route = "native"
        primary_extractor = "pymupdf"
        fallback_extractor = ""
        reason = (
            "Page contains substantial native text "
            "with limited visual coverage."
        )

    elif category == "native_text_with_visuals":
        route = "native_plus_visual"
        primary_extractor = "pymupdf"
        fallback_extractor = "paddleocr_vl"
        visual_review = True
        reason = (
            "Page contains substantial native text "
            "plus a significant visual region."
        )

    elif category == "native_text_light":
        route = "native"
        primary_extractor = "pymupdf"
        fallback_extractor = "tesseract"
        reason = (
            "Page contains usable native text but "
            "less text than a typical document page."
        )

    elif category == "mixed_or_visual":
        route = "native_plus_visual"
        primary_extractor = "pymupdf"
        fallback_extractor = "paddleocr_vl"
        visual_review = True

        if (
            native_characters < 300
            and image_coverage >= 0.25
        ):
            advanced_ocr_candidate = True

        reason = (
            "Page contains native text and embedded "
            "visual content. Preserve native text "
            "and review visual regions separately."
        )

    elif category == "ocr_or_visual":
        route = "tesseract_first"
        primary_extractor = "tesseract"
        fallback_extractor = "paddleocr_vl"
        visual_review = True

        if image_coverage >= 0.25:
            advanced_ocr_candidate = True

        reason = (
            "Page has very little native text and "
            "contains image content. Run fast OCR "
            "first and escalate if extraction quality "
            "is poor."
        )

    elif category == "sparse_or_vector":
        route = "tesseract_first"
        primary_extractor = "tesseract"
        fallback_extractor = "paddleocr_vl"
        visual_review = True
        advanced_ocr_candidate = True
        reason = (
            "Page contains very little native text "
            "and no clearly embedded raster image. "
            "Rendered-page OCR should be attempted."
        )

    else:
        route = "manual_review"
        primary_extractor = ""
        fallback_extractor = ""
        visual_review = True
        reason = (
            "Inventory category was not recognized."
        )

    routed_record = dict(
        record
    )

    routed_record.update(
        {
            "route": route,
            "primary_extractor": (
                primary_extractor
            ),
            "fallback_extractor": (
                fallback_extractor
            ),
            "visual_review": (
                visual_review
            ),
            "advanced_ocr_candidate": (
                advanced_ocr_candidate
            ),
            "reason": reason,
        }
    )

    return routed_record


def build_routing_plan(
    inventory_records: list[
        dict[str, object]
    ],
) -> list[dict[str, object]]:
    """Route every inventoried PDF page."""

    return [
        route_page(
            record
        )
        for record
        in inventory_records
    ]


def save_routing_plan(
    routing_records: list[
        dict[str, object]
    ],
    output_path: Path = (
        ROUTING_OUTPUT_PATH
    ),
) -> None:
    """Save the page-level extraction-routing plan."""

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
        "inventory_category",
        "route",
        "primary_extractor",
        "fallback_extractor",
        "visual_review",
        "advanced_ocr_candidate",
        "reason",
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
            routing_records
        )


def build_summary(
    routing_records: list[
        dict[str, object]
    ],
) -> dict[str, object]:
    """Build summary statistics for the routing plan."""

    route_counts = Counter(
        str(
            record["route"]
        )
        for record
        in routing_records
    )

    extractor_counts = Counter(
        str(
            record[
                "primary_extractor"
            ]
        )
        for record
        in routing_records
        if record[
            "primary_extractor"
        ]
    )

    fallback_counts = Counter(
        str(
            record[
                "fallback_extractor"
            ]
        )
        for record
        in routing_records
        if record[
            "fallback_extractor"
        ]
    )

    visual_review_pages = sum(
        1
        for record
        in routing_records
        if bool(
            record[
                "visual_review"
            ]
        )
    )

    advanced_ocr_candidates = sum(
        1
        for record
        in routing_records
        if bool(
            record[
                "advanced_ocr_candidate"
            ]
        )
    )

    return {
        "pages_total": len(
            routing_records
        ),
        "routes": dict(
            sorted(
                route_counts.items()
            )
        ),
        "primary_extractors": dict(
            sorted(
                extractor_counts.items()
            )
        ),
        "fallback_extractors": dict(
            sorted(
                fallback_counts.items()
            )
        ),
        "visual_review_pages": (
            visual_review_pages
        ),
        "advanced_ocr_candidates": (
            advanced_ocr_candidates
        ),
    }


def save_summary(
    summary: dict[str, object],
    output_path: Path = (
        SUMMARY_OUTPUT_PATH
    ),
) -> None:
    """Save routing summary statistics."""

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
    """Print the extraction-routing summary."""

    print(
        "\n"
        + "=" * 80
    )

    print(
        "EXTRACTION ROUTING PLAN"
    )

    print(
        "=" * 80
    )

    print(
        f"Pages analyzed: "
        f"{summary['pages_total']}"
    )

    print(
        "\nRoutes:"
    )

    routes = summary[
        "routes"
    ]

    if isinstance(
        routes,
        dict,
    ):
        for (
            route,
            count,
        ) in routes.items():
            print(
                f"  {route}: "
                f"{count}"
            )

    print(
        "\nPrimary extractors:"
    )

    primary_extractors = summary[
        "primary_extractors"
    ]

    if isinstance(
        primary_extractors,
        dict,
    ):
        for (
            extractor,
            count,
        ) in primary_extractors.items():
            print(
                f"  {extractor}: "
                f"{count}"
            )

    print(
        "\nFallback extractors:"
    )

    fallback_extractors = summary[
        "fallback_extractors"
    ]

    if isinstance(
        fallback_extractors,
        dict,
    ):
        for (
            extractor,
            count,
        ) in fallback_extractors.items():
            print(
                f"  {extractor}: "
                f"{count}"
            )

    print(
        "\nPages requiring visual review: "
        f"{summary['visual_review_pages']}"
    )

    print(
        "Advanced OCR candidates: "
        f"{summary['advanced_ocr_candidates']}"
    )

    print(
        "\nRouting CSV:"
    )

    print(
        ROUTING_OUTPUT_PATH
    )

    print(
        "\nSummary JSON:"
    )

    print(
        SUMMARY_OUTPUT_PATH
    )


def main() -> None:
    """Generate the extraction-routing plan."""

    inventory_records = (
        load_inventory()
    )

    routing_records = (
        build_routing_plan(
            inventory_records
        )
    )

    save_routing_plan(
        routing_records
    )

    summary = build_summary(
        routing_records
    )

    save_summary(
        summary
    )

    print_summary(
        summary
    )


if __name__ == "__main__":
    main()