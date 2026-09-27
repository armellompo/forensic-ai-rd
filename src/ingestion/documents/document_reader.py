"""Utilities for locally inspecting and extracting forensic PDF documents."""
import csv
import hashlib
import shutil
from pathlib import Path
import unicodedata
import json
import numpy as np
import pymupdf



def load_extraction_routing_plan(
    routing_file: Path = Path(
        "outputs/corpus_inventory/extraction_routing_plan.csv"
    ),
) -> dict[tuple[str, int], dict[str, object]]:
    """Load page-level extraction routing information from CSV."""

    if not routing_file.is_file():
        raise FileNotFoundError(
            f"Routing plan not found: {routing_file}"
        )

    routing_plan: dict[
        tuple[str, int],
        dict[str, object],
    ] = {}

    with routing_file.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(
            file
        )

        for row in reader:
            relative_path = (
                row["relative_path"]
                .strip()
                .replace("\\", "/")
            )

            page_number = int(
                row["page_number"]
            )

            routing_plan[
                (
                    relative_path,
                    page_number,
                )
            ] = {
                "route": (
                    row["route"].strip()
                ),
                "primary_extractor": (
                    row[
                        "primary_extractor"
                    ].strip()
                ),
                "fallback_extractor": (
                    row[
                        "fallback_extractor"
                    ].strip()
                ),
                "visual_review": (
                    row[
                        "visual_review"
                    ]
                    .strip()
                    .lower()
                    == "true"
                ),
                "advanced_ocr_candidate": (
                    row[
                        "advanced_ocr_candidate"
                    ]
                    .strip()
                    .lower()
                    == "true"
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
                "inventory_category": (
                    row[
                        "inventory_category"
                    ].strip()
                ),
                "routing_reason": (
                    row[
                        "reason"
                    ].strip()
                ),
            }

    return routing_plan



def classify_page_status(
    extracted_text: str,
    routing_info: dict[str, object] | None = None,
) -> str:
    """Classify a page after text extraction."""

    extracted_character_count = len(
        extracted_text.strip()
    )

    if extracted_character_count >= 50:
        return "text_content"

    if routing_info is None:
        return "low_text"

    embedded_images = int(
        routing_info.get(
            "embedded_images",
            0,
        )
    )

    image_coverage = float(
        routing_info.get(
            "image_coverage",
            0.0,
        )
    )

    if (
        embedded_images > 0
        and image_coverage >= 0.85
    ):
        return "image_or_blank_candidate"

    if embedded_images > 0:
        return "low_text_visual"

    return "sparse_text"


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a document."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def validate_pdf_file(file_path: Path) -> None:
    """Verify that the supplied path exists and points to a PDF file."""

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Document path is not a file: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Document is not a PDF file: {file_path}")


def open_pdf(file_path: Path) -> pymupdf.Document:
    """Open a validated PDF document for local analysis."""

    try:
        document = pymupdf.open(file_path)
    except Exception as error:
        raise RuntimeError(
            f"Unable to open PDF document: {file_path}"
        ) from error

    if document.page_count == 0:
        document.close()
        raise ValueError(f"PDF contains no pages: {file_path}")

    return document


def locate_tessdata() -> Path:
    """Locate the Tesseract language-data directory installed on the system."""

    tesseract_executable = shutil.which("tesseract")

    if tesseract_executable is None:
        raise RuntimeError(
            "Tesseract OCR is not available on the system PATH."
        )

    tessdata_path = Path(tesseract_executable).parent / "tessdata"

    if not tessdata_path.is_dir():
        raise RuntimeError(
            f"Tesseract tessdata directory was not found: {tessdata_path}"
        )

    return tessdata_path



def detect_vertical_gutter(
    page: pymupdf.Page,
    dpi: int = 150,
    top_fraction: float = 0.15,
    bottom_fraction: float = 0.80,
    search_left_fraction: float = 0.40,
    search_right_fraction: float = 0.60,
    ink_threshold: int = 200,
    maximum_gutter_density: float = 0.001,
    smoothing_window: int = 21,
) -> dict[str, float] | None:
    """Detect a low-content vertical gutter near the center of a page."""

    pixmap = page.get_pixmap(
        dpi=dpi,
        colorspace=pymupdf.csGRAY,
        alpha=False,
    )

    image = np.frombuffer(
        pixmap.samples,
        dtype=np.uint8,
    ).reshape(
        pixmap.height,
        pixmap.width,
    )

    top_pixel = int(pixmap.height * top_fraction)
    bottom_pixel = int(pixmap.height * bottom_fraction)

    body = image[top_pixel:bottom_pixel, :]

    ink_profile = (body < ink_threshold).mean(axis=0)

    smoothing_kernel = (
        np.ones(smoothing_window, dtype=np.float64)
        / smoothing_window
    )

    smoothed_profile = np.convolve(
        ink_profile,
        smoothing_kernel,
        mode="same",
    )

    search_start = int(
        pixmap.width * search_left_fraction
    )
    search_end = int(
        pixmap.width * search_right_fraction
    )

    search_profile = smoothed_profile[
        search_start:search_end
    ]

    minimum_relative_index = int(
        np.argmin(search_profile)
    )

    low_density_mask = (
        search_profile <= maximum_gutter_density
    )

    low_density_indices = np.flatnonzero(
        low_density_mask
    )

    if low_density_indices.size == 0:
        return None

    groups = np.split(
        low_density_indices,
        np.where(
            np.diff(low_density_indices) > 1
        )[0]
        + 1,
    )

    containing_group = next(
        (
            group
            for group in groups
            if minimum_relative_index in group
        ),
        None,
    )

    if containing_group is None:
        return None

    start_pixel = (
        search_start + int(containing_group[0])
    )
    end_pixel = (
        search_start + int(containing_group[-1])
    )

    points_per_pixel = (
        page.rect.width / pixmap.width
    )

    start_x = start_pixel * points_per_pixel
    end_x = end_pixel * points_per_pixel
    center_x = (start_x + end_x) / 2

    return {
        "start_x": start_x,
        "end_x": end_x,
        "center_x": center_x,
        "width": end_x - start_x,
        "minimum_density": float(
            search_profile[minimum_relative_index]
        ),
    }




def build_two_column_regions(
    page: pymupdf.Page,
    body_top: float,
    body_bottom: float,
    left_margin: float = 20.0,
    right_margin: float = 20.0,
) -> list[tuple[str, pymupdf.Rect]] | None:
    """Build ordered two-column OCR regions from an automatically detected gutter."""

    gutter = detect_vertical_gutter(page)

    if gutter is None:
        return None

    left_column = pymupdf.Rect(
        left_margin,
        body_top,
        gutter["start_x"],
        body_bottom,
    )

    right_column = pymupdf.Rect(
        gutter["end_x"],
        body_top,
        page.rect.width - right_margin,
        body_bottom,
    )

    return [
        ("left_column", left_column),
        ("right_column", right_column),
    ]



def extract_ocr_text(
    page: pymupdf.Page,
    clip: pymupdf.Rect | None = None,
    dpi: int = 300,
    language: str = "eng",
) -> str:
    """Extract raw text from a PDF page or page region using Tesseract OCR."""

    tessdata_path = locate_tessdata()

    pixmap = page.get_pixmap(
        dpi=dpi,
        clip=clip,
        alpha=False,
    )

    ocr_pdf_bytes = pixmap.pdfocr_tobytes(
        language=language,
        tessdata=str(tessdata_path),
    )

    ocr_document = pymupdf.open(
        "pdf",
        ocr_pdf_bytes,
    )

    try:
        text = ocr_document[0].get_text("text")
    finally:
        ocr_document.close()

    return text


def extract_ocr_regions(
    page: pymupdf.Page,
    regions: list[tuple[str, pymupdf.Rect]],
    dpi: int = 300,
    language: str = "eng",
) -> list[dict[str, object]]:
    """OCR named page regions while preserving raw and normalized text."""

    extracted_regions: list[dict[str, object]] = []

    for region_name, rectangle in regions:
        raw_text = extract_ocr_text(
            page=page,
            clip=rectangle,
            dpi=dpi,
            language=language,
        )

        normalized_text = normalize_extracted_text(raw_text)

        extracted_regions.append(
            {
                "region": region_name,
                "bounding_box": (
                    rectangle.x0,
                    rectangle.y0,
                    rectangle.x1,
                    rectangle.y1,
                ),
                "raw_text": raw_text,
                "normalized_text": normalized_text,
            }
        )

    return extracted_regions


def combine_region_text(
    extracted_regions: list[dict[str, object]],
    text_field: str = "normalized_text",
) -> str:
    """Combine a selected text field from OCR regions in reading order."""

    region_texts: list[str] = []

    for region in extracted_regions:
        text = region.get(text_field)

        if isinstance(text, str) and text:
            region_texts.append(text)

    return "\n\n".join(region_texts)


def normalize_extracted_text(text: str) -> str:
    """Conservatively normalize extracted text without correcting content."""

    normalized = unicodedata.normalize("NFC", text)

    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    lines = [
        line.rstrip()
        for line in normalized.split("\n")
    ]

    return "\n".join(lines).strip()



def extract_page_record(
    page: pymupdf.Page,
    page_number: int,
    minimum_native_characters: int = 50,
    ocr_regions: list[
        tuple[str, pymupdf.Rect]
    ]
    | None = None,
    dpi: int = 300,
    language: str = "eng",
    routing_info: dict[str, object] | None = None,
) -> dict[str, object]:
    """Extract one PDF page using the selected extraction route."""

    raw_native_text = page.get_text(
        "text"
    )

    normalized_native_text = (
        normalize_extracted_text(
            raw_native_text
        )
    )

    native_character_count = len(
        normalized_native_text
    )

    route = ""
    primary_extractor = ""
    fallback_extractor = ""
    visual_review = False
    advanced_ocr_candidate = False
    embedded_images = 0
    image_coverage = 0.0
    inventory_category = ""
    routing_reason = ""

    if routing_info is not None:
        route = str(
            routing_info.get(
                "route",
                "",
            )
        )

        primary_extractor = str(
            routing_info.get(
                "primary_extractor",
                "",
            )
        )

        fallback_extractor = str(
            routing_info.get(
                "fallback_extractor",
                "",
            )
        )

        visual_review = bool(
            routing_info.get(
                "visual_review",
                False,
            )
        )

        advanced_ocr_candidate = bool(
            routing_info.get(
                "advanced_ocr_candidate",
                False,
            )
        )

        embedded_images = int(
            routing_info.get(
                "embedded_images",
                0,
            )
        )

        image_coverage = float(
            routing_info.get(
                "image_coverage",
                0.0,
            )
        )

        inventory_category = str(
            routing_info.get(
                "inventory_category",
                "",
            )
        )

        routing_reason = str(
            routing_info.get(
                "routing_reason",
                "",
            )
        )

    routing_metadata = {
        "route": (
            route
            if route
            else "legacy_threshold"
        ),
        "primary_extractor": (
            primary_extractor
            if primary_extractor
            else "automatic"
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
        "embedded_images": (
            embedded_images
        ),
        "image_coverage": (
            image_coverage
        ),
        "inventory_category": (
            inventory_category
        ),
        "routing_reason": (
            routing_reason
        ),
    }

    if ocr_regions:
        extracted_regions = (
            extract_ocr_regions(
                page=page,
                regions=ocr_regions,
                dpi=dpi,
                language=language,
            )
        )

        raw_text = (
            combine_region_text(
                extracted_regions,
                text_field="raw_text",
            )
        )

        normalized_text = (
            combine_region_text(
                extracted_regions,
                text_field="normalized_text",
            )
        )

        page_status = classify_page_status(
            normalized_text,
            routing_info,
        )

        return {
            "page_number": page_number,
            "page_width": (
                page.rect.width
            ),
            "page_height": (
                page.rect.height
            ),
            "extraction_method": (
                "ocr_regions"
            ),
            "native_character_count": (
                native_character_count
            ),
            "extracted_character_count": len(
                normalized_text
            ),
            "page_status": (
                page_status
            ),
            "raw_text": raw_text,
            "normalized_text": (
                normalized_text
            ),
            "regions": (
                extracted_regions
            ),
            **routing_metadata,
        }

    force_native = route in {
        "native",
        "native_plus_visual",
    }

    force_ocr = (
        route == "tesseract_first"
    )

    use_native_text = (
        force_native
        or (
            not force_ocr
            and native_character_count
            >= minimum_native_characters
        )
    )

    if use_native_text:
        page_status = classify_page_status(
            normalized_native_text,
            routing_info,
        )

        return {
            "page_number": page_number,
            "page_width": (
                page.rect.width
            ),
            "page_height": (
                page.rect.height
            ),
            "extraction_method": (
                "native"
            ),
            "native_character_count": (
                native_character_count
            ),
            "extracted_character_count": len(
                normalized_native_text
            ),
            "page_status": (
                page_status
            ),
            "raw_text": (
                raw_native_text
            ),
            "normalized_text": (
                normalized_native_text
            ),
            "regions": [],
            **routing_metadata,
        }

    raw_text = extract_ocr_text(
        page=page,
        dpi=dpi,
        language=language,
    )

    normalized_text = (
        normalize_extracted_text(
            raw_text
        )
    )

    page_status = classify_page_status(
        normalized_text,
        routing_info,
    )

    return {
        "page_number": page_number,
        "page_width": (
            page.rect.width
        ),
        "page_height": (
            page.rect.height
        ),
        "extraction_method": (
            "ocr_full_page"
        ),
        "native_character_count": (
            native_character_count
        ),
        "extracted_character_count": len(
            normalized_text
        ),
        "page_status": (
            page_status
        ),
        "raw_text": raw_text,
        "normalized_text": (
            normalized_text
        ),
        "regions": [],
        **routing_metadata,
    }




def extract_document_record(
    file_path: Path,
    page_ocr_regions: dict[
        int,
        list[tuple[str, pymupdf.Rect]],
    ]
    | None = None,
    minimum_native_characters: int = 50,
    dpi: int = 300,
    language: str = "eng",
    source_root: Path | None = None,
    routing_plan: dict[
        tuple[str, int],
        dict[str, object],
    ]
    | None = None,
) -> dict[str, object]:
    """Extract a PDF into a structured document-level evidence record."""

    validate_pdf_file(
        file_path
    )

    document_hash = calculate_sha256(
        file_path
    )

    if source_root is not None:
        try:
            relative_path = str(
                file_path.resolve().relative_to(
                    source_root.resolve()
                )
            )
        except ValueError:
            raise ValueError(
                f"File '{file_path}' is not inside "
                f"source root '{source_root}'."
            )
    else:
        relative_path = (
            file_path.name
        )

    routing_relative_path = (
        relative_path.replace(
            "\\",
            "/",
        )
    )

    document = open_pdf(
        file_path
    )

    page_records: list[
        dict[str, object]
    ] = []

    try:
        for page_index, page in enumerate(
            document
        ):
            page_number = (
                page_index + 1
            )

            ocr_regions = None

            if page_ocr_regions is not None:
                ocr_regions = (
                    page_ocr_regions.get(
                        page_number
                    )
                )

            routing_info = None

            if routing_plan is not None:
                routing_info = (
                    routing_plan.get(
                        (
                            routing_relative_path,
                            page_number,
                        )
                    )
                )

                if routing_info is None:
                    raise KeyError(
                        "No routing entry found for "
                        f"'{relative_path}', "
                        f"page {page_number}."
                    )

            page_record = extract_page_record(
                page=page,
                page_number=page_number,
                minimum_native_characters=(
                    minimum_native_characters
                ),
                ocr_regions=ocr_regions,
                dpi=dpi,
                language=language,
                routing_info=routing_info,
            )

            page_record[
                "source_relative_path"
            ] = relative_path

            page_record[
                "source_sha256"
            ] = document_hash

            page_records.append(
                page_record
            )

        return {
            "file_name": file_path.name,
            "relative_path": relative_path,
            "file_extension": (
                file_path.suffix.lower()
            ),
            "sha256": document_hash,
            "page_count": (
                document.page_count
            ),
            "pages": page_records,
        }

    finally:
        document.close()
        


def save_document_record(
    record: dict[str, object],
    output_directory: Path = Path("outputs/documents"),
) -> Path:
    """Save a structured document evidence record as UTF-8 JSON."""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_name = record.get("file_name")
    sha256 = record.get("sha256")

    if not isinstance(file_name, str) or not file_name:
        raise ValueError(
            "Document record is missing a valid file_name."
        )

    if not isinstance(sha256, str) or not sha256:
        raise ValueError(
            "Document record is missing a valid SHA-256 hash."
        )

    file_stem = Path(file_name).stem
    hash_prefix = sha256[:12]

    output_path = (
        output_directory
        / f"{file_stem}-{hash_prefix}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as output_file:
        json.dump(
            record,
            output_file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path




def process_pdf_directory(
    input_directory: Path = Path("evidence/documents"),
    output_directory: Path = Path("outputs/documents"),
    minimum_native_characters: int = 50,
    dpi: int = 300,
    language: str = "eng",
    routing_file: Path | None = None,
) -> list[dict[str, object]]:
    """Recursively process PDFs and preserve their source paths."""

    if not input_directory.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_directory}"
        )

    routing_plan = None

    if routing_file is not None:
        routing_plan = load_extraction_routing_plan(
            routing_file
        )

    pdf_files = sorted(
        (
            file_path
            for file_path
            in input_directory.rglob("*")
            if (
                file_path.is_file()
                and file_path.suffix.lower()
                == ".pdf"
            )
        ),
        key=lambda file_path: str(
            file_path.relative_to(
                input_directory
            )
        ).lower(),
    )

    results: list[
        dict[str, object]
    ] = []

    for file_path in pdf_files:
        try:
            relative_path = str(
                file_path.relative_to(
                    input_directory
                )
            )

            record = extract_document_record(
                file_path=file_path,
                minimum_native_characters=(
                    minimum_native_characters
                ),
                dpi=dpi,
                language=language,
                source_root=input_directory,
                routing_plan=routing_plan,
            )

            output_path = save_document_record(
                record=record,
                output_directory=output_directory,
            )

            extraction_methods = sorted(
                {
                    page["extraction_method"]
                    for page in record["pages"]
                    if isinstance(
                        page,
                        dict,
                    )
                }
            )

            results.append(
                {
                    "file_name": (
                        file_path.name
                    ),
                    "relative_path": (
                        relative_path
                    ),
                    "sha256": (
                        record["sha256"]
                    ),
                    "status": "success",
                    "page_count": (
                        record["page_count"]
                    ),
                    "extraction_methods": (
                        extraction_methods
                    ),
                    "output_path": str(
                        output_path
                    ),
                }
            )

        except Exception as error:
            try:
                relative_path = str(
                    file_path.relative_to(
                        input_directory
                    )
                )
            except ValueError:
                relative_path = str(
                    file_path
                )

            results.append(
                {
                    "file_name": (
                        file_path.name
                    ),
                    "relative_path": (
                        relative_path
                    ),
                    "status": "failed",
                    "error": str(
                        error
                    ),
                }
            )

    return results


def inspect_native_text(
    document: pymupdf.Document,
    minimum_characters: int = 50,
) -> list[dict[str, object]]:
    """Inspect native PDF text and determine whether each page requires OCR."""

    page_results: list[dict[str, object]] = []

    print(f"Page count: {document.page_count}")
    print("\nNative text inspection:")

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()
        character_count = len(text)

        requires_ocr = character_count < minimum_characters

        page_result = {
            "page_number": page_number,
            "native_character_count": character_count,
            "requires_ocr": requires_ocr,
            "extraction_method": "ocr" if requires_ocr else "native",
        }

        page_results.append(page_result)

        print(
            f"  Page {page_number}: "
            f"{character_count} extractable characters | "
            f"{'OCR required' if requires_ocr else 'native text'}"
        )

    return page_results


def main() -> None:
    """Run the first document-ingestion inspection workflow."""

    file_path = Path(
        "evidence/documents/April 2012 - Mike Haugen-1.PDF"
    )

    validate_pdf_file(file_path)

    print(f"Document: {file_path}")
    print(f"SHA-256: {calculate_sha256(file_path)}")

    document = open_pdf(file_path)

    try:
        inspect_native_text(document)
    finally:
        document.close()


if __name__ == "__main__":
    main()
