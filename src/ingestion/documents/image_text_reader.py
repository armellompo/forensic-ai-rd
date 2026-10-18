"""Extract forensic text records from image files in the document corpus.

Images such as maps and screenshots are read with Tesseract OCR, the
same engine used for scanned PDF pages. Source files are only opened
for reading.
"""

import argparse
import io
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image

from src.ingestion.documents.docx_reader import (
    DEFAULT_OUTPUT_DIRECTORY,
    DEFAULT_SOURCE_ROOT,
    get_relative_path,
)
from src.ingestion.documents.document_reader import (
    calculate_sha256,
    locate_tessdata,
    normalize_extracted_text,
)


IMAGE_DOCUMENT_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
}

SUMMARY_FILE_NAME = "image_text_summary.json"


def find_image_documents(
    source_root: Path,
) -> list[Path]:
    """Find every image file recursively under the source root."""

    return sorted(
        (
            file_path
            for file_path in source_root.rglob("*")
            if (
                file_path.is_file()
                and file_path.suffix.lower()
                in IMAGE_DOCUMENT_EXTENSIONS
            )
        ),
        key=lambda file_path: str(
            file_path.relative_to(
                source_root
            )
        ).lower(),
    )


def prepare_ocr_image(
    image: Image.Image,
) -> Image.Image:
    """Flatten transparency onto white so hidden areas read as background."""

    rgba_image = image.convert(
        "RGBA"
    )

    background = Image.new(
        "RGBA",
        rgba_image.size,
        "white",
    )

    return Image.alpha_composite(
        background,
        rgba_image,
    ).convert(
        "RGB"
    )


def ocr_image(
    file_path: Path,
    language: str = "eng",
) -> str:
    """Read the text in an image file with Tesseract OCR."""

    with Image.open(file_path) as image:
        prepared_image = prepare_ocr_image(
            image
        )

    buffer = io.BytesIO()

    prepared_image.save(
        buffer,
        "PNG",
    )

    pixmap = pymupdf.Pixmap(
        buffer.getvalue()
    )

    ocr_pdf_bytes = pixmap.pdfocr_tobytes(
        language=language,
        tessdata=str(
            locate_tessdata()
        ),
    )

    ocr_document = pymupdf.open(
        "pdf",
        ocr_pdf_bytes,
    )

    try:
        return ocr_document[0].get_text(
            "text"
        )

    finally:
        ocr_document.close()


def build_text_blocks(
    text: str,
) -> list[dict[str, object]]:
    """Split OCR text into paragraph blocks separated by blank lines."""

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(
            r"\n\s*\n",
            text,
        )
        if paragraph.strip()
    ]

    return [
        {
            "block_number": block_number,
            "block_type": "ocr_paragraph",
            "raw_text": paragraph,
            "normalized_text": normalize_extracted_text(
                paragraph
            ),
            "extraction_method": "tesseract-ocr",
        }
        for block_number, paragraph in enumerate(
            paragraphs,
            start=1,
        )
    ]


def extract_image_text_record(
    file_path: Path,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    language: str = "eng",
) -> dict[str, object]:
    """Extract a structured forensic text record from an image file."""

    sha256 = calculate_sha256(
        file_path
    )

    with Image.open(file_path) as image:
        image_width, image_height = image.size

    raw_text = ocr_image(
        file_path,
        language=language,
    )

    normalized_text = normalize_extracted_text(
        raw_text
    )

    blocks = build_text_blocks(
        raw_text
    )

    return {
        "file_name": file_path.name,
        "relative_path": get_relative_path(
            file_path=file_path,
            source_root=source_root,
        ),
        "file_type": file_path.suffix.lower().lstrip("."),
        "sha256": sha256,
        "extraction_method": "tesseract-ocr",
        "ocr_language": language,
        "image_width": image_width,
        "image_height": image_height,
        "text_status": (
            "text_found"
            if blocks
            else "no_text"
        ),
        "content_block_count": len(blocks),
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "blocks": blocks,
    }


def build_output_path(
    record: dict[str, object],
    output_directory: Path,
) -> Path:
    """Build an output path that keeps the image extension."""

    relative_path = Path(
        str(record["relative_path"])
    )

    return (
        output_directory
        / relative_path.parent
        / f"{relative_path.name}.json"
    )


def save_image_text_record(
    record: dict[str, object],
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> Path:
    """Save an image text record as JSON."""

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


def process_image_documents(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    language: str = "eng",
) -> dict[str, object]:
    """OCR and save records for every image under the document corpus."""

    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Evidence source directory not found: {source_root}"
        )

    image_files = find_image_documents(
        source_root
    )

    results = []
    images_without_text = []
    successful_files = 0

    for index, file_path in enumerate(
        image_files,
        start=1,
    ):
        relative_path = get_relative_path(
            file_path=file_path,
            source_root=source_root,
        )

        print(
            f"[{index}/{len(image_files)}] {relative_path}"
        )

        try:
            record = extract_image_text_record(
                file_path=file_path,
                source_root=source_root,
                language=language,
            )

            output_path = save_image_text_record(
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

        if record["text_status"] == "no_text":
            images_without_text.append(
                relative_path
            )

        results.append(
            {
                "relative_path": relative_path,
                "sha256": record["sha256"],
                "status": "success",
                "text_status": record["text_status"],
                "character_count": len(
                    str(record["normalized_text"])
                ),
                "output_path": str(output_path),
            }
        )

        print(
            f"  {record['text_status']}: "
            f"{len(str(record['normalized_text']))} characters"
        )

    summary = {
        "source_root": str(source_root),
        "output_directory": str(output_directory),
        "ocr_language": language,
        "files_selected": len(image_files),
        "successful_files": successful_files,
        "failed_files": len(image_files) - successful_files,
        # Images with no readable text may still need visual review.
        "images_without_text": images_without_text,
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
    """Run image text extraction from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Read text from image files in the document corpus."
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

    parser.add_argument(
        "--language",
        default="eng",
    )

    arguments = parser.parse_args()

    summary = process_image_documents(
        source_root=arguments.source_root,
        output_directory=arguments.output_directory,
        language=arguments.language,
    )

    print()
    print("=" * 80)
    print("IMAGE TEXT SUMMARY")
    print("=" * 80)
    print(f"Files selected:     {summary['files_selected']}")
    print(f"Successful files:   {summary['successful_files']}")
    print(f"Failed files:       {summary['failed_files']}")
    print(f"Without text:       {len(summary['images_without_text'])}")
    print()
    print(
        "Summary: "
        f"{Path(summary['output_directory']) / SUMMARY_FILE_NAME}"
    )


if __name__ == "__main__":
    main()
