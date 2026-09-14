"""Utilities for locally inspecting and extracting forensic PDF documents."""

from pathlib import Path
import hashlib

import pymupdf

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


def inspect_native_text(document: pymupdf.Document) -> None:
    """Inspect how much native text is available on each PDF page."""

    print(f"Page count: {document.page_count}")
    print("\nNative text inspection:")

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()
        character_count = len(text)

        print(
            f"  Page {page_number}: "
            f"{character_count} extractable characters"
        )
        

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
