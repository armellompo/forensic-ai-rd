"""Utilities for safely reading and inspecting Outlook PST forensic evidence."""
from pathlib import Path
import hashlib
import argparse
import pypff

def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def validate_evidence_file(file_path: Path) -> None:
    """Verify that the supplied evidence path exists and is a file."""

    if not file_path.exists():
        raise FileNotFoundError(f"Evidence file not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Evidence path is not a file: {file_path}")
    
def validate_pff_signature(file_path: Path) -> None:
    """Verify that the file has a valid Personal Folder File signature."""

    if not pypff.check_file_signature(str(file_path)):
        raise ValueError(f"File is not a valid PST/OST/PFF file: {file_path}")
    
def open_pst(file_path: Path):
    """Open a validated PST file in read-only mode."""

    pst_file = pypff.file()
    pst_file.open(str(file_path), mode="r")

    return pst_file

def inspect_root_folder(pst_file) -> None:
    """Display basic information about the PST root folder."""

    root_folder = pst_file.get_root_folder()

    print(f"Root folder: {root_folder.name}")
    print(f"Top-level folders: {root_folder.number_of_sub_folders}")
    

def main() -> None:
    """Run the PST validation and inspection workflow."""

    parser = argparse.ArgumentParser(
        description="Safely validate and inspect an Outlook PST forensic evidence file."
    )

    parser.add_argument(
        "pst_path",
        type=Path,
        help="Path to the PST evidence file.",
    )

    args = parser.parse_args()
    pst_path = args.pst_path

    validate_evidence_file(pst_path)

    print(f"Evidence file: {pst_path}")
    print(f"SHA-256: {calculate_sha256(pst_path)}")

    validate_pff_signature(pst_path)
    print("PST signature: valid")

    pst_file = open_pst(pst_path)

    try:
        inspect_root_folder(pst_file)
    finally:
        pst_file.close()


if __name__ == "__main__":
    main()