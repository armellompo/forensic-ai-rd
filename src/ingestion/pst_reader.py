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

def print_folder_tree(folder, depth: int = 0) -> None:
    """Recursively display folders and basic message metadata."""

    indent = "  " * depth
    folder_name = folder.name or "[Unnamed Folder]"
    message_count = folder.number_of_sub_messages

    print(f"{indent}- {folder_name} ({message_count} messages)")

    for message_index in range(message_count):
        message = folder.get_sub_message(message_index)

        print(f"{indent}  Message {message_index + 1}:")
        print(f"{indent}    Subject: {message.subject}")
        print(f"{indent}    Sender: {message.sender_name}")
        print(f"{indent}    Delivery time: {message.delivery_time}")

        try:
            body = message.plain_text_body
        except OSError:
            body = None

        if body:
            print(f"{indent}    Body: {body}")
        else:
            print(f"{indent}    Body: [No plain-text body available]")

        try:
            attachment_count = message.number_of_attachments
        except OSError as error:
            attachment_count = "Unable to determine"
            print(f"{indent}    Attachment warning: {error}")

        print(f"{indent}    Attachments: {attachment_count}")

    for index in range(folder.number_of_sub_folders):
        sub_folder = folder.get_sub_folder(index)
        print_folder_tree(sub_folder, depth + 1)
        
def inspect_root_folder(pst_file) -> None:
    """Display the PST folder hierarchy."""

    root_folder = pst_file.get_root_folder()

    print("\nPST Folder Structure:")
    print_folder_tree(root_folder)
    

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