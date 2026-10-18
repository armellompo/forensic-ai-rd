"""Find duplicate evidence across the whole corpus.

Reports three kinds of duplication, without changing any records:

- identical files: the same SHA-256 under different names or folders;
- same text: different files whose extracted text is the same, such as
  a .doc and .docx of one letter;
- stale records: one evidence file described by more than one record.

Model-generated text, such as photo descriptions, is not compared,
because different photos can receive the same description.
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORIES = {
    "documents": PROJECT_ROOT / "outputs" / "source_documents",
    "photos": PROJECT_ROOT / "outputs" / "source_images",
}

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "duplicate_audit.json"
)

# Shorter texts, like "Page 1" or a map label, match too easily.
MINIMUM_TEXT_CHARACTERS = 200


def load_records(
    directories: dict[str, Path],
) -> tuple[list[dict[str, object]], list[str]]:
    """Load evidence records, skipping summaries and unreadable files."""

    records = []
    unreadable_files = []

    for collection, directory in directories.items():
        if not directory.is_dir():
            continue

        for record_path in sorted(
            directory.rglob("*.json")
        ):
            try:
                record = json.loads(
                    record_path.read_text(
                        encoding="utf-8"
                    )
                )

            except (OSError, json.JSONDecodeError):
                unreadable_files.append(
                    str(record_path)
                )
                continue

            if not (
                isinstance(record, dict)
                and isinstance(record.get("sha256"), str)
                and isinstance(record.get("relative_path"), str)
            ):
                continue

            records.append(
                {
                    "collection": collection,
                    "record_file": str(record_path),
                    "record": record,
                }
            )

    return records, unreadable_files


def extract_record_text(
    record: dict[str, object],
) -> str:
    """Join a record's evidence text from its pages or blocks."""

    pages = record.get(
        "pages"
    )

    if isinstance(pages, list) and pages:
        parts = [
            page.get("normalized_text", "")
            for page in pages
            if isinstance(page, dict)
        ]

    else:
        blocks = record.get(
            "blocks"
        )

        parts = [
            block.get("normalized_text", "")
            for block in (
                blocks
                if isinstance(blocks, list)
                else []
            )
            if (
                isinstance(block, dict)
                and not block.get("model_generated")
            )
        ]

    return "\n\n".join(
        part
        for part in parts
        if isinstance(part, str) and part.strip()
    )


def text_fingerprint(
    text: str,
    minimum_characters: int = MINIMUM_TEXT_CHARACTERS,
) -> str | None:
    """Hash text with spacing and case ignored, or None if too short."""

    collapsed = re.sub(
        r"\s+",
        " ",
        text,
    ).strip().casefold()

    if len(collapsed) < minimum_characters:
        return None

    return hashlib.sha256(
        collapsed.encode("utf-8")
    ).hexdigest()


def describe_file(
    entry: dict[str, object],
) -> dict[str, object]:
    """Summarise one evidence file for the report."""

    record = entry["record"]

    return {
        "collection": entry["collection"],
        "relative_path": record["relative_path"],
        "file_name": record.get("file_name"),
        "sha256": record["sha256"],
        # Set by the PDF annotation stage; shows which copy has notes.
        "annotation_count": record.get("annotation_count"),
        "record_file": entry["record_file"],
    }


def sort_files(
    files: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Sort files by collection and path, ignoring case."""

    return sorted(
        files,
        key=lambda file: (
            str(file["collection"]),
            str(file["relative_path"]).lower(),
        ),
    )


def build_duplicate_audit(
    directories: dict[str, Path] = DEFAULT_DIRECTORIES,
    minimum_text_characters: int = MINIMUM_TEXT_CHARACTERS,
) -> dict[str, object]:
    """Build the duplicate report for the given record folders."""

    records, unreadable_files = load_records(
        directories
    )

    # One evidence file can have several record files (stale records).
    entries_by_file: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for entry in records:
        entries_by_file[
            (
                entry["collection"],
                entry["record"]["relative_path"],
            )
        ].append(
            entry
        )

    stale_record_groups = [
        {
            "collection": collection,
            "relative_path": relative_path,
            "record_files": sorted(
                entry["record_file"]
                for entry in entries
            ),
        }
        for (collection, relative_path), entries in sorted(
            entries_by_file.items()
        )
        if len(entries) > 1
    ]

    unique_files = [
        describe_file(
            entries[0]
        )
        for entries in entries_by_file.values()
    ]

    texts_by_path = {
        (
            entries[0]["collection"],
            entries[0]["record"]["relative_path"],
        ): extract_record_text(
            entries[0]["record"]
        )
        for entries in entries_by_file.values()
    }

    files_by_sha256 = defaultdict(list)

    for file in unique_files:
        files_by_sha256[
            file["sha256"]
        ].append(
            file
        )

    identical_file_groups = [
        {
            "sha256": sha256,
            "files": sort_files(
                files
            ),
        }
        for sha256, files in files_by_sha256.items()
        if len(files) > 1
    ]

    files_by_text = defaultdict(list)
    character_counts = {}

    for file in unique_files:
        text = texts_by_path[
            (
                file["collection"],
                file["relative_path"],
            )
        ]

        fingerprint = text_fingerprint(
            text,
            minimum_characters=minimum_text_characters,
        )

        if fingerprint is None:
            continue

        files_by_text[
            fingerprint
        ].append(
            file
        )

        character_counts[
            fingerprint
        ] = len(
            text
        )

    same_text_groups = [
        {
            "text_fingerprint": fingerprint,
            "character_count": character_counts[fingerprint],
            "files": sort_files(
                files
            ),
        }
        for fingerprint, files in files_by_text.items()
        if len(
            {
                file["sha256"]
                for file in files
            }
        ) > 1
    ]

    for groups in (
        identical_file_groups,
        same_text_groups,
    ):
        groups.sort(
            key=lambda group: str(
                group["files"][0]["relative_path"]
            ).lower()
        )

    return {
        "directories": {
            collection: str(directory)
            for collection, directory in directories.items()
        },
        "minimum_text_characters": minimum_text_characters,
        "records_checked": len(records),
        "distinct_files": len(files_by_sha256),
        "extra_identical_copies": (
            len(unique_files)
            - len(files_by_sha256)
        ),
        "identical_file_groups": identical_file_groups,
        "same_text_groups": same_text_groups,
        "stale_record_groups": stale_record_groups,
        "unreadable_files": unreadable_files,
    }


def print_report(
    report: dict[str, object],
) -> None:
    """Print the duplicate report for review."""

    print()
    print("=" * 80)
    print("DUPLICATE AUDIT")
    print("=" * 80)
    print(f"Records checked:        {report['records_checked']}")
    print(f"Distinct files:         {report['distinct_files']}")
    print(f"Extra identical copies: {report['extra_identical_copies']}")
    print(f"Identical file groups:  {len(report['identical_file_groups'])}")
    print(f"Same-text groups:       {len(report['same_text_groups'])}")
    print(f"Stale record groups:    {len(report['stale_record_groups'])}")
    print(f"Unreadable files:       {len(report['unreadable_files'])}")

    sections = (
        ("IDENTICAL FILES (same SHA-256)", "identical_file_groups"),
        ("SAME TEXT, DIFFERENT FILES", "same_text_groups"),
    )

    for title, key in sections:
        if not report[key]:
            continue

        print()
        print(title)
        print("-" * 80)

        for group in report[key]:
            for file in group["files"]:
                annotations = (
                    f"  ({file['annotation_count']} annotations)"
                    if file["annotation_count"]
                    else ""
                )

                print(
                    f"  [{file['collection']}] {file['relative_path']}"
                    f"{annotations}"
                )

            print()

    if report["stale_record_groups"]:
        print("STALE RECORDS (one file, several records)")
        print("-" * 80)

        for group in report["stale_record_groups"]:
            print(
                f"  [{group['collection']}] {group['relative_path']}"
            )

            for record_file in group["record_files"]:
                print(
                    f"      {record_file}"
                )

        print()


def main() -> None:
    """Run the duplicate audit from the command line."""

    parser = argparse.ArgumentParser(
        description="Find duplicate evidence across the corpus.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )

    arguments = parser.parse_args()

    report = build_duplicate_audit()

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print_report(
        report
    )

    print(
        f"Output: {arguments.output}"
    )


if __name__ == "__main__":
    main()
