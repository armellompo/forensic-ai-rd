"""Check the photo collection for JPEGs re-saved after leaving the camera.

There is no set of photos known to come straight from each camera, so
each JPEG is compared with the other JPEGs from the same camera model,
leaving itself (and exact copies of itself) out. A photo whose
compression tables or file sections no other photo from its camera
shares was probably re-encoded by an app; see jpeg_structure.py.

A JPEG from a camera model whose other photos are mostly HEIC is also
suspect: iPhones save HEIC by default and write a JPEG when a photo is
exported, shared or edited.

Camera models with fewer than MINIMUM_REFERENCES other JPEGs are
reported as "too few references" instead of being guessed at; only
the format and editor clues apply to them.

Reads only file headers, so the whole collection takes seconds.

Example:
    python -m src.ingestion.images.resave_check
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.ingestion.images.jpeg_structure import (
    FLAG_EDITOR,
    JPEG_FORMATS,
    RESAVE_FLAGS,
    build_camera_profile,
    check_against_profile,
    read_jpeg_structure,
)
from src.ingestion.images.photo_describer import (
    find_record_paths,
    load_source_root,
)
from src.ingestion.images.photo_reader import (
    DEFAULT_OUTPUT_DIRECTORY as DEFAULT_RECORD_DIRECTORY,
    calculate_sha256,
)


MINIMUM_REFERENCES = 3

HEIF_FORMATS = {
    "HEIF",
    "HEIC",
}

# A JPEG is out of place when at least this share of the other photos
# from its camera (and at least MINIMUM_REFERENCES of them) are HEIC.
HEIF_SHARE = 0.7

FLAG_FORMAT = "FORMAT_DIFFERS_FROM_CAMERA"
FLAG_EXIF_EDITOR = "EDITOR_IN_EXIF"

COLLECTION_FLAGS = RESAVE_FLAGS | {
    FLAG_FORMAT,
    FLAG_EXIF_EDITOR,
}

STATUS_CHECKED = "checked"
STATUS_TOO_FEW = "too few references"
STATUS_NO_MODEL = "no camera model"
STATUS_NOT_JPEG = "not a JPEG"


def camera_key(
    record: dict[str, object],
) -> str | None:
    """'make model' from EXIF, or None when the model is unknown."""

    exif = record.get("exif") or {}
    model = exif.get("camera_model")

    if not model:
        return None

    make = exif.get("camera_make") or ""

    return f"{make} {model}".strip().lower()


def format_flag(
    record: dict[str, object],
    siblings: list[dict[str, object]],
) -> bool:
    """True when the camera's other photos are mostly HEIC."""

    others = [
        sibling
        for sibling in siblings
        if sibling is not record
    ]

    heif = sum(
        sibling.get("image_format") in HEIF_FORMATS
        for sibling in others
    )

    return (
        heif >= MINIMUM_REFERENCES
        and heif / len(others) >= HEIF_SHARE
    )


def check_photo(
    record: dict[str, object],
    structure: dict[str, object],
    siblings: list[dict[str, object]],
    structures: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Compare one JPEG with the other JPEGs from its camera model."""

    references = [
        structures[sibling["relative_path"]]
        for sibling in siblings
        if sibling["relative_path"] in structures
        and sibling["relative_path"] != record["relative_path"]
        and sibling["sha256"] != record["sha256"]
    ]

    flags = []

    if len(references) >= MINIMUM_REFERENCES:
        status = STATUS_CHECKED

        flags.extend(
            check_against_profile(
                structure,
                build_camera_profile(references),
            )["flags"]
        )

    else:
        status = STATUS_TOO_FEW

        if structure["editor_hint"]:
            flags.append(FLAG_EDITOR)

    if format_flag(record, siblings):
        flags.append(FLAG_FORMAT)

    if (record.get("exif") or {}).get("software_kind") == "editor":
        flags.append(FLAG_EXIF_EDITOR)

    return {
        "status": status,
        "references": len(references),
        "container": structure["container"],
        "estimated_quality": structure["estimated_quality"],
        "editor_hint": structure["editor_hint"],
        "flags": flags,
        "resave_suspected": bool(
            COLLECTION_FLAGS.intersection(flags)
        ),
    }


def process_resave_checks(
    record_directory: Path = DEFAULT_RECORD_DIRECTORY,
    source_root: Path | None = None,
) -> dict[str, object]:
    """Add a re-save check to every photo record."""

    if source_root is None:
        source_root = load_source_root(
            record_directory
        )

    records = {}
    structures = {}
    failures = []

    for record_path in find_record_paths(
        record_directory
    ):
        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        if not (
            isinstance(record.get("sha256"), str)
            and isinstance(record.get("relative_path"), str)
        ):
            continue

        relative_path = record["relative_path"]

        if record.get("image_format") in JPEG_FORMATS:
            try:
                file_path = source_root / relative_path

                if calculate_sha256(file_path) != record["sha256"]:
                    raise ValueError(
                        "Photo has changed since metadata extraction: "
                        f"{relative_path}"
                    )

                structures[relative_path] = read_jpeg_structure(
                    file_path
                )

            except (ValueError, OSError) as error:
                failures.append(
                    {
                        "relative_path": relative_path,
                        "error": str(error),
                    }
                )

                print(
                    f"FAILED: {relative_path}: {error}"
                )

                continue

        records[record_path] = record

    by_camera = defaultdict(list)

    for record in records.values():
        key = camera_key(record)

        if key is not None:
            by_camera[key].append(record)

    # How varied each camera is: many table sets in its own photos mean
    # a table seen only once is weak evidence on its own.
    cameras = {}

    for key, siblings in sorted(by_camera.items()):
        jpegs = [
            structures[sibling["relative_path"]]
            for sibling in siblings
            if sibling["relative_path"] in structures
        ]

        cameras[key] = {
            "photos": len(siblings),
            "jpegs": len(jpegs),
            "heif": sum(
                sibling.get("image_format") in HEIF_FORMATS
                for sibling in siblings
            ),
            "table_variants": len(
                {structure["table_signature"] for structure in jpegs}
            ),
            "qualities": dict(
                Counter(
                    structure["estimated_quality"]
                    for structure in jpegs
                ).most_common()
            ),
            "flagged": 0,
        }

    status_counts = Counter()
    flag_counts = Counter()
    flagged = []

    for record_path, record in records.items():
        relative_path = record["relative_path"]
        key = camera_key(record)

        if relative_path not in structures:
            check = {
                "status": STATUS_NOT_JPEG,
                "flags": [],
                "resave_suspected": False,
            }

        elif key is None:
            check = {
                "status": STATUS_NO_MODEL,
                "flags": [],
                "resave_suspected": False,
            }

        else:
            check = check_photo(
                record,
                structures[relative_path],
                by_camera[key],
                structures,
            )

        check["camera"] = key

        status_counts[check["status"]] += 1
        flag_counts.update(check["flags"])

        if check["resave_suspected"]:
            cameras[key]["flagged"] += 1

            flagged.append(
                {
                    "relative_path": relative_path,
                    "camera": key,
                    "status": check["status"],
                    "quality": check["estimated_quality"],
                    "flags": check["flags"],
                }
            )

        # Re-read so fields another stage saved meanwhile are kept.
        current = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        current["resave_check"] = check

        record_path.write_text(
            json.dumps(
                current,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return {
        "photos": len(records),
        "status_counts": dict(
            sorted(status_counts.items())
        ),
        "flag_counts": dict(
            flag_counts.most_common()
        ),
        "cameras": cameras,
        "flagged": flagged,
        "failed_files": len(failures),
        "failures": failures,
    }


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print counts and the flagged file names (no photo content)."""

    print()
    print("=" * 80)
    print("RE-SAVE CHECK SUMMARY")
    print("=" * 80)
    print(f"Photos:          {summary['photos']}")
    print(f"Failed files:    {summary['failed_files']}")
    print()
    print("Status:")

    for status, count in summary["status_counts"].items():
        print(f"  {status}: {count}")

    print()
    print("Flags:")

    for flag, count in summary["flag_counts"].items():
        print(f"  {flag}: {count}")

    print()
    print("Per camera (JPEGs, HEIC, distinct table sets, JPEG qualities, flagged):")

    for key, camera in summary["cameras"].items():
        qualities = ", ".join(
            f"{quality}x{count}"
            for quality, count in camera["qualities"].items()
        )

        print(
            f"  {key:<32} JPEG {camera['jpegs']:>3}  HEIC {camera['heif']:>3}  "
            f"tables {camera['table_variants']:>2}  quality [{qualities}]  "
            f"flagged {camera['flagged']}"
        )

    print()
    print(f"Flagged as probably re-saved: {len(summary['flagged'])}")

    for item in summary["flagged"]:
        print(
            f"  {item['relative_path']}  [{item['status']}]  "
            f"quality {item['quality']}  {', '.join(item['flags'])}"
        )


def main() -> None:
    """Run the re-save check on photo records from the command line."""

    parser = argparse.ArgumentParser(
        description="Flag JPEGs that differ from their camera's other photos.",
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )
    parser.add_argument("--source-root", type=Path, default=None)

    arguments = parser.parse_args()

    print_summary(
        process_resave_checks(
            record_directory=arguments.record_directory,
            source_root=arguments.source_root,
        )
    )


if __name__ == "__main__":
    main()
