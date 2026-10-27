"""Extract forensic metadata records from photo evidence.

Stage 1 of photo ingestion: hashes, EXIF metadata, metadata flags and
duplicate detection. Source files are only opened for reading.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

# iPhones save photos as HEIC, which Pillow reads only with this plugin.
try:
    from pillow_heif import register_heif_opener

except ImportError:
    HEIF_SUPPORTED = False

else:
    register_heif_opener()
    HEIF_SUPPORTED = True


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_SOURCE_ROOT = (
    PROJECT_ROOT
    / "evidence"
    / "source_files"
)

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_images"
)

SUMMARY_FILE_NAME = "photo_ingestion_summary.json"

HEIF_EXTENSIONS = {
    ".heic",
    ".heif",
}

# HEIC/HEIF are always listed so they are reported as failed instead of
# silently skipped when pillow-heif is not installed.
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
    ".bmp",
    ".gif",
    ".heic",
    ".heif",
}

NEAR_DUPLICATE_MAXIMUM_DISTANCE = 6

# Phones and cameras write their firmware into the EXIF Software tag,
# so a Software value alone does not mean the photo was edited.
FIRMWARE_PATTERNS = (
    # Build codes such as Samsung's G998USQSEGXK3.
    re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9]{8,}$"),
    # Bare versions such as iOS's 16.5.1.
    re.compile(r"^v?\d+(\.\d+)+[a-z]?$", re.IGNORECASE),
    # Camera labels such as "Firmware Version 1.0.2" or "Ver.1.00".
    re.compile(
        r"^(firmware\s*)?(ver(sion)?\.?\s*)\d+(\.\d+)*$",
        re.IGNORECASE,
    ),
)

EDITING_SOFTWARE_NAMES = (
    "photoshop",
    "lightroom",
    "gimp",
    "snapseed",
    "picasa",
    "paint.net",
    "affinity photo",
    "pixelmator",
    "capture one",
    "luminar",
    "darktable",
    "rawtherapee",
    "acdsee",
    "corel",
    "photoscape",
    "picsart",
    "vsco",
    "facetune",
    "canva",
    "fotor",
    "polarr",
    "photo editor",
)

EXIF_IFD = 0x8769
GPS_IFD = 0x8825

TAG_MAKE = 271
TAG_MODEL = 272
TAG_ORIENTATION = 274
TAG_SOFTWARE = 305
TAG_DATETIME = 306
TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME_DIGITIZED = 36868
TAG_OFFSET_TIME = 36880
TAG_OFFSET_TIME_ORIGINAL = 36881

GPS_LATITUDE_REF = 1
GPS_LATITUDE = 2
GPS_LONGITUDE_REF = 3
GPS_LONGITUDE = 4
GPS_ALTITUDE_REF = 5
GPS_ALTITUDE = 6


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_relative_path(
    file_path: Path,
    source_root: Path,
) -> str:
    """Create a stable relative source path."""

    try:
        return str(
            file_path.resolve().relative_to(
                source_root.resolve()
            )
        )

    except ValueError:
        return file_path.name


def find_image_files(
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
                in IMAGE_EXTENSIONS
            )
        ),
        key=lambda file_path: str(
            file_path.relative_to(
                source_root
            )
        ).lower(),
    )


def clean_exif_text(
    value: object,
) -> str | None:
    """Return a stripped EXIF string, or None when it is empty."""

    if isinstance(value, bytes):
        value = value.decode(
            "utf-8",
            errors="replace",
        )

    if not isinstance(value, str):
        return None

    cleaned = value.replace(
        "\x00",
        "",
    ).strip()

    return cleaned or None


def parse_exif_datetime(
    value: object,
    offset: object = None,
) -> str | None:
    """Convert an EXIF datetime to ISO 8601, or None if it is not a time."""

    text = clean_exif_text(
        value
    )

    if text is None:
        return None

    try:
        parsed = datetime.strptime(
            text,
            "%Y:%m:%d %H:%M:%S",
        )

    except ValueError:
        return None

    iso_value = parsed.isoformat()

    offset_text = clean_exif_text(
        offset
    )

    if offset_text is not None:
        iso_value += offset_text

    return iso_value


def classify_software(
    software: str | None,
    camera_model: str | None = None,
) -> str | None:
    """Classify an EXIF Software value as firmware, editor or unknown."""

    if software is None:
        return None

    lowered = software.lower()

    if any(
        name in lowered
        for name in EDITING_SOFTWARE_NAMES
    ):
        return "editor"

    # Cameras such as Nikon's write "<model>V1.0" as their firmware.
    if (
        camera_model is not None
        and lowered.startswith(
            camera_model.lower()
        )
    ):
        return "firmware"

    if any(
        pattern.match(software)
        for pattern in FIRMWARE_PATTERNS
    ):
        return "firmware"

    return "unknown"


def convert_gps_coordinate(
    degrees_minutes_seconds: object,
    reference: object,
) -> float | None:
    """Convert EXIF degrees, minutes and seconds to signed decimal degrees."""

    try:
        degrees, minutes, seconds = (
            float(part)
            for part in degrees_minutes_seconds
        )

    except (TypeError, ValueError, ZeroDivisionError):
        return None

    decimal = (
        degrees
        + minutes / 60
        + seconds / 3600
    )

    # Some cameras write 0/0 when they had no fix, which reads as NaN.
    if not math.isfinite(decimal):
        return None

    if clean_exif_text(reference) in {"S", "W"}:
        decimal = -decimal

    return round(
        decimal,
        6,
    )


def extract_gps(
    gps_ifd: dict,
) -> dict[str, float | None] | None:
    """Extract GPS position from the EXIF GPS block."""

    latitude = convert_gps_coordinate(
        gps_ifd.get(GPS_LATITUDE),
        gps_ifd.get(GPS_LATITUDE_REF),
    )

    longitude = convert_gps_coordinate(
        gps_ifd.get(GPS_LONGITUDE),
        gps_ifd.get(GPS_LONGITUDE_REF),
    )

    if latitude is None or longitude is None:
        return None

    altitude = None

    if GPS_ALTITUDE in gps_ifd:
        try:
            altitude = float(
                gps_ifd[GPS_ALTITUDE]
            )

            # Altitude reference 1 means below sea level.
            if gps_ifd.get(GPS_ALTITUDE_REF) in {1, b"\x01"}:
                altitude = -altitude

            altitude = (
                round(
                    altitude,
                    3,
                )
                if math.isfinite(altitude)
                else None
            )

        except (TypeError, ValueError, ZeroDivisionError):
            altitude = None

    return {
        "latitude": latitude,
        "longitude": longitude,
        "altitude_meters": altitude,
    }


def extract_exif_metadata(
    image: Image.Image,
) -> dict[str, object]:
    """Extract the forensic EXIF fields from an opened image."""

    exif = image.getexif()
    exif_ifd = exif.get_ifd(EXIF_IFD)
    gps_ifd = exif.get_ifd(GPS_IFD)

    orientation = exif.get(
        TAG_ORIENTATION
    )

    software = clean_exif_text(
        exif.get(TAG_SOFTWARE)
    )

    camera_model = clean_exif_text(
        exif.get(TAG_MODEL)
    )

    return {
        "has_exif": bool(
            exif
        ),
        "capture_time": parse_exif_datetime(
            exif_ifd.get(TAG_DATETIME_ORIGINAL),
            exif_ifd.get(TAG_OFFSET_TIME_ORIGINAL),
        ),
        "digitized_time": parse_exif_datetime(
            exif_ifd.get(TAG_DATETIME_DIGITIZED),
        ),
        "modified_time": parse_exif_datetime(
            exif.get(TAG_DATETIME),
            exif_ifd.get(TAG_OFFSET_TIME),
        ),
        "camera_make": clean_exif_text(
            exif.get(TAG_MAKE)
        ),
        "camera_model": camera_model,
        "software": software,
        "software_kind": classify_software(
            software,
            camera_model,
        ),
        "orientation": (
            orientation
            if isinstance(orientation, int)
            else None
        ),
        "gps": extract_gps(
            gps_ifd
        ),
    }


def build_metadata_flags(
    metadata: dict[str, object],
) -> list[str]:
    """Flag metadata worth a reviewer's attention.

    Flags are hints for review, not proof of editing.
    """

    flags = []

    if not metadata["has_exif"]:
        flags.append(
            "NO_EXIF"
        )

    if metadata["software_kind"] == "editor":
        flags.append(
            "EDITING_SOFTWARE_TAG"
        )

    capture_time = metadata["capture_time"]
    modified_time = metadata["modified_time"]

    if (
        capture_time is not None
        and modified_time is not None
        and modified_time[:19] > capture_time[:19]
    ):
        flags.append(
            "MODIFIED_AFTER_CAPTURE"
        )

    return flags


def calculate_difference_hash(
    image: Image.Image,
    hash_size: int = 8,
) -> str:
    """Calculate a 64-bit perceptual difference hash as hexadecimal.

    Resized or re-compressed copies of a photo produce close hashes.
    """

    grayscale = image.convert("L").resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS,
    )

    # One byte per pixel in grayscale ("L") mode.
    pixels = grayscale.tobytes()

    bits = 0

    for row in range(hash_size):
        row_start = row * (hash_size + 1)

        for column in range(hash_size):
            left = pixels[row_start + column]
            right = pixels[row_start + column + 1]

            bits = (bits << 1) | int(left > right)

    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance(
    first_hash: str,
    second_hash: str,
) -> int:
    """Count the differing bits between two hexadecimal hashes."""

    return (
        int(first_hash, 16)
        ^ int(second_hash, 16)
    ).bit_count()


def extract_photo_record(
    file_path: Path,
    source_root: Path = DEFAULT_SOURCE_ROOT,
) -> dict[str, object]:
    """Extract a structured forensic metadata record from a photo."""

    if (
        file_path.suffix.lower() in HEIF_EXTENSIONS
        and not HEIF_SUPPORTED
    ):
        raise ValueError(
            "HEIC/HEIF photos need the pillow-heif package: "
            "pip install pillow-heif"
        )

    sha256 = calculate_sha256(
        file_path
    )

    try:
        with Image.open(file_path) as image:
            image_format = image.format
            width, height = image.size

            metadata = extract_exif_metadata(
                image
            )

            # Hash the image as it is displayed, so a copy whose
            # pixels were rotated still matches one with a rotation flag.
            oriented_image = ImageOps.exif_transpose(
                image
            )

            difference_hash = calculate_difference_hash(
                oriented_image
            )

    except UnidentifiedImageError as error:
        raise ValueError(
            f"Unsupported or unreadable image: {file_path.name}"
        ) from error

    return {
        "file_name": file_path.name,
        "relative_path": get_relative_path(
            file_path=file_path,
            source_root=source_root,
        ),
        "file_type": "image",
        "image_format": image_format,
        "sha256": sha256,
        "file_size_bytes": (
            file_path.stat().st_size
        ),
        "width": width,
        "height": height,
        "difference_hash": difference_hash,
        "extraction_method": "pillow-exif",
        "exif": metadata,
        "metadata_flags": build_metadata_flags(
            metadata
        ),
        # Filled by later stages, such as visual descriptions.
        "blocks": [],
    }


def find_duplicate_groups(
    records: list[dict[str, object]],
    maximum_distance: int = NEAR_DUPLICATE_MAXIMUM_DISTANCE,
) -> dict[str, list[dict[str, object]]]:
    """Group byte-identical photos and pair visually near-identical ones."""

    paths_by_sha256: dict[str, list[str]] = defaultdict(list)

    for record in records:
        paths_by_sha256[
            str(record["sha256"])
        ].append(
            str(record["relative_path"])
        )

    exact_duplicate_groups = [
        {
            "sha256": sha256,
            "relative_paths": sorted(paths),
        }
        for sha256, paths in sorted(
            paths_by_sha256.items()
        )
        if len(paths) > 1
    ]

    near_duplicate_pairs = []

    for first_index, first in enumerate(records):
        for second in records[first_index + 1:]:
            if first["sha256"] == second["sha256"]:
                continue

            distance = hamming_distance(
                str(first["difference_hash"]),
                str(second["difference_hash"]),
            )

            if distance <= maximum_distance:
                near_duplicate_pairs.append(
                    {
                        "relative_paths": [
                            str(first["relative_path"]),
                            str(second["relative_path"]),
                        ],
                        "hash_distance": distance,
                    }
                )

    return {
        "exact_duplicate_groups": exact_duplicate_groups,
        "near_duplicate_pairs": near_duplicate_pairs,
    }


def build_output_path(
    record: dict[str, object],
    output_directory: Path,
) -> Path:
    """Build an output path that keeps the source extension.

    IMG_0001.jpg and IMG_0001.png therefore get separate records.
    """

    relative_path = Path(
        str(record["relative_path"])
    )

    return (
        output_directory
        / relative_path.parent
        / f"{relative_path.name}.json"
    )


# Fields added by later stages: descriptions and object detections.
LATER_STAGE_FIELDS = (
    "visual_description",
    "blocks",
    "object_detections",
    "resave_check",
    "copy_move_check",
    "splice_check",
    "pscc_check",
)


def carry_over_later_stages(
    record: dict[str, object],
    output_directory: Path,
) -> dict[str, object]:
    """Keep later-stage results from the existing record if the photo is unchanged.

    Rewriting a record from scratch would otherwise erase work such as
    model descriptions, which take about a minute per photo.
    """

    existing_path = build_output_path(
        record=record,
        output_directory=output_directory,
    )

    if not existing_path.is_file():
        return record

    try:
        existing = json.loads(
            existing_path.read_text(
                encoding="utf-8"
            )
        )

    except (OSError, json.JSONDecodeError):
        return record

    if (
        not isinstance(existing, dict)
        or existing.get("sha256") != record["sha256"]
        or not any(
            field in existing
            for field in LATER_STAGE_FIELDS
            if field != "blocks"
        )
    ):
        return record

    carried = dict(
        record
    )

    for field in LATER_STAGE_FIELDS:
        if field in existing:
            carried[field] = existing[field]

    return carried


def save_photo_record(
    record: dict[str, object],
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> Path:
    """Save a photo metadata record as UTF-8 JSON."""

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


def process_photo_directory(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    maximum_files: int | None = None,
) -> dict[str, object]:
    """Extract and save metadata records for every photo under a folder."""

    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Evidence source directory not found: {source_root}"
        )

    image_files = find_image_files(
        source_root
    )

    if maximum_files is not None:
        image_files = image_files[:maximum_files]

    records = []
    results = []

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
            record = extract_photo_record(
                file_path=file_path,
                source_root=source_root,
            )

            record = carry_over_later_stages(
                record,
                output_directory,
            )

            output_path = save_photo_record(
                record=record,
                output_directory=output_directory,
            )

            records.append(
                record
            )

            results.append(
                {
                    "relative_path": relative_path,
                    "sha256": record["sha256"],
                    "status": "success",
                    "metadata_flags": record["metadata_flags"],
                    "output_path": str(output_path),
                }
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

    flag_counts = Counter(
        flag
        for record in records
        for flag in record["metadata_flags"]
    )

    summary = {
        "source_root": str(source_root),
        "output_directory": str(output_directory),
        "files_selected": len(image_files),
        "successful_files": len(records),
        "failed_files": len(image_files) - len(records),
        "photos_with_capture_time": sum(
            1
            for record in records
            if record["exif"]["capture_time"] is not None
        ),
        "photos_with_gps": sum(
            1
            for record in records
            if record["exif"]["gps"] is not None
        ),
        "metadata_flag_counts": dict(
            sorted(flag_counts.items())
        ),
        # Software values that are neither known firmware nor a known
        # editor, listed so a reviewer can classify them by hand.
        "unknown_software_values": sorted(
            {
                str(record["exif"]["software"])
                for record in records
                if record["exif"]["software_kind"] == "unknown"
            }
        ),
        "duplicates": find_duplicate_groups(
            records
        ),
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


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print a short ingestion summary."""

    duplicates = summary["duplicates"]

    print()
    print("=" * 80)
    print("PHOTO METADATA SUMMARY")
    print("=" * 80)
    print(f"Files selected:        {summary['files_selected']}")
    print(f"Successful files:      {summary['successful_files']}")
    print(f"Failed files:          {summary['failed_files']}")
    print(f"With capture time:     {summary['photos_with_capture_time']}")
    print(f"With GPS:              {summary['photos_with_gps']}")
    print(
        "Exact duplicate groups: "
        f"{len(duplicates['exact_duplicate_groups'])}"
    )
    print(
        "Near-duplicate pairs:   "
        f"{len(duplicates['near_duplicate_pairs'])}"
    )
    print()
    print("Metadata flags:")

    for flag, count in summary["metadata_flag_counts"].items():
        print(f"  {flag}: {count}")

    if summary["unknown_software_values"]:
        print()
        print("Unrecognised Software values (review by hand):")

        for software in summary["unknown_software_values"]:
            print(f"  {software}")

    print()
    print(
        "Summary: "
        f"{Path(summary['output_directory']) / SUMMARY_FILE_NAME}"
    )


def main() -> None:
    """Run photo metadata extraction from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Extract forensic metadata records from photo evidence."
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
        "--limit",
        type=int,
        default=None,
        help="Process only the first N photos. Useful for testing.",
    )

    arguments = parser.parse_args()

    if (
        arguments.limit is not None
        and arguments.limit < 1
    ):
        parser.error(
            "--limit must be at least 1."
        )

    summary = process_photo_directory(
        source_root=arguments.source_root,
        output_directory=arguments.output_directory,
        maximum_files=arguments.limit,
    )

    print_summary(
        summary
    )


if __name__ == "__main__":
    main()
