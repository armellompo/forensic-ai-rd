"""Tell whether a JPEG came straight from its camera or was re-saved.

Every camera writes its own JPEG compression tables (quantization
tables) and its own sequence of file sections (EXIF, JFIF, maker data).
An app that edits or re-shares a photo re-encodes it with its own
tables, and often leaves traces such as Adobe XMP or Photoshop sections.
Comparing a photo with what its camera normally writes catches this
even when the EXIF data looks untouched.

Quality is estimated from the luminance table by matching the IJG
(libjpeg) reference table scaled to each quality from 1 to 100.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, JpegImagePlugin

from src.ingestion.images.photo_reader import (
    EDITING_SOFTWARE_NAMES,
)


# IJG reference luminance table, row by row (natural order).
IJG_LUMINANCE = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]

# Position in natural order of each zig-zag entry.
ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]

SUBSAMPLING = {
    0: "4:4:4",
    1: "4:2:2",
    2: "4:2:0",
}

SEGMENT_PREFIXES = (
    (b"Exif\x00", "Exif"),
    (b"JFIF\x00", "JFIF"),
    (b"JFXX\x00", "JFXX"),
    (b"http://ns.adobe.com/xap/1.0/", "XMP"),
    (b"http://ns.adobe.com/xmp/extension/", "XMP-extended"),
    (b"ICC_PROFILE\x00", "ICC"),
    (b"MPF\x00", "MPF"),
    (b"Photoshop 3.0\x00", "Photoshop"),
    (b"Adobe", "Adobe"),
    (b"Ducky", "Ducky"),
)

# Pillow reports JPEGs that carry extra pictures (iPhone depth maps,
# previews) as MPO; the main picture is an ordinary JPEG.
JPEG_FORMATS = {
    "JPEG",
    "MPO",
}

FLAG_TABLES = "TABLES_NOT_FROM_CAMERA"
FLAG_STRUCTURE = "STRUCTURE_DIFFERS"
FLAG_EDITOR = "EDITOR_IN_XMP"
FLAG_SUBSAMPLING = "SUBSAMPLING_DIFFERS"

# Any of these on its own means the file was probably re-saved.
RESAVE_FLAGS = {
    FLAG_TABLES,
    FLAG_STRUCTURE,
    FLAG_EDITOR,
}


def ijg_table(
    quality: int,
) -> list[int]:
    """The IJG luminance table libjpeg writes at a quality setting."""

    scale = (
        5000 // quality
        if quality < 50
        else 200 - 2 * quality
    )

    return [
        min(255, max(1, (value * scale + 50) // 100))
        for value in IJG_LUMINANCE
    ]


def estimate_quality(
    table: list[int],
) -> int:
    """The IJG quality whose luminance table is closest to this one."""

    table = list(table)
    zigzag = [table[index] for index in ZIGZAG]

    def error(
        quality: int,
    ) -> int:
        reference = ijg_table(quality)

        return min(
            sum(abs(a - b) for a, b in zip(reference, table)),
            sum(abs(a - b) for a, b in zip(reference, zigzag)),
        )

    return min(
        range(1, 101),
        key=error,
    )


def name_segment(
    marker: str,
    data: bytes,
) -> str:
    """'APP1' plus what the section holds, e.g. 'APP1:Exif'."""

    for prefix, name in SEGMENT_PREFIXES:
        if data.startswith(prefix):
            return f"{marker}:{name}"

    return marker


def find_editor(
    segments: list[tuple[str, bytes]],
) -> str | None:
    """An editing program named in XMP or Photoshop sections."""

    for _, data in segments:
        if not (
            data.startswith(b"http://ns.adobe.com/")
            or data.startswith(b"Photoshop 3.0")
        ):
            continue

        text = data.decode("utf-8", errors="ignore").lower()

        for name in EDITING_SOFTWARE_NAMES:
            if name in text:
                return name

    return None


def read_jpeg_structure(
    file_path: Path,
) -> dict[str, object]:
    """Compression tables, sections and quality of a JPEG file."""

    with Image.open(file_path) as image:
        if image.format not in JPEG_FORMATS:
            return {
                "is_jpeg": False,
                "format": image.format,
            }

        container = image.format

        tables = {
            int(table_id): list(values)
            for table_id, values in image.quantization.items()
        }

        sampling = SUBSAMPLING.get(
            JpegImagePlugin.get_sampling(image),
            "other",
        )

        raw_segments = list(
            getattr(image, "applist", [])
        )

    names = []

    for marker, data in raw_segments:
        name = name_segment(marker, data)

        # ICC profiles and XMP can be split over several sections.
        if not names or names[-1] != name:
            names.append(name)

    return {
        "is_jpeg": True,
        "container": container,
        "table_count": len(tables),
        "table_signature": hashlib.sha256(
            json.dumps(sorted(tables.items())).encode("ascii")
        ).hexdigest()[:16],
        "estimated_quality": (
            estimate_quality(tables[min(tables)])
            if tables
            else None
        ),
        "subsampling": sampling,
        "segments": names,
        "structure_signature": "|".join(names),
        "editor_hint": find_editor(
            raw_segments
        ),
    }


def build_camera_profile(
    structures: list[dict[str, object]],
) -> dict[str, object]:
    """What a camera writes, from photos known to come straight from it."""

    jpegs = [
        structure
        for structure in structures
        if structure.get("is_jpeg")
    ]

    return {
        "photos": len(jpegs),
        "table_signatures": dict(
            Counter(structure["table_signature"] for structure in jpegs)
        ),
        "structure_signatures": dict(
            Counter(structure["structure_signature"] for structure in jpegs)
        ),
        "subsampling": dict(
            Counter(structure["subsampling"] for structure in jpegs)
        ),
        "qualities": dict(
            Counter(structure["estimated_quality"] for structure in jpegs)
        ),
    }


def check_against_profile(
    structure: dict[str, object],
    profile: dict[str, object],
) -> dict[str, object]:
    """Flag what differs from the camera's profile."""

    if not structure.get("is_jpeg"):
        return {
            "flags": ["NOT_JPEG"],
            "resave_suspected": True,
        }

    flags = []

    if structure["table_signature"] not in profile["table_signatures"]:
        flags.append(FLAG_TABLES)

    if structure["structure_signature"] not in profile["structure_signatures"]:
        flags.append(FLAG_STRUCTURE)

    if structure["editor_hint"]:
        flags.append(FLAG_EDITOR)

    if structure["subsampling"] not in profile["subsampling"]:
        flags.append(FLAG_SUBSAMPLING)

    return {
        "flags": flags,
        "resave_suspected": bool(
            RESAVE_FLAGS.intersection(flags)
        ),
    }
