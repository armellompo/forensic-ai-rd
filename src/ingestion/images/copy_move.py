"""Find regions copied and pasted within the same photo (copy-move).

Follows the keypoint method of Amerini et al. (2011), "A SIFT-based
forensic method for copy-move attack detection and transformation
recovery":

1. SIFT keypoints are found in the photo, and each one is compared with
   all the others in the same photo.
2. A keypoint's nearest matches are kept while each is clearly closer
   than the next one (the g2NN test, ratio 0.5). Pairs closer than
   MINIMUM_DISTANCE pixels are the same spot, not a copy.
3. A copied region gives many pairs that all follow one geometric
   transform (shift, rotation, scale); RANSAC finds the transform with
   the most pairs. Repeated textures such as tiles or windows give
   pairs too, which is the method's main source of false alarms.

The photo is flagged when that transform has at least MINIMUM_INLIERS
pairs. Large photos are shrunk to MAX_SIDE pixels first; points are
reported in the photo's own pixels.

Not covered: mirrored or heavily blurred copies, and regions pasted
from another photo (splicing).

Example (adds a copy-move check to every photo record):
    python -m src.ingestion.images.copy_move
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.ingestion.images.photo_describer import (
    find_record_paths,
    load_source_root,
)
from src.ingestion.images.photo_reader import (
    DEFAULT_OUTPUT_DIRECTORY as DEFAULT_RECORD_DIRECTORY,
    calculate_sha256,
)


METHOD = "SIFT, g2NN matching, RANSAC (Amerini et al. 2011)"

MAX_SIDE = 1600
MAX_KEYPOINTS = 5000
NEIGHBOURS = 10
RATIO = 0.5
MINIMUM_DISTANCE = 10.0
RANSAC_THRESHOLD = 3.0
RANDOM_SEED = 0

# Pairs that must share one transform before a photo is flagged. On the
# COCO forgery benchmark (the development set), 10 flagged 0 of 440
# untouched photos and caught half the forgeries; 6 caught 66% but
# flagged 1.8% of untouched photos, so 6-9 only marks a photo for review.
MINIMUM_INLIERS = 10
WEAK_INLIERS = 6

STATUS_SUSPECTED = "suspected"
STATUS_WEAK = "weak"
STATUS_NONE = "none"


def to_grey(
    image: Image.Image,
    max_side: int,
) -> tuple[np.ndarray, float]:
    """Upright greyscale pixels, shrunk so the longer side fits max_side."""

    grey = np.asarray(
        ImageOps.exif_transpose(image).convert("L")
    )

    height, width = grey.shape

    scale = min(
        1.0,
        max_side / max(height, width),
    )

    if scale < 1.0:
        grey = cv2.resize(
            grey,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    return grey, scale


def find_pairs(
    points: np.ndarray,
    descriptors: np.ndarray,
    ratio: float = RATIO,
    neighbours: int = NEIGHBOURS,
    minimum_distance: float = MINIMUM_DISTANCE,
) -> list[tuple[int, int]]:
    """Keypoint pairs that pass the g2NN test and are far enough apart."""

    if len(points) < 3:
        return []

    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        descriptors,
        descriptors,
        k=min(neighbours + 1, len(points)),
    )

    pairs = set()

    for index, row in enumerate(matches):
        others = [
            match
            for match in row
            if match.trainIdx != index
        ]

        for position in range(len(others) - 1):
            closer = others[position].distance
            next_one = others[position + 1].distance

            # Stop at the first match that is not clearly closer than the
            # next; exact copies (both distances zero) are kept.
            if not (closer < ratio * next_one or next_one == 0):
                break

            other = others[position].trainIdx

            if np.linalg.norm(points[index] - points[other]) < minimum_distance:
                continue

            pairs.add(
                (min(index, other), max(index, other))
            )

    return sorted(pairs)


def fit_transform(
    a: np.ndarray,
    b: np.ndarray,
    threshold: float = RANSAC_THRESHOLD,
) -> tuple[np.ndarray | None, np.ndarray]:
    """The shift, rotation and scale most pairs agree on, and which pairs.

    Each pair is offered both ways round, so a copy from a to b and one
    from b to a compete fairly; returns the matrix and, per pair, +1 if
    it fits a -> b, -1 if it fits b -> a, 0 if neither.
    """

    count = len(a)

    if count < 2:
        return None, np.zeros(count, dtype=int)

    cv2.setRNGSeed(
        RANDOM_SEED
    )

    matrix, mask = cv2.estimateAffinePartial2D(
        np.vstack([a, b]).astype(np.float32),
        np.vstack([b, a]).astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=threshold,
        maxIters=2000,
        confidence=0.995,
    )

    if matrix is None:
        return None, np.zeros(count, dtype=int)

    mask = mask.ravel().astype(bool)

    direction = np.where(
        mask[:count],
        1,
        np.where(mask[count:], -1, 0),
    )

    return matrix, direction


def describe_transform(
    matrix: np.ndarray,
    image_scale: float,
) -> dict[str, object]:
    """Shift (in the photo's own pixels), rotation and scale of a match."""

    scale = math.hypot(
        matrix[0, 0],
        matrix[1, 0],
    )

    return {
        "shift": [
            round(float(matrix[0, 2]) / image_scale, 1),
            round(float(matrix[1, 2]) / image_scale, 1),
        ],
        "rotation_degrees": round(
            math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])),
            1,
        ),
        "scale": round(scale, 3),
    }


def bounding_box(
    points: np.ndarray,
) -> list[float]:
    """x0, y0, x1, y1 around a set of points."""

    return [
        round(float(value), 1)
        for value in (
            *points.min(axis=0),
            *points.max(axis=0),
        )
    ]


def detect_copy_move(
    image: Image.Image,
    max_side: int = MAX_SIDE,
    minimum_inliers: int = MINIMUM_INLIERS,
) -> dict[str, object]:
    """Look for one region of the photo repeated elsewhere in it."""

    grey, scale = to_grey(
        image,
        max_side,
    )

    keypoints, descriptors = cv2.SIFT_create(
        nfeatures=MAX_KEYPOINTS
    ).detectAndCompute(
        grey,
        None,
    )

    result = {
        "method": METHOD,
        "copy_move_suspected": False,
        "inliers": 0,
        "minimum_inliers": minimum_inliers,
        "keypoints": len(keypoints),
        "matched_pairs": 0,
        "scale": round(scale, 4),
        "transform": None,
        "points": {"a": [], "b": []},
        "boxes": None,
    }

    if descriptors is None:
        return result

    points = np.array(
        [keypoint.pt for keypoint in keypoints],
        dtype=np.float64,
    )

    pairs = find_pairs(
        points,
        descriptors,
    )

    result["matched_pairs"] = len(pairs)

    if not pairs:
        return result

    pairs = np.array(pairs)

    matrix, direction = fit_transform(
        points[pairs[:, 0]],
        points[pairs[:, 1]],
    )

    if matrix is None:
        return result

    # Orient every agreeing pair from the copied region to the copy.
    kept = direction != 0

    a = np.where(
        (direction[kept] == 1)[:, None],
        points[pairs[kept, 0]],
        points[pairs[kept, 1]],
    ) / scale

    b = np.where(
        (direction[kept] == 1)[:, None],
        points[pairs[kept, 1]],
        points[pairs[kept, 0]],
    ) / scale

    result.update(
        {
            "copy_move_suspected": len(a) >= minimum_inliers,
            "inliers": int(len(a)),
            "transform": describe_transform(
                matrix,
                scale,
            ),
            "points": {
                "a": a.round(1).tolist(),
                "b": b.round(1).tolist(),
            },
            "boxes": {
                "a": bounding_box(a),
                "b": bounding_box(b),
            },
        }
    )

    return result


def analyze_photo_copy_move(
    file_path: Path,
    max_side: int = MAX_SIDE,
    minimum_inliers: int = MINIMUM_INLIERS,
) -> dict[str, object]:
    """Run the copy-move check on one photo file."""

    with Image.open(file_path) as image:
        image.load()

        return detect_copy_move(
            image,
            max_side,
            minimum_inliers,
        )


def copy_move_status(
    inliers: int,
    minimum_inliers: int = MINIMUM_INLIERS,
    weak_inliers: int = WEAK_INLIERS,
) -> str:
    """'suspected', 'weak' (worth a look) or 'none'."""

    if inliers >= minimum_inliers:
        return STATUS_SUSPECTED

    if inliers >= weak_inliers:
        return STATUS_WEAK

    return STATUS_NONE


def process_copy_move_checks(
    record_directory: Path = DEFAULT_RECORD_DIRECTORY,
    source_root: Path | None = None,
    max_side: int = MAX_SIDE,
) -> dict[str, object]:
    """Add a copy-move check to every photo record."""

    if source_root is None:
        source_root = load_source_root(
            record_directory
        )

    photos_checked = 0
    status_counts = Counter()
    listed = {
        STATUS_SUSPECTED: [],
        STATUS_WEAK: [],
    }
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

        photos_checked += 1
        relative_path = record["relative_path"]

        try:
            file_path = source_root / relative_path

            if calculate_sha256(file_path) != record["sha256"]:
                raise ValueError(
                    "Photo has changed since metadata extraction: "
                    f"{relative_path}"
                )

            result = analyze_photo_copy_move(
                file_path,
                max_side,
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

        # The matched points can run to hundreds; the boxes say where.
        check = {
            key: value
            for key, value in result.items()
            if key != "points"
        }

        check["status"] = copy_move_status(
            result["inliers"]
        )
        check["weak_inliers"] = WEAK_INLIERS

        status_counts[check["status"]] += 1

        if check["status"] in listed:
            listed[check["status"]].append(
                {
                    "relative_path": relative_path,
                    "inliers": check["inliers"],
                    "transform": check["transform"],
                    "boxes": check["boxes"],
                }
            )

        # Re-read so fields another stage saved meanwhile are kept.
        current = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        current["copy_move_check"] = check

        record_path.write_text(
            json.dumps(
                current,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if photos_checked % 25 == 0:
            print(f"  {photos_checked} photos")

    return {
        "photos_checked": photos_checked,
        "minimum_inliers": MINIMUM_INLIERS,
        "weak_inliers": WEAK_INLIERS,
        "status_counts": dict(
            sorted(status_counts.items())
        ),
        "suspected": listed[STATUS_SUSPECTED],
        "weak": listed[STATUS_WEAK],
        "failed_files": len(failures),
        "failures": failures,
    }


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print counts and the names of photos to look at (no content)."""

    print()
    print("=" * 80)
    print("COPY-MOVE CHECK SUMMARY")
    print("=" * 80)
    print(f"Photos checked:  {summary['photos_checked']}")
    print(f"Failed files:    {summary['failed_files']}")
    print(
        f"Rule: suspected at {summary['minimum_inliers']}+ matches sharing "
        f"one transform; weak at {summary['weak_inliers']}-"
        f"{summary['minimum_inliers'] - 1}"
    )
    print()
    print("Status:")

    for status, count in summary["status_counts"].items():
        print(f"  {status}: {count}")

    for status in (STATUS_SUSPECTED, STATUS_WEAK):
        print()
        print(f"{status.capitalize()}: {len(summary[status])}")

        for item in summary[status]:
            transform = item["transform"]

            print(
                f"  {item['relative_path']}  {item['inliers']} matches  "
                f"shift {transform['shift']}  "
                f"rotation {transform['rotation_degrees']}  "
                f"scale {transform['scale']}"
            )

            # Pixel boxes (left, top, right, bottom) on the upright photo.
            print(
                f"    look at {item['boxes']['a']} and {item['boxes']['b']}"
            )


def main() -> None:
    """Run the copy-move check on photo records from the command line."""

    parser = argparse.ArgumentParser(
        description="Look for regions copied within the same photo.",
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--max-side", type=int, default=MAX_SIDE)

    arguments = parser.parse_args()

    print_summary(
        process_copy_move_checks(
            record_directory=arguments.record_directory,
            source_root=arguments.source_root,
            max_side=arguments.max_side,
        )
    )


if __name__ == "__main__":
    main()
