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
"""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


METHOD = "SIFT, g2NN matching, RANSAC (Amerini et al. 2011)"

MAX_SIDE = 1600
MAX_KEYPOINTS = 5000
NEIGHBOURS = 10
RATIO = 0.5
MINIMUM_DISTANCE = 10.0
RANSAC_THRESHOLD = 3.0
RANDOM_SEED = 0

# Pairs that must share one transform before a photo is flagged.
MINIMUM_INLIERS = 10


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
