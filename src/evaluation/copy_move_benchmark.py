"""Measure copy-move detection on forgeries made from COCO photos.

For each photo of the COCO sample (downloaded by coco_benchmark), one
labelled object is cut out along its COCO outline and pasted elsewhere
in the same photo, where it does not overlap itself. The outlines give
the exact answer: which pixels were copied and where they went.

Versions of each photo, all saved as JPEG:

- original, original_q75: nothing pasted (a flag is a false alarm);
- moved: the object pasted as it is;
- rotated: turned 10-30 degrees either way;
- scaled: shrunk or enlarged by 10-20%;
- moved_q75: the moved forgery saved at quality 75, as sharing apps do.

Everything else is saved at quality 95. The pastes have hard edges and
no retouching, so this is a best case; CoMoFoD's hand-made forgeries
are the harder, held-out test. Detector settings may be chosen on this
set, never on CoMoFoD.

Steps:
    python -m src.evaluation.copy_move_benchmark prepare
    python -m src.evaluation.copy_move_benchmark score
"""

import argparse
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.evaluation.coco_benchmark import (
    ANNOTATIONS_FILE,
    DEFAULT_DIRECTORY as COCO_DIRECTORY,
    DEFAULT_SEED,
    IMAGES_DIRECTORY,
    SAMPLE_FILE,
)
from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.ingestion.images.copy_move import (
    MINIMUM_INLIERS,
    analyze_photo_copy_move,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "copy_move"
)

FORGERIES_FILE = "forgeries.json"
RESULTS_FILE = "results.json"

ORIGINAL_VARIANTS = ["original", "original_q75"]
FORGED_VARIANTS = ["moved", "rotated", "scaled", "moved_q75"]

HIGH_QUALITY = 95
LOW_QUALITY = 75

# Objects between 1% and 10% of the photo: big enough to hold
# keypoints, small enough to leave room for the copy.
MINIMUM_OBJECT_SHARE = 0.01
MAXIMUM_OBJECT_SHARE = 0.10

# Gap kept between the object and its copy, in pixels.
PASTE_GAP = 8
PLACEMENT_ATTEMPTS = 200

# A match point within this many pixels of a region counts as in it.
LOCATION_TOLERANCE = 5

# A detection is located when most of its matches join source and copy.
LOCATED_SHARE = 0.5

THRESHOLDS = (4, 6, 8, 10, 15, 20, 30)

# Object size as a share of the photo; the last band includes its top.
SIZE_BANDS = (
    (0.01, 0.025, "1-2.5%"),
    (0.025, 0.05, "2.5-5%"),
    (0.05, 0.10, "5-10%"),
)


def polygon_mask(
    segmentation: list[list[float]],
    size: tuple[int, int],
) -> Image.Image:
    """COCO polygon outline(s) as a black-and-white mask."""

    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)

    for polygon in segmentation:
        draw.polygon(
            list(zip(polygon[0::2], polygon[1::2])),
            fill=255,
        )

    return mask


def choose_object(
    annotations: list[dict[str, object]],
    width: int,
    height: int,
    rng: random.Random,
) -> dict[str, object] | None:
    """A random single (not crowd) object of 1-10% of the photo."""

    candidates = [
        annotation
        for annotation in annotations
        if not annotation["iscrowd"]
        and isinstance(annotation["segmentation"], list)
        and MINIMUM_OBJECT_SHARE
        <= annotation["area"] / (width * height)
        <= MAXIMUM_OBJECT_SHARE
    ]

    if not candidates:
        return None

    return rng.choice(
        sorted(candidates, key=lambda annotation: annotation["id"])
    )


def boxes_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    gap: int = PASTE_GAP,
) -> bool:
    """Whether two x0, y0, x1, y1 boxes come within gap pixels."""

    return not (
        first[2] + gap <= second[0]
        or second[2] + gap <= first[0]
        or first[3] + gap <= second[1]
        or second[3] + gap <= first[1]
    )


def make_forgery(
    image: Image.Image,
    mask: Image.Image,
    rng: random.Random,
    rotation: float = 0.0,
    scale: float = 1.0,
) -> tuple[Image.Image, Image.Image, Image.Image, dict[str, object]] | None:
    """Paste the masked object elsewhere in the same photo.

    Returns the forged photo, the source and target masks and where the
    copy went, or None when the copy cannot fit without overlapping.
    """

    box = mask.getbbox()

    if box is None:
        return None

    patch = image.crop(box)
    patch_mask = mask.crop(box)

    if scale != 1.0:
        size = (
            max(1, round(patch.width * scale)),
            max(1, round(patch.height * scale)),
        )

        patch = patch.resize(size, Image.Resampling.BICUBIC)
        patch_mask = patch_mask.resize(size, Image.Resampling.NEAREST)

    if rotation:
        patch = patch.rotate(
            rotation,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )
        patch_mask = patch_mask.rotate(
            rotation,
            resample=Image.Resampling.NEAREST,
            expand=True,
        )

    room_x = image.width - patch.width
    room_y = image.height - patch.height

    if room_x < 0 or room_y < 0:
        return None

    for _ in range(PLACEMENT_ATTEMPTS):
        x = rng.randint(0, room_x)
        y = rng.randint(0, room_y)

        if not boxes_overlap(
            box,
            (x, y, x + patch.width, y + patch.height),
        ):
            break

    else:
        return None

    forged = image.copy()
    forged.paste(patch, (x, y), patch_mask)

    target = Image.new("L", image.size, 0)
    target.paste(patch_mask, (x, y))

    return forged, mask, target, {
        "position": [x, y],
        "rotation": rotation,
        "scale": scale,
    }


def prepare(
    coco_directory: Path = COCO_DIRECTORY,
    directory: Path = DEFAULT_DIRECTORY,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Make the original and forged versions of every sample photo."""

    sample = json.loads(
        (coco_directory / SAMPLE_FILE).read_text(
            encoding="utf-8"
        )
    )

    annotations = json.loads(
        (coco_directory / ANNOTATIONS_FILE).read_text(
            encoding="utf-8"
        )
    )

    categories = {
        category["id"]: category["name"]
        for category in annotations["categories"]
    }

    by_image = {}

    for annotation in annotations["annotations"]:
        by_image.setdefault(
            annotation["image_id"],
            [],
        ).append(annotation)

    rng = random.Random(seed)
    entries = []
    skipped = Counter()

    def save(
        picture: Image.Image,
        variant: str,
        name: str,
        quality: int,
    ) -> str:
        relative = f"images/{variant}/{name}"
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        picture.save(path, "JPEG", quality=quality)

        return relative

    def save_mask(
        mask: Image.Image,
        variant: str,
        name: str,
    ) -> str:
        relative = f"masks/{variant}/{name}"
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(path, "PNG")

        return relative

    for index, item in enumerate(sample["images"], start=1):
        with Image.open(
            coco_directory / IMAGES_DIRECTORY / item["file_name"]
        ) as opened:
            image = opened.convert("RGB")

        chosen = choose_object(
            by_image.get(item["image_id"], []),
            image.width,
            image.height,
            rng,
        )

        if chosen is None:
            skipped["no usable object"] += 1
            continue

        mask = polygon_mask(
            chosen["segmentation"],
            image.size,
        )

        rotation = round(rng.uniform(10, 30) * rng.choice((-1, 1)), 1)
        scale = round(rng.choice((rng.uniform(0.8, 0.9), rng.uniform(1.1, 1.2))), 2)

        forgeries = {
            "moved": make_forgery(image, mask, rng),
            "rotated": make_forgery(image, mask, rng, rotation=rotation),
            "scaled": make_forgery(image, mask, rng, scale=scale),
        }

        if any(forgery is None for forgery in forgeries.values()):
            skipped["no room to paste"] += 1
            continue

        forgeries["moved_q75"] = forgeries["moved"]

        name = item["file_name"]
        stem = Path(name).stem

        common = {
            "image_id": item["image_id"],
            "file_name": name,
            "object_category": categories.get(chosen["category_id"]),
            "object_share": round(
                chosen["area"] / (image.width * image.height),
                4,
            ),
        }

        for variant in ORIGINAL_VARIANTS:
            entries.append(
                {
                    **common,
                    "variant": variant,
                    "forged": False,
                    "path": save(
                        image,
                        variant,
                        name,
                        LOW_QUALITY if variant.endswith("q75") else HIGH_QUALITY,
                    ),
                }
            )

        for variant in FORGED_VARIANTS:
            forged, source, target, placement = forgeries[variant]

            entries.append(
                {
                    **common,
                    **placement,
                    "variant": variant,
                    "forged": True,
                    "path": save(
                        forged,
                        variant,
                        name,
                        LOW_QUALITY if variant.endswith("q75") else HIGH_QUALITY,
                    ),
                    "source_mask": save_mask(source, variant, f"{stem}_source.png"),
                    "target_mask": save_mask(target, variant, f"{stem}_target.png"),
                }
            )

        if index % 50 == 0:
            print(f"  {index}/{len(sample['images'])} photos")

    forgeries_file = {
        "dataset": "COCO 2017 validation, copy-move forgeries made here",
        "seed": seed,
        "variants": ORIGINAL_VARIANTS + FORGED_VARIANTS,
        "skipped": dict(skipped),
        "entries": entries,
    }

    directory.mkdir(parents=True, exist_ok=True)

    (directory / FORGERIES_FILE).write_text(
        json.dumps(
            forgeries_file,
            indent=2,
        ),
        encoding="utf-8",
    )

    return forgeries_file


def load_region(
    path: Path,
) -> np.ndarray:
    """A mask widened by LOCATION_TOLERANCE pixels, as True/False."""

    mask = np.asarray(
        Image.open(path).convert("L")
    ) > 0

    size = 2 * LOCATION_TOLERANCE + 1

    return cv2.dilate(
        mask.astype(np.uint8),
        np.ones((size, size), np.uint8),
    ) > 0


def located_share(
    points: dict[str, list[list[float]]],
    source: np.ndarray,
    target: np.ndarray,
) -> float:
    """Share of matched pairs with one end in the object, one in its copy."""

    def inside(
        region: np.ndarray,
        point: list[float],
    ) -> bool:
        x, y = int(round(point[0])), int(round(point[1]))

        return (
            0 <= y < region.shape[0]
            and 0 <= x < region.shape[1]
            and bool(region[y, x])
        )

    pairs = list(zip(points["a"], points["b"]))

    if not pairs:
        return 0.0

    joined = sum(
        (inside(source, a) and inside(target, b))
        or (inside(source, b) and inside(target, a))
        for a, b in pairs
    )

    return joined / len(pairs)


def score(
    directory: Path = DEFAULT_DIRECTORY,
    detector=analyze_photo_copy_move,
    minimum_inliers: int = MINIMUM_INLIERS,
    thresholds: tuple[int, ...] = THRESHOLDS,
) -> dict[str, object]:
    """Run the detector on every version and measure what it finds."""

    forgeries = json.loads(
        (directory / FORGERIES_FILE).read_text(
            encoding="utf-8"
        )
    )

    rows = []
    seconds = []

    for index, entry in enumerate(forgeries["entries"], start=1):
        started = time.perf_counter()

        result = detector(
            directory / entry["path"]
        )

        seconds.append(
            time.perf_counter() - started
        )

        share = None

        if entry["forged"] and result["inliers"]:
            share = located_share(
                result["points"],
                load_region(directory / entry["source_mask"]),
                load_region(directory / entry["target_mask"]),
            )

        rows.append(
            {
                "variant": entry["variant"],
                "file_name": entry["file_name"],
                "forged": entry["forged"],
                "object_share": entry["object_share"],
                "inliers": result["inliers"],
                "located_share": share,
            }
        )

        if index % 200 == 0:
            print(f"  {index}/{len(forgeries['entries'])} photos")

    variants = {}

    for variant in forgeries["variants"]:
        variant_rows = [
            row
            for row in rows
            if row["variant"] == variant
        ]

        flagged = [
            row
            for row in variant_rows
            if row["inliers"] >= minimum_inliers
        ]

        variants[variant] = {
            "photos": len(variant_rows),
            "flagged": describe_rate(
                len(flagged),
                len(variant_rows),
            ),
            "located": sum(
                (row["located_share"] or 0) >= LOCATED_SHARE
                for row in flagged
            ) if variant in FORGED_VARIANTS else None,
            "median_inliers": (
                statistics.median(row["inliers"] for row in variant_rows)
                if variant_rows
                else None
            ),
        }

    forged = [row for row in rows if row["forged"]]
    originals = [row for row in rows if not row["forged"]]

    sweep = []

    for threshold in thresholds:
        detected = sum(row["inliers"] >= threshold for row in forged)
        false_alarms = sum(row["inliers"] >= threshold for row in originals)

        sweep.append(
            {
                "minimum_inliers": threshold,
                "detected": detected,
                "detection_rate": detected / len(forged) if forged else None,
                "false_alarms": false_alarms,
                "false_alarm_rate": (
                    false_alarms / len(originals)
                    if originals
                    else None
                ),
            }
        )

    by_size = []

    for low, high, band in SIZE_BANDS:
        band_rows = [
            row
            for row in forged
            if low <= row["object_share"] < high
            or (high == SIZE_BANDS[-1][1] and row["object_share"] == high)
        ]

        by_size.append(
            {
                "band": band,
                "forged": len(band_rows),
                "detected": sum(
                    row["inliers"] >= minimum_inliers
                    for row in band_rows
                ),
            }
        )

    true_positives = sum(row["inliers"] >= minimum_inliers for row in forged)
    false_positives = sum(row["inliers"] >= minimum_inliers for row in originals)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = true_positives / len(forged) if forged else None

    return {
        "minimum_inliers": minimum_inliers,
        "forged_photos": len(forged),
        "original_photos": len(originals),
        "skipped": forgeries["skipped"],
        "variants": variants,
        "thresholds": sweep,
        "by_object_size": by_size,
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision and recall
            else None
        ),
        "median_seconds": (
            round(statistics.median(seconds), 3)
            if seconds
            else None
        ),
        "rows": rows,
    }


def print_report(
    report: dict[str, object],
) -> None:
    """Print detection, false alarms, location and the threshold sweep."""

    print()
    print("=" * 80)
    print("COPY-MOVE BENCHMARK (COCO forgeries)")
    print("=" * 80)
    print(
        f"Forged versions: {report['forged_photos']}   "
        f"Original versions: {report['original_photos']}   "
        f"Skipped photos: {report['skipped']}"
    )
    print(
        f"Flag rule: {report['minimum_inliers']} or more matches sharing one transform"
    )
    print(f"Median time per photo: {report['median_seconds']} s")
    print()
    print("Per version (flagged; located = matches join the object and its copy):")

    for variant, result in report["variants"].items():
        flagged = result["flagged"]
        located = (
            f"   located {result['located']}/{flagged['count']}"
            if result["located"] is not None
            else ""
        )

        print(
            f"  {variant:<13} {flagged['count']:>3}/{result['photos']:<3} "
            f"{flagged['rate']:.0%} ({flagged['ci_low']:.0%}-{flagged['ci_high']:.0%})"
            f"   median matches {result['median_inliers']}{located}"
        )

    print()
    print(
        f"All versions: precision {report['precision'] or 0:.1%}, "
        f"recall {report['recall'] or 0:.1%}, F1 {report['f1'] or 0:.1%}"
    )
    print()
    print("Forgeries caught by object size (share of the photo):")

    for row in report["by_object_size"]:
        rate = (
            f"{row['detected'] / row['forged']:.0%}"
            if row["forged"]
            else "-"
        )

        print(f"  {row['band']:<7} {row['detected']:>3}/{row['forged']:<3} {rate}")

    print()
    print("Flag rule sweep (minimum matches: detected, false alarms):")

    for row in report["thresholds"]:
        print(
            f"  {row['minimum_inliers']:>3}: "
            f"detected {row['detected']}/{report['forged_photos']} "
            f"({row['detection_rate']:.0%})   "
            f"false alarms {row['false_alarms']}/{report['original_photos']} "
            f"({row['false_alarm_rate']:.1%})"
        )


def main() -> None:
    """Prepare or score the copy-move benchmark from the command line."""

    parser = argparse.ArgumentParser(
        description="Benchmark copy-move detection on COCO forgeries.",
    )

    parser.add_argument("step", choices=["prepare", "score"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--coco-directory", type=Path, default=COCO_DIRECTORY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--minimum-inliers", type=int, default=MINIMUM_INLIERS)

    arguments = parser.parse_args()

    if arguments.step == "prepare":
        forgeries = prepare(
            arguments.coco_directory,
            arguments.directory,
            arguments.seed,
        )

        print()
        print(f"Versions written: {len(forgeries['entries'])}")
        print(f"Photos skipped:   {forgeries['skipped']}")

        return

    report = score(
        arguments.directory,
        minimum_inliers=arguments.minimum_inliers,
    )

    (arguments.directory / RESULTS_FILE).write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print_report(
        report
    )

    print()
    print(f"Results: {arguments.directory / RESULTS_FILE}")


if __name__ == "__main__":
    main()
