"""Measure splice detection on forgeries made from COCO photos.

For each photo of the COCO sample (downloaded by coco_benchmark), one
labelled object is cut out of another sample photo (the donor) along
its COCO outline and pasted into it at a random place, at its own size
so its old compression grid survives. The outline gives the answer:
which pixels came from elsewhere.

Versions of each photo:

- original, original_q75: nothing pasted, saved at quality 95 and 75;
- spliced: the donor object pasted as the donor photo had it, then the
  photo saved at quality 95;
- spliced_low_donor: the donor first saved at quality 60, as a photo
  taken from the web might have been, then pasted and saved at 95;
- spliced_q75: the spliced photo saved at quality 75, as sharing apps do.

Each spliced version is compared with the original saved the same way.
The pastes have hard edges and no retouching, so this is a best case;
it is the development set for any splice detector, trained or not.

Steps:
    python -m src.evaluation.splice_benchmark prepare
    python -m src.evaluation.splice_benchmark score
"""

import argparse
import io
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.evaluation.coco_benchmark import (
    ANNOTATIONS_FILE,
    DEFAULT_DIRECTORY as COCO_DIRECTORY,
    DEFAULT_SEED,
    IMAGES_DIRECTORY,
    SAMPLE_FILE,
)
from src.evaluation.copy_move_benchmark import (
    HIGH_QUALITY,
    LOW_QUALITY,
    choose_object,
    load_region,
    polygon_mask,
)
from src.evaluation.face_benchmark import (
    roc_auc,
)
from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.ingestion.images.splice_detection import (
    analyze_photo_splicing,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "splice"
)

SPLICES_FILE = "splices.json"
RESULTS_FILE = "results.json"
RESULTS_WITH_MODEL_FILE = "results_with_model.json"

ORIGINAL_VARIANTS = ["original", "original_q75"]
SPLICED_VARIANTS = ["spliced", "spliced_low_donor", "spliced_q75"]

# The original each spliced version is compared with.
PAIRED_ORIGINAL = {
    "spliced": "original",
    "spliced_low_donor": "original",
    "spliced_q75": "original_q75",
}

DONOR_QUALITY = 60

# A spliced photo counts as detected when it scores above all but this
# share of the matching originals.
FALSE_ALARM_RATE = 0.05

CHECKS = ("grid", "noise")


def jpeg_round_trip(
    image: Image.Image,
    quality: int,
) -> Image.Image:
    """The photo as it looks after one more save at this JPEG quality."""

    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as saved:
        return saved.convert("RGB")


def make_splice(
    target: Image.Image,
    piece: Image.Image,
    piece_mask: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, Image.Image, list[int]] | None:
    """Paste a masked piece into the target at a random place.

    Returns the spliced photo, the mask of pasted pixels and the
    piece's top-left corner, or None when the piece does not fit.
    """

    room_x = target.width - piece.width
    room_y = target.height - piece.height

    if room_x < 0 or room_y < 0:
        return None

    x = rng.randint(0, room_x)
    y = rng.randint(0, room_y)

    forged = target.copy()
    forged.paste(piece, (x, y), piece_mask)

    mask = Image.new("L", target.size, 0)
    mask.paste(piece_mask, (x, y))

    return forged, mask, [x, y]


def prepare(
    coco_directory: Path = COCO_DIRECTORY,
    directory: Path = DEFAULT_DIRECTORY,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Make the original and spliced versions of every sample photo."""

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

    images_by_id = {
        image["id"]: image
        for image in annotations["images"]
    }

    by_image = {}

    for annotation in annotations["annotations"]:
        by_image.setdefault(
            annotation["image_id"],
            [],
        ).append(annotation)

    rng = random.Random(seed)

    # One object per photo that can be given away as a donor.
    donors = {}

    for item in sample["images"]:
        image = images_by_id[item["image_id"]]

        chosen = choose_object(
            by_image.get(item["image_id"], []),
            image["width"],
            image["height"],
            rng,
        )

        if chosen is not None:
            donors[item["image_id"]] = chosen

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

    for index, item in enumerate(sample["images"], start=1):
        candidates = sorted(
            image_id
            for image_id in donors
            if image_id != item["image_id"]
        )

        if not candidates:
            skipped["no donor"] += 1
            continue

        donor_id = rng.choice(candidates)
        donor_object = donors[donor_id]
        donor_name = images_by_id[donor_id]["file_name"]

        with Image.open(
            coco_directory / IMAGES_DIRECTORY / item["file_name"]
        ) as opened:
            target = opened.convert("RGB")

        with Image.open(
            coco_directory / IMAGES_DIRECTORY / donor_name
        ) as opened:
            donor = opened.convert("RGB")

        donor_mask = polygon_mask(
            donor_object["segmentation"],
            donor.size,
        )

        box = donor_mask.getbbox()

        if box is None:
            skipped["empty outline"] += 1
            continue

        piece_mask = donor_mask.crop(box)

        splice = make_splice(
            target,
            donor.crop(box),
            piece_mask,
            rng,
        )

        if splice is None:
            skipped["no room to paste"] += 1
            continue

        spliced, mask, position = splice

        # The same piece, at the same place, from a donor saved at 60.
        low_donor = target.copy()
        low_donor.paste(
            jpeg_round_trip(donor, DONOR_QUALITY).crop(box),
            tuple(position),
            piece_mask,
        )

        name = item["file_name"]
        stem = Path(name).stem

        mask_relative = f"masks/{stem}.png"
        (directory / "masks").mkdir(parents=True, exist_ok=True)
        mask.save(directory / mask_relative, "PNG")

        common = {
            "image_id": item["image_id"],
            "file_name": name,
            "object_category": categories.get(donor_object["category_id"]),
            "object_share": round(
                donor_object["area"] / (target.width * target.height),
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
                        target,
                        variant,
                        name,
                        LOW_QUALITY if variant.endswith("q75") else HIGH_QUALITY,
                    ),
                }
            )

        pictures = {
            "spliced": (spliced, HIGH_QUALITY),
            "spliced_low_donor": (low_donor, HIGH_QUALITY),
            "spliced_q75": (spliced, LOW_QUALITY),
        }

        for variant in SPLICED_VARIANTS:
            picture, quality = pictures[variant]

            entries.append(
                {
                    **common,
                    "variant": variant,
                    "forged": True,
                    "donor_file": donor_name,
                    "position": position,
                    # Where the donor's 8 x 8 grid falls in the target;
                    # [0, 0] means it lines up with the target's grid.
                    "grid_shift": [
                        (position[0] - box[0]) % 8,
                        (position[1] - box[1]) % 8,
                    ],
                    "mask": mask_relative,
                    "path": save(
                        picture,
                        variant,
                        name,
                        quality,
                    ),
                }
            )

        if index % 50 == 0:
            print(f"  {index}/{len(sample['images'])} photos")

    splices = {
        "dataset": "COCO 2017 validation, splices made here",
        "seed": seed,
        "donor_quality": DONOR_QUALITY,
        "variants": ORIGINAL_VARIANTS + SPLICED_VARIANTS,
        "skipped": dict(skipped),
        "entries": entries,
    }

    directory.mkdir(parents=True, exist_ok=True)

    (directory / SPLICES_FILE).write_text(
        json.dumps(
            splices,
            indent=2,
        ),
        encoding="utf-8",
    )

    return splices


def box_hits(
    region: np.ndarray,
    box: list[int],
) -> bool:
    """Whether an x0, y0, x1, y1 box touches the region."""

    height, width = region.shape
    x0, y0, x1, y1 = box

    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)

    return x0 < x1 and y0 < y1 and bool(region[y0:y1, x0:x1].any())


def chance_of_hit(
    region: np.ndarray,
    box_width: int,
    box_height: int,
) -> float:
    """Share of all placements of a box this size that touch the region."""

    height, width = region.shape

    if box_width > width or box_height > height:
        return 1.0

    # With the anchor at the kernel's corner, a pixel is set when the
    # box whose top-left corner it is touches the region.
    touched = cv2.dilate(
        region.astype(np.uint8),
        np.ones((box_height, box_width), np.uint8),
        anchor=(0, 0),
    )

    return float(
        touched[: height - box_height + 1, : width - box_width + 1].mean()
    )


def score(
    directory: Path = DEFAULT_DIRECTORY,
    detector=analyze_photo_splicing,
    false_alarm_rate: float = FALSE_ALARM_RATE,
    checks: tuple[str, ...] = CHECKS,
) -> dict[str, object]:
    """Run the splice checks on every version and measure each check."""

    splices = json.loads(
        (directory / SPLICES_FILE).read_text(
            encoding="utf-8"
        )
    )

    rows = []
    seconds = []
    regions = {}

    for index, entry in enumerate(splices["entries"], start=1):
        started = time.perf_counter()

        result = detector(
            directory / entry["path"]
        )

        seconds.append(
            time.perf_counter() - started
        )

        row = {
            "variant": entry["variant"],
            "file_name": entry["file_name"],
            "forged": entry["forged"],
            "grid_shift": entry.get("grid_shift"),
        }

        for check in checks:
            row[f"{check}_score"] = result[check]["score"]

        if entry["forged"]:
            if entry["mask"] not in regions:
                regions[entry["mask"]] = load_region(
                    directory / entry["mask"]
                )

            region = regions[entry["mask"]]

            for check in checks:
                peak = result[check]["peak"]

                row[f"{check}_located"] = box_hits(region, peak)
                row[f"{check}_chance"] = chance_of_hit(
                    region,
                    max(1, peak[2] - peak[0]),
                    max(1, peak[3] - peak[1]),
                )

        rows.append(row)

        if index % 200 == 0:
            print(f"  {index}/{len(splices['entries'])} photos")

    measured = {}

    for check in checks:
        measured[check] = {}

        for variant in SPLICED_VARIANTS:
            spliced = [row for row in rows if row["variant"] == variant]
            originals = [
                row
                for row in rows
                if row["variant"] == PAIRED_ORIGINAL[variant]
            ]

            if not spliced or not originals:
                continue

            spliced_scores = np.array([row[f"{check}_score"] for row in spliced])
            original_scores = np.array([row[f"{check}_score"] for row in originals])

            threshold = float(
                np.quantile(original_scores, 1 - false_alarm_rate)
            )

            measured[check][variant] = {
                "photos": len(spliced),
                "auc": round(
                    roc_auc(
                        np.concatenate([spliced_scores, original_scores]),
                        np.concatenate(
                            [
                                np.ones(len(spliced_scores), dtype=bool),
                                np.zeros(len(original_scores), dtype=bool),
                            ]
                        ),
                    ),
                    4,
                ),
                "threshold": round(threshold, 4),
                "detected": describe_rate(
                    int((spliced_scores > threshold).sum()),
                    len(spliced),
                ),
                "located": describe_rate(
                    sum(row[f"{check}_located"] for row in spliced),
                    len(spliced),
                ),
                "chance_located": round(
                    statistics.mean(row[f"{check}_chance"] for row in spliced),
                    4,
                ),
            }

    return {
        "spliced_photos": sum(row["forged"] for row in rows),
        "original_photos": sum(not row["forged"] for row in rows),
        "skipped": splices["skipped"],
        "false_alarm_rate": false_alarm_rate,
        "checks": measured,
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
    """Print each check's ranking, detection and location per version."""

    print()
    print("=" * 80)
    print("SPLICE BENCHMARK (COCO splices)")
    print("=" * 80)
    print(
        f"Spliced versions: {report['spliced_photos']}   "
        f"Original versions: {report['original_photos']}   "
        f"Skipped photos: {report['skipped']}"
    )
    print(f"Median time per photo: {report['median_seconds']} s")
    print(
        "AUC = chance a spliced photo outscores its untouched original "
        "(0.5 = no better than guessing)."
    )
    print(
        f"Detected = scores above all but {report['false_alarm_rate']:.0%} "
        "of the untouched originals."
    )
    print(
        "Located = the most suspicious spot touches the pasted object "
        "(chance = by luck)."
    )

    for check, variants in report["checks"].items():
        print()
        print(f"{check}:")

        for variant, result in variants.items():
            detected = result["detected"]
            located = result["located"]

            print(
                f"  {variant:<18} AUC {result['auc']:.3f}   "
                f"detected {detected['count']}/{result['photos']} "
                f"({detected['rate']:.0%})   "
                f"located {located['count']}/{result['photos']} "
                f"({located['rate']:.0%}, chance {result['chance_located']:.0%})"
            )


def main() -> None:
    """Prepare or score the splice benchmark from the command line."""

    parser = argparse.ArgumentParser(
        description="Benchmark splice detection on COCO splices.",
    )

    parser.add_argument("step", choices=["prepare", "score"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--coco-directory", type=Path, default=COCO_DIRECTORY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="also score a trained splice model (see splice_training)",
    )

    arguments = parser.parse_args()

    if arguments.step == "prepare":
        splices = prepare(
            arguments.coco_directory,
            arguments.directory,
            arguments.seed,
        )

        print()
        print(f"Versions written: {len(splices['entries'])}")
        print(f"Photos skipped:   {splices['skipped']}")

        return

    detector = analyze_photo_splicing
    checks = CHECKS
    results_path = arguments.directory / RESULTS_FILE

    if arguments.model is not None:
        # Imported only here, so the classical checks run without PyTorch.
        from src.ingestion.images.splice_model import (
            load_model,
            score_photo,
        )

        model, _ = load_model(
            arguments.model
        )

        def with_model(
            path: Path,
        ) -> dict[str, dict[str, object]]:
            result = analyze_photo_splicing(path)

            with Image.open(path) as image:
                image.load()
                result["model"] = score_photo(model, image)

            return result

        detector = with_model
        checks = CHECKS + ("model",)
        results_path = arguments.directory / RESULTS_WITH_MODEL_FILE

    report = score(
        arguments.directory,
        detector=detector,
        checks=checks,
    )

    results_path.write_text(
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
    print(f"Results: {results_path}")


if __name__ == "__main__":
    main()
