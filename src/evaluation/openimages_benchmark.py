"""Measure subject search on Open Images: guns, knives, phones, wildlife.

Open Images has labels COCO lacks: firearms, and animals such as raccoon
and deer that the COCO-trained object detector cannot name. This tests
two things COCO cannot:

- whether photo descriptions find guns, which the detector cannot see;
- how often the detector names a COCO animal (cat, dog, bear ...) when
  the photo really shows a raccoon or deer.

Open Images labels are not exhaustive, so absence counts only when a
person checked the photo and marked the object absent; unchecked photos
count neither way. Depictions (toys, drawings, statues) and objects
under about 0.33% of the photo (COCO's "small" size) are left out.

Steps, each restartable:
    python -m src.evaluation.openimages_benchmark prepare
    python -m src.evaluation.openimages_benchmark describe   # vision server on
    python -m src.evaluation.openimages_benchmark detect
    python -m src.evaluation.openimages_benchmark score

Labels are CC BY 4.0 (Google); photos are listed as CC BY 2.0 and are
used here for evaluation only.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.coco_benchmark import (
    IMAGES_DIRECTORY,
    RECORDS_DIRECTORY,
    RESULTS_FILE,
    SAMPLE_FILE,
    describe,
    download_file,
    format_measure,
    subject_metrics,
)
from src.search.photo_search import (
    load_described_photos,
    matches_filters,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "openimages"
)

BBOX_URL = (
    "https://storage.googleapis.com/openimages/v5/"
    "validation-annotations-bbox.csv"
)
LABELS_URL = (
    "https://storage.googleapis.com/openimages/v5/"
    "validation-annotations-human-imagelabels-boxable.csv"
)
# Public bucket read anonymously by the official downloader.py.
IMAGE_URL = (
    "https://open-images-dataset.s3.amazonaws.com/validation/"
    "{image_id}.jpg"
)

BBOX_FILE = "validation-annotations-bbox.csv"
LABELS_FILE = "validation-annotations-human-imagelabels-boxable.csv"

# Roughly COCO's 32x32 "small" limit on a 640x480 photo.
MINIMUM_AREA_FRACTION = 0.0033

DETECTOR_SCORE = 0.35

DEFAULT_POSITIVES = 30
DEFAULT_NEGATIVES = 10
DEFAULT_SEED = 2026

# Open Images class ids from oidv7-class-descriptions-boxable.csv.
SUBJECTS = {
    "gun": {
        "classes": ["/m/0gxl3", "/m/06c54", "/m/06nrc"],  # Handgun, Rifle, Shotgun
        "synonyms": [
            "handgun", "pistol", "revolver", "rifle", "shotgun",
            "firearm", "weapon",
        ],
        "detector_labels": [],
    },
    "knife": {
        "classes": ["/m/04ctx", "/m/058qzx", "/m/02gzp"],  # Knife, Kitchen knife, Dagger
        "synonyms": ["knives", "blade", "dagger"],
        "detector_labels": ["knife"],
    },
    "cell phone": {
        "classes": ["/m/050k8"],  # Mobile phone
        "synonyms": ["phone", "smartphone", "cellphone", "mobile phone"],
        "detector_labels": ["cell phone"],
    },
    "raccoon": {
        "classes": ["/m/0dq75"],
        "synonyms": [],
        "detector_labels": [],
    },
    "deer": {
        "classes": ["/m/09kx5"],
        "synonyms": ["fawn", "doe", "stag", "elk"],
        "detector_labels": [],
    },
}

WILDLIFE = ["raccoon", "deer"]

COCO_ANIMALS = {
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe",
}

MODES = ["exact", "with_synonyms", "detector", "either", "both"]


def subject_for_class(
    subjects: list[str],
) -> dict[str, str]:
    """Map each Open Images class id to the subject it belongs to."""

    return {
        class_id: subject
        for subject in subjects
        for class_id in SUBJECTS[subject]["classes"]
    }


def build_ground_truth(
    box_rows,
    label_rows,
    subjects: list[str],
) -> dict[str, dict[str, bool | None]]:
    """Per photo and subject: True, False (checked absent) or None."""

    class_subject = subject_for_class(
        subjects
    )

    boxes = defaultdict(list)
    labels = defaultdict(set)
    image_ids = set()

    for row in box_rows:
        subject = class_subject.get(row["LabelName"])

        if subject is None:
            continue

        area = (
            (float(row["XMax"]) - float(row["XMin"]))
            * (float(row["YMax"]) - float(row["YMin"]))
        )

        boxes[(row["ImageID"], subject)].append(
            (area, row.get("IsDepiction") == "1")
        )
        image_ids.add(row["ImageID"])

    for row in label_rows:
        subject = class_subject.get(row["LabelName"])

        if subject is None:
            continue

        labels[(row["ImageID"], subject)].add(
            str(row["Confidence"]).strip()
        )
        image_ids.add(row["ImageID"])

    truth = {}

    for image_id in image_ids:
        image_truth = {}

        for subject in subjects:
            found = boxes.get((image_id, subject))
            confidences = labels.get((image_id, subject), set())

            if found:
                image_truth[subject] = (
                    True
                    if any(
                        area >= MINIMUM_AREA_FRACTION and not depiction
                        for area, depiction in found
                    )
                    else None
                )

            elif "1" in confidences:
                image_truth[subject] = True

            elif "0" in confidences:
                image_truth[subject] = False

            else:
                image_truth[subject] = None

        truth[image_id] = image_truth

    return truth


def sample_images(
    truth: dict[str, dict[str, bool | None]],
    subjects: list[str],
    positives: int = DEFAULT_POSITIVES,
    negatives: int = DEFAULT_NEGATIVES,
    seed: int = DEFAULT_SEED,
) -> list[str]:
    """Photos containing each subject plus photos checked to lack it."""

    generator = random.Random(
        seed
    )

    image_ids = sorted(
        truth
    )

    chosen: list[str] = []
    chosen_set: set[str] = set()

    def take(
        wanted: bool,
        subject: str,
        count: int,
    ) -> None:
        pool = [
            image_id
            for image_id in image_ids
            if truth[image_id][subject] is wanted
            and image_id not in chosen_set
        ]

        for image_id in generator.sample(
            pool,
            min(count, len(pool)),
        ):
            chosen.append(image_id)
            chosen_set.add(image_id)

    for subject in subjects:
        take(True, subject, positives)
        take(False, subject, negatives)

    return sorted(
        chosen
    )


def described_with(
    photo: dict[str, object],
    terms: list[str],
) -> bool:
    """Whether the description or object list names any term."""

    return any(
        matches_filters(
            photo,
            required_objects=[term],
            detection_score=None,
        )
        for term in terms
    )


def predict(
    photo: dict[str, object],
    subject: str,
    mode: str,
) -> bool | None:
    """Would this search mode return the photo? None if it cannot tell."""

    settings = SUBJECTS[subject]

    exact = described_with(
        photo,
        [subject],
    )

    if mode == "exact":
        return exact

    described = exact or described_with(
        photo,
        settings["synonyms"],
    )

    if mode == "with_synonyms":
        return described

    detected = (
        any(
            detection["label"] in settings["detector_labels"]
            and detection["score"] >= DETECTOR_SCORE
            for detection in photo.get("detected_objects") or []
        )
        if settings["detector_labels"]
        else None
    )

    if mode == "detector":
        return detected

    if mode == "either":
        return described or bool(detected)

    # "both": meaningless when the detector cannot see the subject.
    return (
        None
        if detected is None
        else described and detected
    )


def count_wildlife_mislabels(
    photos: list[dict[str, object]],
    subject: str,
) -> dict[str, object]:
    """On photos that show the animal: what the detector and description said."""

    animal_counts = Counter()
    named_a_coco_animal = 0
    description_named_it = 0

    for photo in photos:
        animals = {
            detection["label"]
            for detection in photo.get("detected_objects") or []
            if detection["label"] in COCO_ANIMALS
            and detection["score"] >= DETECTOR_SCORE
        }

        if animals:
            named_a_coco_animal += 1
            animal_counts.update(
                sorted(animals)
            )

        if predict(photo, subject, "with_synonyms"):
            description_named_it += 1

    return {
        "photos": len(photos),
        "detector_named_a_coco_animal": named_a_coco_animal,
        "coco_animal_counts": dict(
            animal_counts.most_common()
        ),
        "description_named_it": description_named_it,
    }


def score_benchmark(
    sample_path: Path,
    records_directory: Path,
) -> dict[str, object]:
    """Score each subject and the wildlife mislabels on described photos."""

    sample = json.loads(
        sample_path.read_text(
            encoding="utf-8"
        )
    )

    photos = {
        photo["file_name"]: photo
        for photo in load_described_photos(
            records_directory
        )
    }

    described = [
        (image, photos[image["file_name"]])
        for image in sample["images"]
        if image["file_name"] in photos
    ]

    subjects = {}

    for subject in sample["subjects"]:
        truths = [
            image["truth"].get(subject)
            for image, _ in described
        ]

        result = {
            "photos_with_subject": sum(1 for truth in truths if truth is True),
            "checked_absent": sum(1 for truth in truths if truth is False),
        }

        for mode in MODES:
            predictions = [
                predict(photo, subject, mode)
                for _, photo in described
            ]

            result[mode] = (
                None
                if any(prediction is None for prediction in predictions)
                else subject_metrics(predictions, truths)
            )

        subjects[subject] = result

    wildlife = {
        subject: count_wildlife_mislabels(
            [
                photo
                for image, photo in described
                if image["truth"].get(subject) is True
            ],
            subject,
        )
        for subject in WILDLIFE
        if subject in sample["subjects"]
    }

    return {
        "sample_images": len(sample["images"]),
        "described_images": len(described),
        "detector_score": DETECTOR_SCORE,
        "subjects": subjects,
        "wildlife": wildlife,
    }


def read_matching_rows(
    path: Path,
    class_ids: set[str],
):
    """Stream the CSV rows whose LabelName is one of class_ids."""

    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["LabelName"] in class_ids:
                yield row


def prepare(
    directory: Path,
    subjects: list[str],
    positives: int,
    negatives: int,
    seed: int,
) -> dict[str, object]:
    """Download labels, choose the sample and download its photos."""

    print("Downloading Open Images validation labels (about 40 MB, once)...")

    bbox_path = download_file(
        BBOX_URL,
        directory / BBOX_FILE,
    )
    labels_path = download_file(
        LABELS_URL,
        directory / LABELS_FILE,
    )

    class_ids = set(
        subject_for_class(subjects)
    )

    truth = build_ground_truth(
        read_matching_rows(bbox_path, class_ids),
        read_matching_rows(labels_path, class_ids),
        subjects,
    )

    chosen = sample_images(
        truth,
        subjects,
        positives,
        negatives,
        seed,
    )

    images_directory = directory / IMAGES_DIRECTORY
    images = []
    failures = []

    print(f"Downloading {len(chosen)} photos...")

    for index, image_id in enumerate(chosen, start=1):
        file_name = f"{image_id}.jpg"

        try:
            download_file(
                IMAGE_URL.format(image_id=image_id),
                images_directory / file_name,
            )

        except OSError as error:
            failures.append(
                {
                    "image_id": image_id,
                    "error": str(error),
                }
            )
            continue

        images.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "truth": truth[image_id],
            }
        )

        if index % 50 == 0 or index == len(chosen):
            print(f"  {index}/{len(chosen)}")

    sample = {
        "dataset": "Open Images V7 validation",
        "subjects": subjects,
        "positives_per_subject": positives,
        "negatives_per_subject": negatives,
        "seed": seed,
        "minimum_area_fraction": MINIMUM_AREA_FRACTION,
        "download_failures": failures,
        "images": images,
    }

    (directory / SAMPLE_FILE).write_text(
        json.dumps(
            sample,
            indent=2,
        ),
        encoding="utf-8",
    )

    return sample


def detect(
    directory: Path,
) -> None:
    """Run the object detector on the described sample."""

    from src.ingestion.images import object_detector

    object_detector.print_summary(
        object_detector.process_object_detections(
            record_directory=directory / RECORDS_DIRECTORY,
        )
    )


def print_report(
    report: dict[str, object],
) -> None:
    """Print the subject tables and the wildlife mislabels."""

    def measure(
        metrics: dict[str, object] | None,
    ) -> str:
        return (
            format_measure(metrics)
            if metrics is not None
            else "detector cannot see this"
        )

    print()
    print("=" * 112)
    print("OPEN IMAGES SUBJECT SEARCH BENCHMARK")
    print("=" * 112)
    print(
        f"Photos described: {report['described_images']} of "
        f"{report['sample_images']}"
    )
    print(
        "P = precision, R = recall; 95% ranges in brackets. "
        "Absent = photos a person checked and marked absent."
    )
    print()
    print(
        f"{'Subject':<11} {'Photos':>6} {'Absent':>6}   "
        f"{'Exact word':<36}   With synonyms"
    )

    for subject, result in report["subjects"].items():
        print(
            f"{subject:<11} {result['photos_with_subject']:>6} "
            f"{result['checked_absent']:>6}   "
            f"{measure(result['exact']):<36}   "
            f"{measure(result['with_synonyms'])}"
        )

    print()
    print(
        f"{'Subject':<11} {'Detector only':<36}   "
        f"{'Description or detector':<36}   Both must agree"
    )

    for subject, result in report["subjects"].items():
        print(
            f"{subject:<11} {measure(result['detector']):<36}   "
            f"{measure(result['either']):<36}   "
            f"{measure(result['both'])}"
        )

    for subject, wildlife in report["wildlife"].items():
        animals = ", ".join(
            f"{name} {count}"
            for name, count in wildlife["coco_animal_counts"].items()
        ) or "none"

        print()
        print(
            f"{subject}: {wildlife['photos']} photos. Description named it in "
            f"{wildlife['description_named_it']}; detector named a COCO "
            f"animal in {wildlife['detector_named_a_coco_animal']} ({animals})."
        )


def main() -> None:
    """Prepare, describe, detect or score the Open Images benchmark."""

    parser = argparse.ArgumentParser(
        description="Benchmark gun, knife, phone and wildlife search.",
    )

    parser.add_argument(
        "command",
        choices=["prepare", "describe", "detect", "score"],
    )
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--positives", type=int, default=DEFAULT_POSITIVES)
    parser.add_argument("--negatives", type=int, default=DEFAULT_NEGATIVES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    arguments = parser.parse_args()
    directory = arguments.directory

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    if arguments.command == "prepare":
        sample = prepare(
            directory,
            list(SUBJECTS),
            arguments.positives,
            arguments.negatives,
            arguments.seed,
        )

        print()
        print(f"Sample: {len(sample['images'])} photos")

        for subject in sample["subjects"]:
            present = sum(
                1
                for image in sample["images"]
                if image["truth"][subject] is True
            )
            absent = sum(
                1
                for image in sample["images"]
                if image["truth"][subject] is False
            )

            print(
                f"  {subject:<11} {present} contain it, "
                f"{absent} checked absent"
            )

        if sample["download_failures"]:
            print(
                f"  {len(sample['download_failures'])} photos could "
                "not be downloaded and were left out"
            )

        return

    if arguments.command == "describe":
        describe(
            directory
        )
        return

    if arguments.command == "detect":
        detect(
            directory
        )
        return

    report = score_benchmark(
        directory / SAMPLE_FILE,
        directory / RECORDS_DIRECTORY,
    )

    (directory / RESULTS_FILE).write_text(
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
    print(f"Results: {directory / RESULTS_FILE}")


if __name__ == "__main__":
    main()
