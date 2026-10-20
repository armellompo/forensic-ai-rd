"""Measure subject search (dog, cat, person, ...) on COCO photos.

COCO's validation photos come with human labels of the objects in them.
This runs the real photo pipeline on a sample and checks, per subject,
how often a search finds the photos that contain it (recall) and how
often what it finds is right (precision).

Three steps, each restartable:
    python -m src.evaluation.coco_benchmark prepare    # download, sample
    python -m src.evaluation.coco_benchmark describe   # vision server on
    python -m src.evaluation.coco_benchmark score

Fairness rules:
- Objects smaller than COCO's "small" size (32x32 pixels) do not count
  either way; a description is not expected to mention them.
- Searches are scored with the exact subject word and with common
  synonyms ("man", "woman" for person), to show what synonyms add.
- The sample holds about the same number of photos per subject, so
  subjects are far more common here than in real collections; precision
  on real evidence will be lower for rare subjects.

COCO annotations are CC BY 4.0; the photos keep their Flickr licences
and are used here for evaluation only.
"""

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

from src.evaluation.photo_description_eval import (
    wilson_interval,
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
    / "coco"
)

ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/"
    "annotations_trainval2017.zip"
)
ANNOTATIONS_ZIP = "annotations_trainval2017.zip"
ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
ANNOTATIONS_FILE = "instances_val2017.json"

IMAGES_DIRECTORY = "images"
RECORDS_DIRECTORY = "records"
SAMPLE_FILE = "sample.json"
RESULTS_FILE = "results.json"

DEFAULT_SUBJECTS = [
    "person",
    "dog",
    "cat",
    "car",
    "truck",
    "bicycle",
    "cell phone",
    "laptop",
    "backpack",
    "knife",
]

# COCO calls objects under 32x32 pixels "small".
MINIMUM_OBJECT_AREA = 32 * 32

DEFAULT_PER_SUBJECT = 25
DEFAULT_EXTRA = 50
DEFAULT_SEED = 2026

# Words the description model uses instead of the COCO category name.
SYNONYMS = {
    "person": [
        "people", "man", "men", "woman", "women", "child", "children",
        "kid", "boy", "girl", "player", "crowd",
    ],
    "dog": ["puppy"],
    "cat": ["kitten"],
    "car": ["sedan", "suv", "taxi", "jeep", "minivan"],
    "truck": ["pickup", "lorry"],
    "bicycle": ["bike", "cyclist"],
    "cell phone": ["phone", "smartphone", "cellphone", "mobile phone"],
    "laptop": ["notebook computer"],
    "backpack": ["rucksack"],
    "knife": ["knives", "blade"],
}


def build_ground_truth(
    annotations: dict[str, object],
    subjects: list[str],
) -> dict[int, dict[str, bool | None]]:
    """Per image and subject: True, False, or None if only tiny ones."""

    category_ids = {
        category["name"]: category["id"]
        for category in annotations["categories"]
    }

    unknown = [
        subject
        for subject in subjects
        if subject not in category_ids
    ]

    if unknown:
        raise ValueError(
            f"Not COCO categories: {', '.join(unknown)}"
        )

    largest_area: dict[tuple[int, int], float] = {}

    for annotation in annotations["annotations"]:
        key = (
            annotation["image_id"],
            annotation["category_id"],
        )

        largest_area[key] = max(
            largest_area.get(key, 0.0),
            float(annotation["area"]),
        )

    truth = {}

    for image in annotations["images"]:
        image_truth = {}

        for subject in subjects:
            area = largest_area.get(
                (image["id"], category_ids[subject])
            )

            if area is None:
                image_truth[subject] = False

            elif area >= MINIMUM_OBJECT_AREA:
                image_truth[subject] = True

            else:
                image_truth[subject] = None

        truth[image["id"]] = image_truth

    return truth


def sample_images(
    truth: dict[int, dict[str, bool | None]],
    subjects: list[str],
    per_subject: int = DEFAULT_PER_SUBJECT,
    extra: int = DEFAULT_EXTRA,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Pick photos containing each subject, plus random others."""

    generator = random.Random(
        seed
    )

    image_ids = sorted(
        truth
    )

    chosen: list[int] = []
    chosen_set: set[int] = set()

    def take(
        candidates: list[int],
        count: int,
    ) -> None:
        for image_id in generator.sample(
            candidates,
            min(count, len(candidates)),
        ):
            chosen.append(image_id)
            chosen_set.add(image_id)

    for subject in subjects:
        take(
            [
                image_id
                for image_id in image_ids
                if truth[image_id][subject] is True
                and image_id not in chosen_set
            ],
            per_subject,
        )

    take(
        [
            image_id
            for image_id in image_ids
            if image_id not in chosen_set
        ],
        extra,
    )

    return sorted(
        chosen
    )


def predict_subject(
    photo: dict[str, object],
    subject: str,
    use_synonyms: bool,
    use_people_count: bool = False,
) -> bool:
    """Would a search for this subject return the photo?"""

    terms = [subject]

    if use_synonyms:
        terms.extend(
            SYNONYMS.get(subject, [])
        )

    found = any(
        matches_filters(
            photo,
            required_objects=[term],
        )
        for term in terms
    )

    if use_people_count and subject == "person":
        found = found or (photo.get("people_count") or 0) > 0

    return found


def subject_metrics(
    predictions: list[bool | None],
    truths: list[bool | None],
) -> dict[str, object]:
    """Precision and recall with 95% intervals; None truths are skipped."""

    counts = {
        (True, True): 0,
        (True, False): 0,
        (False, True): 0,
        (False, False): 0,
    }

    excluded = 0

    for prediction, truth in zip(predictions, truths):
        if truth is None:
            excluded += 1
            continue

        counts[(bool(prediction), truth)] += 1

    true_positives = counts[(True, True)]
    false_positives = counts[(True, False)]
    false_negatives = counts[(False, True)]

    found = true_positives + false_positives
    present = true_positives + false_negatives

    precision = true_positives / found if found else None
    recall = true_positives / present if present else None

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": counts[(False, False)],
        "excluded": excluded,
        "precision": precision,
        "precision_ci": (
            list(wilson_interval(true_positives, found))
            if found
            else None
        ),
        "recall": recall,
        "recall_ci": (
            list(wilson_interval(true_positives, present))
            if present
            else None
        ),
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision and recall
            else None
        ),
    }


def score_benchmark(
    sample_path: Path,
    records_directory: Path,
) -> dict[str, object]:
    """Score every subject on the described sample photos."""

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
            image["truth"][subject]
            for image, _ in described
        ]

        variants = {
            "exact": dict(use_synonyms=False),
            "with_synonyms": dict(use_synonyms=True),
        }

        if subject == "person":
            variants["synonyms_or_people_count"] = dict(
                use_synonyms=True,
                use_people_count=True,
            )

        subjects[subject] = {
            "photos_with_subject": sum(
                1
                for truth in truths
                if truth is True
            ),
            **{
                name: subject_metrics(
                    [
                        predict_subject(photo, subject, **options)
                        for _, photo in described
                    ],
                    truths,
                )
                for name, options in variants.items()
            },
        }

    return {
        "sample_images": len(sample["images"]),
        "described_images": len(described),
        "not_described": len(sample["images"]) - len(described),
        "minimum_object_area": MINIMUM_OBJECT_AREA,
        "subjects": subjects,
    }


def download_file(
    url: str,
    target: Path,
) -> Path:
    """Download once; a finished file is never fetched again."""

    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    partial = target.with_name(
        target.name + ".part"
    )

    with urlopen(url, timeout=120) as response, partial.open("wb") as file:
        shutil.copyfileobj(
            response,
            file,
            length=1024 * 1024,
        )

    partial.replace(
        target
    )

    return target


def extract_zip_member(
    archive: Path,
    member: str,
    target: Path,
) -> Path:
    """Extract one file from a zip archive to an exact path."""

    with zipfile.ZipFile(archive) as handle:
        with handle.open(member) as source, target.open("wb") as file:
            shutil.copyfileobj(
                source,
                file,
            )

    return target


def prepare(
    directory: Path,
    subjects: list[str],
    per_subject: int,
    extra: int,
    seed: int,
) -> dict[str, object]:
    """Download labels, choose the sample and download its photos."""

    annotations_path = directory / ANNOTATIONS_FILE

    if not annotations_path.is_file():
        archive = directory / ANNOTATIONS_ZIP

        print("Downloading COCO labels (about 240 MB, once)...")

        download_file(
            ANNOTATIONS_URL,
            archive,
        )

        extract_zip_member(
            archive,
            ANNOTATIONS_MEMBER,
            annotations_path,
        )

        # Only the validation labels are needed.
        archive.unlink()

    annotations = json.loads(
        annotations_path.read_text(
            encoding="utf-8"
        )
    )

    truth = build_ground_truth(
        annotations,
        subjects,
    )

    chosen = sample_images(
        truth,
        subjects,
        per_subject,
        extra,
        seed,
    )

    images_by_id = {
        image["id"]: image
        for image in annotations["images"]
    }

    images_directory = directory / IMAGES_DIRECTORY

    print(f"Downloading {len(chosen)} photos...")

    for index, image_id in enumerate(chosen, start=1):
        image = images_by_id[image_id]

        download_file(
            image["coco_url"],
            images_directory / image["file_name"],
        )

        if index % 50 == 0 or index == len(chosen):
            print(f"  {index}/{len(chosen)}")

    sample = {
        "dataset": "COCO 2017 validation",
        "subjects": subjects,
        "per_subject": per_subject,
        "extra": extra,
        "seed": seed,
        "minimum_object_area": MINIMUM_OBJECT_AREA,
        "images": [
            {
                "image_id": image_id,
                "file_name": images_by_id[image_id]["file_name"],
                "truth": truth[image_id],
            }
            for image_id in chosen
        ],
    }

    (directory / SAMPLE_FILE).write_text(
        json.dumps(
            sample,
            indent=2,
        ),
        encoding="utf-8",
    )

    return sample


def describe(
    directory: Path,
) -> None:
    """Run the real Stage 1 and Stage 2 photo pipeline on the sample."""

    from src.ingestion.images import photo_describer, photo_reader

    records_directory = directory / RECORDS_DIRECTORY

    photo_reader.print_summary(
        photo_reader.process_photo_directory(
            source_root=directory / IMAGES_DIRECTORY,
            output_directory=records_directory,
        )
    )

    photo_describer.print_summary(
        photo_describer.process_photo_descriptions(
            record_directory=records_directory,
        )
    )


def format_measure(
    metrics: dict[str, object],
) -> str:
    """Format 'P 92% (78-97)  R 60% (41-77)'."""

    def part(
        letter: str,
        value: float | None,
        interval: list[float] | None,
    ) -> str:
        if value is None:
            return f"{letter}  n/a        "

        return (
            f"{letter} {value:4.0%} "
            f"({interval[0]:.0%}-{interval[1]:.0%})"
        )

    return (
        part("P", metrics["precision"], metrics["precision_ci"])
        + "  "
        + part("R", metrics["recall"], metrics["recall_ci"])
    )


def print_report(
    report: dict[str, object],
) -> None:
    """Print one line per subject."""

    print()
    print("=" * 96)
    print("COCO SUBJECT SEARCH BENCHMARK")
    print("=" * 96)
    print(
        f"Photos described: {report['described_images']} of "
        f"{report['sample_images']}"
    )
    print(
        "P = precision (results that are right), "
        "R = recall (photos found); 95% ranges in brackets"
    )
    print()
    print(
        f"{'Subject':<12} {'Photos':>6}   "
        f"{'Exact word':<36}   {'With synonyms'}"
    )

    for subject, result in report["subjects"].items():
        print(
            f"{subject:<12} {result['photos_with_subject']:>6}   "
            f"{format_measure(result['exact']):<36}   "
            f"{format_measure(result['with_synonyms'])}"
        )

    person = report["subjects"].get("person", {})

    if "synonyms_or_people_count" in person:
        print()
        print(
            "person, synonyms or model's people count:  "
            f"{format_measure(person['synonyms_or_people_count'])}"
        )


def main() -> None:
    """Prepare, describe or score the COCO benchmark."""

    parser = argparse.ArgumentParser(
        description="Benchmark subject search on COCO photos.",
    )

    parser.add_argument(
        "command",
        choices=["prepare", "describe", "score"],
    )
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--per-subject", type=int, default=DEFAULT_PER_SUBJECT)
    parser.add_argument("--extra", type=int, default=DEFAULT_EXTRA)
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
            DEFAULT_SUBJECTS,
            arguments.per_subject,
            arguments.extra,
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

            print(f"  {subject:<12} {present} photos contain it")

        return

    if arguments.command == "describe":
        describe(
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
