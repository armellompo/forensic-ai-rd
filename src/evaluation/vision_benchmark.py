"""Measure camera identification (PRNU) on the VISION dataset.

VISION (University of Florence, CC BY-SA 4.0) has photos from 35 phones,
including several units of the same model. For each chosen phone this
builds a sensor fingerprint from its flat photos (walls, sky), then asks
which phone took each test photo:

- native photos, straight from the phone;
- the WhatsApp copies of the same photos, recompressed and resized.

Same-model units are the real test: PRNU identifies the individual
sensor, so telling two iPhone 5c apart is what makes it evidence.

Steps, each restartable:
    python -m src.evaluation.vision_benchmark prepare        # about 600 MB
    python -m src.evaluation.vision_benchmark fingerprints
    python -m src.evaluation.vision_benchmark score

Please cite: Shullani et al., "VISION: a video and image dataset for
source identification", EURASIP Journal on Information Security, 2017.
"""

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from src.evaluation.coco_benchmark import (
    download_file,
)
from src.evaluation.photo_description_eval import (
    describe_rate,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "vision"
)

FILE_LIST_URL = "https://lesc.dinfo.unifi.it/VISION/VISION_files.txt"
FILE_LIST = "VISION_files.txt"
SAMPLE_FILE = "sample.json"
SCORES_FILE = "scores.json"
RESULTS_FILE = "results.json"
FINGERPRINT_DIRECTORY = "fingerprints"
IMAGES_DIRECTORY = "images"

# Three iPhone 5c, two iPhone 4s and two Galaxy S3 Mini: same-model units.
DEFAULT_DEVICES = [
    "D01_Samsung_GalaxyS3Mini",
    "D26_Samsung_GalaxyS3Mini",
    "D02_Apple_iPhone4s",
    "D10_Apple_iPhone4s",
    "D05_Apple_iPhone5c",
    "D14_Apple_iPhone5c",
    "D18_Apple_iPhone5c",
]

DEFAULT_FLAT_COUNT = 20
DEFAULT_TEST_COUNT = 10
DEFAULT_SEED = 2026
DEFAULT_CROP = 1024

# Same threshold as camera_fingerprint.MATCH_PCE (Goljan et al.).
MATCH_PCE = 60.0

CONDITIONS = {
    "nat": "Native photos",
    "natWA": "WhatsApp copies",
}

FILE_PATTERN = re.compile(
    r"/dataset/(D\d+_[^/]+)/images/(flat|nat|natWA)/([^/]+\.jpg)$",
    re.IGNORECASE,
)


def model_name(
    device: str,
) -> str:
    """'D05_Apple_iPhone5c' -> 'Apple_iPhone5c'."""

    return device.split("_", 1)[1]


def photo_number(
    url: str,
) -> str:
    """'.../D01_I_natWA_0001.jpg' -> '0001.jpg', shared by a photo and its copies."""

    return url.rsplit("_", 1)[1]


def parse_file_list(
    text: str,
) -> dict[str, dict[str, list[str]]]:
    """Group VISION's image URLs by device and kind (flat, nat, natWA)."""

    index: dict[str, dict[str, list[str]]] = {}

    for line in text.splitlines():
        match = FILE_PATTERN.search(
            line.strip()
        )

        if match is None:
            continue

        device, kind, _ = match.groups()

        index.setdefault(
            device,
            {},
        ).setdefault(
            kind,
            [],
        ).append(
            line.strip()
        )

    return index


def select_files(
    index: dict[str, dict[str, list[str]]],
    devices: list[str],
    flat_count: int = DEFAULT_FLAT_COUNT,
    test_count: int = DEFAULT_TEST_COUNT,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, list[str]]]:
    """Flat photos for each fingerprint; test photos and their WhatsApp copies."""

    generator = random.Random(
        seed
    )

    selection = {}

    for device in devices:
        files = index[device]

        flats = sorted(files.get("flat", []))
        natives = sorted(files.get("nat", []))

        chosen_natives = sorted(
            generator.sample(
                natives,
                min(test_count, len(natives)),
            )
        )

        copies = {
            photo_number(url): url
            for url in files.get("natWA", [])
        }

        selection[device] = {
            "flat": sorted(
                generator.sample(
                    flats,
                    min(flat_count, len(flats)),
                )
            ),
            "nat": chosen_natives,
            "natWA": [
                copies[photo_number(url)]
                for url in chosen_natives
                if photo_number(url) in copies
            ],
        }

    return selection


def local_path(
    directory: Path,
    url: str,
) -> Path:
    """Where a VISION file is stored: images/<device>/<kind>/<file>."""

    device, kind, name = FILE_PATTERN.search(url).groups()

    return directory / IMAGES_DIRECTORY / device / kind / name


def identification_metrics(
    photos: list[dict[str, object]],
    condition: str,
    threshold: float = MATCH_PCE,
) -> dict[str, object]:
    """Which phone wins, and match rates at the PCE threshold."""

    rows = [
        photo
        for photo in photos
        if photo["condition"] == condition
    ]

    correct = 0
    wrong_unit_of_same_model = 0
    true_matches = 0
    own_scores = []
    other_scores = []

    pairs = {
        "same": [0, 0],
        "other": [0, 0],
    }

    for photo in rows:
        device = photo["device"]
        scores = photo["scores"]

        predicted = max(
            scores,
            key=scores.get,
        )

        if predicted == device:
            correct += 1

        elif model_name(predicted) == model_name(device):
            wrong_unit_of_same_model += 1

        own = scores[device]
        own_scores.append(own)
        true_matches += own >= threshold

        for other, score in scores.items():
            if other == device:
                continue

            other_scores.append(score)

            kind = (
                "same"
                if model_name(other) == model_name(device)
                else "other"
            )

            pairs[kind][0] += score >= threshold
            pairs[kind][1] += 1

    def false_matches(
        kind: str,
    ) -> dict[str, object]:
        count, total = pairs[kind]

        return {
            **describe_rate(count, total),
            "pairs": total,
        }

    return {
        "condition": condition,
        "photos": len(rows),
        "threshold": threshold,
        "identified_correctly": describe_rate(correct, len(rows)),
        "wrong_unit_of_same_model": wrong_unit_of_same_model,
        "true_match": describe_rate(true_matches, len(rows)),
        "false_match_same_model": false_matches("same"),
        "false_match_other_model": false_matches("other"),
        "median_own_pce": (
            statistics.median(own_scores)
            if own_scores
            else None
        ),
        "highest_other_pce": (
            max(other_scores)
            if other_scores
            else None
        ),
    }


def prepare(
    directory: Path,
    devices: list[str],
    flat_count: int,
    test_count: int,
    seed: int,
) -> dict[str, object]:
    """Download the file list, choose the subset and download it."""

    list_path = download_file(
        FILE_LIST_URL,
        directory / FILE_LIST,
    )

    selection = select_files(
        parse_file_list(
            list_path.read_text(
                encoding="utf-8"
            )
        ),
        devices,
        flat_count,
        test_count,
        seed,
    )

    urls = [
        url
        for files in selection.values()
        for kind in ("flat", "nat", "natWA")
        for url in files[kind]
    ]

    print(f"Downloading {len(urls)} photos (about 600 MB, once)...")

    for index, url in enumerate(urls, start=1):
        download_file(
            url,
            local_path(directory, url),
        )

        if index % 20 == 0 or index == len(urls):
            print(f"  {index}/{len(urls)}")

    sample = {
        "dataset": "VISION (University of Florence)",
        "devices": devices,
        "flat_count": flat_count,
        "test_count": test_count,
        "seed": seed,
        "files": {
            device: {
                kind: [
                    str(local_path(directory, url).relative_to(directory))
                    for url in files[kind]
                ]
                for kind in ("flat", "nat", "natWA")
            }
            for device, files in selection.items()
        },
    }

    (directory / SAMPLE_FILE).write_text(
        json.dumps(
            sample,
            indent=2,
        ),
        encoding="utf-8",
    )

    return sample


def build_fingerprints(
    directory: Path,
    crop: int = DEFAULT_CROP,
) -> None:
    """Build and save one fingerprint per phone from its flat photos."""

    from src.ingestion.images import camera_fingerprint

    sample = json.loads(
        (directory / SAMPLE_FILE).read_text(
            encoding="utf-8"
        )
    )

    for device, files in sample["files"].items():
        fingerprint = camera_fingerprint.build_fingerprint(
            [directory / path for path in files["flat"]],
            crop=crop,
        )

        camera_fingerprint.save_fingerprint(
            fingerprint,
            directory / FINGERPRINT_DIRECTORY / f"{device}.npz",
        )

        print(
            f"{device}: {fingerprint['photos_used']} flat photos used, "
            f"{fingerprint['photos_skipped']} skipped (other orientation), "
            f"sensor {fingerprint['source_shape'][1]}x"
            f"{fingerprint['source_shape'][0]}"
        )


def score(
    directory: Path,
) -> dict[str, object]:
    """Score every test photo against every fingerprint."""

    from src.ingestion.images import camera_fingerprint

    sample = json.loads(
        (directory / SAMPLE_FILE).read_text(
            encoding="utf-8"
        )
    )

    fingerprints = {
        device: camera_fingerprint.load_fingerprint(
            directory / FINGERPRINT_DIRECTORY / f"{device}.npz"
        )
        for device in sample["files"]
    }

    tests = [
        (device, condition, path)
        for device, files in sample["files"].items()
        for condition in CONDITIONS
        for path in files[condition]
    ]

    photos = []

    for index, (device, condition, path) in enumerate(tests, start=1):
        photos.append(
            {
                "device": device,
                "condition": condition,
                "file": path,
                "scores": camera_fingerprint.score_photo_many(
                    directory / path,
                    fingerprints,
                ),
            }
        )

        if index % 10 == 0 or index == len(tests):
            print(f"  {index}/{len(tests)} photos scored")

    (directory / SCORES_FILE).write_text(
        json.dumps(
            photos,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "devices": sample["devices"],
        "flat_photos_per_fingerprint": sample["flat_count"],
        "conditions": {
            condition: identification_metrics(photos, condition)
            for condition in CONDITIONS
        },
    }


def print_report(
    report: dict[str, object],
) -> None:
    """Print identification results per condition."""

    def rate(
        measure: dict[str, object],
    ) -> str:
        if measure["rate"] is None:
            return "n/a"

        return (
            f"{measure['rate']:.0%} "
            f"({measure['ci_low']:.0%}-{measure['ci_high']:.0%})"
        )

    print()
    print("=" * 80)
    print("VISION CAMERA IDENTIFICATION BENCHMARK")
    print("=" * 80)
    print(
        f"{len(report['devices'])} phones, fingerprints from "
        f"{report['flat_photos_per_fingerprint']} flat photos each; "
        f"match = PCE >= {MATCH_PCE:.0f}"
    )

    for condition, result in report["conditions"].items():
        print()
        print(f"{CONDITIONS[condition]} ({result['photos']} photos)")
        print(
            "  Right phone ranked first:   "
            f"{result['identified_correctly']['count']}/{result['photos']}  "
            f"{rate(result['identified_correctly'])}"
        )
        print(
            "  Wrong unit, same model:     "
            f"{result['wrong_unit_of_same_model']}"
        )
        print(
            "  Matched own phone (>= 60):  "
            f"{result['true_match']['count']}/{result['photos']}  "
            f"{rate(result['true_match'])}"
        )
        print(
            "  False match, same model:    "
            f"{result['false_match_same_model']['count']}/"
            f"{result['false_match_same_model']['pairs']} pairs"
        )
        print(
            "  False match, other model:   "
            f"{result['false_match_other_model']['count']}/"
            f"{result['false_match_other_model']['pairs']} pairs"
        )
        print(
            "  Median own-phone PCE:       "
            f"{result['median_own_pce']:.0f}   highest other-phone PCE: "
            f"{result['highest_other_pce']:.0f}"
        )


def main() -> None:
    """Prepare, fingerprint or score the VISION benchmark."""

    parser = argparse.ArgumentParser(
        description="Benchmark camera identification on VISION.",
    )

    parser.add_argument(
        "command",
        choices=["prepare", "fingerprints", "score"],
    )
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--flat", type=int, default=DEFAULT_FLAT_COUNT)
    parser.add_argument("--tests", type=int, default=DEFAULT_TEST_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--crop", type=int, default=DEFAULT_CROP)

    arguments = parser.parse_args()
    directory = arguments.directory

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    if arguments.command == "prepare":
        sample = prepare(
            directory,
            DEFAULT_DEVICES,
            arguments.flat,
            arguments.tests,
            arguments.seed,
        )

        print()

        for device, files in sample["files"].items():
            print(
                f"  {device}: {len(files['flat'])} flat, "
                f"{len(files['nat'])} native, "
                f"{len(files['natWA'])} WhatsApp"
            )

        return

    if arguments.command == "fingerprints":
        build_fingerprints(
            directory,
            arguments.crop,
        )
        return

    report = score(
        directory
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
