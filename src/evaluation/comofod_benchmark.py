"""Test the copy-move detector on CoMoFoD, the held-out benchmark.

CoMoFoD (Tralic et al., ELMAR 2013) holds hand-made copy-move forgeries
with their untouched originals and masks of the copied regions. Each
pair also comes post-processed (JPEG compression, noise, blur,
brightness, colour reduction, contrast), so the results show which
processing defeats the detector.

The detector runs with the settings chosen on the COCO forgeries
(copy_move_benchmark) and nothing is tuned here: this is the test set.
CoMoFoD is for research use; cite the paper above when reporting.

Files are named like 001_F.png (forged), 001_O.png (original),
001_B.png (binary mask) and 001_F_JC3.jpg (forged, then processed).

Steps (the archive is about 3.2 GB; extract it into data/ first):
    python -m src.evaluation.comofod_benchmark prepare
    python -m src.evaluation.comofod_benchmark score
"""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from src.evaluation.copy_move_benchmark import (
    LOCATED_SHARE,
    load_region,
)
from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.ingestion.images.copy_move import (
    MINIMUM_INLIERS,
    WEAK_INLIERS,
    analyze_photo_copy_move,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "comofod"
)

ARCHIVE_URL = "https://www.vcl.fer.hr/comofod/comofod_small.rar"

DATA_DIRECTORY = "data"
PREPARED_FILE = "comofod.json"
RESULTS_FILE = "results.json"

NAME_PATTERN = re.compile(
    r"^(\d{3})_([FOBM])(?:_([A-Z]{2}\d))?\.(png|jpg|jpeg|bmp|tif|tiff)$",
    re.IGNORECASE,
)

PROCESSING_FAMILIES = {
    "none": "no processing",
    "JC": "JPEG compression",
    "NA": "noise added",
    "IB": "blurring",
    "BC": "brightness change",
    "CR": "colour reduction",
    "CA": "contrast change",
}


def parse_name(
    name: str,
) -> tuple[str, str, str] | None:
    """(number, kind F/O/B/M, processing or 'none') from a file name."""

    match = NAME_PATTERN.match(name)

    if match is None:
        return None

    number, kind, processing, _ = match.groups()

    return (
        number,
        kind.upper(),
        processing.upper() if processing else "none",
    )


def processing_order(
    processing: str,
) -> tuple[int, str]:
    """Sort 'none' first, then by family as listed, then by level."""

    family = processing[:2] if processing != "none" else "none"
    families = list(PROCESSING_FAMILIES)

    return (
        families.index(family) if family in families else len(families),
        processing,
    )


def prepare(
    directory: Path = DEFAULT_DIRECTORY,
) -> dict[str, object]:
    """List every forged and original photo with its mask."""

    data = directory / DATA_DIRECTORY

    photos = []
    masks = {}
    unmatched = []

    for path in sorted(data.rglob("*")):
        if not path.is_file():
            continue

        parsed = parse_name(path.name)

        if parsed is None:
            unmatched.append(path.name)
            continue

        number, kind, processing = parsed
        relative = path.relative_to(directory).as_posix()

        if kind in {"B", "M"}:
            # Binary masks are preferred to the coloured ones.
            if kind == "B" or number not in masks:
                masks[number] = relative

            continue

        photos.append((number, kind, processing, relative))

    entries = [
        {
            "number": number,
            "kind": kind,
            "processing": processing,
            "forged": kind == "F",
            "path": relative,
            "mask": masks.get(number) if kind == "F" else None,
        }
        for number, kind, processing, relative in photos
    ]

    prepared = {
        "dataset": "CoMoFoD small (Tralic et al., 2013)",
        "forged": sum(entry["forged"] for entry in entries),
        "originals": sum(not entry["forged"] for entry in entries),
        "masks": len(masks),
        "unmatched_files": len(unmatched),
        "unmatched_examples": unmatched[:10],
        "entries": entries,
    }

    (directory / PREPARED_FILE).write_text(
        json.dumps(
            prepared,
            indent=2,
        ),
        encoding="utf-8",
    )

    return prepared


def touches_region(
    points: dict[str, list[list[float]]],
    region,
) -> float:
    """Share of matched pairs with at least one end in the marked region."""

    def inside(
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

    return sum(
        inside(a) or inside(b)
        for a, b in pairs
    ) / len(pairs)


def summarise(
    rows: list[dict[str, object]],
) -> dict[str, object]:
    """Detection, false alarms and F1 at the flag and weak levels."""

    forged = [row for row in rows if row["forged"]]
    originals = [row for row in rows if not row["forged"]]

    def flagged(
        group: list[dict[str, object]],
        level: int,
    ) -> int:
        return sum(row["inliers"] >= level for row in group)

    true_positives = flagged(forged, MINIMUM_INLIERS)
    false_positives = flagged(originals, MINIMUM_INLIERS)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = true_positives / len(forged) if forged else None

    return {
        "forged": len(forged),
        "originals": len(originals),
        "detected": describe_rate(true_positives, len(forged)),
        "false_alarms": describe_rate(false_positives, len(originals)),
        "detected_weak": describe_rate(flagged(forged, WEAK_INLIERS), len(forged)),
        "false_alarms_weak": describe_rate(
            flagged(originals, WEAK_INLIERS),
            len(originals),
        ),
        "located": sum(
            row["inliers"] >= MINIMUM_INLIERS
            and (row["located_share"] or 0) >= LOCATED_SHARE
            for row in forged
        ),
        "f1": (
            round(2 * precision * recall / (precision + recall), 4)
            if precision and recall
            else None
        ),
    }


def false_alarm_spread(
    rows: list[dict[str, object]],
    level: int = MINIMUM_INLIERS,
) -> dict[str, int]:
    """Whether false alarms come from a few originals flagged again and again.

    Each original appears in 25 versions (plain and 24 processed); one
    whose content repeats will be flagged in most of them.
    """

    versions = Counter()
    flagged = Counter()

    for row in rows:
        if row["forged"]:
            continue

        versions[row["number"]] += 1

        if row["inliers"] >= level:
            flagged[row["number"]] += 1

    repeat = [
        number
        for number, count in flagged.items()
        if count > versions[number] / 2
    ]

    return {
        "originals": len(versions),
        "flags": sum(flagged.values()),
        "flagged_ever": len(flagged),
        "flagged_in_most_versions": len(repeat),
        "flags_from_those": sum(flagged[number] for number in repeat),
    }


def print_spread(
    spread: dict[str, int],
) -> None:
    """Print where the false alarms come from."""

    print()
    print("False alarms by original photo:")
    print(f"  Originals:                          {spread['originals']}")
    print(f"  False alarms, all versions:         {spread['flags']}")
    print(f"  Originals flagged at least once:    {spread['flagged_ever']}")
    print(
        f"  Originals flagged in most versions: "
        f"{spread['flagged_in_most_versions']} "
        f"(giving {spread['flags_from_those']} of the {spread['flags']} false alarms)"
    )


def score(
    directory: Path = DEFAULT_DIRECTORY,
    detector=analyze_photo_copy_move,
) -> dict[str, object]:
    """Run the detector on every photo and measure it per processing."""

    prepared = json.loads(
        (directory / PREPARED_FILE).read_text(
            encoding="utf-8"
        )
    )

    rows = []
    seconds = []
    regions = {}

    for index, entry in enumerate(prepared["entries"], start=1):
        started = time.perf_counter()

        result = detector(
            directory / entry["path"]
        )

        seconds.append(
            time.perf_counter() - started
        )

        share = None

        if entry["forged"] and entry["mask"] and result["inliers"]:
            if entry["mask"] not in regions:
                regions[entry["mask"]] = load_region(
                    directory / entry["mask"]
                )

            share = touches_region(
                result["points"],
                regions[entry["mask"]],
            )

        rows.append(
            {
                "number": entry["number"],
                "processing": entry["processing"],
                "forged": entry["forged"],
                "inliers": result["inliers"],
                "located_share": share,
            }
        )

        if index % 500 == 0:
            print(f"  {index}/{len(prepared['entries'])} photos")

    processings = sorted(
        {row["processing"] for row in rows},
        key=processing_order,
    )

    families = sorted(
        {
            processing[:2] if processing != "none" else "none"
            for processing in processings
        },
        key=processing_order,
    )

    return {
        "minimum_inliers": MINIMUM_INLIERS,
        "weak_inliers": WEAK_INLIERS,
        "overall": summarise(rows),
        "false_alarm_spread": false_alarm_spread(rows),
        "families": {
            family: summarise(
                [
                    row
                    for row in rows
                    if (row["processing"][:2] if row["processing"] != "none" else "none")
                    == family
                ]
            )
            for family in families
        },
        "processing": {
            processing: summarise(
                [row for row in rows if row["processing"] == processing]
            )
            for processing in processings
        },
        "median_seconds": (
            round(statistics.median(seconds), 3)
            if seconds
            else None
        ),
        "rows": rows,
    }


def format_line(
    label: str,
    result: dict[str, object],
) -> str:
    """One line: caught and false alarms at the flag, then at weak."""

    detected = result["detected"]
    false_alarms = result["false_alarms"]
    f1 = f"{result['f1']:.1%}" if result["f1"] is not None else "-"

    return (
        f"  {label:<20} caught {detected['count']:>4}/{result['forged']:<4} "
        f"({detected['rate'] or 0:.0%})  false alarms "
        f"{false_alarms['count']:>3}/{result['originals']:<4} "
        f"({false_alarms['rate'] or 0:.1%})  F1 {f1}  "
        f"located {result['located']}   | weak or more: caught "
        f"{result['detected_weak']['rate'] or 0:.0%}, false alarms "
        f"{result['false_alarms_weak']['rate'] or 0:.1%}"
    )


def print_report(
    report: dict[str, object],
) -> None:
    """Print overall, per processing family and per processing level."""

    print()
    print("=" * 80)
    print("COPY-MOVE ON CoMoFoD (held-out test)")
    print("=" * 80)
    print(
        f"Rule: flagged at {report['minimum_inliers']}+ matches, "
        f"weak at {report['weak_inliers']}+ (both set on COCO, not here)"
    )
    print(f"Median time per photo: {report['median_seconds']} s")
    print()
    print(format_line("All photos", report["overall"]))
    print()
    print("By processing family:")

    for family, result in report["families"].items():
        print(format_line(PROCESSING_FAMILIES.get(family, family), result))

    print()
    print("By processing level:")

    for processing, result in report["processing"].items():
        print(format_line(processing, result))

    print_spread(
        report["false_alarm_spread"]
    )


def main() -> None:
    """Prepare or score the CoMoFoD test from the command line."""

    parser = argparse.ArgumentParser(
        description="Test copy-move detection on CoMoFoD.",
    )

    parser.add_argument("step", choices=["prepare", "score", "recount"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)

    arguments = parser.parse_args()

    if arguments.step == "recount":
        # Recount from saved results, without running the detector again.
        results_path = arguments.directory / RESULTS_FILE

        report = json.loads(
            results_path.read_text(
                encoding="utf-8"
            )
        )

        report["false_alarm_spread"] = false_alarm_spread(
            report["rows"]
        )

        results_path.write_text(
            json.dumps(
                report,
                indent=2,
            ),
            encoding="utf-8",
        )

        print_spread(
            report["false_alarm_spread"]
        )

        return

    if arguments.step == "prepare":
        prepared = prepare(
            arguments.directory
        )

        print()
        print(f"Forged photos:    {prepared['forged']}")
        print(f"Original photos:  {prepared['originals']}")
        print(f"Masks:            {prepared['masks']}")
        print(f"Other files:      {prepared['unmatched_files']}")

        for name in prepared["unmatched_examples"]:
            print(f"  {name}")

        processing_counts = Counter(
            entry["processing"]
            for entry in prepared["entries"]
        )

        print(f"Processing kinds: {len(processing_counts)}")

        return

    report = score(
        arguments.directory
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
