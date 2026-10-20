"""Measure re-save detection on VISION: native photos against WhatsApp copies.

For each phone, a camera profile (its JPEG compression tables and file
sections) is built from its flat photos, which are known to come
straight from the phone. Then:

- its native test photos should match the profile (a flag = false alarm);
- the WhatsApp copies of the same photos should not (a flag = detection).

Uses the VISION subset downloaded by vision_benchmark; reads only file
headers, so it runs in seconds.

Example:
    python -m src.evaluation.resave_benchmark
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.evaluation.vision_benchmark import (
    DEFAULT_DIRECTORY,
    SAMPLE_FILE,
)
from src.ingestion.images.jpeg_structure import (
    build_camera_profile,
    check_against_profile,
    read_jpeg_structure,
)


RESULTS_FILE = "resave_results.json"

CONDITIONS = {
    "nat": "Native photos (should pass)",
    "natWA": "WhatsApp copies (should be flagged)",
}


def run_benchmark(
    directory: Path = DEFAULT_DIRECTORY,
) -> dict[str, object]:
    """Profile each phone from its flat photos, then check its test photos."""

    sample = json.loads(
        (directory / SAMPLE_FILE).read_text(
            encoding="utf-8"
        )
    )

    rows = {
        condition: []
        for condition in CONDITIONS
    }

    devices = {}

    for device, files in sample["files"].items():
        profile = build_camera_profile(
            [
                read_jpeg_structure(directory / path)
                for path in files["flat"]
            ]
        )

        device_result = {
            "camera_table_variants": len(profile["table_signatures"]),
            "camera_structure_variants": len(profile["structure_signatures"]),
            "camera_qualities": profile["qualities"],
        }

        for condition in CONDITIONS:
            flagged = 0

            for path in files[condition]:
                structure = read_jpeg_structure(
                    directory / path
                )

                check = check_against_profile(
                    structure,
                    profile,
                )

                flagged += check["resave_suspected"]

                rows[condition].append(
                    {
                        "device": device,
                        "file": path,
                        "quality": structure.get("estimated_quality"),
                        "flags": check["flags"],
                        "resave_suspected": check["resave_suspected"],
                    }
                )

            device_result[f"{condition}_flagged"] = (
                f"{flagged}/{len(files[condition])}"
            )

        devices[device] = device_result

    conditions = {}

    for condition, condition_rows in rows.items():
        qualities = [
            row["quality"]
            for row in condition_rows
            if row["quality"] is not None
        ]

        conditions[condition] = {
            "photos": len(condition_rows),
            "flagged": describe_rate(
                sum(row["resave_suspected"] for row in condition_rows),
                len(condition_rows),
            ),
            "flag_counts": dict(
                Counter(
                    flag
                    for row in condition_rows
                    for flag in row["flags"]
                ).most_common()
            ),
            "median_quality": (
                statistics.median(qualities)
                if qualities
                else None
            ),
        }

    return {
        "devices": devices,
        "conditions": conditions,
        "rows": rows,
    }


def print_report(
    report: dict[str, object],
) -> None:
    """Print detection and false-alarm rates, then the per-phone view."""

    print()
    print("=" * 80)
    print("RE-SAVE DETECTION BENCHMARK (VISION)")
    print("=" * 80)

    for condition, label in CONDITIONS.items():
        result = report["conditions"][condition]
        flagged = result["flagged"]

        print()
        print(f"{label}: {result['photos']} photos")
        print(
            f"  Flagged as re-saved:  {flagged['count']}/{result['photos']}  "
            f"{flagged['rate']:.0%} ({flagged['ci_low']:.0%}-{flagged['ci_high']:.0%})"
        )
        print(f"  Median JPEG quality:  {result['median_quality']}")

        for flag, count in result["flag_counts"].items():
            print(f"    {flag}: {count}")

    print()
    print("Per phone (table variants in its own photos; flagged native / WhatsApp):")

    for device, result in report["devices"].items():
        print(
            f"  {device:<26} {result['camera_table_variants']} table set(s)   "
            f"native {result['nat_flagged']}   WhatsApp {result['natWA_flagged']}"
        )


def main() -> None:
    """Run the re-save benchmark from the command line."""

    parser = argparse.ArgumentParser(
        description="Benchmark re-save detection on VISION.",
    )

    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)

    arguments = parser.parse_args()

    report = run_benchmark(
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
