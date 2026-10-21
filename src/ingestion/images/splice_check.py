"""Run the trained splice network over the photo collection.

Each photo's record gets the score of its most suspicious 64 x 64 piece
and how many pieces reach the flag level: the score that flagged 5% of
untouched COCO photos in the splice benchmark. A photo is flagged when
its most suspicious piece reaches that level.

This measures what the benchmark could not: how often the network
flags real, untouched phone photos. Those are far larger than COCO
photos (about 11,600 pieces at 12 megapixels, against 266), and every
extra piece is another chance of a false alarm. The network learned on
JPEG splices, so HEIC and PNG photos are counted apart: its scores on
them are untested.

Photos are never shrunk, so a 12-megapixel photo takes about 15 seconds.

Example:
    python -m src.ingestion.images.splice_check
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from PIL import Image

from src.ingestion.images.jpeg_structure import (
    JPEG_FORMATS,
)
from src.ingestion.images.photo_describer import (
    find_record_paths,
    load_source_root,
)
from src.ingestion.images.photo_reader import (
    DEFAULT_OUTPUT_DIRECTORY as DEFAULT_RECORD_DIRECTORY,
    PROJECT_ROOT,
    calculate_sha256,
)


SPLICE_MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "splice_cnn.pt"

SPLICE_RESULTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "splice"
    / "results_with_model.json"
)


def load_splice_flag_level(
    results_path: Path = SPLICE_RESULTS_PATH,
) -> float | None:
    """The score that flagged 5% of untouched COCO photos in the benchmark."""

    if not results_path.is_file():
        return None

    report = json.loads(
        results_path.read_text(
            encoding="utf-8"
        )
    )

    return report["checks"]["model"]["spliced"]["threshold"]


def load_scorer(
    model_path: Path = SPLICE_MODEL_PATH,
):
    """The trained network as scorer(image, level) -> its photo score."""

    from src.ingestion.images.splice_model import (
        load_model,
        score_photo,
    )

    model, _ = load_model(model_path)

    def scorer(
        image: Image.Image,
        level: float | None,
    ) -> dict[str, object]:
        return score_photo(
            model,
            image,
            level=level,
        )

    return scorer


def format_family(
    image_format: object,
) -> str:
    """'JPEG' for formats the network was trained on, else 'other'."""

    return "JPEG" if image_format in JPEG_FORMATS else "other"


def process_splice_checks(
    record_directory: Path = DEFAULT_RECORD_DIRECTORY,
    source_root: Path | None = None,
    scorer=None,
    flag_level: float | None = None,
) -> dict[str, object]:
    """Add a splice check to every photo record."""

    if source_root is None:
        source_root = load_source_root(
            record_directory
        )

    if scorer is None:
        scorer = load_scorer()

    started = time.perf_counter()
    scores = {"JPEG": [], "other": []}
    flagged_counts = {"JPEG": 0, "other": 0}
    flagged = []
    failures = []
    photos_checked = 0

    record_paths = find_record_paths(
        record_directory
    )

    for record_path in record_paths:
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
        family = format_family(record.get("image_format"))

        try:
            file_path = source_root / relative_path

            if calculate_sha256(file_path) != record["sha256"]:
                raise ValueError(
                    "Photo has changed since metadata extraction: "
                    f"{relative_path}"
                )

            photo_started = time.perf_counter()

            with Image.open(file_path) as image:
                image.load()

                result = scorer(
                    image,
                    flag_level,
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

        suspected = (
            flag_level is not None
            and result["score"] >= flag_level
        )

        check = {
            "score": result["score"],
            "peak": result["peak"],
            "windows": result["windows"],
            "windows_above": result.get("windows_above"),
            "top_scores": result.get("top_scores"),
            "flag_level": flag_level,
            "suspected": suspected,
            "format_family": family,
            "seconds": round(time.perf_counter() - photo_started, 1),
        }

        scores[family].append(result["score"])

        if suspected:
            flagged_counts[family] += 1

            flagged.append(
                {
                    "relative_path": relative_path,
                    "format_family": family,
                    "score": check["score"],
                    "windows_above": check["windows_above"],
                    "windows": check["windows"],
                    "peak": check["peak"],
                }
            )

        # Re-read so fields another stage saved meanwhile are kept.
        current = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        current["splice_check"] = check

        record_path.write_text(
            json.dumps(
                current,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if photos_checked % 10 == 0:
            elapsed = time.perf_counter() - started
            left = elapsed / photos_checked * (len(record_paths) - photos_checked)

            print(
                f"  {photos_checked} photos, about {left / 60:.0f} min left"
            )

    return {
        "photos_checked": photos_checked,
        "flag_level": flag_level,
        "by_format": {
            family: {
                "photos": len(values),
                "flagged": flagged_counts[family],
                "median_score": (
                    round(statistics.median(values), 4)
                    if values
                    else None
                ),
                "highest_score": (
                    round(max(values), 4)
                    if values
                    else None
                ),
            }
            for family, values in scores.items()
        },
        "flagged": flagged,
        "failed_files": len(failures),
        "failures": failures,
        "minutes": round((time.perf_counter() - started) / 60, 1),
    }


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print counts and the names of flagged photos (no content)."""

    print()
    print("=" * 80)
    print("SPLICE CHECK SUMMARY")
    print("=" * 80)
    print(f"Photos checked:  {summary['photos_checked']}")
    print(f"Failed files:    {summary['failed_files']}")
    print(f"Flag level:      {summary['flag_level']}")
    print(f"Time:            {summary['minutes']} min")
    print()
    print("By format (JPEG = what the network was trained on):")

    for family, result in summary["by_format"].items():
        print(
            f"  {family:<6} {result['photos']:>3} photos, "
            f"flagged {result['flagged']}, "
            f"median score {result['median_score']}, "
            f"highest {result['highest_score']}"
        )

    print()
    print(f"Flagged: {len(summary['flagged'])}")

    for item in summary["flagged"]:
        print(
            f"  {item['relative_path']}  [{item['format_family']}]  "
            f"score {item['score']}  pieces at or above the level "
            f"{item['windows_above']}/{item['windows']}  at {item['peak']}"
        )


def main() -> None:
    """Run the splice check on photo records from the command line."""

    parser = argparse.ArgumentParser(
        description="Score every photo with the trained splice network.",
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=SPLICE_MODEL_PATH)

    arguments = parser.parse_args()

    print_summary(
        process_splice_checks(
            record_directory=arguments.record_directory,
            source_root=arguments.source_root,
            scorer=load_scorer(arguments.model_path),
            flag_level=load_splice_flag_level(),
        )
    )


if __name__ == "__main__":
    main()
