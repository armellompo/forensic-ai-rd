"""Measure how accurate the vision model's photo descriptions are.

1. `sample` picks a reproducible random sample of described photos and
   writes a review sheet (CSV, opens in Excel) with empty grade columns.
2. A person compares each description with the photo and fills them in,
   in Excel or, one photo at a time, with `review` (a page on this
   computer that saves into the same sheet).
3. `score` reads the grades and reports accuracy with 95% confidence
   intervals, because a sample of 30 gives wide margins.

The review sheet quotes descriptions of evidence, so it is written to
outputs/, which stays out of git.

Examples:
    python -m src.evaluation.photo_description_eval sample
    python -m src.evaluation.photo_description_eval review
    python -m src.evaluation.photo_description_eval score
"""

import argparse
import csv
import io
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

from src.search.photo_search import (
    DEFAULT_RECORD_DIRECTORY,
    load_described_photos,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation"
)

DEFAULT_SHEET_PATH = (
    EVALUATION_DIRECTORY
    / "photo_description_review.csv"
)

DEFAULT_SCORES_PATH = (
    EVALUATION_DIRECTORY
    / "photo_description_scores.json"
)

DEFAULT_SAMPLE_SIZE = 30
DEFAULT_SEED = 2026

GRADE_COLUMNS = [
    "subject_correct",
    "grade",
    "invented_details",
    "wrong_details",
    "missed_important",
]

SHEET_COLUMNS = [
    "sample_number",
    "relative_path",
    "capture_time",
    "camera_model",
    "description",
    "objects",
    "visible_text",
    "people_count",
    *GRADE_COLUMNS,
    "notes",
]

YES_VALUES = {"yes", "y", "true", "1"}
NO_VALUES = {"no", "n", "false", "0"}

GRADE_VALUES = {
    "accurate": "accurate",
    "a": "accurate",
    "correct": "accurate",
    "partly": "partly",
    "partial": "partly",
    "partially": "partly",
    "p": "partly",
    "wrong": "wrong",
    "w": "wrong",
    "incorrect": "wrong",
}

# 95% confidence.
Z_SCORE = 1.96


def sample_photos(
    photos: list[dict[str, object]],
    size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, object]]:
    """Pick a reproducible random sample, sorted by file for grading."""

    ordered = sorted(
        photos,
        key=lambda photo: str(photo["relative_path"]).lower(),
    )

    chosen = random.Random(
        seed
    ).sample(
        ordered,
        min(size, len(ordered)),
    )

    return sorted(
        chosen,
        key=lambda photo: str(photo["relative_path"]).lower(),
    )


def write_review_sheet(
    photos: list[dict[str, object]],
    sheet_path: Path = DEFAULT_SHEET_PATH,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Path:
    """Write the review sheet; never replace grades unless asked to."""

    if sheet_path.exists() and not overwrite:
        raise FileExistsError(
            "Review sheet already exists and may be already graded: "
            f"{sheet_path}. Use --overwrite to replace it."
        )

    sheet_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # utf-8-sig adds the byte-order mark Excel needs for accents.
    with sheet_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=SHEET_COLUMNS,
        )

        writer.writeheader()

        for number, photo in enumerate(
            photos,
            start=1,
        ):
            writer.writerow(
                {
                    "sample_number": number,
                    "relative_path": photo["relative_path"],
                    "capture_time": photo.get("capture_time") or "",
                    "camera_model": photo.get("camera_model") or "",
                    "description": photo.get("description") or "",
                    "objects": ", ".join(photo.get("objects") or []),
                    "visible_text": photo.get("visible_text") or "",
                    "people_count": (
                        ""
                        if photo.get("people_count") is None
                        else photo["people_count"]
                    ),
                    **{
                        column: ""
                        for column in GRADE_COLUMNS
                    },
                    "notes": "",
                }
            )

    sheet_path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "sample_size": len(photos),
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(timespec="seconds"),
                "description_models": sorted(
                    {
                        str(photo.get("description_model"))
                        for photo in photos
                    }
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return sheet_path


def read_review_sheet(
    sheet_path: Path = DEFAULT_SHEET_PATH,
) -> list[dict[str, str]]:
    """Read the review sheet, as saved by this tool or by Excel."""

    raw = sheet_path.read_bytes()

    try:
        text = raw.decode(
            "utf-8-sig"
        )

    except UnicodeDecodeError:
        # Excel's plain "CSV" format on Windows.
        text = raw.decode(
            "cp1252"
        )

    header = text.split(
        "\n",
        1,
    )[0]

    # Some Excel locales separate columns with semicolons.
    delimiter = (
        ";"
        if ";" in header and "," not in header
        else ","
    )

    return [
        {
            key: (value or "").strip()
            for key, value in row.items()
            if key is not None
        }
        for row in csv.DictReader(
            io.StringIO(text),
            delimiter=delimiter,
        )
    ]


def parse_yes_no(
    value: str,
    column: str,
    row_number: int,
    default: bool | None = None,
) -> bool:
    """Parse a yes/no cell, or raise naming the sheet row."""

    lowered = value.strip().lower()

    if not lowered and default is not None:
        return default

    if lowered in YES_VALUES:
        return True

    if lowered in NO_VALUES:
        return False

    raise ValueError(
        f"Sheet row {row_number}: {column} must be yes or no, "
        f"not '{value}'."
    )


def parse_count(
    value: str,
    column: str,
    row_number: int,
) -> int:
    """Parse a non-negative whole number; blank means 0."""

    if not value.strip():
        return 0

    try:
        count = int(
            float(value)
        )

    except ValueError:
        count = -1

    if count < 0:
        raise ValueError(
            f"Sheet row {row_number}: {column} must be a whole number "
            f"of 0 or more, not '{value}'."
        )

    return count


def parse_review_row(
    row: dict[str, str],
    row_number: int,
) -> dict[str, object] | None:
    """Return a parsed grade, or None if the row is not graded yet."""

    if not any(
        row.get(column, "").strip()
        for column in GRADE_COLUMNS
    ):
        return None

    for column in ("subject_correct", "grade"):
        if not row.get(column, "").strip():
            raise ValueError(
                f"Sheet row {row_number}: {column} is empty but other "
                "grade columns are filled."
            )

    grade = GRADE_VALUES.get(
        row["grade"].strip().lower()
    )

    if grade is None:
        raise ValueError(
            f"Sheet row {row_number}: grade must be accurate, partly "
            f"or wrong, not '{row['grade']}'."
        )

    return {
        "subject_correct": parse_yes_no(
            row["subject_correct"],
            "subject_correct",
            row_number,
        ),
        "grade": grade,
        "invented_details": parse_count(
            row.get("invented_details", ""),
            "invented_details",
            row_number,
        ),
        "wrong_details": parse_count(
            row.get("wrong_details", ""),
            "wrong_details",
            row_number,
        ),
        "missed_important": parse_yes_no(
            row.get("missed_important", ""),
            "missed_important",
            row_number,
            default=False,
        ),
    }


def wilson_interval(
    successes: int,
    total: int,
    z: float = Z_SCORE,
) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; sound for small samples."""

    if total == 0:
        return 0.0, 1.0

    proportion = successes / total
    z_squared = z * z
    denominator = 1 + z_squared / total

    centre = (
        proportion
        + z_squared / (2 * total)
    ) / denominator

    margin = z * math.sqrt(
        proportion * (1 - proportion) / total
        + z_squared / (4 * total * total)
    ) / denominator

    low = 0.0 if successes == 0 else max(0.0, centre - margin)
    high = 1.0 if successes == total else min(1.0, centre + margin)

    return low, high


def describe_rate(
    count: int,
    total: int,
) -> dict[str, object]:
    """Count, rate and 95% interval for one measure."""

    low, high = wilson_interval(
        count,
        total,
    )

    return {
        "count": count,
        "rate": count / total if total else None,
        "ci_low": low if total else None,
        "ci_high": high if total else None,
    }


def score_reviews(
    rows: list[dict[str, str]],
) -> dict[str, object]:
    """Compute accuracy measures from the graded review sheet."""

    graded = []

    # Row 1 of the sheet is the header.
    for row_number, row in enumerate(
        rows,
        start=2,
    ):
        parsed = parse_review_row(
            row,
            row_number,
        )

        if parsed is not None:
            graded.append(
                parsed
            )

    total = len(graded)

    grades = {
        "accurate": 0,
        "partly": 0,
        "wrong": 0,
    }

    for review in graded:
        grades[review["grade"]] += 1

    invented_total = sum(
        review["invented_details"]
        for review in graded
    )

    wrong_total = sum(
        review["wrong_details"]
        for review in graded
    )

    return {
        "graded_photos": total,
        "ungraded_photos": len(rows) - total,
        "grades": grades,
        "subject_correct": describe_rate(
            sum(review["subject_correct"] for review in graded),
            total,
        ),
        "fully_accurate": describe_rate(
            grades["accurate"],
            total,
        ),
        "photos_with_invented_details": describe_rate(
            sum(1 for review in graded if review["invented_details"]),
            total,
        ),
        "photos_with_wrong_details": describe_rate(
            sum(1 for review in graded if review["wrong_details"]),
            total,
        ),
        "missed_important": describe_rate(
            sum(review["missed_important"] for review in graded),
            total,
        ),
        "invented_details_total": invented_total,
        "invented_details_per_photo": (
            invented_total / total
            if total
            else None
        ),
        "wrong_details_total": wrong_total,
        "wrong_details_per_photo": (
            wrong_total / total
            if total
            else None
        ),
    }


def format_rate(
    measure: dict[str, object],
    total: int,
) -> str:
    """Format '24/30  80%  (95% CI 63%-91%)'."""

    if not total:
        return "no graded photos"

    return (
        f"{measure['count']}/{total}  {measure['rate']:.0%}  "
        f"(95% CI {measure['ci_low']:.0%}-{measure['ci_high']:.0%})"
    )


def print_report(
    report: dict[str, object],
) -> None:
    """Print the scores in a form ready for the report."""

    total = report["graded_photos"]

    print()
    print("=" * 80)
    print("PHOTO DESCRIPTION ACCURACY")
    print("=" * 80)
    print(f"Graded photos:            {total}")
    print(f"Not yet graded:           {report['ungraded_photos']}")
    print()
    print(
        "Main subject correct:     "
        f"{format_rate(report['subject_correct'], total)}"
    )
    print(
        "Fully accurate:           "
        f"{format_rate(report['fully_accurate'], total)}"
    )
    print(
        "Has invented details:     "
        f"{format_rate(report['photos_with_invented_details'], total)}"
    )
    print(
        "Has wrong details:        "
        f"{format_rate(report['photos_with_wrong_details'], total)}"
    )
    print(
        "Missed something major:   "
        f"{format_rate(report['missed_important'], total)}"
    )

    if total:
        print()
        print(
            "Grades:                   "
            f"accurate {report['grades']['accurate']}, "
            f"partly {report['grades']['partly']}, "
            f"wrong {report['grades']['wrong']}"
        )
        print(
            "Invented details/photo:   "
            f"{report['invented_details_per_photo']:.2f} "
            f"({report['invented_details_total']} total)"
        )
        print(
            "Wrong details/photo:      "
            f"{report['wrong_details_per_photo']:.2f} "
            f"({report['wrong_details_total']} total)"
        )


# Charts about the case collection stay with the case outputs (Decision 42).
FIGURES_DIRECTORY = PROJECT_ROOT / "outputs" / "figures"


def accuracy_figure(
    report: dict[str, object],
    path: Path,
) -> Path:
    """The graded rates with their 95% intervals (counts only, no photo)."""

    import matplotlib.pyplot as plt

    from src.evaluation import charts

    charts.use_style()
    total = report["graded_photos"]

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 2.6))
    charts.interval_bars(
        axis,
        [
            (label, [(report[key]["count"], total)])
            for label, key in (
                ("Main subject\ncorrect", "subject_correct"),
                ("Fully accurate", "fully_accurate"),
                ("Has invented\ndetails", "photos_with_invented_details"),
                ("Has wrong\ndetails", "photos_with_wrong_details"),
                ("Missed something\nimportant", "missed_important"),
            )
        ],
        ["Photos"],
    )
    axis.set_title(f"Photo descriptions graded by hand ({total} photos)")

    return charts.save(figure, path)


def main() -> None:
    """Sample photos for review, or score a graded review sheet."""

    parser = argparse.ArgumentParser(
        description="Evaluate photo descriptions against human grades.",
    )

    subcommands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    sample_parser = subcommands.add_parser(
        "sample",
        help="Write a review sheet for a random sample of photos.",
    )
    sample_parser.add_argument("--size", type=int, default=DEFAULT_SAMPLE_SIZE)
    sample_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample_parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET_PATH)
    sample_parser.add_argument("--overwrite", action="store_true")
    sample_parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )

    score_parser = subcommands.add_parser(
        "score",
        help="Score a graded review sheet.",
    )
    score_parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET_PATH)
    score_parser.add_argument("--output", type=Path, default=DEFAULT_SCORES_PATH)
    score_parser.add_argument("--no-show", action="store_true", help="Save the chart without opening it.")

    review_parser = subcommands.add_parser(
        "review",
        help="Grade the review sheet one photo at a time, in a page on this computer.",
    )
    review_parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET_PATH)
    review_parser.add_argument("--record-directory", type=Path, default=DEFAULT_RECORD_DIRECTORY)
    review_parser.add_argument("--port", type=int, default=8770)
    review_parser.add_argument("--no-browser", action="store_true", help="Do not open the page automatically.")

    arguments = parser.parse_args()

    if arguments.command == "review":
        from src.evaluation.photo_review_page import serve
        from src.ingestion.images.photo_describer import load_source_root

        if not arguments.sheet.exists():
            parser.error(f"No review sheet yet at {arguments.sheet}: run the sample step first.")

        serve(
            arguments.sheet,
            load_source_root(arguments.record_directory),
            port=arguments.port,
            open_browser=not arguments.no_browser,
        )

        return

    if arguments.command == "sample":
        photos = sample_photos(
            load_described_photos(
                arguments.record_directory
            ),
            size=arguments.size,
            seed=arguments.seed,
        )

        try:
            sheet_path = write_review_sheet(
                photos,
                arguments.sheet,
                seed=arguments.seed,
                overwrite=arguments.overwrite,
            )

        except FileExistsError as error:
            parser.error(
                str(error)
            )

        print(
            f"Review sheet with {len(photos)} photos (seed "
            f"{arguments.seed}): {sheet_path}"
        )
        print()
        print("For each row, open the photo and fill in:")
        print("  subject_correct   yes / no   (main subject right?)")
        print("  grade             accurate / partly / wrong")
        print("  invented_details  number of things described that are not there")
        print("  wrong_details     number of real things described wrongly")
        print("  missed_important  yes / no   (left out something important?)")
        print("  notes             anything worth remembering")

        return

    try:
        report = score_reviews(
            read_review_sheet(
                arguments.sheet
            )
        )

    except ValueError as error:
        parser.error(
            str(error)
        )

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.output.write_text(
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
    print(f"Scores: {arguments.output}")

    if report["graded_photos"]:
        chart = accuracy_figure(report, FIGURES_DIRECTORY / "photo_descriptions.png")
        print(f"Chart: {chart}")

        if not arguments.no_show:
            from src.evaluation.charts import open_figures

            open_figures([chart])


if __name__ == "__main__":
    main()
