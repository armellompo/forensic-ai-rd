"""False alarms of PSCC-Net on untouched phone photos from VISION.

On the 100 project photos, PSCC-Net checked at full size in tiles flagged
81 (Experiment 30), against 0.7% of untouched CASIA photos. VISION's native
photos are public and untouched, straight from seven phones, so they
measure the same thing without the case collection (Decision 43):

- every native photo shrunk to 1,024 pixels, about the size of the CASIA
  photos it handled well;
- a few native photos per phone at full size, in tiles, as on the project
  photos (slow: about 1 to 2 minutes per photo).

Every photo is untouched, so every flag is a false alarm. Nothing is set
here: the rule is the authors' own (0.5).

It uses the photos the VISION benchmark downloaded (vision_benchmark
prepare), and draws its charts into docs/figures/vision.

sizes shrinks every native photo to 256, 384, 512 and 1,024 pixels, to see
whether the false alarms depend on the scale (a few minutes). With
--jpeg-quality, each shrunk photo is saved as a JPEG at that quality before
it is checked, to see whether they depend on compression instead.

Examples:
    python -m src.evaluation.vision_pscc_benchmark
    python -m src.evaluation.vision_pscc_benchmark figures
    python -m src.evaluation.vision_pscc_benchmark sizes
    python -m src.evaluation.vision_pscc_benchmark sizes --jpeg-quality 75
"""

import argparse
import io
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.evaluation.vision_benchmark import (
    DEFAULT_DIRECTORY,
    DEFAULT_SEED,
    SAMPLE_FILE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_FILE = "results_pscc.json"
FIGURES_DIRECTORY = PROJECT_ROOT / "docs" / "figures" / "vision"

# Full-size photos per phone; each takes 1 to 2 minutes.
DEFAULT_PER_PHONE = 2

# Untouched CASIA JPEGs flagged at the same rule (Experiment 29).
CASIA_UNTOUCHED = (7, 990)

# The size test: longest sides, from the network's 256-pixel training crops
# to the 1,024 pixels of Experiment 31.
SIZES_FILE = "results_pscc_sizes.json"
DEFAULT_SIZES = (256, 384, 512, 1024)


def choose_full_size(
    sample: dict[str, object],
    per_phone: int,
    seed: int = DEFAULT_SEED,
) -> set[str]:
    """The native photos also checked at full size: a fixed few per phone."""

    rng = random.Random(seed)
    chosen = set()

    for device in sorted(sample["files"]):
        natives = sorted(sample["files"][device]["nat"])
        chosen.update(rng.sample(natives, min(per_phone, len(natives))))

    return chosen


def summarise(
    rows: list[dict[str, object]],
) -> dict[str, object]:
    """False-alarm rates, shrunk and at full size, overall and by phone."""

    full = [row for row in rows if row["full_size"] is not None]

    def flagged(
        group: list[dict[str, object]],
        key: str,
    ) -> dict[str, object]:
        return describe_rate(sum(row[key]["suspected"] for row in group), len(group))

    flagged_marks = [row["shrunk"]["mask_share"] for row in rows if row["shrunk"]["suspected"]]

    return {
        "photos": len(rows),
        "shrunk": flagged(rows, "shrunk"),
        "shrunk_median_score": round(statistics.median(row["shrunk"]["score"] for row in rows), 4) if rows else None,
        "shrunk_median_marked_when_flagged": round(statistics.median(flagged_marks), 4) if flagged_marks else None,
        "full_size_photos": len(full),
        "full_size": flagged(full, "full_size"),
        "full_size_tiles": describe_rate(
            sum(row["full_size"]["tiles_flagged"] for row in full),
            sum(row["full_size"]["tiles"] for row in full),
        ),
        # The same photos shrunk, so the two ways compare photo for photo.
        "same_photos_shrunk": flagged(full, "shrunk"),
        "by_phone": {
            device: flagged([row for row in rows if row["device"] == device], "shrunk")
            for device in sorted({row["device"] for row in rows})
        },
    }


def run(
    directory: Path,
    shrunk_scorer,
    full_scorer,
    per_phone: int = DEFAULT_PER_PHONE,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Check every native photo shrunk, and a few per phone at full size."""

    sample = json.loads((directory / SAMPLE_FILE).read_text(encoding="utf-8"))
    full_size = choose_full_size(sample, per_phone, seed)
    natives = [(device, path) for device in sorted(sample["files"]) for path in sorted(sample["files"][device]["nat"])]

    rows = []
    started = time.perf_counter()

    for index, (device, path) in enumerate(natives, start=1):
        with Image.open(directory / path) as image:
            image.load()
            shrunk = shrunk_scorer(image)
            full = full_scorer(image) if path in full_size else None
            size = list(image.size)

        rows.append(
            {
                "device": device,
                "path": path,
                "size": size,
                "shrunk": {key: shrunk[key] for key in ("score", "suspected", "mask_share")},
                "full_size": (
                    {key: full[key] for key in ("score", "suspected", "mask_share", "tiles", "tiles_flagged")}
                    if full
                    else None
                ),
            }
        )

        elapsed = time.perf_counter() - started
        left = elapsed / index * (len(natives) - index)
        print(f"  {index}/{len(natives)} photos, about {left / 60:.0f} min left", flush=True)

    return {
        "dataset": "VISION native photos (untouched)",
        "flag_level": 0.5,
        "per_phone_full_size": per_phone,
        "seed": seed,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "summary": summarise(rows),
        "rows": rows,
    }


def print_report(
    report: dict[str, object],
) -> None:
    """Print the false-alarm rates (public data: counts and phone names)."""

    summary = report["summary"]

    print()
    print("=" * 80)
    print("PSCC-Net on untouched VISION phone photos (every flag is a false alarm)")
    print("=" * 80)
    print(f"Native photos: {summary['photos']}; rule: probability {report['flag_level']} or more")
    print(f"Shrunk to 1,024 pixels:      flagged {summary['shrunk']['count']} of {summary['photos']} "
          f"({summary['shrunk']['rate']:.1%}, {summary['shrunk']['ci_low']:.1%}-{summary['shrunk']['ci_high']:.1%})")
    print(f"  median score {summary['shrunk_median_score']}; "
          f"median marked share when flagged {summary['shrunk_median_marked_when_flagged']}")
    print(f"Full size, in tiles:         flagged {summary['full_size']['count']} of {summary['full_size_photos']} "
          f"({summary['full_size']['rate']:.1%}, {summary['full_size']['ci_low']:.1%}-{summary['full_size']['ci_high']:.1%})")
    print(f"  tiles flagged {summary['full_size_tiles']['count']} "
          f"({summary['full_size_tiles']['rate']:.1%}; tiles of one photo are not independent)")
    print(f"  the same photos shrunk:    flagged {summary['same_photos_shrunk']['count']} of {summary['full_size_photos']}")
    print("Shrunk, by phone:")

    for device, rate in summary["by_phone"].items():
        print(f"  {device:<28} {rate['count']} flagged ({rate['rate']:.0%})")

    print(f"Took {report['minutes']} min")


def make_figures(
    report: dict[str, object],
    figures_directory: Path = FIGURES_DIRECTORY,
) -> list[Path]:
    """False alarms against CASIA, by phone, and how the scores spread."""

    import matplotlib.pyplot as plt

    from src.evaluation import charts

    charts.use_style()
    summary = report["summary"]
    rows = report["rows"]
    full = [row for row in rows if row["full_size"] is not None]
    saved = []

    def counts(
        rate: dict[str, object],
        total: int,
    ) -> tuple[int, int]:
        return rate["count"], total

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 2.1))
    charts.interval_bars(
        axis,
        [
            ("CASIA photos,\nchecked whole", [CASIA_UNTOUCHED]),
            ("VISION photos,\nshrunk to 1,024 px", [counts(summary["shrunk"], summary["photos"])]),
            ("VISION photos,\nfull size in tiles", [counts(summary["full_size"], summary["full_size_photos"])]),
        ],
        ["Untouched photos flagged"],
    )
    axis.set_title("PSCC-Net false alarms on untouched photos")
    saved.append(charts.save(figure, figures_directory / "vision_false_alarms.png"))

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 2.6))
    charts.interval_bars(
        axis,
        [
            # The device number tells apart phones of the same model.
            (device.replace("_", " "), [counts(rate, sum(row["device"] == device for row in rows))])
            for device, rate in summary["by_phone"].items()
        ],
        ["Shrunk to 1,024 px"],
    )
    axis.set_title("False alarms by phone (VISION, shrunk)")
    saved.append(charts.save(figure, figures_directory / "vision_by_phone.png"))

    edges = np.linspace(0, 1, 21)
    figure, axes = plt.subplots(2, 1, figsize=(charts.SINGLE_COLUMN, 3.0), sharex=True, sharey=True, layout="constrained")

    for axis, (label, scores, colour, hatch) in zip(
        axes,
        (
            (f"Shrunk to 1,024 px ({len(rows)} photos)", [row["shrunk"]["score"] for row in rows], charts.FIRST, ""),
            (f"Full size in tiles ({len(full)} photos)", [row["full_size"]["score"] for row in full], charts.SECOND, "////"),
        ),
    ):
        histogram, _ = np.histogram(scores, bins=edges)
        axis.bar(
            edges[:-1],
            histogram / max(1, len(scores)),
            width=0.05,
            align="edge",
            color=colour,
            hatch=hatch,
            edgecolor="white",
            linewidth=1,
        )
        axis.axvline(report["flag_level"], color=charts.INK, linestyle="--", linewidth=0.9)
        axis.set_title(label, loc="left")
        axis.set_ylabel("Share")
        axis.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axis.grid(axis="x", visible=False)

    axes[0].text(report["flag_level"] + 0.01, 0.9, "Flagged from here (0.5)", transform=axes[0].get_xaxis_transform(), fontsize=6.5)
    axes[1].set_xlabel("PSCC-Net's probability that the photo was edited (all photos untouched)")
    saved.append(charts.save(figure, figures_directory / "vision_scores.png"))

    return saved


def shrink_to(
    image: Image.Image,
    side: int,
    jpeg_quality: int | None = None,
) -> Image.Image:
    """The photo with its longest side at this many pixels, shrunk as score_image does.

    With a JPEG quality, the shrunk photo is saved as a JPEG in memory and
    read back, so it carries compression at the size it is checked, as
    CASIA's photos do.
    """

    rgb = image.convert("RGB")
    scale = side / max(rgb.size)
    shrunk = rgb.resize((round(rgb.width * scale), round(rgb.height * scale)), Image.BILINEAR)

    if jpeg_quality is None:
        return shrunk

    buffer = io.BytesIO()
    shrunk.save(buffer, "JPEG", quality=jpeg_quality)
    buffer.seek(0)
    compressed = Image.open(buffer)
    compressed.load()

    return compressed


def run_sizes(
    directory: Path,
    scorer,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    jpeg_quality: int | None = None,
) -> dict[str, object]:
    """Every native photo shrunk to each size: do false alarms depend on the scale?

    PSCC-Net was trained on 256-pixel crops, and CASIA's photos, where it
    flagged 0.7% of untouched ones, are mostly about 384 x 256 pixels.
    """

    sample = json.loads((directory / SAMPLE_FILE).read_text(encoding="utf-8"))
    natives = [(device, path) for device in sorted(sample["files"]) for path in sorted(sample["files"][device]["nat"])]

    rows = []
    started = time.perf_counter()

    for index, (device, path) in enumerate(natives, start=1):
        with Image.open(directory / path) as image:
            image.load()
            by_size = {}

            for side in sizes:
                result = scorer(shrink_to(image, side, jpeg_quality))
                by_size[str(side)] = {key: result[key] for key in ("score", "suspected", "mask_share")}

        rows.append({"device": device, "path": path, "by_size": by_size})

        elapsed = time.perf_counter() - started
        print(f"  {index}/{len(natives)} photos, about {elapsed / index * (len(natives) - index) / 60:.0f} min left", flush=True)

    return {
        "dataset": "VISION native photos (untouched)",
        "flag_level": 0.5,
        "sizes": list(sizes),
        "jpeg_quality": jpeg_quality,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "summary": {
            str(side): {
                "flagged": describe_rate(sum(row["by_size"][str(side)]["suspected"] for row in rows), len(rows)),
                "median_score": round(statistics.median(row["by_size"][str(side)]["score"] for row in rows), 4) if rows else None,
            }
            for side in sizes
        },
        "rows": rows,
    }


def print_sizes(
    report: dict[str, object],
) -> None:
    """Print the false-alarm rate at each size."""

    photos = len(report["rows"])
    quality = report.get("jpeg_quality")

    print()
    print("=" * 80)
    print("PSCC-Net on untouched VISION phone photos, by size (every flag is a false alarm)")

    if quality:
        print(f"Each shrunk photo saved as JPEG at quality {quality} before the check")
    print("=" * 80)

    for side in report["sizes"]:
        result = report["summary"][str(side)]
        rate = result["flagged"]

        print(
            f"  Longest side {side:>5} px: flagged {rate['count']} of {photos} "
            f"({rate['rate']:.1%}, {rate['ci_low']:.1%}-{rate['ci_high']:.1%}); median score {result['median_score']}"
        )

    print(f"  Untouched CASIA JPEGs, for comparison: {CASIA_UNTOUCHED[0]} of {CASIA_UNTOUCHED[1]}")
    print(f"Took {report['minutes']} min")


def sizes_figure(
    report: dict[str, object],
    path: Path,
) -> Path:
    """False alarms at each size, with CASIA for comparison."""

    import matplotlib.pyplot as plt

    from src.evaluation import charts

    charts.use_style()
    photos = len(report["rows"])

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 0.45 * (len(report["sizes"]) + 1) + 0.6))
    charts.interval_bars(
        axis,
        [("CASIA photos,\nchecked whole", [CASIA_UNTOUCHED])]
        + [
            (f"VISION, {side:,} px", [(report["summary"][str(side)]["flagged"]["count"], photos)])
            for side in report["sizes"]
        ],
        ["Untouched photos flagged"],
    )
    quality = report.get("jpeg_quality")
    axis.set_title(
        "PSCC-Net false alarms by photo size"
        + (f", saved as JPEG (quality {quality})" if quality else "")
    )

    return charts.save(figure, path)


def main() -> None:
    """Run the test, or redraw its charts from the saved results."""

    parser = argparse.ArgumentParser(
        description="False alarms of PSCC-Net on untouched VISION phone photos.",
    )

    parser.add_argument("step", nargs="?", default="run", choices=["run", "figures", "sizes"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--per-phone", type=int, default=DEFAULT_PER_PHONE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-show", action="store_true", help="Save the charts without opening them.")
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=None,
        help="sizes: save each shrunk photo as a JPEG at this quality before checking it.",
    )

    arguments = parser.parse_args()
    results_path = arguments.directory / RESULTS_FILE

    if arguments.step == "sizes":
        from src.evaluation.charts import open_figures
        from src.ingestion.images.pscc_check import load_networks, score_image

        networks = load_networks()
        quality = arguments.jpeg_quality
        report = run_sizes(arguments.directory, lambda image: score_image(networks, image), jpeg_quality=quality)
        suffix = f"_q{quality}" if quality else ""
        sizes_path = arguments.directory / SIZES_FILE.replace(".json", f"{suffix}.json")
        sizes_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print_sizes(report)
        chart = sizes_figure(report, FIGURES_DIRECTORY / f"vision_sizes{suffix}.png")
        print(f"Chart: {chart}")
        print(f"Results: {sizes_path}")

        if not arguments.no_show:
            open_figures([chart])

        return

    if arguments.step == "run":
        from src.ingestion.images.pscc_check import load_networks, score_image, score_tiled

        networks = load_networks()

        report = run(
            arguments.directory,
            shrunk_scorer=lambda image: score_image(networks, image),
            full_scorer=lambda image: score_tiled(networks, image),
            per_phone=arguments.per_phone,
            seed=arguments.seed,
        )

        results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    else:
        report = json.loads(results_path.read_text(encoding="utf-8"))

    print_report(report)

    from src.evaluation.charts import open_figures

    saved = make_figures(report)

    for path in saved:
        print(f"Chart: {path}")

    print(f"Results: {results_path}")

    if not arguments.no_show:
        open_figures(saved)


if __name__ == "__main__":
    main()
