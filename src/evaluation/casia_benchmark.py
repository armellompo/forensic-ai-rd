"""Test the copy-move detector and the splice network on CASIA v2.

CASIA v2 (Dong, Wang and Tan, ChinaSIP 2013) holds 7,491 untouched
photos (Au_*) and 5,123 hand-made forgeries, many with retouched edges:
Tp_D_* pasted in from a different photo (splicing) and Tp_S_* copied
within the same photo (copy-move). It is the first test of either
detector on forgeries made by people rather than by this project.

Nothing is tuned here: the copy-move rule and the splice flag level are
the ones set on COCO. Each detector is also run on the other kind of
forgery, to show whether it reacts to tampering in general.

Known bias: many CASIA forgeries are saved as TIFF while the untouched
photos are JPEG, so a detector can score well just by telling the
formats apart. The splice network is therefore also scored on JPEG
files only.

The masks (Tp_*_gt.png) come separately, from the corrected set at
github.com/namtpham/casia2groundtruth; without them, location is not
scored.

score-pscc tests the pre-trained PSCC-Net (src/ingestion/images/pscc_check)
on the same sample. Its weights were trained on synthetic forgeries, not
on CASIA, so this is an unseen test for it too; it is judged by its
authors' own rule (probability 0.5 or more), with nothing set on CASIA.

Steps (unzip the download into data/ first):
    python -m src.evaluation.casia_benchmark prepare
    python -m src.evaluation.casia_benchmark score
    python -m src.evaluation.casia_benchmark score-pscc
    python -m src.evaluation.casia_benchmark figures

figures draws the saved results into docs/figures/casia (rates over this
public dataset only).
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.comofod_benchmark import (
    touches_region,
)
from src.evaluation.copy_move_benchmark import (
    LOCATED_SHARE,
    load_region,
)
from src.evaluation.face_benchmark import (
    roc_auc,
)
from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.evaluation.splice_benchmark import (
    box_hits,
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
    / "casia"
)

DATA_DIRECTORY = "data"
PREPARED_FILE = "casia.json"
RESULTS_FILE = "results.json"
PSCC_RESULTS_FILE = "results_pscc.json"

# PSCC-Net through the compress-then-check recipe (Experiment 33).
RECIPE_RESULTS_FILE = "results_pscc_recipe.json"

FIGURES_DIRECTORY = PROJECT_ROOT / "docs" / "figures" / "casia"

DEFAULT_SEED = 2026
DEFAULT_AUTHENTIC = 1000
DEFAULT_PER_TYPE = 750

IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".bmp": "BMP",
    ".png": "PNG",
}

KINDS = ("authentic", "splice", "copy_move")

MASK_SUFFIX = "_gt.png"


def parse_casia_name(
    name: str,
) -> tuple[str, str] | None:
    """(kind, stem) from a CASIA file name; kind is authentic, splice,
    copy_move or mask."""

    lowered = name.lower()

    if lowered.endswith(MASK_SUFFIX):
        return "mask", name[: -len(MASK_SUFFIX)]

    path = Path(name)

    if path.suffix.lower() not in IMAGE_FORMATS:
        return None

    if lowered.startswith("au_"):
        return "authentic", path.stem

    if lowered.startswith("tp_d_"):
        return "splice", path.stem

    if lowered.startswith("tp_s_"):
        return "copy_move", path.stem

    return None


def prepare(
    directory: Path = DEFAULT_DIRECTORY,
    seed: int = DEFAULT_SEED,
    authentic: int = DEFAULT_AUTHENTIC,
    per_type: int = DEFAULT_PER_TYPE,
) -> dict[str, object]:
    """Sample untouched photos and each kind of forgery, with masks."""

    found = {kind: [] for kind in KINDS}
    masks = {}
    unmatched = []

    for path in sorted((directory / DATA_DIRECTORY).rglob("*")):
        if not path.is_file():
            continue

        parsed = parse_casia_name(path.name)

        if parsed is None:
            unmatched.append(path.name)
            continue

        kind, stem = parsed
        relative = path.relative_to(directory).as_posix()

        if kind == "mask":
            masks[stem] = relative

        else:
            found[kind].append((stem, relative, IMAGE_FORMATS[path.suffix.lower()]))

    rng = random.Random(seed)

    wanted = {
        "authentic": authentic,
        "splice": per_type,
        "copy_move": per_type,
    }

    entries = []

    for kind in KINDS:
        chosen = rng.sample(
            found[kind],
            min(wanted[kind], len(found[kind])),
        )

        for stem, relative, image_format in sorted(chosen):
            entries.append(
                {
                    "kind": kind,
                    "path": relative,
                    "format": image_format,
                    "mask": masks.get(stem) if kind != "authentic" else None,
                }
            )

    warnings = []

    # The corrected masks come as a zip inside their repository's zip.
    if not masks:
        warnings.append(
            "No masks (*_gt.png) found, so location will not be scored; "
            "unzip CASIA2.0_Groundtruth.zip into data/"
        )

    prepared = {
        "dataset": "CASIA v2 (Dong, Wang and Tan, 2013)",
        "seed": seed,
        "warnings": warnings,
        "available": {
            **{kind: len(found[kind]) for kind in KINDS},
            "masks": len(masks),
        },
        "sampled": {
            kind: sum(entry["kind"] == kind for entry in entries)
            for kind in KINDS
        },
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


def load_mask(
    directory: Path,
    entry: dict[str, object],
    size: tuple[int, int],
) -> np.ndarray | None:
    """The forgery's mask, widened a little; None if missing or mismatched."""

    if not entry["mask"]:
        return None

    region = load_region(
        directory / entry["mask"]
    )

    # Some CASIA masks belong to a differently sized image.
    if region.shape != (size[1], size[0]):
        return None

    return region


def network_measures(
    spliced: list[dict[str, object]],
    authentic: list[dict[str, object]],
    flag_level: float | None,
) -> dict[str, object]:
    """AUC, detection and false alarms of the splice network."""

    def flagged(
        rows: list[dict[str, object]],
    ) -> int:
        return sum(
            flag_level is not None and row["splice_score"] >= flag_level
            for row in rows
        )

    auc = None

    if spliced and authentic:
        scores = np.array(
            [row["splice_score"] for row in spliced + authentic]
        )
        labels = np.array(
            [True] * len(spliced) + [False] * len(authentic)
        )

        auc = round(roc_auc(scores, labels), 4)

    return {
        "spliced": len(spliced),
        "authentic": len(authentic),
        "auc": auc,
        "detected": describe_rate(flagged(spliced), len(spliced)),
        "false_alarms": describe_rate(flagged(authentic), len(authentic)),
        "located": sum(
            bool(row["splice_located"])
            for row in spliced
            if flag_level is not None and row["splice_score"] >= flag_level
        ),
    }


def score(
    directory: Path = DEFAULT_DIRECTORY,
    splice_scorer=None,
    copy_move_detector=analyze_photo_copy_move,
    flag_level: float | None = None,
) -> dict[str, object]:
    """Run both detectors on the sample and measure each on its forgeries."""

    prepared = json.loads(
        (directory / PREPARED_FILE).read_text(
            encoding="utf-8"
        )
    )

    rows = []
    seconds = []

    for index, entry in enumerate(prepared["entries"], start=1):
        started = time.perf_counter()
        path = directory / entry["path"]

        with Image.open(path) as image:
            image.load()
            size = image.size

            splice = splice_scorer(
                image,
                flag_level,
            )

        copy_move = copy_move_detector(
            path
        )

        mask = load_mask(
            directory,
            entry,
            size,
        )

        rows.append(
            {
                "path": entry["path"],
                "kind": entry["kind"],
                "format": entry["format"],
                "has_mask": mask is not None,
                "splice_score": splice["score"],
                "splice_windows_above": splice.get("windows_above"),
                "splice_located": (
                    box_hits(mask, splice["peak"])
                    if mask is not None
                    else None
                ),
                "inliers": copy_move["inliers"],
                "copy_move_located": (
                    touches_region(copy_move["points"], mask) >= LOCATED_SHARE
                    if mask is not None and copy_move["inliers"]
                    else None
                ),
            }
        )

        seconds.append(
            time.perf_counter() - started
        )

        if index % 200 == 0:
            left = statistics.mean(seconds) * (len(prepared["entries"]) - index)

            print(
                f"  {index}/{len(prepared['entries'])} photos, "
                f"about {left / 60:.0f} min left"
            )

    def of_kind(
        kind: str,
        jpeg_only: bool = False,
    ) -> list[dict[str, object]]:
        return [
            row
            for row in rows
            if row["kind"] == kind
            and (not jpeg_only or row["format"] == "JPEG")
        ]

    authentic = of_kind("authentic")
    splices = of_kind("splice")
    copies = of_kind("copy_move")

    def copy_flagged(
        group: list[dict[str, object]],
        level: int,
    ) -> int:
        return sum(row["inliers"] >= level for row in group)

    true_positives = copy_flagged(copies, MINIMUM_INLIERS)
    false_positives = copy_flagged(authentic, MINIMUM_INLIERS)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = true_positives / len(copies) if copies else None

    def splice_flagged(
        group: list[dict[str, object]],
    ) -> int:
        return sum(
            flag_level is not None and row["splice_score"] >= flag_level
            for row in group
        )

    return {
        "flag_level": flag_level,
        "minimum_inliers": MINIMUM_INLIERS,
        "sampled": prepared["sampled"],
        "formats": {
            kind: dict(
                sorted(
                    {
                        image_format: sum(
                            row["format"] == image_format
                            for row in of_kind(kind)
                        )
                        for image_format in {row["format"] for row in of_kind(kind)}
                    }.items()
                )
            )
            for kind in KINDS
        },
        "splice_network": {
            "all": network_measures(splices, authentic, flag_level),
            "jpeg_only": network_measures(
                of_kind("splice", jpeg_only=True),
                of_kind("authentic", jpeg_only=True),
                flag_level,
            ),
            "on_copy_moves": describe_rate(splice_flagged(copies), len(copies)),
        },
        "copy_move": {
            "detected": describe_rate(true_positives, len(copies)),
            "false_alarms": describe_rate(false_positives, len(authentic)),
            "detected_weak": describe_rate(
                copy_flagged(copies, WEAK_INLIERS),
                len(copies),
            ),
            "false_alarms_weak": describe_rate(
                copy_flagged(authentic, WEAK_INLIERS),
                len(authentic),
            ),
            "f1": (
                round(2 * precision * recall / (precision + recall), 4)
                if precision and recall
                else None
            ),
            "located": sum(
                bool(row["copy_move_located"])
                for row in copies
                if row["inliers"] >= MINIMUM_INLIERS
            ),
            "on_splices": describe_rate(
                copy_flagged(splices, MINIMUM_INLIERS),
                len(splices),
            ),
        },
        "median_seconds": (
            round(statistics.median(seconds), 3)
            if seconds
            else None
        ),
        "rows": rows,
    }


def pscc_measures(
    edited: list[dict[str, object]],
    authentic: list[dict[str, object]],
) -> dict[str, object]:
    """AUC, detection and false alarms of PSCC-Net at its own 0.5 rule."""

    auc = None

    if edited and authentic:
        auc = round(
            roc_auc(
                np.array([row["pscc_score"] for row in edited + authentic]),
                np.array([True] * len(edited) + [False] * len(authentic)),
            ),
            4,
        )

    return {
        "edited": len(edited),
        "authentic": len(authentic),
        "auc": auc,
        "detected": describe_rate(sum(row["pscc_flagged"] for row in edited), len(edited)),
        "false_alarms": describe_rate(sum(row["pscc_flagged"] for row in authentic), len(authentic)),
    }


def mask_at_size(
    mask: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """A predicted mask at the photo's own size (width, height)."""

    if mask.shape == (size[1], size[0]):
        return mask

    shrunk = Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8))

    return np.asarray(shrunk.resize(size, Image.BILINEAR), dtype=np.float32) / 255


def score_pscc(
    directory: Path = DEFAULT_DIRECTORY,
    scorer=None,
) -> dict[str, object]:
    """Run PSCC-Net on the prepared sample and measure it.

    Location, on splices with a usable mask: whether the most suspicious
    point is in the pasted region, against the chance of that (the
    region's share of the photo), and the overlap (F1) of the marked
    pixels with the region.
    """

    from src.ingestion.images.pscc_check import FLAG_LEVEL, MASK_LEVEL

    prepared = json.loads(
        (directory / PREPARED_FILE).read_text(
            encoding="utf-8"
        )
    )

    rows = []
    seconds = []

    for index, entry in enumerate(prepared["entries"], start=1):
        started = time.perf_counter()

        with Image.open(directory / entry["path"]) as image:
            image.load()
            size = image.size
            result = scorer(image)

        row = {
            "path": entry["path"],
            "kind": entry["kind"],
            "format": entry["format"],
            "pscc_score": result["score"],
            "pscc_flagged": bool(result["suspected"]),
            "has_mask": False,
        }

        region = load_mask(directory, entry, size)

        if region is not None and entry["kind"] == "splice":
            marked = mask_at_size(result["mask"], size) >= MASK_LEVEL
            overlap = int((marked & region).sum())
            total = int(marked.sum() + region.sum())
            column = min(max(int(result["peak"][0]), 0), size[0] - 1)
            line = min(max(int(result["peak"][1]), 0), size[1] - 1)

            row.update(
                {
                    "has_mask": True,
                    "peak_inside": bool(region[line, column]),
                    "region_share": float(region.mean()),
                    "f1": 2 * overlap / total if total else 0.0,
                }
            )

        rows.append(row)
        seconds.append(time.perf_counter() - started)

        if index % 100 == 0:
            left = statistics.mean(seconds) * (len(prepared["entries"]) - index)

            print(
                f"  {index}/{len(prepared['entries'])} photos, "
                f"about {left / 60:.0f} min left",
                flush=True,
            )

    def of_kind(
        kind: str,
        jpeg_only: bool = False,
    ) -> list[dict[str, object]]:
        return [
            row
            for row in rows
            if row["kind"] == kind
            and (not jpeg_only or row["format"] == "JPEG")
        ]

    located = [row for row in of_kind("splice") if row["has_mask"]]

    return {
        "flag_level": FLAG_LEVEL,
        "sampled": prepared["sampled"],
        "splices": {
            "all": pscc_measures(of_kind("splice"), of_kind("authentic")),
            "jpeg_only": pscc_measures(of_kind("splice", True), of_kind("authentic", True)),
        },
        "copy_moves": {
            "all": pscc_measures(of_kind("copy_move"), of_kind("authentic")),
            "jpeg_only": pscc_measures(of_kind("copy_move", True), of_kind("authentic", True)),
        },
        "location": {
            "with_mask": len(located),
            "peak_inside": describe_rate(sum(row["peak_inside"] for row in located), len(located)),
            "by_luck": (
                round(statistics.mean(row["region_share"] for row in located), 4)
                if located
                else None
            ),
            "mean_f1": (
                round(statistics.mean(row["f1"] for row in located), 4)
                if located
                else None
            ),
        },
        "median_seconds": (
            round(statistics.median(seconds), 3)
            if seconds
            else None
        ),
        "rows": rows,
    }


def print_pscc_report(
    report: dict[str, object],
) -> None:
    """Print PSCC-Net's results on CASIA v2."""

    print()
    print("=" * 80)
    print("PSCC-Net (pre-trained, never trained on CASIA) on CASIA v2")
    print("=" * 80)
    print(f"Sample: {report['sampled']}")
    print(f"Median time per photo: {report['median_seconds']} s")
    print(f"Rule: edited when the probability is {report['flag_level']} or more (the authors' own)")

    for title, key in (("Splices", "splices"), ("Copy-moves", "copy_moves")):
        print()
        print(f"{title}:")

        for label, part in (("All files", "all"), ("JPEG files only", "jpeg_only")):
            result = report[key][part]
            auc = f"{result['auc']:.3f}" if result["auc"] is not None else "-"

            print(
                f"  {label:<16} AUC {auc}   caught "
                f"{rate_text(result['detected'], result['edited'])}   "
                f"untouched flagged {rate_text(result['false_alarms'], result['authentic'])}"
            )

    location = report["location"]

    if location["with_mask"]:
        print()
        print(f"Location (splices with a mask: {location['with_mask']}):")
        print(
            f"  Most suspicious point in the pasted region: "
            f"{rate_text(location['peak_inside'], location['with_mask'])}   "
            f"by luck: {location['by_luck']:.0%}"
        )
        print(f"  Overlap of marked pixels with the region (mean F1): {location['mean_f1']:.3f}")


def rate_text(
    rate: dict[str, object],
    total: int,
) -> str:
    """'12/100 (12%, 7-20%)'."""

    if not total:
        return "0/0"

    return (
        f"{rate['count']}/{total} ({rate['rate']:.0%}, "
        f"{rate['ci_low']:.0%}-{rate['ci_high']:.0%})"
    )


def print_report(
    report: dict[str, object],
) -> None:
    """Print both detectors' results on CASIA v2."""

    print()
    print("=" * 80)
    print("CASIA v2 (held-out, hand-made forgeries)")
    print("=" * 80)
    print(f"Sample: {report['sampled']}")
    print(f"Formats: {report['formats']}")
    print(f"Median time per photo: {report['median_seconds']} s")

    print()
    print(f"Splice network (flag level {report['flag_level']}, set on COCO):")

    network = report["splice_network"]

    for label, key in (("All files", "all"), ("JPEG files only", "jpeg_only")):
        result = network[key]
        auc = f"{result['auc']:.3f}" if result["auc"] is not None else "-"

        print(
            f"  {label:<16} AUC {auc}   splices caught "
            f"{rate_text(result['detected'], result['spliced'])}   "
            f"untouched flagged {rate_text(result['false_alarms'], result['authentic'])}   "
            f"located {result['located']}"
        )

    copies = report["sampled"]["copy_move"]

    print(
        f"  On copy-moves:   flagged "
        f"{rate_text(network['on_copy_moves'], copies)}"
    )

    copy_move = report["copy_move"]
    authentic = report["sampled"]["authentic"]
    splices = report["sampled"]["splice"]
    f1 = f"{copy_move['f1']:.1%}" if copy_move["f1"] is not None else "-"

    print()
    print(f"Copy-move detector ({report['minimum_inliers']}+ matches, set on COCO):")
    print(
        f"  Copy-moves caught {rate_text(copy_move['detected'], copies)}   "
        f"untouched flagged {rate_text(copy_move['false_alarms'], authentic)}   "
        f"F1 {f1}   located {copy_move['located']}"
    )
    print(
        f"  Weak or more: caught {rate_text(copy_move['detected_weak'], copies)}   "
        f"untouched flagged {rate_text(copy_move['false_alarms_weak'], authentic)}"
    )
    print(
        f"  On splices:  flagged {rate_text(copy_move['on_splices'], splices)}"
    )


def make_figures(
    directory: Path = DEFAULT_DIRECTORY,
    figures_directory: Path = FIGURES_DIRECTORY,
    pscc_file: str = PSCC_RESULTS_FILE,
    prefix: str = "casia",
) -> list[Path]:
    """Charts of the saved results: ROC curves, formats, location, scores.

    Needs PSCC-Net's results; the other detectors' curves are added when
    their results are there too. Only rates over this public dataset are
    drawn, nothing about single photos.
    """

    import matplotlib.pyplot as plt

    from src.evaluation import charts

    charts.use_style()

    pscc = json.loads((directory / pscc_file).read_text(encoding="utf-8"))
    own_path = directory / RESULTS_FILE
    own = json.loads(own_path.read_text(encoding="utf-8")) if own_path.is_file() else None

    def jpeg(
        rows: list[dict[str, object]],
        kind: str,
    ) -> list[dict[str, object]]:
        return [row for row in rows if row["kind"] == kind and row["format"] == "JPEG"]

    saved = []

    # ROC curves on JPEG files, with each check's fixed rule as a dot.
    figure, axes = plt.subplots(1, 2, figsize=(charts.DOUBLE_COLUMN, 3.5), layout="constrained")
    panels = (
        (
            "Splices, JPEG files",
            "splice",
            ("PSCC-Net", pscc["rows"], "pscc_score", pscc["flag_level"]),
            ("Own splice network", own and own["rows"], "splice_score", own and own["flag_level"]),
        ),
        (
            "Copy-moves, JPEG files",
            "copy_move",
            ("PSCC-Net", pscc["rows"], "pscc_score", pscc["flag_level"]),
            ("Own copy-move detector", own and own["rows"], "inliers", own and own["minimum_inliers"]),
        ),
    )

    for axis, (title, kind, *curves) in zip(axes, panels):
        for (name, rows, key, level), colour, style in zip(curves, (charts.FIRST, charts.SECOND), ("-", "--")):
            if not rows:
                continue

            edited, untouched = jpeg(rows, kind), jpeg(rows, "authentic")
            scores = np.array([row[key] for row in edited + untouched], dtype=float)
            labels = np.array([True] * len(edited) + [False] * len(untouched))
            false_alarms, caught = charts.roc_points(scores, labels)

            axis.plot(
                false_alarms,
                caught,
                color=colour,
                linestyle=style,
                linewidth=1.6,
                label=f"{name}, AUC {roc_auc(scores, labels):.2f}",
            )

            if level is not None:
                x, y = charts.rule_point(scores, labels, level)
                axis.plot(x, y, "o", color=colour, markersize=6, markeredgecolor="white", markeredgewidth=1, zorder=3)

        axis.plot([0, 1], [0, 1], color=charts.MUTED, linestyle=":", linewidth=1, label="Chance")
        axis.set_title(title)
        axis.set_xlabel("Untouched photos flagged (false alarms)")
        axis.set_ylabel("Edited photos caught")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_aspect("equal")
        axis.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axis.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axis.legend(loc="lower right", fontsize=7, handlelength=2.4)

    figure.supxlabel(
        "Dots: each check's fixed rule (PSCC-Net: its authors' 0.5; the project's own checks: set on COCO).",
        fontsize=7,
        color=charts.SECONDARY_INK,
    )
    saved.append(charts.save(figure, figures_directory / f"{prefix}_roc.png"))

    # PSCC-Net's rates by file format, at its authors' rule.
    rows = pscc["rows"]
    others = sorted({row["format"] for row in rows} - {"JPEG"})

    def flagged(
        kind: str,
        is_jpeg: bool,
    ) -> tuple[int, int]:
        group = [row for row in rows if row["kind"] == kind and (row["format"] == "JPEG") == is_jpeg]
        return sum(row["pscc_flagged"] for row in group), len(group)

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 2.3))
    charts.interval_bars(
        axis,
        [
            (label, [flagged(kind, True), flagged(kind, False)])
            for label, kind in (
                ("Splices caught", "splice"),
                ("Copy-moves caught", "copy_move"),
                ("Untouched photos\nflagged", "authentic"),
            )
        ],
        ["JPEG files", f"Other formats ({', '.join(others)})"],
    )
    axis.set_title("PSCC-Net at its authors' rule, by file format")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7)
    saved.append(charts.save(figure, figures_directory / f"{prefix}_formats.png"))

    # Where it points, against chance.
    located = [row for row in rows if row["kind"] == "splice" and row["has_mask"]]
    inside = describe_rate(sum(row["peak_inside"] for row in located), len(located))
    luck = statistics.mean(row["region_share"] for row in located)

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 1.5))
    axis.barh(1, inside["rate"], height=0.55, color=charts.FIRST)
    axis.errorbar(
        inside["rate"],
        1,
        xerr=[[inside["rate"] - inside["ci_low"]], [inside["ci_high"] - inside["rate"]]],
        color=charts.INK,
        linewidth=0.8,
        capsize=2,
    )
    axis.barh(0, luck, height=0.55, color=charts.MUTED, hatch="////", edgecolor="white", linewidth=0)
    axis.text(inside["ci_high"] + 0.015, 1, f"{charts.percent(inside['rate'])}  ({inside['count']} of {len(located)})", va="center", fontsize=7)
    axis.text(luck + 0.015, 0, f"{charts.percent(luck)}  (the regions' mean share of the photo)", va="center", fontsize=7)
    axis.set_yticks([1, 0], ["PSCC-Net's most\nsuspicious point", "A point picked\nat random"])
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    axis.set_title(f"Inside the pasted region ({len(located)} splices)")
    saved.append(charts.save(figure, figures_directory / f"{prefix}_location.png"))

    # How PSCC-Net's scores spread, against its authors' rule.
    edges = np.linspace(0, 1, 21)
    figure, axes = plt.subplots(2, 1, figsize=(charts.SINGLE_COLUMN, 3.0), sharex=True, sharey=True, layout="constrained")

    for axis, (label, kind, colour, hatch) in zip(
        axes,
        (("Untouched", "authentic", charts.FIRST, ""), ("Spliced", "splice", charts.SECOND, "////")),
    ):
        scores = [row["pscc_score"] for row in jpeg(rows, kind)]
        counts, _ = np.histogram(scores, bins=edges)
        axis.bar(
            edges[:-1],
            counts / max(1, len(scores)),
            width=0.05,
            align="edge",
            color=colour,
            hatch=hatch,
            edgecolor="white",
            linewidth=1,
        )
        axis.axvline(pscc["flag_level"], color=charts.INK, linestyle="--", linewidth=0.9)
        axis.set_title(f"{label} JPEG photos ({len(scores)})", loc="left")
        axis.set_ylabel("Share")
        axis.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axis.grid(axis="x", visible=False)

    axes[0].text(pscc["flag_level"] + 0.01, 0.9, "Flagged from here (0.5)", transform=axes[0].get_xaxis_transform(), fontsize=6.5)
    axes[1].set_xlabel("PSCC-Net's probability that the photo was edited")
    saved.append(charts.save(figure, figures_directory / f"{prefix}_scores.png"))

    return saved


def main() -> None:
    """Prepare or score the CASIA v2 test from the command line."""

    parser = argparse.ArgumentParser(
        description="Test both forgery detectors on CASIA v2.",
    )

    parser.add_argument("step", choices=["prepare", "score", "score-pscc", "figures"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--authentic", type=int, default=DEFAULT_AUTHENTIC)
    parser.add_argument("--per-type", type=int, default=DEFAULT_PER_TYPE)
    parser.add_argument("--no-show", action="store_true", help="Save the charts without opening them.")
    parser.add_argument(
        "--recipe",
        action="store_true",
        help="score-pscc and figures: check each photo through the compress-then-check recipe (Experiment 33).",
    )

    arguments = parser.parse_args()

    if arguments.step == "prepare":
        prepared = prepare(
            arguments.directory,
            arguments.seed,
            arguments.authentic,
            arguments.per_type,
        )

        print()
        print(f"Found:   {prepared['available']}")
        print(f"Sampled: {prepared['sampled']}")
        print(f"Other files: {prepared['unmatched_files']}")

        for name in prepared["unmatched_examples"]:
            print(f"  {name}")

        for warning in prepared["warnings"]:
            print(f"Warning: {warning}")

        return

    pscc_file = RECIPE_RESULTS_FILE if arguments.recipe else PSCC_RESULTS_FILE
    prefix = "casia_recipe" if arguments.recipe else "casia"

    def draw() -> None:
        # Needs PSCC-Net's results; drawn again after every scoring run.
        if not (arguments.directory / pscc_file).is_file():
            print("Charts: run score-pscc first.")
            return

        from src.evaluation.charts import open_figures

        saved = make_figures(arguments.directory, pscc_file=pscc_file, prefix=prefix)

        for path in saved:
            print(f"Chart: {path}")

        if not arguments.no_show:
            open_figures(saved)

    if arguments.step == "figures":
        draw()

        return

    if arguments.step == "score-pscc":
        from src.ingestion.images.pscc_check import RECIPE_QUALITY, RECIPE_SIDE, load_networks, score_image, score_recipe

        networks = load_networks()
        started = time.perf_counter()
        check = score_recipe if arguments.recipe else score_image

        report = score_pscc(
            arguments.directory,
            scorer=lambda image: check(networks, image),
        )

        (arguments.directory / pscc_file).write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        if arguments.recipe:
            print(f"Recipe: each photo shrunk to at most {RECIPE_SIDE} px and saved as JPEG (quality {RECIPE_QUALITY}) first")

        print_pscc_report(report)
        print()
        print(f"Took {(time.perf_counter() - started) / 60:.0f} min")
        print(f"Results: {arguments.directory / pscc_file}")
        draw()

        return

    from src.ingestion.images.splice_check import (
        load_scorer,
        load_splice_flag_level,
    )

    report = score(
        arguments.directory,
        splice_scorer=load_scorer(),
        flag_level=load_splice_flag_level(),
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
    draw()


if __name__ == "__main__":
    main()
