"""Test the fingerprint splice check on VISION phone photos.

For each untouched native photo of the VISION sample (Experiment 20), a
splice is made by pasting a PATCH x PATCH region from a native photo of a
different phone into the central crop where the phone's fingerprint was
estimated. Both the untouched and the spliced photo are checked as they
are, and again after one JPEG save at quality 90, the step that defeated
PSCC-Net (Experiment 34).

Half of each phone's photos, fixed by the seed, are development photos:
the flag level is set on them, as the score that flags at most 5% of the
untouched development photos. The other half are the test, scored once
with that level.

Uses the VISION photos and fingerprints (vision_benchmark prepare, then
fingerprint). Charts go to docs/figures/vision.

The second version (Experiment 36) learns each camera's predictor and its
flag level on all the photos used so far (now development photos), then is
tested once on native photos no test has used, downloaded for it.

Examples:
    python -m src.evaluation.prnu_splice_benchmark
    python -m src.evaluation.prnu_splice_benchmark download-heldout
    python -m src.evaluation.prnu_splice_benchmark run-v2
"""

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.face_benchmark import (
    roc_auc,
)
from src.evaluation.photo_description_eval import (
    describe_rate,
)
from src.evaluation.vision_benchmark import (
    DEFAULT_DIRECTORY,
    DEFAULT_SEED,
    FINGERPRINT_DIRECTORY,
    SAMPLE_FILE,
)
from src.ingestion.images.camera_fingerprint import (
    center_crop,
    load_fingerprint,
    to_gray,
)
from src.ingestion.images.prnu_splice import (
    check_photo,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_FILE = "results_prnu_splice.json"
FIGURES_DIRECTORY = PROJECT_ROOT / "docs" / "figures" / "vision"

# The pasted square, in pixels: 6.25% of a 1,024-pixel crop.
PATCH = 256

# The share of untouched development photos the flag level may flag.
DEVELOPMENT_FALSE_ALARMS = 0.05

JPEG_AGAIN = 90

VARIANTS = ("as_saved", "jpeg_again")


def split_natives(
    sample: dict[str, object],
    seed: int = DEFAULT_SEED,
) -> list[tuple[str, str, str]]:
    """(device, path, "development" or "test"): half of each phone's photos each."""

    rng = random.Random(seed)
    split = []

    for device in sorted(sample["files"]):
        natives = sorted(sample["files"][device]["nat"])
        rng.shuffle(natives)
        half = len(natives) // 2
        split += [(device, path, "development" if index < half else "test") for index, path in enumerate(natives)]

    return split


def make_splice(
    host: np.ndarray,
    donor: np.ndarray,
    crop: int,
    rng: random.Random,
    patch: int = PATCH,
) -> tuple[np.ndarray, np.ndarray]:
    """Paste a patch of the donor inside the host's central crop; the photo and the patch's mask."""

    height, width = host.shape[:2]
    side = min(crop, height, width)
    top0, left0 = (height - side) // 2, (width - side) // 2
    top, left = top0 + rng.randrange(side - patch + 1), left0 + rng.randrange(side - patch + 1)
    from_top = rng.randrange(donor.shape[0] - patch + 1)
    from_left = rng.randrange(donor.shape[1] - patch + 1)

    spliced = host.copy()
    spliced[top:top + patch, left:left + patch] = donor[from_top:from_top + patch, from_left:from_left + patch]

    mask = np.zeros((height, width), dtype=bool)
    mask[top:top + patch, left:left + patch] = True

    return spliced, mask


def jpeg_again(
    rgb: np.ndarray,
    quality: int = JPEG_AGAIN,
) -> np.ndarray:
    """The photo after one more JPEG save."""

    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as image:
        return np.asarray(image.convert("RGB"))


def level_for(
    scores: list[float],
    share: float = DEVELOPMENT_FALSE_ALARMS,
) -> float:
    """The lowest flag level (score at or above it) that flags at most this share of scores."""

    ordered = sorted(scores, reverse=True)
    allowed = math.floor(share * len(ordered))

    if allowed >= len(ordered):
        return ordered[-1]

    # Halfway between the last score allowed above it and the first kept below.
    above = ordered[allowed - 1] if allowed else ordered[0] + 1e-6

    return (above + ordered[allowed]) / 2 if allowed else above


def run(
    directory: Path,
    seed: int = DEFAULT_SEED,
    patch: int = PATCH,
) -> dict[str, object]:
    """Check every native photo and its splice, as saved and after a JPEG save."""

    sample = json.loads((directory / SAMPLE_FILE).read_text(encoding="utf-8"))
    fingerprints = {device: load_fingerprint(directory / FINGERPRINT_DIRECTORY / f"{device}.npz") for device in sample["files"]}
    split = split_natives(sample, seed)
    rng = random.Random(seed + 1)
    rows = []
    example = None
    started = time.perf_counter()

    for index, (device, path, part) in enumerate(split, start=1):
        fingerprint = fingerprints[device]
        donor_device, donor_path, _ = rng.choice([item for item in split if item[0] != device])

        with Image.open(directory / path) as image:
            host = np.asarray(image.convert("RGB"))

        with Image.open(directory / donor_path) as image:
            donor = np.asarray(image.convert("RGB"))

        spliced, mask = make_splice(host, donor, fingerprint["crop"], rng, patch)
        photos = {
            "as_saved": {"untouched": host, "spliced": spliced},
            "jpeg_again": {"untouched": jpeg_again(host), "spliced": jpeg_again(spliced)},
        }
        row = {"device": device, "path": path, "part": part, "donor_device": donor_device}

        for variant, pair in photos.items():
            for kind, rgb in pair.items():
                result = check_photo(to_gray(rgb), fingerprint)
                entry = {key: result.get(key) for key in ("applicable", "reason", "pce", "score", "box", "median_correlation", "usable_share")}

                if result["applicable"] and kind == "spliced":
                    region = center_crop(np.rot90(mask, result["quarter_turns"]), fingerprint["crop"])
                    left, top, right, bottom = result["box"]
                    centre = region[(top + bottom) // 2, (left + right) // 2]
                    entry["points_inside"] = bool(centre)
                    entry["box_overlap"] = round(float(region[top:bottom, left:right].mean()), 4)

                    if example is None and part == "test" and variant == "as_saved":
                        down, across = np.nonzero(region)
                        example = {
                            "device": device,
                            "gap": (1 - result["relative"]).round(3).tolist(),
                            "usable": result["usable"].tolist(),
                            "patch": [int(across.min()), int(down.min()), int(across.max()) + 1, int(down.max()) + 1],
                            "box": result["box"],
                            "crop": fingerprint["crop"],
                        }

                row[f"{variant}_{kind}"] = entry

        rows.append(row)
        elapsed = time.perf_counter() - started
        print(f"  {index}/{len(split)} photos, about {elapsed / index * (len(split) - index) / 60:.0f} min left", flush=True)

    development = [
        row["as_saved_untouched"]["score"]
        for row in rows
        if row["part"] == "development" and row["as_saved_untouched"]["applicable"]
    ]
    level = level_for(development)

    return {
        "dataset": "VISION native photos, with splices made for this test",
        "patch": patch,
        "jpeg_again": JPEG_AGAIN,
        "seed": seed,
        "flag_level": round(level, 4),
        "development_photos": len(development),
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "summary": summarise(rows, level),
        "example": example,
        "rows": rows,
    }


def summarise(
    rows: list[dict[str, object]],
    level: float,
) -> dict[str, object]:
    """Test-photo results for each variant, at the flag level set on development photos."""

    test = [row for row in rows if row["part"] == "test"]
    summary = {}

    for variant in VARIANTS:
        untouched = [row[f"{variant}_untouched"] for row in test]
        spliced = [row[f"{variant}_spliced"] for row in test]
        scores = [entry["score"] for entry in untouched + spliced if entry["applicable"]]
        labels = [False] * sum(entry["applicable"] for entry in untouched) + [True] * sum(entry["applicable"] for entry in spliced)
        flagged = lambda entries: sum(entry["applicable"] and entry["score"] >= level for entry in entries)
        caught = [entry for entry in spliced if entry["applicable"] and entry["score"] >= level]

        summary[variant] = {
            "untouched": len(untouched),
            "false_alarms": describe_rate(flagged(untouched), len(untouched)),
            "spliced": len(spliced),
            "caught": describe_rate(flagged(spliced), len(spliced)),
            "not_applicable": sum(not entry["applicable"] for entry in untouched + spliced),
            "auc": round(roc_auc(np.array(scores), np.array(labels)), 4) if any(labels) and not all(labels) else None,
            "points_inside": describe_rate(sum(entry["points_inside"] for entry in caught), len(caught)),
            "mean_box_overlap": round(float(np.mean([entry["box_overlap"] for entry in caught])), 4) if caught else None,
        }

    return summary


def print_report(
    report: dict[str, object],
) -> None:
    """Print the test results (public data)."""

    print()
    print("=" * 80)
    print("Fingerprint (PRNU) splice check on VISION phone photos")
    print("=" * 80)
    print(
        f"Splices: a {report['patch']} x {report['patch']} square from another phone's photo; "
        f"flag level {report['flag_level']} (set on {report['development_photos']} untouched development photos)"
    )

    for variant, label in (("as_saved", "As saved by the phone"), ("jpeg_again", f"Saved again as JPEG ({report['jpeg_again']})")):
        result = report["summary"][variant]
        rates = {key: result[key] for key in ("caught", "false_alarms", "points_inside")}

        print()
        print(f"{label}:")
        print(f"  AUC {result['auc']}")

        for key, total, text in (
            ("caught", result["spliced"], "Splices caught"),
            ("false_alarms", result["untouched"], "Untouched flagged"),
        ):
            rate = rates[key]
            print(f"  {text:<18} {rate['count']}/{total} ({rate['rate']:.0%}, {rate['ci_low']:.0%}-{rate['ci_high']:.0%})")

        inside = rates["points_inside"]
        caught = result["caught"]["count"]

        if caught:
            print(f"  Pointing inside the pasted square: {inside['count']}/{caught} ({inside['rate']:.0%}); by luck about 6%")

        print(f"  Not applicable (photo did not match its camera): {result['not_applicable']}")

    print()
    print(f"Took {report['minutes']} min")


def make_figures(
    report: dict[str, object],
    figures_directory: Path = FIGURES_DIRECTORY,
) -> list[Path]:
    """Rates with intervals, how the scores spread, and one example map."""

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from src.evaluation import charts

    charts.use_style()
    summary = report["summary"]
    saved = []

    figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 1.9))
    charts.interval_bars(
        axis,
        [
            ("Splices caught", [(summary[variant]["caught"]["count"], summary[variant]["spliced"]) for variant in VARIANTS]),
            ("Untouched photos\nflagged", [(summary[variant]["false_alarms"]["count"], summary[variant]["untouched"]) for variant in VARIANTS]),
        ],
        ["As saved by the phone", f"Saved again as JPEG ({report['jpeg_again']})"],
    )
    axis.set_title("Fingerprint splice check, VISION test photos")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    saved.append(charts.save(figure, figures_directory / "prnu_splice_rates.png"))

    test = [row for row in report["rows"] if row["part"] == "test"]
    edges = np.linspace(0, 1, 21)
    figure, axes = plt.subplots(2, 1, figsize=(charts.SINGLE_COLUMN, 3.0), sharex=True, sharey=True, layout="constrained")

    for axis, (label, key, colour, hatch) in zip(
        axes,
        (("Untouched", "as_saved_untouched", charts.FIRST, ""), ("Spliced", "as_saved_spliced", charts.SECOND, "////")),
    ):
        scores = [min(1.0, max(0.0, row[key]["score"])) for row in test if row[key]["applicable"]]
        counts, _ = np.histogram(scores, bins=edges)
        axis.bar(edges[:-1], counts / max(1, len(scores)), width=0.05, align="edge", color=colour, hatch=hatch, edgecolor="white", linewidth=1)
        axis.axvline(report["flag_level"], color=charts.INK, linestyle="--", linewidth=0.9)
        axis.set_title(f"{label} test photos ({len(scores)}), as saved", loc="left")
        axis.set_ylabel("Share")
        axis.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axis.grid(axis="x", visible=False)

    axes[0].text(report["flag_level"] + 0.01, 0.9, f"Flag level ({report['flag_level']:.2f})", transform=axes[0].get_xaxis_transform(), fontsize=6.5)
    axes[1].set_xlabel("Largest drop in the camera's fingerprint (score)")
    saved.append(charts.save(figure, figures_directory / "prnu_splice_scores.png"))

    example = report.get("example")

    if example:
        from src.ingestion.images.prnu_splice import BLOCK, STEP

        gap = np.ma.masked_array(np.clip(np.array(example["gap"]), 0, 1), mask=~np.array(example["usable"]))
        span = STEP * (gap.shape[1] - 1) + BLOCK
        figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 3.0))
        colours = plt.get_cmap("Blues").with_extremes(bad="#e1e0d9")
        shown = axis.imshow(gap, cmap=colours, vmin=0, vmax=1, extent=(0, span, span, 0))
        left, top, right, bottom = example["patch"]
        axis.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=charts.INK, linestyle="--", linewidth=1.2, label="Pasted square"))
        left, top, right, bottom = example["box"]
        axis.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=charts.SECOND, linewidth=1.6, label="Where the check points"))
        axis.set_title("Where the fingerprint is missing (one test photo)")
        axis.set_xlabel("Pixels")
        axis.grid(False)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.03).set_label("Fingerprint missing (0 to 1)", fontsize=7)
        saved.append(charts.save(figure, figures_directory / "prnu_splice_example.png"))

    return saved


# Second version (Experiment 36) ----------------------------------------------

HELDOUT_FILE = "heldout_natives.json"
V2_RESULTS_FILE = "results_prnu_splice_v2.json"
DEFAULT_HELDOUT = 10

# The first version's flag level from Experiment 35, kept unchanged so both
# versions can be compared on the same new photos.
V1_LEVEL = 1.3596


def download_heldout(
    directory: Path,
    per_phone: int = DEFAULT_HELDOUT,
    seed: int = DEFAULT_SEED + 2,
) -> dict[str, list[str]]:
    """Download native photos of the same phones that no test has used yet (once)."""

    from src.evaluation.coco_benchmark import download_file
    from src.evaluation.vision_benchmark import FILE_LIST, FILE_LIST_URL, local_path, parse_file_list

    sample = json.loads((directory / SAMPLE_FILE).read_text(encoding="utf-8"))
    listing = parse_file_list(download_file(FILE_LIST_URL, directory / FILE_LIST).read_text(encoding="utf-8"))
    used = {path for files in sample["files"].values() for kind in ("flat", "nat", "natWA") for path in files[kind]}
    rng = random.Random(seed)
    chosen = {}

    for device in sorted(sample["files"]):
        candidates = sorted(
            url for url in listing.get(device, {}).get("nat", []) if str(local_path(directory, url).relative_to(directory)) not in used
        )
        picked = rng.sample(candidates, min(per_phone, len(candidates)))

        for url in picked:
            download_file(url, local_path(directory, url))

        chosen[device] = sorted(str(local_path(directory, url).relative_to(directory)) for url in picked)
        print(f"  {device}: {len(picked)} new photos", flush=True)

    (directory / HELDOUT_FILE).write_text(json.dumps({"seed": seed, "files": chosen}, indent=2), encoding="utf-8")

    return chosen


def development_blocks(
    directory: Path,
    sample: dict[str, object],
    fingerprints: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    """Block correlations and features of every untouched photo used so far, and the same against another camera."""

    from src.ingestion.images.camera_fingerprint import MATCH_PCE
    from src.ingestion.images.prnu_splice import block_correlations, block_features, orient

    devices = sorted(sample["files"])
    photos = []

    for number, device in enumerate(devices):
        # Another phone's fingerprint shows how correlations spread when the fingerprint is missing.
        other = fingerprints[devices[(number + 1) % len(devices)]]

        for path in sorted(sample["files"][device]["nat"]):
            with Image.open(directory / path) as image:
                gray = to_gray(np.asarray(image.convert("RGB")))

            oriented = orient(gray, fingerprints[device])

            if oriented is None or oriented["pce"] < MATCH_PCE:
                continue

            own = block_correlations(oriented["crop"], oriented["residual"], fingerprints[device]["pattern"])
            null = block_correlations(oriented["crop"], oriented["residual"], other["pattern"])

            photos.append(
                {
                    "device": device,
                    "path": path,
                    "correlation": own["correlation"],
                    "usable": own["usable"],
                    "features": block_features(oriented["crop"]),
                    "null": null["correlation"][own["usable"]],
                }
            )

        print(f"  development: {device} done", flush=True)

    return photos


def fit_device(
    photos: list[dict[str, object]],
) -> dict[str, object]:
    """One camera's predictor, from its untouched photos."""

    from src.ingestion.images.prnu_splice import fit_predictor

    return fit_predictor(
        [photo["features"] for photo in photos],
        [photo["correlation"] for photo in photos],
        [photo["usable"] for photo in photos],
        float(np.concatenate([photo["null"] for photo in photos]).std()),
    )


def photo_evidence(
    photo: dict[str, object],
    predictor: dict[str, object],
) -> float:
    """The second version's score of a development photo."""

    from src.ingestion.images.prnu_splice import largest_evidence, missing_evidence, predict

    evidence, decidable = missing_evidence(photo["correlation"], predict(photo["features"], predictor), photo["usable"], predictor)

    return largest_evidence(evidence, decidable)[0]


def cross_fitted_level(
    photos: list[dict[str, object]],
) -> tuple[float, list[float]]:
    """The flag level from untouched photos, each scored by a predictor that never saw it.

    Each camera's photos are split in two folds; each fold is scored by the
    predictor learned on the other.
    """

    scores = []

    for device in sorted({photo["device"] for photo in photos}):
        own = [photo for photo in photos if photo["device"] == device]

        for fold in (0, 1):
            train = [photo for index, photo in enumerate(own) if index % 2 != fold]
            held = [photo for index, photo in enumerate(own) if index % 2 == fold]

            if train and held:
                predictor = fit_device(train)
                scores += [photo_evidence(photo, predictor) for photo in held]

    return level_for(scores), scores


def evaluate(
    untouched: list[dict[str, object]],
    spliced: list[dict[str, object]],
    key: str,
    level: float,
) -> dict[str, object]:
    """False alarms, catches and AUC for one score of one variant."""

    def flagged(
        entries: list[dict[str, object]],
    ) -> int:
        return sum(entry["applicable"] and entry[key] >= level for entry in entries)

    scores = [entry[key] for entry in untouched + spliced if entry["applicable"]]
    labels = [False] * sum(entry["applicable"] for entry in untouched) + [True] * sum(entry["applicable"] for entry in spliced)

    return {
        "untouched": len(untouched),
        "false_alarms": describe_rate(flagged(untouched), len(untouched)),
        "spliced": len(spliced),
        "caught": describe_rate(flagged(spliced), len(spliced)),
        "not_applicable": sum(not entry["applicable"] for entry in untouched + spliced),
        "auc": round(roc_auc(np.array(scores), np.array(labels)), 4) if any(labels) and not all(labels) else None,
    }


def summarise_v2(
    rows: list[dict[str, object]],
    level: float,
) -> dict[str, object]:
    """Both versions on the new photos, as saved and after a JPEG save."""

    summary = {}

    for variant in VARIANTS:
        untouched = [row[f"{variant}_untouched"] for row in rows]
        spliced = [row[f"{variant}_spliced"] for row in rows]
        second = evaluate(untouched, spliced, "score", level)
        caught = [entry for entry in spliced if entry["applicable"] and entry["score"] >= level and entry.get("box")]
        second["points_inside"] = describe_rate(sum(entry["points_inside"] for entry in caught), len(caught))

        summary[variant] = {"second": second, "first": evaluate(untouched, spliced, "first_score", V1_LEVEL)}

    return summary


def run_v2(
    directory: Path,
    seed: int = DEFAULT_SEED,
    patch: int = PATCH,
) -> dict[str, object]:
    """Learn the predictors and the level on the photos used so far; test once on new ones."""

    sample = json.loads((directory / SAMPLE_FILE).read_text(encoding="utf-8"))
    fingerprints = {device: load_fingerprint(directory / FINGERPRINT_DIRECTORY / f"{device}.npz") for device in sample["files"]}
    heldout = json.loads((directory / HELDOUT_FILE).read_text(encoding="utf-8"))["files"]
    started = time.perf_counter()

    development = development_blocks(directory, sample, fingerprints)
    level, development_scores = cross_fitted_level(development)
    predictors = {
        device: fit_device([photo for photo in development if photo["device"] == device])
        for device in sorted({photo["device"] for photo in development})
    }

    items = [(device, path) for device in sorted(heldout) for path in heldout[device]]
    rng = random.Random(seed + 3)
    rows = []
    example = None

    for index, (device, path) in enumerate(items, start=1):
        fingerprint = fingerprints[device]
        donor_device, donor_path = rng.choice([item for item in items if item[0] != device])

        with Image.open(directory / path) as image:
            host = np.asarray(image.convert("RGB"))

        with Image.open(directory / donor_path) as image:
            donor = np.asarray(image.convert("RGB"))

        spliced, mask = make_splice(host, donor, fingerprint["crop"], rng, patch)
        photos = {
            "as_saved": {"untouched": host, "spliced": spliced},
            "jpeg_again": {"untouched": jpeg_again(host), "spliced": jpeg_again(spliced)},
        }
        row = {"device": device, "path": path, "donor_device": donor_device}

        for variant, pair in photos.items():
            for kind, rgb in pair.items():
                result = check_photo(to_gray(rgb), fingerprint, predictors.get(device))
                entry = {key: result.get(key) for key in ("applicable", "reason", "pce", "score", "box", "decidable_share")}

                if result["applicable"]:
                    entry["first_score"] = result["first_version"]["score"]

                    if kind == "spliced" and result["box"]:
                        region = center_crop(np.rot90(mask, result["quarter_turns"]), fingerprint["crop"])
                        left, top, right, bottom = result["box"]
                        entry["points_inside"] = bool(region[(top + bottom) // 2, (left + right) // 2])
                        entry["box_overlap"] = round(float(region[top:bottom, left:right].mean()), 4)

                        if example is None and variant == "as_saved":
                            down, across = np.nonzero(region)
                            example = {
                                "device": device,
                                "evidence": result["evidence"].round(2).tolist(),
                                "decidable": result["decidable"].tolist(),
                                "patch": [int(across.min()), int(down.min()), int(across.max()) + 1, int(down.max()) + 1],
                                "box": result["box"],
                            }

                row[f"{variant}_{kind}"] = entry

        rows.append(row)
        elapsed = time.perf_counter() - started
        print(f"  test: {index}/{len(items)} photos, {elapsed / 60:.0f} min so far", flush=True)

    return {
        "dataset": "VISION native photos not used before, with splices made for this test",
        "patch": patch,
        "jpeg_again": JPEG_AGAIN,
        "seed": seed,
        "flag_level": round(level, 3),
        "first_version_level": V1_LEVEL,
        "development_photos": len(development_scores),
        "predictors": {device: {key: predictor[key] for key in ("sigma", "null_sigma", "blocks")} for device, predictor in predictors.items()},
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "summary": summarise_v2(rows, level),
        "example": example,
        "rows": rows,
    }


def print_v2(
    report: dict[str, object],
) -> None:
    """Print both versions on the new photos (public data)."""

    print()
    print("=" * 80)
    print("Fingerprint splice check, version 2 (with a predictor), on VISION photos not used before")
    print("=" * 80)
    print(
        f"Flag level {report['flag_level']} (set on {report['development_photos']} untouched photos used so far, "
        f"cross-fitted); first version kept at {report['first_version_level']}"
    )

    for variant, label in (("as_saved", "As saved by the phone"), ("jpeg_again", f"Saved again as JPEG ({report['jpeg_again']})")):
        print()
        print(f"{label}:")

        for version, name in (("second", "Version 2"), ("first", "Version 1")):
            result = report["summary"][variant][version]
            caught, alarms = result["caught"], result["false_alarms"]

            print(
                f"  {name}: AUC {result['auc']}   caught {caught['count']}/{result['spliced']} "
                f"({caught['rate']:.0%}, {caught['ci_low']:.0%}-{caught['ci_high']:.0%})   untouched flagged "
                f"{alarms['count']}/{result['untouched']} ({alarms['rate']:.0%}, {alarms['ci_low']:.0%}-{alarms['ci_high']:.0%})"
            )

        inside = report["summary"][variant]["second"]["points_inside"]
        flags = report["summary"][variant]["second"]["caught"]["count"]

        if flags:
            print(f"  Version 2 flags pointing inside the pasted square: {inside['count']}/{flags}; by luck about 6%")

        print(f"  Not applicable (photo did not match its camera): {report['summary'][variant]['second']['not_applicable']}")

    print()
    print(f"Took {report['minutes']} min")


def figures_v2(
    report: dict[str, object],
    figures_directory: Path = FIGURES_DIRECTORY,
) -> list[Path]:
    """Version 2's rates, both versions side by side, and one example map."""

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from src.evaluation import charts

    charts.use_style()
    summary = report["summary"]
    saved = []

    def rows_for(
        results: list[dict[str, object]],
    ) -> list[tuple[str, list[tuple[int, int]]]]:
        return [
            ("Splices caught", [(result["caught"]["count"], result["spliced"]) for result in results]),
            ("Untouched photos\nflagged", [(result["false_alarms"]["count"], result["untouched"]) for result in results]),
        ]

    for name, results, series, title in (
        (
            "prnu_v2_rates.png",
            [summary[variant]["second"] for variant in VARIANTS],
            ["As saved by the phone", f"Saved again as JPEG ({report['jpeg_again']})"],
            "Fingerprint check with a predictor, new photos",
        ),
        (
            "prnu_v1_v2.png",
            [summary["as_saved"]["first"], summary["as_saved"]["second"]],
            ["First version", "With the predictor"],
            "Both versions on the same new photos (as saved)",
        ),
    ):
        figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 1.9))
        charts.interval_bars(axis, rows_for(results), series)
        axis.set_title(title)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
        saved.append(charts.save(figure, figures_directory / name))

    # How the scores spread: why splices below the level are missed.
    edges = np.linspace(0, 105, 22)
    figure, axes = plt.subplots(2, 1, figsize=(charts.SINGLE_COLUMN, 3.0), sharex=True, sharey=True, layout="constrained")

    for axis, (label, key, colour, hatch) in zip(
        axes,
        (("Untouched", "as_saved_untouched", charts.FIRST, ""), ("Spliced", "as_saved_spliced", charts.SECOND, "////")),
    ):
        scores = [min(104.9, max(0.0, row[key]["score"])) for row in report["rows"] if row[key]["applicable"]]
        counts, _ = np.histogram(scores, bins=edges)
        axis.bar(edges[:-1], counts / max(1, len(scores)), width=5, align="edge", color=colour, hatch=hatch, edgecolor="white", linewidth=1)
        axis.axvline(report["flag_level"], color=charts.INK, linestyle="--", linewidth=0.9)
        axis.set_title(f"{label} new photos ({len(scores)}), as saved", loc="left")
        axis.set_ylabel("Share")
        axis.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axis.grid(axis="x", visible=False)

    axes[0].text(report["flag_level"] + 1, 0.9, f"Flag level ({report['flag_level']:.0f})", transform=axes[0].get_xaxis_transform(), fontsize=6.5)
    axes[1].set_xlabel("Evidence the fingerprint is missing (score; 100 or more shown at the right)")
    saved.append(charts.save(figure, figures_directory / "prnu_v2_scores.png"))

    example = report.get("example")

    if example:
        from src.ingestion.images.prnu_splice import BLOCK, STEP

        evidence = np.ma.masked_array(np.clip(np.array(example["evidence"]), 0, 10), mask=~np.array(example["decidable"]))
        span = STEP * (evidence.shape[1] - 1) + BLOCK
        figure, axis = plt.subplots(figsize=(charts.SINGLE_COLUMN, 3.0))
        colours = plt.get_cmap("Blues").with_extremes(bad="#e1e0d9")
        shown = axis.imshow(evidence, cmap=colours, vmin=0, vmax=10, extent=(0, span, span, 0))
        left, top, right, bottom = example["patch"]
        axis.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=charts.INK, linestyle="--", linewidth=1.2, label="Pasted square"))

        if example["box"]:
            left, top, right, bottom = example["box"]
            axis.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=charts.SECOND, linewidth=1.6, label="Where the check points"))

        axis.set_title("Evidence the fingerprint is missing (one new photo)")
        axis.set_xlabel("Pixels; grey blocks are not judged")
        axis.grid(False)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7)
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.03).set_label("Log-likelihood ratio (capped at 10)", fontsize=7)
        saved.append(charts.save(figure, figures_directory / "prnu_v2_example.png"))

    return saved


def main() -> None:
    """Run a test, download the new photos, or redraw charts from saved results."""

    parser = argparse.ArgumentParser(description="Test the fingerprint splice check on VISION phone photos.")
    parser.add_argument("step", nargs="?", default="run", choices=["run", "figures", "download-heldout", "run-v2", "figures-v2"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-show", action="store_true", help="Save the charts without opening them.")

    arguments = parser.parse_args()

    from src.evaluation.charts import open_figures

    if arguments.step == "download-heldout":
        print(f"Downloading {DEFAULT_HELDOUT} new native photos per phone (internet needed, once)...")
        chosen = download_heldout(arguments.directory)
        print(f"Saved the list of {sum(len(paths) for paths in chosen.values())} photos to {arguments.directory / HELDOUT_FILE}")

        return

    v2 = arguments.step in ("run-v2", "figures-v2")
    results_path = arguments.directory / (V2_RESULTS_FILE if v2 else RESULTS_FILE)

    if arguments.step in ("run", "run-v2"):
        report = (run_v2 if v2 else run)(arguments.directory, arguments.seed)
        results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    else:
        report = json.loads(results_path.read_text(encoding="utf-8"))

    (print_v2 if v2 else print_report)(report)
    saved = (figures_v2 if v2 else make_figures)(report)

    for path in saved:
        print(f"Chart: {path}")

    print(f"Results: {results_path}")

    if not arguments.no_show:
        open_figures(saved)


if __name__ == "__main__":
    main()
