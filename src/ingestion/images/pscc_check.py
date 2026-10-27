"""Splice check with the pre-trained PSCC-Net, offline on the CPU.

PSCC-Net (Liu et al., 2022; see src/ingestion/images/pscc) was trained by
its authors on about 380,000 synthetic forgeries (splicing, copy-move and
removal) and released with its weights under the MIT licence. It gives:

- a score: the probability that the photo was edited, from its
  detection head; the authors' own rule, 0.5 or more, flags it;
- a mask: how likely each pixel is to be edited, from which come the
  share of the photo marked, the box around the marked pixels and the
  most suspicious point.

The weights are downloaded once (about 15 MB) into the local model folder
and checked against their SHA-256 hashes; after that nothing goes online.
The network works on the image at full size, which takes about 13 seconds
at 1,024 pixels on this laptop's CPU. Larger photos are checked in
full-resolution tiles (Decision 41). Shrinking them instead is faster, but
it blurs the traces the network looks for and made its result on a large
photo depend on the resizing filter (Issue 38), so shrunk results are
marked and should not be relied on.

Like every check here, a flag is a lead for a person to verify. On CASIA
v2 it flagged 0.7% of untouched JPEG photos but caught only 15% of the
spliced ones (Experiment 29), so no flag does not clear a photo; and it
flagged uncompressed files far more often, so a flag on a file that is not
a JPEG is weaker.

collection runs it over every photo record of the pipeline (the record's
pscc_check); photos already checked are skipped, so an interrupted run
picks up where it stopped.

Examples:
    python -m src.ingestion.images.pscc_check download
    python -m src.ingestion.images.pscc_check check photo.jpg
    python -m src.ingestion.images.pscc_check check photo.jpg --shrink
    python -m src.ingestion.images.pscc_check collection
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.ingestion.images.pscc.networks import (
    DetectionHead,
    HighResolutionNet,
    NLCDetection,
)


# Next to the face and object models, outside the repository.
MODEL_DIRECTORY = (
    Path.home()
    / ".cache"
    / "forensic-ai-rd"
    / "models"
    / "pscc"
)

# The repository's state when the weights were checked, so the files
# cannot change under the same name.
COMMIT = "53e5ff77d8dc5feddda060cd085f9b765761f816"

BASE_URL = f"https://github.com/proteus1991/PSCC-Net/raw/{COMMIT}/checkpoint"

WEIGHTS = {
    "HRNet": (
        "HRNet_checkpoint/HRNet.pth",
        "d3b21edc4930187a6801cc818bd7b999fb5d8078d8f2e2193572e91ea5160096",
    ),
    "NLCDetection": (
        "NLCDetection_checkpoint/NLCDetection.pth",
        "11ea3461253cf059b299ad4b6b89008485f94a2d2b2da83ec28c2282a095b00b",
    ),
    "DetectionHead": (
        "DetectionHead_checkpoint/DetectionHead.pth",
        "a17581e8a3489a360257a266ca9b2db1b7c9b43337fbcc4aeb8d751f593f66f5",
    ),
}

# Larger photos are checked in tiles of this side, or shrunk to it.
MAX_SIDE = 1024

# The authors' decision rule: edited when the probability is 0.5 or more.
FLAG_LEVEL = 0.5

# A pixel counts as marked when the mask reaches this value.
MASK_LEVEL = 0.5

# Full-resolution tiles overlap by this many pixels, so an edit on a tile
# border is seen whole by at least one tile.
TILE_OVERLAP = 64

DOWNLOAD_HINT = (
    "Download them once, with the internet on: "
    "python -m src.ingestion.images.pscc_check download"
)


def sha256_of(
    path: Path,
) -> str:
    """The file's SHA-256, as hexadecimal."""

    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def download_weights(
    directory: Path = MODEL_DIRECTORY,
    fetch=urlretrieve,
    weights: dict[str, tuple[str, str]] = WEIGHTS,
) -> list[Path]:
    """Fetch the weights that are missing and check every file's hash."""

    directory.mkdir(parents=True, exist_ok=True)
    saved = []

    for relative, expected in weights.values():
        path = directory / Path(relative).name

        if not (path.is_file() and sha256_of(path) == expected):
            fetch(f"{BASE_URL}/{relative}", str(path))

            if sha256_of(path) != expected:
                path.unlink()
                raise ValueError(
                    f"{path.name} does not have the expected SHA-256; "
                    "it was deleted, not used."
                )

        saved.append(path)

    return saved


def build_networks() -> dict[str, torch.nn.Module]:
    """The three networks, untrained, ready for evaluation."""

    networks = {
        "HRNet": HighResolutionNet(),
        "NLCDetection": NLCDetection(),
        "DetectionHead": DetectionHead(),
    }

    for network in networks.values():
        network.eval()

    return networks


def load_networks(
    directory: Path = MODEL_DIRECTORY,
) -> dict[str, torch.nn.Module]:
    """The networks with the released weights, checked, on the CPU."""

    networks = build_networks()

    for name, (relative, expected) in WEIGHTS.items():
        path = directory / Path(relative).name

        if not path.is_file():
            raise FileNotFoundError(
                f"PSCC-Net weights not found in {directory}. {DOWNLOAD_HINT}"
            )

        if sha256_of(path) != expected:
            raise ValueError(
                f"{path} does not have the expected SHA-256. {DOWNLOAD_HINT}"
            )

        # Tensors only: a weights file cannot run code when it is loaded.
        state = torch.load(path, map_location="cpu", weights_only=True)

        # Saved from a multi-GPU wrapper, so every name starts "module.".
        networks[name].load_state_dict(
            {key.removeprefix("module."): value for key, value in state.items()}
        )

    return networks


def score_image(
    networks: dict[str, object],
    image: Image.Image,
) -> dict[str, object]:
    """Probability that the photo was edited, and where, in its own pixels."""

    rgb = image.convert("RGB")
    width, height = rgb.size
    scale = 1.0

    if max(width, height) > MAX_SIDE:
        scale = MAX_SIDE / max(width, height)
        rgb = rgb.resize(
            (round(width * scale), round(height * scale)),
            Image.BILINEAR,
        )

    pixels = np.asarray(rgb, dtype=np.float32) / 255
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None]

    with torch.no_grad():
        features = networks["HRNet"](tensor)
        mask = networks["NLCDetection"](features)[0]
        logit = networks["DetectionHead"](features)

    probability = float(torch.softmax(logit, dim=1)[0, 1])

    mask = F.interpolate(
        mask,
        size=tensor.shape[2:],
        mode="bilinear",
        align_corners=True,
    )[0, 0].numpy()

    marked = mask >= MASK_LEVEL
    box = None

    if marked.any():
        rows = np.flatnonzero(marked.any(axis=1))
        columns = np.flatnonzero(marked.any(axis=0))

        box = [
            round(columns[0] / scale),
            round(rows[0] / scale),
            min(width, round((columns[-1] + 1) / scale)),
            min(height, round((rows[-1] + 1) / scale)),
        ]

    peak_row, peak_column = np.unravel_index(int(np.argmax(mask)), mask.shape)

    return {
        "score": round(probability, 4),
        "suspected": probability >= FLAG_LEVEL,
        "flag_level": FLAG_LEVEL,
        "mask_share": round(float(marked.mean()), 4),
        "box": box,
        "peak": [round(peak_column / scale), round(peak_row / scale)],
        "mask": mask,
        "scale": scale,
        # Shrinking blurs the traces the network looks for (Issue 38).
        "shrunk": scale < 1,
    }


def tile_starts(
    length: int,
    side: int,
    overlap: int = TILE_OVERLAP,
) -> list[int]:
    """Where tiles of this side start along one edge, the last flush with it."""

    if length <= side:
        return [0]

    starts = list(range(0, length - side, side - overlap))
    starts.append(length - side)

    return starts


def tile_count(
    width: int,
    height: int,
) -> int:
    """How many tiles score_tiled checks for a photo of this size."""

    return len(tile_starts(width, min(MAX_SIDE, width))) * len(tile_starts(height, min(MAX_SIDE, height)))


def score_tiled(
    networks: dict[str, object],
    image: Image.Image,
) -> dict[str, object]:
    """Check a photo of any size at full resolution, tile by tile.

    Shrinking a large photo blurs the traces the network looks for
    (Issue 38), so a photo larger than MAX_SIDE is checked in overlapping
    MAX_SIDE tiles instead. The most suspicious tile gives the score and
    the box; the marked share counts each pixel once. On the laptop's CPU
    this takes about 13 seconds per tile, so a 12-megapixel photo (12
    tiles) takes about 3 minutes.
    """

    rgb = image.convert("RGB")
    width, height = rgb.size
    tile_width, tile_height = min(MAX_SIDE, width), min(MAX_SIDE, height)

    marked = np.zeros((height, width), dtype=bool)
    best = None
    peak = None
    flagged = 0
    tiles = 0

    for top in tile_starts(height, tile_height):
        for left in tile_starts(width, tile_width):
            result = score_image(
                networks,
                rgb.crop((left, top, left + tile_width, top + tile_height)),
            )
            tiles += 1
            flagged += int(result["suspected"])

            marked[top : top + tile_height, left : left + tile_width] |= result["mask"] >= MASK_LEVEL

            if best is None or result["score"] > best[0]["score"]:
                best = (result, left, top)

            strongest = float(result["mask"].max())

            if peak is None or strongest > peak[0]:
                peak = (strongest, result["peak"][0] + left, result["peak"][1] + top)

    result, left, top = best
    box = result["box"]

    return {
        "score": result["score"],
        "suspected": result["score"] >= FLAG_LEVEL,
        "flag_level": FLAG_LEVEL,
        "mask_share": round(float(marked.mean()), 6),
        "box": (
            [box[0] + left, box[1] + top, box[2] + left, box[3] + top]
            if box
            else None
        ),
        "peak": [peak[1], peak[2]],
        "mask": None,
        "scale": 1.0,
        "shrunk": False,
        "tiles": tiles,
        "tiles_flagged": flagged,
    }


def process_pscc_checks(
    record_directory: Path,
    source_root: Path | None = None,
    scorer=None,
    redo: bool = False,
) -> dict[str, object]:
    """Add PSCC-Net's check to every photo record that does not have it yet."""

    from src.ingestion.images.jpeg_structure import JPEG_FORMATS
    from src.ingestion.images.photo_describer import find_record_paths, load_source_root
    from src.ingestion.images.photo_reader import calculate_sha256

    if source_root is None:
        source_root = load_source_root(record_directory)

    if scorer is None:
        networks = load_networks()
        scorer = lambda image: score_tiled(networks, image)

    started = time.perf_counter()
    counts = {"JPEG": {"photos": 0, "flagged": 0}, "other": {"photos": 0, "flagged": 0}}
    flagged = []
    failures = []
    checked = 0
    skipped = 0

    for record_path in find_record_paths(record_directory):
        record = json.loads(record_path.read_text(encoding="utf-8"))

        if not (isinstance(record.get("sha256"), str) and isinstance(record.get("relative_path"), str)):
            continue

        relative_path = record["relative_path"]
        check = record.get("pscc_check")

        if redo or not (isinstance(check, dict) and check.get("sha256") == record["sha256"]):
            try:
                file_path = source_root / relative_path

                if calculate_sha256(file_path) != record["sha256"]:
                    raise ValueError(f"Photo has changed since metadata extraction: {relative_path}")

                photo_started = time.perf_counter()

                with Image.open(file_path) as image:
                    image.load()
                    result = scorer(image)

            except (ValueError, OSError) as error:
                failures.append({"relative_path": relative_path, "error": str(error)})
                print(f"FAILED: {relative_path}: {error}")
                continue

            check = {
                "detector": "PSCC-Net",
                "score": result["score"],
                "suspected": bool(result["suspected"]),
                "flag_level": result["flag_level"],
                "box": result["box"],
                "peak": result["peak"],
                "mask_share": result["mask_share"],
                "tiles": result.get("tiles", 1),
                "tiles_flagged": result.get("tiles_flagged", int(result["suspected"])),
                "jpeg": record.get("image_format") in JPEG_FORMATS,
                "sha256": record["sha256"],
                "seconds": round(time.perf_counter() - photo_started, 1),
            }

            # Re-read so fields another stage saved meanwhile are kept.
            current = json.loads(record_path.read_text(encoding="utf-8"))
            current["pscc_check"] = check
            record_path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
            checked += 1

            print(f"  {checked} checked ({check['seconds']} s, {check['tiles']} tiles)", flush=True)

        else:
            skipped += 1

        family = "JPEG" if check["jpeg"] else "other"
        counts[family]["photos"] += 1

        if check["suspected"]:
            counts[family]["flagged"] += 1
            flagged.append(
                {
                    "relative_path": relative_path,
                    "format_family": family,
                    "score": check["score"],
                    "tiles_flagged": check["tiles_flagged"],
                    "tiles": check["tiles"],
                    "box": check["box"],
                }
            )

    return {
        "checked": checked,
        "skipped": skipped,
        "flag_level": FLAG_LEVEL,
        "by_format": counts,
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
    print("PSCC-NET SPLICE CHECK SUMMARY")
    print("=" * 80)
    print(f"Checked now:     {summary['checked']}")
    print(f"Already checked: {summary['skipped']}")
    print(f"Failed files:    {summary['failed_files']}")
    print(f"Rule:            edited when the probability is {summary['flag_level']} or more")
    print(f"Time:            {summary['minutes']} min")
    print()
    print("By format (non-JPEG flags are weaker; Experiment 29):")

    for family, result in summary["by_format"].items():
        print(f"  {family:<6} {result['photos']:>3} photos, flagged {result['flagged']}")

    print()
    print(f"Flagged: {len(summary['flagged'])}")

    for item in summary["flagged"]:
        print(
            f"  {item['relative_path']}  [{item['format_family']}]  score {item['score']}  "
            f"tiles flagged {item['tiles_flagged']}/{item['tiles']}  box {item['box']}"
        )


def main() -> None:
    """Download the weights, check one photo, or check the photo collection."""

    parser = argparse.ArgumentParser(
        description="Splice check with the pre-trained PSCC-Net, offline.",
    )

    parser.add_argument("step", choices=["download", "check", "collection"])
    parser.add_argument("photo", nargs="?", type=Path)
    parser.add_argument("--directory", type=Path, default=MODEL_DIRECTORY)
    parser.add_argument("--record-directory", type=Path, default=None)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--redo", action="store_true", help="Check photos again even if already checked.")
    parser.add_argument(
        "--shrink",
        action="store_true",
        help="Shrink a large photo instead of checking it in full-resolution tiles (faster, unreliable).",
    )

    arguments = parser.parse_args()

    if arguments.step == "download":
        for path in download_weights(arguments.directory):
            print(f"OK  {path}")

        return

    if arguments.step == "collection":
        from src.ingestion.images.photo_reader import DEFAULT_OUTPUT_DIRECTORY

        networks = load_networks(arguments.directory)

        print_summary(
            process_pscc_checks(
                arguments.record_directory or DEFAULT_OUTPUT_DIRECTORY,
                source_root=arguments.source_root,
                scorer=lambda image: score_tiled(networks, image),
                redo=arguments.redo,
            )
        )

        return

    if arguments.photo is None:
        parser.error("check needs a photo")

    networks = load_networks(arguments.directory)

    with Image.open(arguments.photo) as image:
        if arguments.shrink:
            result = score_image(networks, image)
        else:
            result = score_tiled(networks, image)

    verdict = "suspected" if result["suspected"] else "not flagged"

    if not arguments.shrink:
        print(f"{result['tiles_flagged']} of {result['tiles']} full-resolution tiles flagged")

    print(
        f"{arguments.photo.name}: probability edited {result['score']:.4f} "
        f"({verdict} at {FLAG_LEVEL}); marked share {result['mask_share']:.1%}; "
        f"box {result['box']}"
    )

    if result["shrunk"]:
        print(
            f"Warning: the photo was shrunk to {MAX_SIDE} pixels to be checked, "
            "which can change the result; treat it as unreliable (Issue 38)."
        )


if __name__ == "__main__":
    main()
