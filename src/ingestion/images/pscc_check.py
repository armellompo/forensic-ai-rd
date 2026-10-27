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
at 1,024 pixels on this laptop's CPU, so larger photos are shrunk to
MAX_SIDE pixels first. Shrinking blurs the traces the network looks for
and made its result on a large photo depend on the resizing filter
(Issue 38), so shrunk results are marked and should not be relied on.

Like every check here, a flag is a lead for a person to verify.

Examples:
    python -m src.ingestion.images.pscc_check download
    python -m src.ingestion.images.pscc_check check photo.jpg
"""

import argparse
import hashlib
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

# Larger photos are shrunk to this longest side before scoring.
MAX_SIDE = 1024

# The authors' decision rule: edited when the probability is 0.5 or more.
FLAG_LEVEL = 0.5

# A pixel counts as marked when the mask reaches this value.
MASK_LEVEL = 0.5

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


def main() -> None:
    """Download the weights, or check one photo."""

    parser = argparse.ArgumentParser(
        description="Splice check with the pre-trained PSCC-Net, offline.",
    )

    parser.add_argument("step", choices=["download", "check"])
    parser.add_argument("photo", nargs="?", type=Path)
    parser.add_argument("--directory", type=Path, default=MODEL_DIRECTORY)

    arguments = parser.parse_args()

    if arguments.step == "download":
        for path in download_weights(arguments.directory):
            print(f"OK  {path}")

        return

    if arguments.photo is None:
        parser.error("check needs a photo")

    networks = load_networks(arguments.directory)

    with Image.open(arguments.photo) as image:
        result = score_image(networks, image)

    verdict = "suspected" if result["suspected"] else "not flagged"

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
