"""A small neural network trained to spot pasted-in regions (splicing).

The network looks at 64 x 64 pixel pieces of a photo's brightness and
gives each a probability that it holds pixels pasted in from another
photo. Its first layer is fixed: three high-pass filters from
steganalysis (the SRM filters used by Rao and Ni, 2016, and Zhou et
al., 2018) that remove most of what the photo shows and keep the
compression and noise traces where a splice differs. The layers after
it are learned (see src/evaluation/splice_training.py).

A photo is scored by sliding the window over it: its score is the
highest piece's probability, and that piece is where to look. Photos
are never shrunk, since shrinking erases the traces.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn


METHOD = "trained CNN on SRM high-pass residuals (after Rao and Ni, 2016)"

PATCH_SIZE = 64
PHOTO_STRIDE = 32
TOP_SCORES = 5
ARCHITECTURE = "srm3-conv32-64-64-128"

# Three 5 x 5 high-pass filters, as in Zhou et al. (2018).
SRM_FILTERS = np.array(
    [
        np.array(
            [
                [0, 0, 0, 0, 0],
                [0, -1, 2, -1, 0],
                [0, 2, -4, 2, 0],
                [0, -1, 2, -1, 0],
                [0, 0, 0, 0, 0],
            ]
        ) / 4,
        np.array(
            [
                [-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1],
            ]
        ) / 12,
        np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, -2, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        ) / 2,
    ],
    dtype=np.float32,
)


def conv_block(
    channels_in: int,
    channels_out: int,
    pool: bool = True,
) -> list[nn.Module]:
    """3 x 3 convolution, normalisation, ReLU and optional 2 x 2 pooling."""

    layers = [
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
    ]

    if pool:
        layers.append(nn.MaxPool2d(2))

    return layers


def build_model() -> nn.Sequential:
    """The network: fixed high-pass filters, then four learned blocks."""

    high_pass = nn.Conv2d(
        1,
        len(SRM_FILTERS),
        5,
        padding=2,
        bias=False,
    )

    with torch.no_grad():
        high_pass.weight.copy_(
            torch.from_numpy(SRM_FILTERS[:, None])
        )

    high_pass.weight.requires_grad_(False)

    return nn.Sequential(
        high_pass,
        *conv_block(len(SRM_FILTERS), 32),
        *conv_block(32, 64),
        *conv_block(64, 64),
        *conv_block(64, 128, pool=False),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 1),
    )


def as_input(
    patches: np.ndarray,
) -> torch.Tensor:
    """uint8 patches (N, 64, 64) as the network's float input (N, 1, 64, 64)."""

    return torch.from_numpy(
        np.ascontiguousarray(patches)
    ).float().div_(255).unsqueeze(1)


def predict_patches(
    model: nn.Module,
    patches: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Probability that each patch holds pasted-in pixels."""

    model.eval()
    outputs = []

    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            logits = model(
                as_input(patches[start : start + batch_size])
            )

            outputs.append(
                torch.sigmoid(logits).squeeze(1).numpy()
            )

    if not outputs:
        return np.zeros(0, dtype=np.float32)

    return np.concatenate(outputs)


def save_model(
    model: nn.Module,
    path: Path,
    info: dict[str, object],
) -> None:
    """Save the learned weights with a description of how they were made."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "architecture": ARCHITECTURE,
            "state_dict": model.state_dict(),
            "info": info,
        },
        path,
    )


def load_model(
    path: Path,
) -> tuple[nn.Sequential, dict[str, object]]:
    """Load saved weights; returns the model and its description."""

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["architecture"] != ARCHITECTURE:
        raise ValueError(
            f"Saved model is {checkpoint['architecture']}, expected {ARCHITECTURE}"
        )

    model = build_model()
    model.load_state_dict(
        checkpoint["state_dict"]
    )
    model.eval()

    return model, checkpoint["info"]


def score_photo(
    model: nn.Module,
    image: Image.Image,
    stride: int = PHOTO_STRIDE,
    level: float | None = None,
) -> dict[str, object]:
    """Slide over the photo; its score is the most suspicious piece's.

    With a level, also counts the pieces at or above it: a real splice
    tends to light up several neighbouring pieces, a false alarm one.
    """

    pixels = np.asarray(
        ImageOps.exif_transpose(image).convert("L"),
        dtype=np.uint8,
    )

    height, width = pixels.shape

    result = {
        "method": METHOD,
        "score": 0.0,
        "peak": [0, 0, 0, 0],
        "windows": 0,
    }

    if height < PATCH_SIZE or width < PATCH_SIZE:
        return result

    windows = np.lib.stride_tricks.sliding_window_view(
        pixels,
        (PATCH_SIZE, PATCH_SIZE),
    )[::stride, ::stride]

    rows, columns = windows.shape[:2]

    probabilities = predict_patches(
        model,
        windows.reshape(-1, PATCH_SIZE, PATCH_SIZE),
    ).reshape(rows, columns)

    row, column = np.unravel_index(
        int(np.argmax(probabilities)),
        probabilities.shape,
    )

    result.update(
        {
            "score": round(float(probabilities.max()), 4),
            "peak": [
                int(column * stride),
                int(row * stride),
                int(column * stride + PATCH_SIZE),
                int(row * stride + PATCH_SIZE),
            ],
            "windows": int(rows * columns),
            "top_scores": [
                round(float(value), 4)
                for value in np.sort(probabilities, axis=None)[::-1][:TOP_SCORES]
            ],
        }
    )

    if level is not None:
        result["windows_above"] = int((probabilities >= level).sum())

    return result
