"""Look for a region pasted in from another photo (splicing).

Two classical checks, each scoring how out of place every part of the
photo looks, then reporting a photo score and the most suspicious spot:

- Grid (after Li, Yuan and Yu, 2009, block artifact grids): a JPEG is
  coded in 8 x 8 pixel blocks, which leave faint edges every 8 pixels.
  A piece cut from another JPEG keeps its own block edges, and unless
  it was pasted at a multiple of 8 pixels they sit off the host photo's
  grid. Each 32 x 32 window is scored by how much stronger its edges
  are at an off-grid position than on the photo's own grid.
- Noise (after Mahdian and Saic, 2009): every camera and every past
  compression leaves its own noise level. The level is estimated in
  each 32 x 32 block from the finest wavelet details, and blocks far
  from the photo's typical level stand out.

Neither needs training. Both struggle where a photo is smooth (sky,
walls) and after strong recompression, which blurs the old grid and
the noise; they are the baseline a trained model has to beat.
"""

from pathlib import Path

import cv2
import numpy as np
import pywt
from PIL import Image, ImageOps


GRID_CELL = 16
GRID_WINDOW_CELLS = 2

NOISE_BLOCK = 32
NOISE_WAVELET = "db8"
NOISE_SMOOTHING = 3

# Median absolute deviation to standard deviation, for normal noise.
MAD_TO_SIGMA = 0.6745


def luminance(
    image: Image.Image,
) -> np.ndarray:
    """Upright greyscale pixels as floats."""

    return np.asarray(
        ImageOps.exif_transpose(image).convert("L"),
        dtype=np.float32,
    )


def edge_excess(
    pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """How much each column boundary's step exceeds its neighbours'.

    Returns the excess E (positive at block edges) and the plain step
    size D; E[:, j] belongs to the boundary right of column j + 1.
    """

    steps = np.abs(np.diff(pixels, axis=1))
    excess = steps[:, 1:-1] - (steps[:, :-2] + steps[:, 2:]) / 2

    return excess, steps[:, 1:-1]


def phase_sums(
    excess: np.ndarray,
    rows: int,
    columns: int,
) -> np.ndarray:
    """Per cell, the edge excess summed at each of the 8 grid positions.

    The position index is (j + 1) mod 8, so position 7 is the boundary
    between pixels 7 and 8: the grid of a JPEG coded from the origin.
    """

    cropped = excess[: rows * GRID_CELL, : columns * GRID_CELL]

    sums = cropped.reshape(
        rows,
        GRID_CELL,
        columns,
        GRID_CELL // 8,
        8,
    ).sum(axis=(1, 3))

    return np.roll(
        sums,
        1,
        axis=2,
    )


def window_total(
    cells: np.ndarray,
    size: int = GRID_WINDOW_CELLS,
) -> np.ndarray:
    """Sum over every size x size group of neighbouring cells."""

    total = cells[: cells.shape[0] - size + 1, : cells.shape[1] - size + 1].copy()

    for row in range(size):
        for column in range(size):
            if row or column:
                total += cells[
                    row : row + total.shape[0],
                    column : column + total.shape[1],
                ]

    return total


def off_grid_score(
    sums: np.ndarray,
    grid: int,
) -> np.ndarray:
    """How far the strongest off-grid position beats the photo's grid."""

    others = np.delete(
        sums,
        grid,
        axis=-1,
    ).max(axis=-1)

    return np.maximum(
        others - sums[..., grid],
        0,
    )


def grid_check(
    image: Image.Image,
) -> dict[str, object]:
    """Score each 32 x 32 window by how off-grid its block edges are."""

    pixels = luminance(image)

    rows = (pixels.shape[0] - 3) // GRID_CELL
    columns = (pixels.shape[1] - 3) // GRID_CELL

    result = {
        "method": "block grid misalignment (Li, Yuan and Yu, 2009)",
        "score": 0.0,
        "peak": [0, 0, 0, 0],
    }

    if rows < GRID_WINDOW_CELLS or columns < GRID_WINDOW_CELLS:
        return result

    excess_x, steps_x = edge_excess(pixels)
    excess_y, steps_y = edge_excess(pixels.T)

    sums_x = phase_sums(excess_x, rows, columns)
    sums_y = phase_sums(excess_y, columns, rows).transpose(1, 0, 2)

    # The photo's own grid: where block edges are strongest overall.
    grid_x = int(np.argmax(sums_x.sum(axis=(0, 1))))
    grid_y = int(np.argmax(sums_y.sum(axis=(0, 1))))

    windows_x = window_total(sums_x)
    windows_y = window_total(sums_y)

    # Scale by the window's average step, so busy areas do not win.
    steps = window_total(
        steps_x[: rows * GRID_CELL, : columns * GRID_CELL]
        .reshape(rows, GRID_CELL, columns, GRID_CELL)
        .mean(axis=(1, 3))
    )

    entries = (GRID_WINDOW_CELLS * GRID_CELL) ** 2 / 8

    scores = (
        off_grid_score(windows_x, grid_x)
        + off_grid_score(windows_y, grid_y)
    ) / entries / (steps / GRID_WINDOW_CELLS**2 + 1.0)

    row, column = np.unravel_index(
        int(np.argmax(scores)),
        scores.shape,
    )

    size = GRID_WINDOW_CELLS * GRID_CELL

    result.update(
        {
            "score": round(float(scores.max()), 4),
            "peak": [
                int(column * GRID_CELL),
                int(row * GRID_CELL),
                int(column * GRID_CELL + size),
                int(row * GRID_CELL + size),
            ],
            "photo_grid": [grid_x, grid_y],
        }
    )

    return result


def noise_check(
    image: Image.Image,
) -> dict[str, object]:
    """Score each 32 x 32 block by how far its noise level is from typical."""

    pixels = luminance(image)

    _, (_, _, details) = pywt.dwt2(
        pixels,
        NOISE_WAVELET,
        mode="periodization",
    )

    side = NOISE_BLOCK // 2
    rows = details.shape[0] // side
    columns = details.shape[1] // side

    result = {
        "method": "wavelet noise level (Mahdian and Saic, 2009)",
        "score": 0.0,
        "peak": [0, 0, 0, 0],
    }

    if rows < NOISE_SMOOTHING or columns < NOISE_SMOOTHING:
        return result

    blocks = np.abs(
        details[: rows * side, : columns * side]
    ).reshape(rows, side, columns, side)

    sigma = np.median(blocks, axis=(1, 3)) / MAD_TO_SIGMA
    level = np.log(sigma + 0.1)

    typical = np.median(level)
    spread = 1.4826 * np.median(np.abs(level - typical))

    if spread == 0:
        return result

    distance = cv2.blur(
        (np.abs(level - typical) / spread).astype(np.float32),
        (NOISE_SMOOTHING, NOISE_SMOOTHING),
        borderType=cv2.BORDER_REFLECT,
    )

    row, column = np.unravel_index(
        int(np.argmax(distance)),
        distance.shape,
    )

    result.update(
        {
            "score": round(float(distance.max()), 4),
            "peak": [
                int(column * NOISE_BLOCK),
                int(row * NOISE_BLOCK),
                int((column + 1) * NOISE_BLOCK),
                int((row + 1) * NOISE_BLOCK),
            ],
        }
    )

    return result


def detect_splicing(
    image: Image.Image,
) -> dict[str, dict[str, object]]:
    """Both splice checks on one photo."""

    return {
        "grid": grid_check(image),
        "noise": noise_check(image),
    }


def analyze_photo_splicing(
    file_path: Path,
) -> dict[str, dict[str, object]]:
    """Run both splice checks on one photo file."""

    with Image.open(file_path) as image:
        image.load()

        return detect_splicing(
            image
        )
