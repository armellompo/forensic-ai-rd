"""Find a pasted region by where the camera's sensor fingerprint is missing.

Every photo a camera takes carries that unit's PRNU fingerprint
(camera_fingerprint). A region pasted in from another photo does not carry
it at that place, so the correlation between the photo's noise and the
expected fingerprint drops to about zero there (Lukas, Fridrich and Goljan,
2006; Chen, Fridrich, Goljan and Lukas, 2008). Unlike a learned detector,
this measures the camera itself, so it cannot learn habits of compression
or file format (Experiments 31 to 34).

It needs the camera's fingerprint, so it applies when the phone is known
and other photos from it are available, and only where the fingerprint
was estimated (its central crop).

The photo's noise is correlated with the expected fingerprint in
overlapping blocks. Each block's correlation is divided by the photo's
own median block correlation, so a block that carries the fingerprint
scores about 1 and a pasted one about 0. Blocks that are too dark or too
bright carry little fingerprint and are left out. The photo's score is the
largest average drop over AREA x AREA neighbouring blocks, and that area
is where the check points.

Like every check here, a flag is a lead for a person to verify.
"""

import numpy as np

from src.ingestion.images.camera_fingerprint import (
    MATCH_PCE,
    center_crop,
    noise_residual,
    pce,
)


BLOCK = 128
STEP = 64

# 2 x 2 blocks at a step of 64 cover 192 x 192 pixels.
AREA = 2

# Mean brightness outside this range: too little fingerprint to judge.
DARK = 30
BRIGHT = 235


def orient(
    gray: np.ndarray,
    fingerprint: dict[str, object],
) -> dict[str, object]:
    """The rotation of the stored pixels that matches the sensor best.

    Returns the quarter turns, the central crop in that rotation, its noise
    residual (reused by the block check) and the crop's PCE.
    """

    best = None

    for quarter_turns in range(4):
        rotated = np.rot90(gray, quarter_turns)

        if rotated.shape != tuple(fingerprint["source_shape"]):
            continue

        crop = np.ascontiguousarray(center_crop(rotated, fingerprint["crop"]))
        residual = noise_residual(crop)
        score = pce(residual, crop * fingerprint["pattern"])

        if best is None or score > best["pce"]:
            best = {"quarter_turns": quarter_turns, "crop": crop, "residual": residual, "pce": score}

    return best


def block_correlations(
    crop: np.ndarray,
    residual: np.ndarray,
    pattern: np.ndarray,
    block: int = BLOCK,
    step: int = STEP,
) -> dict[str, np.ndarray]:
    """Each block's correlation with the fingerprint, relative to the photo's median."""

    expected = crop * pattern
    rows = (crop.shape[0] - block) // step + 1
    columns = (crop.shape[1] - block) // step + 1

    correlation = np.zeros((rows, columns), dtype=np.float32)
    usable = np.zeros((rows, columns), dtype=bool)

    for row in range(rows):
        for column in range(columns):
            window = (slice(row * step, row * step + block), slice(column * step, column * step + block))
            noise = residual[window] - residual[window].mean()
            signal = expected[window] - expected[window].mean()
            energy = np.sqrt((noise ** 2).sum() * (signal ** 2).sum())

            correlation[row, column] = (noise * signal).sum() / energy if energy else 0.0
            usable[row, column] = DARK <= crop[window].mean() <= BRIGHT

    median = float(np.median(correlation[usable])) if usable.any() else 0.0

    return {
        "correlation": correlation,
        "relative": correlation / median if median > 0 else np.zeros_like(correlation),
        "usable": usable,
        "median": median,
    }


def largest_gap(
    relative: np.ndarray,
    usable: np.ndarray,
    area: int = AREA,
) -> tuple[float, tuple[int, int] | None]:
    """The largest mean drop (1 - relative) over area x area usable blocks, and where."""

    best, where = 0.0, None

    for row in range(relative.shape[0] - area + 1):
        for column in range(relative.shape[1] - area + 1):
            if not usable[row:row + area, column:column + area].all():
                continue

            gap = float(np.mean(1 - relative[row:row + area, column:column + area]))

            if where is None or gap > best:
                best, where = gap, (row, column)

    return best, where


def check_crop(
    crop: np.ndarray,
    residual: np.ndarray,
    pattern: np.ndarray,
) -> dict[str, object]:
    """The fingerprint check on a crop aligned with the fingerprint."""

    blocks = block_correlations(crop, residual, pattern)
    score, where = largest_gap(blocks["relative"], blocks["usable"])

    box = None

    if where:
        top, left = where[0] * STEP, where[1] * STEP
        span = (AREA - 1) * STEP + BLOCK
        box = [left, top, left + span, top + span]

    return {
        "score": round(score, 4),
        "box": box,
        "median_correlation": round(blocks["median"], 5),
        "usable_share": round(float(blocks["usable"].mean()), 4),
        "relative": blocks["relative"],
        "usable": blocks["usable"],
    }


def check_photo(
    gray: np.ndarray,
    fingerprint: dict[str, object],
) -> dict[str, object]:
    """Check a photo against its camera's fingerprint; box in the crop's pixels.

    The check only means something when the photo as a whole matches the
    camera (PCE of MATCH_PCE or more); otherwise it says so.
    """

    oriented = orient(gray, fingerprint)

    if oriented is None:
        return {"applicable": False, "reason": "the photo's size does not fit the camera's sensor"}

    if oriented["pce"] < MATCH_PCE:
        return {
            "applicable": False,
            "reason": f"the photo does not match the camera's fingerprint (PCE {oriented['pce']:.0f})",
            "pce": round(oriented["pce"], 1),
        }

    return {
        "applicable": True,
        "pce": round(oriented["pce"], 1),
        "quarter_turns": oriented["quarter_turns"],
        **check_crop(oriented["crop"], oriented["residual"], fingerprint["pattern"]),
    }
