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

A second version (Experiment 36) adds what Chen et al. call a correlation
predictor. Textured and darker areas of an untouched photo show the
fingerprint only faintly, and the first version read them as missing
(Experiment 35). The predictor learns, from untouched photos of the same
camera, how strong the correlation should be in a block given its
brightness, texture and flatness. Each block is then judged by how much
likelier its correlation is if the fingerprint is missing than if it is
present, and a block where the fingerprint could not show anyway is not
judged at all.

Like every check here, a flag is a lead for a person to verify.
"""

import numpy as np
from scipy.ndimage import uniform_filter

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

# The predictor's block features (Chen et al., 2008): near saturation the
# fingerprint fades, and a pixel counts as flat when its 3 x 3 spread is
# below this share of its brightness.
SATURATION = 250
ATTENUATION = 6.0
FLAT_SHARE = 0.03

# A block is judged only where the predicted correlation is at least this
# many times what a missing fingerprint gives by chance.
DECIDABLE = 2.0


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


def block_features(
    crop: np.ndarray,
    block: int = BLOCK,
    step: int = STEP,
) -> np.ndarray:
    """Brightness, texture and flatness of each block, each from 0 to 1."""

    crop = crop.astype(np.float32)
    intensity = np.where(
        crop < SATURATION,
        crop / SATURATION,
        np.exp(-((crop - SATURATION) ** 2) / ATTENUATION),
    )
    local_mean = uniform_filter(crop, 3)
    high_pass = crop - local_mean
    texture = 1 / (1 + uniform_filter(high_pass ** 2, 3))
    spread = np.sqrt(np.maximum(uniform_filter(crop ** 2, 3) - local_mean ** 2, 0))
    flat = (spread < FLAT_SHARE * np.maximum(local_mean, 1)).astype(np.float32)

    rows = (crop.shape[0] - block) // step + 1
    columns = (crop.shape[1] - block) // step + 1
    features = np.zeros((rows, columns, 3), dtype=np.float32)

    for row in range(rows):
        for column in range(columns):
            window = (slice(row * step, row * step + block), slice(column * step, column * step + block))
            features[row, column] = (intensity[window].mean(), texture[window].mean(), flat[window].mean())

    return features


def expand(
    features: np.ndarray,
) -> np.ndarray:
    """Second-order terms of the three features, for a linear fit."""

    flat = features.reshape(-1, 3).astype(np.float64)
    i, t, f = flat[:, 0], flat[:, 1], flat[:, 2]

    return np.stack([np.ones_like(i), i, t, f, i * i, t * t, f * f, i * t, i * f, t * f], axis=1)


def fit_predictor(
    features: list[np.ndarray],
    correlations: list[np.ndarray],
    usable: list[np.ndarray],
    null_sigma: float,
) -> dict[str, object]:
    """Least-squares predictor of a block's correlation, from untouched photos of one camera.

    null_sigma is the spread of correlations when the fingerprint is
    missing (the photo against another camera's fingerprint).
    """

    design = np.concatenate([expand(f)[u.ravel()] for f, u in zip(features, usable)])
    target = np.concatenate([c.ravel()[u.ravel()] for c, u in zip(correlations, usable)])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ coefficients

    return {
        "coefficients": coefficients.tolist(),
        "sigma": float(residuals.std()),
        "null_sigma": float(null_sigma),
        "blocks": int(target.size),
    }


def predict(
    features: np.ndarray,
    predictor: dict[str, object],
) -> np.ndarray:
    """The correlation each block should show if the fingerprint is there."""

    return (expand(features) @ np.array(predictor["coefficients"])).reshape(features.shape[:2])


def missing_evidence(
    correlation: np.ndarray,
    predicted: np.ndarray,
    usable: np.ndarray,
    predictor: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Log-likelihood ratio per block, fingerprint missing against present, and which blocks count.

    Missing: the correlation is about 0, with the spread null_sigma.
    Present: it is about the predicted value, with the predictor's spread.
    """

    null_sigma, sigma = predictor["null_sigma"], predictor["sigma"]
    decidable = usable & (predicted >= DECIDABLE * null_sigma)
    missing = -(correlation ** 2) / (2 * null_sigma ** 2) - np.log(null_sigma)
    present = -((correlation - predicted) ** 2) / (2 * sigma ** 2) - np.log(sigma)

    return (missing - present).astype(np.float32), decidable


def largest_evidence(
    evidence: np.ndarray,
    decidable: np.ndarray,
    area: int = AREA,
) -> tuple[float, tuple[int, int] | None]:
    """The largest summed evidence over area x area decidable blocks, and where."""

    best, where = 0.0, None

    for row in range(evidence.shape[0] - area + 1):
        for column in range(evidence.shape[1] - area + 1):
            if not decidable[row:row + area, column:column + area].all():
                continue

            total = float(evidence[row:row + area, column:column + area].sum())

            if where is None or total > best:
                best, where = total, (row, column)

    return best, where


def area_box(
    where: tuple[int, int] | None,
) -> list[int] | None:
    """The pixel box of an area of blocks."""

    if where is None:
        return None

    top, left = where[0] * STEP, where[1] * STEP
    span = (AREA - 1) * STEP + BLOCK

    return [left, top, left + span, top + span]


def check_predicted(
    crop: np.ndarray,
    residual: np.ndarray,
    pattern: np.ndarray,
    predictor: dict[str, object],
) -> dict[str, object]:
    """The second version: blocks judged against their predicted correlation."""

    blocks = block_correlations(crop, residual, pattern)
    evidence, decidable = missing_evidence(blocks["correlation"], predict(block_features(crop), predictor), blocks["usable"], predictor)
    score, where = largest_evidence(evidence, decidable)

    return {
        "score": round(score, 3),
        "box": area_box(where),
        "decidable_share": round(float(decidable.mean()), 4),
        "evidence": evidence,
        "decidable": decidable,
    }


def check_photo(
    gray: np.ndarray,
    fingerprint: dict[str, object],
    predictor: dict[str, object] | None = None,
) -> dict[str, object]:
    """Check a photo against its camera's fingerprint; box in the crop's pixels.

    The check only means something when the photo as a whole matches the
    camera (PCE of MATCH_PCE or more); otherwise it says so. With a
    predictor for this camera, the second version is used.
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

    matched = {"applicable": True, "pce": round(oriented["pce"], 1), "quarter_turns": oriented["quarter_turns"]}
    first = check_crop(oriented["crop"], oriented["residual"], fingerprint["pattern"])

    if predictor is None:
        return {**matched, **first}

    return {
        **matched,
        **check_predicted(oriented["crop"], oriented["residual"], fingerprint["pattern"], predictor),
        "first_version": {"score": first["score"], "box": first["box"]},
    }
