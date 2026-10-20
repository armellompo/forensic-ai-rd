"""Identify the individual camera that took a photo from its sensor noise.

Every image sensor has tiny, fixed differences in how its pixels respond
to light (Photo-Response Non-Uniformity, PRNU). They leave a faint
pattern in every photo the sensor takes, unique to the unit, not just
the model. Averaging the noise of many photos from one camera gives its
fingerprint; a photo is matched by correlating its noise with it.

Method after Lukas, Fridrich and Goljan (2006) and Goljan et al. (2009),
following the steps of the Politecnico di Milano reference code
(polimi-ispl/prnu-python):

1. noise residual: wavelet denoising (db4, 4 levels, adaptive Wiener on
   the detail bands) keeps the noise and drops the scene;
2. fingerprint: K = sum(W_i * I_i) / sum(I_i^2) over flat photos;
3. both cleaned of patterns shared by every unit of a model (row and
   column means on each 2x2 colour-filter lattice, then a Wiener filter
   in the frequency domain);
4. match: Peak-to-Correlation Energy (PCE) of the cross-correlation;
   PCE above 60 is the usual threshold for "same camera".

Photos are used as their pixels are stored (no EXIF rotation), because
the pattern belongs to the sensor's own orientation.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pywt
from PIL import Image
from scipy.ndimage import uniform_filter


WAVELET = "db4"
WAVELET_LEVELS = 4
WAVELET_SIGMA = 5.0
WIENER_WINDOWS = (3, 5, 7, 9)

DEFAULT_CROP = 1024

# Goljan et al.: PCE above about 60 means the photo came from the camera.
MATCH_PCE = 60.0

PCE_NEIGHBOURHOOD_RADIUS = 2


def to_gray(
    rgb: np.ndarray,
) -> np.ndarray:
    """Luminance as float32, from an RGB array."""

    rgb = rgb.astype(np.float32)

    return (
        0.299 * rgb[..., 0]
        + 0.587 * rgb[..., 1]
        + 0.114 * rgb[..., 2]
    ).astype(np.float32)


def load_gray(
    file_path: Path,
) -> np.ndarray:
    """Read a photo's stored pixels as luminance, without EXIF rotation."""

    with Image.open(file_path) as image:
        return to_gray(
            np.asarray(image.convert("RGB"))
        )


def wiener_adaptive(
    coefficients: np.ndarray,
    noise_variance: float,
) -> np.ndarray:
    """Noise part of wavelet coefficients, by locally adaptive Wiener filtering."""

    energy = coefficients ** 2

    local_variance = np.min(
        [
            np.maximum(
                uniform_filter(energy, size, mode="constant") - noise_variance,
                0,
            )
            for size in WIENER_WINDOWS
        ],
        axis=0,
    )

    return coefficients * noise_variance / (local_variance + noise_variance)


def wavelet_noise(
    gray: np.ndarray,
    levels: int = WAVELET_LEVELS,
    sigma: float = WAVELET_SIGMA,
) -> np.ndarray:
    """Noise residual of an image by wavelet denoising (step 1)."""

    coefficients = pywt.wavedec2(
        gray,
        WAVELET,
        level=levels,
    )

    noise_variance = sigma ** 2

    # The coarse approximation is scene content, never noise.
    coefficients[0] = np.zeros_like(coefficients[0])

    for level in range(1, len(coefficients)):
        coefficients[level] = tuple(
            wiener_adaptive(band, noise_variance)
            for band in coefficients[level]
        )

    noise = pywt.waverec2(
        coefficients,
        WAVELET,
    )

    return noise[: gray.shape[0], : gray.shape[1]].astype(np.float32)


def zero_mean_total(
    pattern: np.ndarray,
) -> np.ndarray:
    """Remove row and column means on each 2x2 colour-filter lattice.

    These shared row/column artefacts appear in every unit of a model
    and would make two phones of the same model look alike.
    """

    cleaned = pattern.astype(np.float32).copy()

    for row_start in (0, 1):
        for column_start in (0, 1):
            lattice = cleaned[row_start::2, column_start::2]
            lattice -= lattice.mean()
            lattice -= lattice.mean(axis=1, keepdims=True)
            lattice -= lattice.mean(axis=0, keepdims=True)
            cleaned[row_start::2, column_start::2] = lattice

    return cleaned


def wiener_dft(
    pattern: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Flatten periodic peaks in the frequency domain (shared artefacts)."""

    height, width = pattern.shape
    spectrum = np.fft.fft2(pattern)
    magnitude = np.abs(spectrum / np.sqrt(height * width))

    filtered_magnitude = wiener_adaptive(
        magnitude,
        sigma ** 2,
    )

    safe_magnitude = np.where(
        magnitude == 0,
        1,
        magnitude,
    )

    filtered_magnitude = np.where(
        magnitude == 0,
        0,
        filtered_magnitude,
    )

    return np.real(
        np.fft.ifft2(spectrum * filtered_magnitude / safe_magnitude)
    ).astype(np.float32)


def clean_pattern(
    pattern: np.ndarray,
) -> np.ndarray:
    """Steps 3: zero-mean lattices, then frequency-domain Wiener filter."""

    cleaned = zero_mean_total(
        pattern
    )

    return wiener_dft(
        cleaned,
        float(cleaned.std(ddof=1)),
    )


def noise_residual(
    gray: np.ndarray,
) -> np.ndarray:
    """The cleaned noise residual of one photo, ready for matching."""

    return clean_pattern(
        wavelet_noise(gray)
    )


def estimate_fingerprint(
    grays: list[np.ndarray],
) -> np.ndarray:
    """A camera's PRNU fingerprint from aligned photos of one size (step 2)."""

    weighted_noise = np.zeros(grays[0].shape, dtype=np.float64)
    energy = np.zeros(grays[0].shape, dtype=np.float64)

    for gray in grays:
        weighted_noise += wavelet_noise(gray) * gray
        energy += gray.astype(np.float64) ** 2

    return clean_pattern(
        (weighted_noise / (energy + 1)).astype(np.float32)
    )


def pce(
    signal: np.ndarray,
    reference: np.ndarray,
    radius: int = PCE_NEIGHBOURHOOD_RADIUS,
) -> float:
    """Peak-to-Correlation Energy of the 2D cross-correlation (step 4)."""

    signal = signal - signal.mean()
    reference = reference - reference.mean()

    correlation = np.real(
        np.fft.ifft2(
            np.fft.fft2(signal) * np.conj(np.fft.fft2(reference))
        )
    )

    peak_index = np.unravel_index(
        np.argmax(correlation),
        correlation.shape,
    )
    peak = float(correlation[peak_index])

    # Centre the peak, then leave out its neighbourhood from the energy.
    centred = np.roll(
        correlation,
        (
            correlation.shape[0] // 2 - peak_index[0],
            correlation.shape[1] // 2 - peak_index[1],
        ),
        axis=(0, 1),
    )

    middle_y = correlation.shape[0] // 2
    middle_x = correlation.shape[1] // 2

    centred[
        middle_y - radius:middle_y + radius + 1,
        middle_x - radius:middle_x + radius + 1,
    ] = 0

    energy = float(
        np.mean(centred ** 2)
    )

    return float(
        np.sign(peak) * peak ** 2 / max(energy, 1e-12)
    )


def score_against(
    gray: np.ndarray,
    pattern: np.ndarray,
) -> float:
    """PCE of a photo's residual against a fingerprint of the same size."""

    return pce(
        noise_residual(gray),
        gray * pattern,
    )


def center_crop(
    image: np.ndarray,
    size: int,
) -> np.ndarray:
    """The central size x size block of an image."""

    height, width = image.shape[:2]
    size = min(size, height, width)

    row = (height - size) // 2
    column = (width - size) // 2

    return image[row:row + size, column:column + size]


def same_aspect(
    shape: tuple[int, int],
    other: tuple[int, int],
    tolerance: float = 0.01,
) -> bool:
    """Whether two image shapes have the same width-to-height ratio."""

    return abs(shape[0] / shape[1] - other[0] / other[1]) <= tolerance * other[0] / other[1]


def align_to_source(
    gray: np.ndarray,
    source_shape: tuple[int, int],
) -> np.ndarray:
    """Scale a resized copy (e.g. sent through an app) back to sensor size."""

    source_shape = tuple(source_shape)

    if gray.shape == source_shape:
        return gray

    image = Image.fromarray(
        gray.astype(np.float32),
        mode="F",
    ).resize(
        (source_shape[1], source_shape[0]),
        Image.Resampling.BICUBIC,
    )

    return np.asarray(
        image,
        dtype=np.float32,
    )


def orientation_candidates(
    gray: np.ndarray,
    source_shape: tuple[int, int],
):
    """The photo in each rotation whose shape fits the sensor."""

    source_shape = tuple(source_shape)

    for quarter_turns in range(4):
        rotated = np.rot90(
            gray,
            quarter_turns,
        )

        if rotated.shape == source_shape or same_aspect(rotated.shape, source_shape):
            yield np.ascontiguousarray(
                align_to_source(
                    rotated,
                    source_shape,
                )
            )


def build_fingerprint(
    file_paths: list[Path],
    crop: int = DEFAULT_CROP,
) -> dict[str, object]:
    """Fingerprint from flat photos, using those in the most common shape."""

    grays = [
        load_gray(path)
        for path in file_paths
    ]

    source_shape = Counter(
        gray.shape
        for gray in grays
    ).most_common(1)[0][0]

    usable = [
        gray
        for gray in grays
        if gray.shape == source_shape
    ]

    crop = min(
        crop,
        *source_shape,
    )

    return {
        "pattern": estimate_fingerprint(
            [
                center_crop(gray, crop)
                for gray in usable
            ]
        ),
        "source_shape": list(source_shape),
        "crop": crop,
        "photos_used": len(usable),
        "photos_skipped": len(grays) - len(usable),
    }


def score_photo(
    file_path: Path,
    fingerprint: dict[str, object],
) -> float:
    """Best PCE of a photo against a fingerprint over the fitting rotations."""

    gray = load_gray(
        file_path
    )

    scores = [
        score_against(
            center_crop(candidate, fingerprint["crop"]),
            fingerprint["pattern"],
        )
        for candidate in orientation_candidates(
            gray,
            fingerprint["source_shape"],
        )
    ]

    return max(
        scores,
        default=float("-inf"),
    )


def score_photo_many(
    file_path: Path,
    fingerprints: dict[str, dict[str, object]],
) -> dict[str, float]:
    """Best PCE of one photo against each of several fingerprints.

    The photo's residual is computed once per orientation and size, not
    once per fingerprint, since that is the slow step.
    """

    gray = load_gray(
        file_path
    )

    residuals = {}
    scores = {}

    for name, fingerprint in fingerprints.items():
        source_shape = tuple(fingerprint["source_shape"])
        crop = fingerprint["crop"]
        best = float("-inf")

        for quarter_turns in range(4):
            rotated = np.rot90(
                gray,
                quarter_turns,
            )

            if not (
                rotated.shape == source_shape
                or same_aspect(rotated.shape, source_shape)
            ):
                continue

            key = (source_shape, crop, quarter_turns)

            if key not in residuals:
                candidate = center_crop(
                    np.ascontiguousarray(
                        align_to_source(rotated, source_shape)
                    ),
                    crop,
                )

                residuals[key] = (
                    candidate,
                    noise_residual(candidate),
                )

            candidate, residual = residuals[key]

            best = max(
                best,
                pce(
                    residual,
                    candidate * fingerprint["pattern"],
                ),
            )

        scores[name] = best

    return scores


def save_fingerprint(
    fingerprint: dict[str, object],
    file_path: Path,
) -> None:
    """Save a fingerprint and its settings to an .npz file."""

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        file_path,
        pattern=fingerprint["pattern"],
        source_shape=np.array(fingerprint["source_shape"]),
        crop=np.array(fingerprint["crop"]),
        photos_used=np.array(fingerprint["photos_used"]),
        photos_skipped=np.array(fingerprint["photos_skipped"]),
    )


def load_fingerprint(
    file_path: Path,
) -> dict[str, object]:
    """Load a fingerprint saved by save_fingerprint."""

    with np.load(file_path) as data:
        return {
            "pattern": data["pattern"],
            "source_shape": data["source_shape"].tolist(),
            "crop": int(data["crop"]),
            "photos_used": int(data["photos_used"]),
            "photos_skipped": int(data["photos_skipped"]),
        }
