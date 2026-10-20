import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

PYWT_AVAILABLE = importlib.util.find_spec("pywt") is not None

if PYWT_AVAILABLE:
    from src.ingestion.images.camera_fingerprint import (
        MATCH_PCE,
        align_to_source,
        build_fingerprint,
        center_crop,
        estimate_fingerprint,
        noise_residual,
        pce,
        score_against,
        score_photo,
        score_photo_many,
    )


SHAPE = (256, 256)


class SimulatedCamera:
    """A camera whose sensor multiplies light by (1 + K), K fixed per unit."""

    def __init__(
        self,
        seed,
    ):
        self.rng = np.random.default_rng(seed)
        self.pattern = self.rng.normal(0, 0.03, SHAPE)

    def shoot(
        self,
        scene,
    ):
        noisy = scene * (1 + self.pattern) + self.rng.normal(0, 2, SHAPE)

        return np.clip(noisy, 0, 255).astype(np.uint8).astype(np.float32)

    def flat(
        self,
    ):
        return self.shoot(
            np.full(SHAPE, 150.0) + np.linspace(0, 20, SHAPE[1])[None, :]
        )

    def scene(
        self,
        seed,
    ):
        texture = gaussian_filter(
            np.random.default_rng(seed).normal(0, 1, SHAPE),
            4,
        )

        return self.shoot(
            np.clip(130 + 600 * texture, 20, 235)
        )


def correlation(
    first,
    second,
):
    first = first - first.mean()
    second = second - second.mean()

    return float(
        (first * second).sum()
        / np.sqrt((first ** 2).sum() * (second ** 2).sum())
    )


@unittest.skipUnless(
    PYWT_AVAILABLE,
    "PyWavelets is not installed",
)
class TestCameraFingerprint(
    unittest.TestCase
):

    @classmethod
    def setUpClass(
        cls,
    ):
        cls.camera_a = SimulatedCamera(1)
        cls.camera_b = SimulatedCamera(2)

        cls.fingerprint_a = estimate_fingerprint(
            [cls.camera_a.flat() for _ in range(20)]
        )
        cls.fingerprint_b = estimate_fingerprint(
            [cls.camera_b.flat() for _ in range(20)]
        )

    def test_residual_keeps_the_pattern_not_the_scene(
        self,
    ):
        smooth = gaussian_filter(
            np.random.default_rng(5).normal(0, 1, SHAPE),
            8,
        ) * 400 + 128

        pattern = np.random.default_rng(6).normal(0, 3, SHAPE)

        self.assertGreater(
            correlation(
                noise_residual(smooth + pattern),
                pattern,
            ),
            0.5,
        )

    def test_fingerprint_matches_the_sensor_pattern(
        self,
    ):
        self.assertGreater(
            correlation(
                self.fingerprint_a,
                self.camera_a.pattern,
            ),
            0.3,
        )
        self.assertLess(
            abs(
                correlation(
                    self.fingerprint_a,
                    self.camera_b.pattern,
                )
            ),
            0.05,
        )

    def test_photo_matches_its_own_camera_only(
        self,
    ):
        photo = self.camera_a.scene(11)

        own = score_against(
            photo,
            self.fingerprint_a,
        )
        other = score_against(
            photo,
            self.fingerprint_b,
        )

        self.assertGreater(
            own,
            MATCH_PCE,
        )
        self.assertLess(
            other,
            MATCH_PCE,
        )

    def test_pce_is_large_for_identical_and_small_for_unrelated(
        self,
    ):
        rng = np.random.default_rng(9)
        signal = rng.normal(0, 1, SHAPE)

        self.assertGreater(
            pce(signal, signal),
            1000,
        )
        self.assertLess(
            pce(signal, rng.normal(0, 1, SHAPE)),
            MATCH_PCE,
        )

    # File handling

    def save(
        self,
        directory,
        name,
        gray,
    ):
        path = Path(directory) / name

        Image.fromarray(
            np.clip(gray, 0, 255).astype(np.uint8)
        ).convert("RGB").save(
            path,
            "PNG",
        )

        return path

    def test_fingerprint_from_files_skips_other_orientations(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                self.save(directory, f"flat{number}.png", self.camera_a.flat())
                for number in range(8)
            ]

            # A photo in another orientation has a different shape.
            portrait = np.rot90(
                np.hstack(
                    [self.camera_a.flat(), self.camera_a.flat()[:, :128]]
                )
            )

            paths.append(
                self.save(
                    directory,
                    "portrait.png",
                    portrait,
                )
            )

            fingerprint = build_fingerprint(
                paths,
                crop=128,
            )

        self.assertEqual(
            fingerprint["photos_used"],
            8,
        )
        self.assertEqual(
            fingerprint["photos_skipped"],
            1,
        )
        self.assertEqual(
            fingerprint["pattern"].shape,
            (128, 128),
        )
        self.assertEqual(
            tuple(fingerprint["source_shape"]),
            SHAPE,
        )

    def test_upside_down_photo_still_matches(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            flats = [
                self.save(directory, f"flat{number}.png", self.camera_a.flat())
                for number in range(20)
            ]

            fingerprint = build_fingerprint(
                flats,
                crop=128,
            )

            upside_down = self.save(
                directory,
                "test.png",
                np.rot90(self.camera_a.scene(21), 2),
            )

            self.assertGreater(
                score_photo(
                    upside_down,
                    fingerprint,
                ),
                MATCH_PCE,
            )

    def test_scoring_against_many_matches_scoring_one_by_one(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            fingerprints = {
                name: build_fingerprint(
                    [
                        self.save(directory, f"{name}{number}.png", camera.flat())
                        for number in range(10)
                    ],
                    crop=128,
                )
                for name, camera in (("a", self.camera_a), ("b", self.camera_b))
            }

            photo = self.save(
                directory,
                "test.png",
                self.camera_a.scene(31),
            )

            many = score_photo_many(
                photo,
                fingerprints,
            )

            for name, fingerprint in fingerprints.items():
                self.assertAlmostEqual(
                    many[name],
                    score_photo(photo, fingerprint),
                    places=3,
                )

        self.assertGreater(
            many["a"],
            many["b"],
        )

    def test_smaller_copy_is_scaled_back_to_the_sensor_size(
        self,
    ):
        small = np.zeros((128, 128), dtype=np.float32)

        self.assertEqual(
            align_to_source(
                small,
                SHAPE,
            ).shape,
            SHAPE,
        )

    def test_center_crop(
        self,
    ):
        image = np.arange(100, dtype=np.float32).reshape(10, 10)

        crop = center_crop(
            image,
            4,
        )

        self.assertEqual(
            crop.shape,
            (4, 4),
        )
        self.assertEqual(
            crop[0, 0],
            33,
        )


if __name__ == "__main__":
    unittest.main()
