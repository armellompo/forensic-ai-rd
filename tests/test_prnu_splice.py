import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.prnu_splice_benchmark import (
    level_for,
    make_figures,
    make_splice,
    run,
    split_natives,
)
from src.evaluation.vision_benchmark import (
    FINGERPRINT_DIRECTORY,
    SAMPLE_FILE,
)
from src.ingestion.images.camera_fingerprint import (
    save_fingerprint,
)
from src.ingestion.images.prnu_splice import (
    check_photo,
    largest_gap,
)


def scene(
    height,
    width,
):
    """A smooth, mid-grey scene, where a sensor's fingerprint shows clearly."""

    across = np.linspace(0, 3, width)[None, :]
    down = np.linspace(0, 2, height)[:, None]

    return (120 + 30 * np.sin(across) + 20 * np.cos(down)).astype(np.float32)


def shot(
    pattern,
    rng,
):
    """A photo through a sensor with this fingerprint (strong, for a clear test)."""

    view = scene(*pattern.shape)

    return np.clip(view * (1 + pattern) + rng.normal(0, 1, pattern.shape), 0, 255).astype(np.float32)


class TestFingerprintSpliceCheck(
    unittest.TestCase
):

    def test_a_pasted_square_is_found_where_the_fingerprint_is_missing(
        self,
    ):
        rng = np.random.default_rng(0)
        pattern = rng.normal(0, 0.05, (512, 512)).astype(np.float32)
        fingerprint = {"pattern": pattern, "source_shape": [512, 512], "crop": 512}

        untouched = shot(pattern, rng)
        spliced = untouched.copy()
        other = shot(rng.normal(0, 0.05, (512, 512)).astype(np.float32), rng)
        spliced[128:384, 192:448] = other[128:384, 192:448]

        clean = check_photo(untouched, fingerprint)
        edited = check_photo(spliced, fingerprint)

        self.assertTrue(clean["applicable"] and edited["applicable"])
        self.assertGreater(edited["score"], clean["score"] + 0.5)

        left, top, right, bottom = edited["box"]
        self.assertTrue(192 <= (left + right) // 2 < 448 and 128 <= (top + bottom) // 2 < 384)

    def test_a_photo_from_another_camera_is_not_judged(
        self,
    ):
        rng = np.random.default_rng(1)
        pattern = rng.normal(0, 0.05, (512, 512)).astype(np.float32)
        other = shot(rng.normal(0, 0.05, (512, 512)).astype(np.float32), rng)

        result = check_photo(other, {"pattern": pattern, "source_shape": [512, 512], "crop": 512})

        self.assertFalse(result["applicable"])
        self.assertIn("does not match", result["reason"])

    def test_the_largest_gap_skips_unusable_blocks(
        self,
    ):
        relative = np.ones((4, 4))
        relative[0:2, 0:2] = 0.0
        relative[2:4, 2:4] = 0.1
        usable = np.ones((4, 4), dtype=bool)
        usable[0, 0] = False

        score, where = largest_gap(relative, usable)

        self.assertEqual(where, (2, 2))
        self.assertAlmostEqual(score, 0.9)


class TestBenchmarkPieces(
    unittest.TestCase
):

    def test_the_flag_level_flags_at_most_five_percent(
        self,
    ):
        scores = [index / 100 for index in range(40)]
        level = level_for(scores)

        self.assertEqual(sum(score >= level for score in scores), 2)
        self.assertGreater(level_for([0.1, 0.2, 0.3]), 0.3)

    def test_the_splice_lies_inside_the_central_crop(
        self,
    ):
        host = np.zeros((600, 800, 3), dtype=np.uint8)
        donor = np.full((300, 300, 3), 255, dtype=np.uint8)

        spliced, mask = make_splice(host, donor, 512, random.Random(3), patch=128)
        rows, columns = np.nonzero(mask)

        self.assertEqual(mask.sum(), 128 * 128)
        self.assertTrue(44 <= rows.min() and rows.max() < 44 + 512)
        self.assertTrue(144 <= columns.min() and columns.max() < 144 + 512)
        self.assertTrue((spliced[mask] == 255).all())

    def test_half_of_each_phones_photos_are_for_development(
        self,
    ):
        sample = {"files": {"A": {"nat": ["a1", "a2", "a3", "a4"]}, "B": {"nat": ["b1", "b2"]}}}
        parts = [part for _, _, part in split_natives(sample)]

        self.assertEqual(parts.count("development"), 3)
        self.assertEqual(parts.count("test"), 3)


class TestBenchmarkRun(
    unittest.TestCase
):

    def test_the_whole_test_runs_on_synthetic_phones(
        self,
    ):
        rng = np.random.default_rng(2)
        shape = (448, 512)

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            files = {}

            for device in ("D01_Phone_A", "D02_Phone_B"):
                pattern = rng.normal(0, 0.05, shape).astype(np.float32)
                save_fingerprint(
                    {"pattern": pattern, "source_shape": list(shape), "crop": 448, "photos_used": 20, "photos_skipped": 0},
                    directory / FINGERPRINT_DIRECTORY / f"{device}.npz",
                )
                natives = []

                for number in range(2):
                    gray = shot(pattern, rng)
                    path = Path("images") / device / "nat" / f"{number}.png"
                    (directory / path).parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2)).save(directory / path)
                    natives.append(str(path))

                files[device] = {"flat": [], "nat": natives, "natWA": []}

            (directory / SAMPLE_FILE).write_text(json.dumps({"files": files}), encoding="utf-8")

            # The fingerprint crop is 448 here, the size of the synthetic sensor's short side.
            for device in files:
                with np.load(directory / FINGERPRINT_DIRECTORY / f"{device}.npz") as data:
                    pattern = center_crop_pattern(data["pattern"])

                save_fingerprint(
                    {"pattern": pattern, "source_shape": list(shape), "crop": 448, "photos_used": 20, "photos_skipped": 0},
                    directory / FINGERPRINT_DIRECTORY / f"{device}.npz",
                )

            report = run(directory, patch=192)
            summary = report["summary"]["as_saved"]

            self.assertEqual((summary["untouched"], summary["spliced"]), (2, 2))
            self.assertEqual(summary["caught"]["count"], 2)
            # Two development photos set the level, so only the ranking is checked.
            self.assertEqual(summary["auc"], 1.0)
            self.assertIsNotNone(report["example"])
            self.assertEqual(len(make_figures(report, directory / "figures")), 3)


def center_crop_pattern(
    pattern,
):
    """The central 448 x 448 block, as build_fingerprint stores it."""

    from src.ingestion.images.camera_fingerprint import center_crop

    return center_crop(pattern, 448)


if __name__ == "__main__":
    unittest.main()
