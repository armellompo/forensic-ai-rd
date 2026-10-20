import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ingestion.images.copy_move import (
    copy_move_status,
    detect_copy_move,
    process_copy_move_checks,
)


def texture(
    width=480,
    height=360,
    seed=0,
):
    """Blurred noise: plenty of distinct SIFT keypoints, no repeats."""

    rng = np.random.default_rng(seed)

    noise = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)

    blurred = cv2.GaussianBlur(noise, (0, 0), 2.0)

    # Blurring flattens noise to near-grey; stretch it back to full range.
    return cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)


def copy_patch(
    pixels,
    source,
    target,
    size=90,
):
    forged = pixels.copy()
    x, y = source
    u, v = target

    forged[v : v + size, u : u + size] = pixels[y : y + size, x : x + size]

    return forged


def inside(
    points,
    corner,
    size=90,
    margin=4,
):
    x, y = corner

    return all(
        x - margin <= px <= x + size + margin
        and y - margin <= py <= y + size + margin
        for px, py in points
    )


class TestCopyMove(
    unittest.TestCase
):

    def test_untouched_photo_is_not_flagged(
        self,
    ):
        result = detect_copy_move(
            Image.fromarray(texture())
        )

        self.assertFalse(
            result["copy_move_suspected"]
        )
        self.assertLess(
            result["inliers"],
            result["minimum_inliers"],
        )

    def test_moved_region_is_found_with_its_shift(
        self,
    ):
        forged = copy_patch(
            texture(),
            (40, 50),
            (300, 200),
        )

        result = detect_copy_move(
            Image.fromarray(forged)
        )

        self.assertTrue(
            result["copy_move_suspected"]
        )

        shift = np.abs(result["transform"]["shift"])

        self.assertAlmostEqual(shift[0], 260, delta=3)
        self.assertAlmostEqual(shift[1], 150, delta=3)

        # The matched points sit in the two copies, one end in each.
        ends = list(zip(result["points"]["a"], result["points"]["b"]))

        for a, b in ends:
            self.assertTrue(
                (inside([a], (40, 50)) and inside([b], (300, 200)))
                or (inside([b], (40, 50)) and inside([a], (300, 200)))
            )

    def test_rotated_region_is_found(
        self,
    ):
        pixels = texture()
        patch = Image.fromarray(pixels[50:170, 40:160]).rotate(
            25,
            resample=Image.Resampling.BICUBIC,
        )

        forged = Image.fromarray(pixels)
        centre = patch.crop((20, 20, 100, 100))
        forged.paste(centre, (320, 220))

        result = detect_copy_move(
            forged
        )

        self.assertTrue(
            result["copy_move_suspected"]
        )
        self.assertAlmostEqual(
            abs(result["transform"]["rotation_degrees"]),
            25,
            delta=3,
        )

    def test_points_are_reported_in_original_pixels(
        self,
    ):
        forged = copy_patch(
            texture(960, 720, seed=1),
            (80, 100),
            (600, 400),
            size=180,
        )

        result = detect_copy_move(
            Image.fromarray(forged),
            max_side=480,
        )

        self.assertTrue(
            result["copy_move_suspected"]
        )
        self.assertEqual(
            result["scale"],
            0.5,
        )

        shift = np.abs(result["transform"]["shift"])

        self.assertAlmostEqual(shift[0], 520, delta=6)
        self.assertAlmostEqual(shift[1], 300, delta=6)

    def test_flat_photo_gives_no_result_and_no_error(
        self,
    ):
        result = detect_copy_move(
            Image.new("RGB", (200, 150), (128, 128, 128))
        )

        self.assertFalse(
            result["copy_move_suspected"]
        )
        self.assertEqual(
            result["inliers"],
            0,
        )

    def test_same_photo_gives_the_same_answer(
        self,
    ):
        forged = Image.fromarray(
            copy_patch(texture(), (40, 50), (300, 200))
        )

        self.assertEqual(
            detect_copy_move(forged)["inliers"],
            detect_copy_move(forged)["inliers"],
        )


class TestCopyMoveCollection(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()

        root = Path(self.temporary_directory.name)

        self.source_root = root / "Photo data"
        self.record_directory = root / "source_images"
        self.source_root.mkdir()
        self.record_directory.mkdir()

        (self.record_directory / "photo_ingestion_summary.json").write_text(
            json.dumps({"source_root": str(self.source_root)}),
            encoding="utf-8",
        )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def add_photo(
        self,
        name,
        pixels,
    ):
        path = self.source_root / name
        Image.fromarray(pixels).save(path, "PNG")

        record = {
            "file_name": name,
            "relative_path": name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "visual_description": {"description": "kept"},
        }

        record_path = self.record_directory / f"{name}.json"
        record_path.write_text(json.dumps(record), encoding="utf-8")

        return record_path

    def load(
        self,
        record_path,
    ):
        return json.loads(record_path.read_text(encoding="utf-8"))

    def test_status_levels(
        self,
    ):
        self.assertEqual(
            [copy_move_status(count) for count in (0, 5, 6, 9, 10, 40)],
            ["none", "none", "weak", "weak", "suspected", "suspected"],
        )

    def test_forged_photo_is_suspected_and_clean_photo_is_not(
        self,
    ):
        forged = self.add_photo(
            "forged.png",
            copy_patch(texture(), (40, 50), (300, 200)),
        )
        clean = self.add_photo(
            "clean.png",
            texture(seed=3),
        )

        summary = process_copy_move_checks(
            self.record_directory
        )

        check = self.load(forged)["copy_move_check"]

        self.assertEqual(
            check["status"],
            "suspected",
        )
        self.assertIsNotNone(
            check["boxes"]
        )
        self.assertNotIn(
            "points",
            check,
        )
        self.assertEqual(
            self.load(clean)["copy_move_check"]["status"],
            "none",
        )
        self.assertEqual(
            self.load(forged)["visual_description"]["description"],
            "kept",
        )
        self.assertEqual(
            summary["status_counts"],
            {"none": 1, "suspected": 1},
        )
        self.assertEqual(
            [item["relative_path"] for item in summary["suspected"]],
            ["forged.png"],
        )

        # Where to look: one region near (40, 50), its copy near (300, 200).
        boxes = summary["suspected"][0]["boxes"]
        corners = sorted([boxes["a"][:2], boxes["b"][:2]])

        self.assertLess(
            abs(corners[0][0] - 40) + abs(corners[0][1] - 50),
            40,
        )
        self.assertLess(
            abs(corners[1][0] - 300) + abs(corners[1][1] - 200),
            40,
        )

    def test_changed_photo_is_refused(
        self,
    ):
        path = self.add_photo(
            "a.png",
            texture(),
        )

        record = self.load(path)
        record["sha256"] = "1" * 64
        path.write_text(json.dumps(record), encoding="utf-8")

        summary = process_copy_move_checks(
            self.record_directory
        )

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertNotIn(
            "copy_move_check",
            self.load(path),
        )


if __name__ == "__main__":
    unittest.main()
