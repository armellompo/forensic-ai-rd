import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.copy_move_benchmark import (
    FORGED_VARIANTS,
    ORIGINAL_VARIANTS,
    choose_object,
    make_forgery,
    polygon_mask,
    prepare,
    score,
)
from tests.test_copy_move import texture


def square(
    x,
    y,
    size,
):
    return [[x, y, x + size, y, x + size, y + size, x, y + size]]


class TestForgeries(
    unittest.TestCase
):

    def test_polygon_mask_fills_the_outline(
        self,
    ):
        mask = np.asarray(
            polygon_mask(square(10, 20, 30), (100, 80))
        )

        self.assertAlmostEqual(
            (mask > 0).sum(),
            31 * 31,
            delta=62,
        )
        self.assertEqual(
            mask[35, 25],
            255,
        )

    def test_only_mid_sized_single_objects_are_chosen(
        self,
    ):
        annotations = [
            {"id": 1, "iscrowd": 1, "area": 900, "segmentation": {"counts": [], "size": [80, 100]}},
            {"id": 2, "iscrowd": 0, "area": 20, "segmentation": square(0, 0, 5)},
            {"id": 3, "iscrowd": 0, "area": 600, "segmentation": square(10, 10, 25)},
        ]

        chosen = choose_object(
            annotations,
            100,
            80,
            random.Random(0),
        )

        self.assertEqual(
            chosen["id"],
            3,
        )
        self.assertIsNone(
            choose_object(annotations[:2], 100, 80, random.Random(0))
        )

    def test_moved_copy_lands_away_from_its_source(
        self,
    ):
        image = Image.fromarray(texture(320, 240))
        mask = polygon_mask(square(20, 30, 50), image.size)

        forged, source, target, placement = make_forgery(
            image,
            mask,
            random.Random(1),
        )

        source_pixels = np.asarray(source) > 0
        target_pixels = np.asarray(target) > 0

        self.assertFalse(
            (source_pixels & target_pixels).any()
        )
        self.assertEqual(
            source_pixels.sum(),
            target_pixels.sum(),
        )

        x, y = placement["position"]
        pasted = np.asarray(forged)[y : y + 51, x : x + 51]
        original = np.asarray(image)[30:81, 20:71]

        self.assertTrue(
            np.array_equal(pasted, original)
        )

    def test_rotated_copy_is_rotated(
        self,
    ):
        image = Image.fromarray(texture(320, 240))
        mask = polygon_mask(square(20, 30, 50), image.size)

        _, _, target, placement = make_forgery(
            image,
            mask,
            random.Random(1),
            rotation=30,
        )

        self.assertEqual(
            placement["rotation"],
            30,
        )
        # A square turned 30 degrees covers a wider box than the square.
        x0, y0, x1, y1 = target.getbbox()

        self.assertGreater(
            x1 - x0,
            60,
        )

    def test_no_room_gives_none(
        self,
    ):
        image = Image.fromarray(texture(100, 80))
        mask = polygon_mask(square(5, 5, 70), image.size)

        self.assertIsNone(
            make_forgery(image, mask, random.Random(0))
        )


class TestBenchmark(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()

        root = Path(self.temporary_directory.name)

        self.coco = root / "coco"
        self.output = root / "copy_move"
        (self.coco / "images").mkdir(parents=True)

        images = []
        annotations = []

        for number, segmentation in ((1, square(30, 40, 60)), (2, square(0, 0, 4))):
            name = f"{number:012d}.jpg"
            Image.fromarray(texture(320, 240, seed=number)).save(
                self.coco / "images" / name,
                quality=95,
            )
            images.append({"id": number, "file_name": name, "width": 320, "height": 240})
            annotations.append(
                {
                    "id": 10 + number,
                    "image_id": number,
                    "category_id": 18,
                    "iscrowd": 0,
                    "area": 3600 if number == 1 else 16,
                    "segmentation": segmentation,
                }
            )

        (self.coco / "instances_val2017.json").write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": [{"id": 18, "name": "dog"}],
                }
            ),
            encoding="utf-8",
        )

        (self.coco / "sample.json").write_text(
            json.dumps(
                {
                    "images": [
                        {"image_id": image["id"], "file_name": image["file_name"]}
                        for image in images
                    ]
                }
            ),
            encoding="utf-8",
        )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_prepare_writes_every_variant_and_skips_unusable_photos(
        self,
    ):
        forgeries = prepare(
            self.coco,
            self.output,
            seed=0,
        )

        variants = sorted(entry["variant"] for entry in forgeries["entries"])

        self.assertEqual(
            variants,
            sorted(ORIGINAL_VARIANTS + FORGED_VARIANTS),
        )
        self.assertEqual(
            forgeries["skipped"],
            {"no usable object": 1},
        )

        for entry in forgeries["entries"]:
            self.assertTrue(
                (self.output / entry["path"]).is_file()
            )
            self.assertEqual(
                entry["forged"],
                entry["variant"] in FORGED_VARIANTS,
            )
            self.assertEqual(
                entry["object_category"],
                "dog",
            )

        self.assertTrue(
            (self.output / "forgeries.json").is_file()
        )

    def test_score_counts_detections_false_alarms_and_location(
        self,
    ):
        forgeries = prepare(
            self.coco,
            self.output,
            seed=0,
        )

        entries = {
            entry["variant"]: entry
            for entry in forgeries["entries"]
        }

        def centre(
            mask_path,
        ):
            mask = np.asarray(Image.open(self.output / mask_path)) > 0
            ys, xs = np.nonzero(mask)

            return [float(xs.mean()), float(ys.mean())]

        moved = entries["moved"]
        right = (centre(moved["source_mask"]), centre(moved["target_mask"]))

        def fake_detector(
            path,
            **_,
        ):
            variant = Path(path).parent.name

            if variant == "moved":
                a, b = right
                return {"inliers": 40, "points": {"a": [a] * 40, "b": [b] * 40}}

            if variant == "rotated":
                return {"inliers": 12, "points": {"a": [[1, 1]] * 12, "b": [[2, 300]] * 12}}

            if variant == "original":
                return {"inliers": 11, "points": {"a": [[1, 1]] * 11, "b": [[50, 50]] * 11}}

            return {"inliers": 0, "points": {"a": [], "b": []}}

        report = score(
            self.output,
            detector=fake_detector,
            minimum_inliers=10,
            thresholds=(10, 20),
        )

        variants = report["variants"]

        self.assertEqual(
            variants["moved"]["flagged"]["count"],
            1,
        )
        self.assertEqual(
            variants["moved"]["located"],
            1,
        )
        # Flagged, but the matches are not where the copy is.
        self.assertEqual(
            (variants["rotated"]["flagged"]["count"], variants["rotated"]["located"]),
            (1, 0),
        )
        self.assertEqual(
            variants["original"]["flagged"]["count"],
            1,
        )
        self.assertEqual(
            variants["moved_q75"]["flagged"]["count"],
            0,
        )

        sweep = {row["minimum_inliers"]: row for row in report["thresholds"]}

        self.assertEqual(
            (sweep[10]["detected"], sweep[10]["false_alarms"]),
            (2, 1),
        )
        self.assertEqual(
            (sweep[20]["detected"], sweep[20]["false_alarms"]),
            (1, 0),
        )
        self.assertEqual(
            report["forged_photos"],
            len(FORGED_VARIANTS),
        )

        # The test object covers 3600 / (320 x 240) = 4.7% of the photo.
        bands = {row["band"]: row for row in report["by_object_size"]}

        self.assertEqual(
            (bands["2.5-5%"]["detected"], bands["2.5-5%"]["forged"]),
            (2, 4),
        )
        self.assertEqual(
            bands["5-10%"]["forged"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
