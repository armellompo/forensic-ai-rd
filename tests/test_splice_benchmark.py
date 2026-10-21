import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.copy_move_benchmark import (
    polygon_mask,
)
from src.evaluation.splice_benchmark import (
    ORIGINAL_VARIANTS,
    SPLICED_VARIANTS,
    make_splice,
    prepare,
    score,
)
from tests.test_copy_move import texture
from tests.test_copy_move_benchmark import square


class TestMakeSplice(
    unittest.TestCase
):

    def test_piece_is_pasted_whole_inside_the_photo(
        self,
    ):
        target = Image.fromarray(texture(320, 240, seed=1))
        donor = Image.fromarray(texture(320, 240, seed=2))
        donor_mask = polygon_mask(square(40, 50, 60), donor.size)

        box = donor_mask.getbbox()

        forged, mask, position = make_splice(
            target,
            donor.crop(box),
            donor_mask.crop(box),
            random.Random(0),
        )

        x, y = position
        pasted = np.asarray(forged)[y : y + 61, x : x + 61]

        self.assertTrue(
            np.array_equal(pasted, np.asarray(donor)[50:111, 40:101])
        )
        self.assertEqual(
            (np.asarray(mask) > 0).sum(),
            (np.asarray(donor_mask) > 0).sum(),
        )

    def test_piece_too_big_gives_none(
        self,
    ):
        target = Image.fromarray(texture(60, 40))
        piece = Image.fromarray(texture(80, 80))

        self.assertIsNone(
            make_splice(
                target,
                piece,
                Image.new("L", piece.size, 255),
                random.Random(0),
            )
        )


class TestSpliceBenchmark(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()

        root = Path(self.temporary_directory.name)

        self.coco = root / "coco"
        self.output = root / "splice"
        (self.coco / "images").mkdir(parents=True)

        images = []
        annotations = []

        for number in (1, 2, 3):
            name = f"{number:012d}.jpg"
            Image.fromarray(texture(320, 240, seed=number)).save(
                self.coco / "images" / name,
                quality=90,
            )
            images.append({"id": number, "file_name": name, "width": 320, "height": 240})
            annotations.append(
                {
                    "id": 10 + number,
                    "image_id": number,
                    "category_id": 18,
                    "iscrowd": 0,
                    "area": 3600,
                    "segmentation": square(30 * number, 40, 60),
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

    def test_prepare_writes_every_version_with_a_donor(
        self,
    ):
        splices = prepare(
            self.coco,
            self.output,
            seed=0,
        )

        entries = splices["entries"]

        self.assertEqual(
            len(entries),
            3 * (len(ORIGINAL_VARIANTS) + len(SPLICED_VARIANTS)),
        )

        for entry in entries:
            self.assertTrue(
                (self.output / entry["path"]).is_file()
            )

            if entry["forged"]:
                self.assertNotEqual(
                    entry["donor_file"],
                    entry["file_name"],
                )
                self.assertEqual(
                    (np.asarray(Image.open(self.output / entry["mask"])) > 0).sum(),
                    61 * 61,
                )
                self.assertEqual(
                    len(entry["grid_shift"]),
                    2,
                )

    def test_score_measures_ranking_threshold_and_location(
        self,
    ):
        prepare(
            self.coco,
            self.output,
            seed=0,
        )

        def mask_box(
            entry_path,
        ):
            stem = Path(entry_path).stem
            mask = np.asarray(Image.open(self.output / "masks" / f"{stem}.png")) > 0
            ys, xs = np.nonzero(mask)

            return [int(xs.min()), int(ys.min()), int(xs.min()) + 32, int(ys.min()) + 32]

        def fake_detector(
            path,
        ):
            spliced = Path(path).parent.name in SPLICED_VARIANTS

            return {
                "grid": {
                    "score": 5.0 if spliced else 1.0,
                    "peak": mask_box(path) if spliced else [0, 0, 32, 32],
                },
                "noise": {
                    "score": 1.0,
                    "peak": [-100, -100, -68, -68],
                },
            }

        report = score(
            self.output,
            detector=fake_detector,
        )

        grid = report["checks"]["grid"]["spliced"]
        noise = report["checks"]["noise"]["spliced"]

        self.assertEqual(
            grid["auc"],
            1.0,
        )
        self.assertEqual(
            noise["auc"],
            0.5,
        )
        self.assertEqual(
            (grid["detected"]["count"], noise["detected"]["count"]),
            (3, 0),
        )
        self.assertEqual(
            (grid["located"]["count"], noise["located"]["count"]),
            (3, 0),
        )
        self.assertTrue(
            0 < grid["chance_located"] < 1
        )
        self.assertEqual(
            report["spliced_photos"],
            3 * len(SPLICED_VARIANTS),
        )

    def test_a_trained_model_is_scored_like_the_other_checks(
        self,
    ):
        prepare(
            self.coco,
            self.output,
            seed=0,
        )

        def fake_detector(
            path,
        ):
            spliced = Path(path).parent.name in SPLICED_VARIANTS
            plain = {"score": 1.0, "peak": [-100, -100, -68, -68]}

            return {
                "grid": plain,
                "noise": plain,
                "model": {
                    "score": 0.9 if spliced else 0.1,
                    "peak": [-100, -100, -36, -36],
                },
            }

        report = score(
            self.output,
            detector=fake_detector,
            checks=("grid", "noise", "model"),
        )

        self.assertEqual(
            report["checks"]["model"]["spliced_q75"]["auc"],
            1.0,
        )
        self.assertEqual(
            report["checks"]["grid"]["spliced"]["auc"],
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
