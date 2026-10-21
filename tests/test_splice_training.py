import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.splice_training import (
    PATCH_SIZE,
    build_patches,
    choose_photos,
    download,
    make_patches,
)
from tests.test_copy_move import texture
from tests.test_copy_move_benchmark import square


def annotation(
    image_id,
    area=3600,
    corner=40,
):
    return {
        "id": 100 + image_id,
        "image_id": image_id,
        "category_id": 18,
        "iscrowd": 0,
        "area": area,
        "segmentation": square(corner, corner, 60),
    }


class TestChoosePhotos(
    unittest.TestCase
):

    def test_benchmark_photos_and_unusable_ones_are_left_out(
        self,
    ):
        annotations = {
            "images": [
                {"id": number, "file_name": f"{number}.jpg", "width": 320,
                 "height": 240, "coco_url": f"http://x/{number}.jpg"}
                for number in range(1, 8)
            ],
            "annotations": [annotation(number) for number in range(1, 7)]
            + [annotation(7, area=10)],
        }

        chosen = choose_photos(
            annotations,
            excluded_ids={1},
            rng=random.Random(0),
            train_count=3,
            validation_count=2,
        )

        train = {photo["image_id"] for photo in chosen["train"]}
        validation = {photo["image_id"] for photo in chosen["validation"]}

        self.assertEqual(
            (len(train), len(validation)),
            (3, 2),
        )
        self.assertFalse(
            train & validation
        )
        self.assertFalse(
            (train | validation) & {1, 7}
        )


class TestMakePatches(
    unittest.TestCase
):

    def test_positives_straddle_the_pasted_edge(
        self,
    ):
        host = Image.fromarray(texture(320, 240, seed=1))
        donor = Image.fromarray(texture(320, 240, seed=2))

        made = make_patches(
            host,
            donor,
            annotation(2),
            random.Random(0),
            positives=8,
            negatives=8,
        )

        self.assertEqual(
            made["positive"].shape,
            (8, PATCH_SIZE, PATCH_SIZE),
        )
        self.assertEqual(
            made["negative"].shape,
            (8, PATCH_SIZE, PATCH_SIZE),
        )
        self.assertEqual(
            made["positive"].dtype,
            np.uint8,
        )
        self.assertTrue(
            all(0.25 <= share <= 0.75 for share in made["positive_shares"])
        )


class TestTrainingData(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()

        root = Path(self.temporary_directory.name)

        self.coco = root / "coco"
        self.source = root / "web"
        self.output = root / "splice_training"
        self.source.mkdir()

        images = []

        for number in range(1, 9):
            name = f"{number:012d}.jpg"
            Image.fromarray(texture(320, 240, seed=number)).save(
                self.source / name,
                quality=90,
            )
            images.append(
                {
                    "id": number,
                    "file_name": name,
                    "width": 320,
                    "height": 240,
                    "coco_url": str(self.source / name),
                }
            )

        self.coco.mkdir()

        (self.coco / "instances_val2017.json").write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": [annotation(number) for number in range(1, 9)],
                    "categories": [{"id": 18, "name": "dog"}],
                }
            ),
            encoding="utf-8",
        )

        (self.coco / "sample.json").write_text(
            json.dumps({"images": [{"image_id": 1, "file_name": images[0]["file_name"]}]}),
            encoding="utf-8",
        )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_download_then_patches(
        self,
    ):
        fetched = []

        def fetch(
            url,
            path,
        ):
            fetched.append(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(url, path)

        plan = download(
            self.coco,
            self.output,
            seed=0,
            train_count=4,
            validation_count=2,
            fetch=fetch,
        )

        self.assertEqual(
            len(fetched),
            6,
        )
        self.assertNotIn(
            1,
            [photo["image_id"] for photo in plan["train"] + plan["validation"]],
        )

        counts = build_patches(
            self.output,
            seed=0,
            positives=4,
            negatives=4,
        )

        for split, photos in (("train", 4), ("validation", 2)):
            data = np.load(self.output / f"patches_{split}.npz")

            self.assertEqual(
                data["x"].shape,
                (photos * 8, PATCH_SIZE, PATCH_SIZE),
            )
            self.assertEqual(
                sorted(set(data["y"].tolist())),
                [0, 1],
            )
            self.assertEqual(
                counts[split]["patches"],
                photos * 8,
            )


if __name__ == "__main__":
    unittest.main()
