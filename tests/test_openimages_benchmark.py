import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.openimages_benchmark import (
    IMAGE_URL,
    SUBJECTS,
    build_ground_truth,
    count_wildlife_mislabels,
    predict,
    sample_images,
    score_benchmark,
)


HANDGUN = SUBJECTS["gun"]["classes"][0]
KNIFE = SUBJECTS["knife"]["classes"][0]
RACCOON = SUBJECTS["raccoon"]["classes"][0]


def box(
    image_id,
    label,
    size=0.5,
    depiction="0",
):
    return {
        "ImageID": image_id,
        "LabelName": label,
        "XMin": "0.1",
        "XMax": str(0.1 + size),
        "YMin": "0.1",
        "YMax": str(0.1 + size),
        "IsDepiction": depiction,
    }


def label(
    image_id,
    label_name,
    confidence,
):
    return {
        "ImageID": image_id,
        "LabelName": label_name,
        "Confidence": confidence,
    }


def photo(
    file_name,
    description,
    objects,
    detections=(),
):
    return {
        "relative_path": file_name,
        "file_name": file_name,
        "description": description,
        "objects": objects,
        "people_count": 0,
        "detected_objects": [
            {"label": name, "score": score}
            for name, score in detections
        ],
    }


class TestGroundTruth(
    unittest.TestCase
):

    def truth(
        self,
        boxes,
        labels,
    ):
        return build_ground_truth(
            boxes,
            labels,
            ["gun", "knife"],
        )

    def test_large_real_box_means_present(
        self,
    ):
        self.assertTrue(
            self.truth([box("a", HANDGUN)], [])["a"]["gun"]
        )

    def test_toy_or_drawing_does_not_count(
        self,
    ):
        self.assertIsNone(
            self.truth([box("a", HANDGUN, depiction="1")], [])["a"]["gun"]
        )

    def test_tiny_box_does_not_count(
        self,
    ):
        self.assertIsNone(
            self.truth([box("a", HANDGUN, size=0.02)], [])["a"]["gun"]
        )

    def test_absent_only_when_a_person_checked(
        self,
    ):
        truth = self.truth(
            [box("a", KNIFE)],
            [label("a", HANDGUN, "0"), label("b", HANDGUN, "0")],
        )

        self.assertIs(
            truth["a"]["gun"],
            False,
        )
        self.assertIs(
            truth["b"]["gun"],
            False,
        )
        # Image b was never checked for knives.
        self.assertIsNone(
            truth["b"]["knife"]
        )

    def test_box_wins_over_a_conflicting_negative_label(
        self,
    ):
        truth = self.truth(
            [box("a", HANDGUN)],
            [label("a", HANDGUN, "0")],
        )

        self.assertTrue(
            truth["a"]["gun"]
        )


class TestSampling(
    unittest.TestCase
):

    def test_positives_and_checked_negatives_per_subject(
        self,
    ):
        truth = {
            f"img{number:03d}": {
                "gun": True if number < 50 else (False if number < 80 else None),
                "knife": None,
            }
            for number in range(100)
        }

        sample = sample_images(
            truth,
            ["gun", "knife"],
            positives=10,
            negatives=5,
            seed=1,
        )

        self.assertEqual(
            sum(1 for image_id in sample if truth[image_id]["gun"] is True),
            10,
        )
        self.assertEqual(
            sum(1 for image_id in sample if truth[image_id]["gun"] is False),
            5,
        )
        self.assertEqual(
            sample,
            sample_images(
                truth,
                ["gun", "knife"],
                positives=10,
                negatives=5,
                seed=1,
            ),
        )

    def test_image_url_uses_the_public_bucket(
        self,
    ):
        self.assertEqual(
            IMAGE_URL.format(image_id="0a1b2c"),
            "https://open-images-dataset.s3.amazonaws.com/validation/0a1b2c.jpg",
        )


class TestPrediction(
    unittest.TestCase
):

    def test_gun_synonyms(
        self,
    ):
        pistol = photo(
            "p.jpg",
            "A man holding a pistol.",
            ["man", "pistol"],
        )

        self.assertFalse(
            predict(pistol, "gun", "exact")
        )
        self.assertTrue(
            predict(pistol, "gun", "with_synonyms")
        )

    def test_detector_cannot_see_guns_or_wildlife(
        self,
    ):
        anything = photo(
            "x.jpg",
            "Grass.",
            ["grass"],
            detections=[("knife", 0.9), ("cat", 0.9)],
        )

        self.assertIsNone(
            predict(anything, "gun", "detector")
        )
        self.assertIsNone(
            predict(anything, "raccoon", "detector")
        )
        self.assertTrue(
            predict(anything, "knife", "detector")
        )

    def test_either_and_agreement_for_knives(
        self,
    ):
        detected_only = photo(
            "k.jpg",
            "A kitchen counter.",
            ["counter"],
            detections=[("knife", 0.8)],
        )

        self.assertTrue(
            predict(detected_only, "knife", "either")
        )
        self.assertFalse(
            predict(detected_only, "knife", "both")
        )


class TestWildlife(
    unittest.TestCase
):

    def test_mislabels_are_counted_by_animal(
        self,
    ):
        photos = [
            photo("r1.jpg", "Two raccoons in a tree.", ["raccoon"], detections=[("cat", 0.71), ("dog", 0.38)]),
            photo("r2.jpg", "A raccoon on a fence.", ["raccoon"], detections=[("bear", 0.6)]),
            photo("r3.jpg", "An animal in the grass.", ["animal"], detections=[("person", 0.9)]),
        ]

        report = count_wildlife_mislabels(
            photos,
            "raccoon",
        )

        self.assertEqual(
            report["photos"],
            3,
        )
        self.assertEqual(
            report["detector_named_a_coco_animal"],
            2,
        )
        self.assertEqual(
            report["coco_animal_counts"],
            {"cat": 1, "dog": 1, "bear": 1},
        )
        self.assertEqual(
            report["description_named_it"],
            2,
        )


class TestScoring(
    unittest.TestCase
):

    def test_score_end_to_end(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records"
            records.mkdir()

            def record(
                name,
                text,
                objects,
                detections,
            ):
                (records / f"{name}.json").write_text(
                    json.dumps(
                        {
                            "file_name": name,
                            "relative_path": name,
                            "sha256": name.ljust(64, "0")[:64],
                            "exif": {},
                            "visual_description": {
                                "description": text,
                                "objects": objects,
                                "people_count": 1,
                            },
                            "object_detections": {
                                "detections": [
                                    {"label": label_name, "score": score, "box": [0, 0, 1, 1]}
                                    for label_name, score in detections
                                ],
                            },
                        }
                    ),
                    encoding="utf-8",
                )

            record("g1.jpg", "A man holding a rifle.", ["man", "rifle"], [("person", 0.9)])
            record("g2.jpg", "A kitchen with knives.", ["knives"], [("knife", 0.7)])
            record("r1.jpg", "Two raccoons.", ["raccoon"], [("cat", 0.71)])

            (root / "sample.json").write_text(
                json.dumps(
                    {
                        "subjects": ["gun", "knife", "raccoon"],
                        "images": [
                            {"image_id": "g1", "file_name": "g1.jpg", "truth": {"gun": True, "knife": None, "raccoon": None}},
                            {"image_id": "g2", "file_name": "g2.jpg", "truth": {"gun": False, "knife": True, "raccoon": None}},
                            {"image_id": "r1", "file_name": "r1.jpg", "truth": {"gun": None, "knife": None, "raccoon": True}},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = score_benchmark(
                root / "sample.json",
                records,
            )

        gun = report["subjects"]["gun"]

        self.assertEqual(
            gun["with_synonyms"]["true_positives"],
            1,
        )
        self.assertEqual(
            gun["with_synonyms"]["true_negatives"],
            1,
        )
        self.assertIsNone(
            gun["detector"]
        )
        self.assertEqual(
            report["subjects"]["knife"]["either"]["true_positives"],
            1,
        )
        self.assertEqual(
            report["wildlife"]["raccoon"]["detector_named_a_coco_animal"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
