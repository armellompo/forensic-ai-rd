import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.evaluation.coco_benchmark import (
    MINIMUM_OBJECT_AREA,
    build_ground_truth,
    compare_channel_orders,
    extract_zip_member,
    predict_subject,
    sample_images,
    score_benchmark,
    subject_metrics,
)


SUBJECTS = ["person", "dog"]

ANNOTATIONS = {
    "categories": [
        {"id": 1, "name": "person"},
        {"id": 18, "name": "dog"},
        {"id": 3, "name": "car"},
    ],
    "images": [
        {"id": 1, "file_name": "000000000001.jpg", "coco_url": "http://x/1.jpg"},
        {"id": 2, "file_name": "000000000002.jpg", "coco_url": "http://x/2.jpg"},
        {"id": 3, "file_name": "000000000003.jpg", "coco_url": "http://x/3.jpg"},
        {"id": 4, "file_name": "000000000004.jpg", "coco_url": "http://x/4.jpg"},
    ],
    "annotations": [
        # Image 1: a large person and a large dog.
        {"image_id": 1, "category_id": 1, "area": 5000.0, "iscrowd": 0},
        {"image_id": 1, "category_id": 18, "area": 4000.0, "iscrowd": 0},
        # Image 2: only a tiny dog far away.
        {"image_id": 2, "category_id": 18, "area": 100.0, "iscrowd": 0},
        # Image 3: a person and a car.
        {"image_id": 3, "category_id": 1, "area": MINIMUM_OBJECT_AREA, "iscrowd": 0},
        {"image_id": 3, "category_id": 3, "area": 9000.0, "iscrowd": 0},
        # Image 4: nothing we track.
    ],
}


def photo(
    file_name,
    description,
    objects,
    people_count=0,
    detections=(),
):
    return {
        "relative_path": file_name,
        "file_name": file_name,
        "description": description,
        "objects": objects,
        "people_count": people_count,
        "detected_objects": [
            {"label": label, "score": score}
            for label, score in detections
        ],
    }


class TestGroundTruth(
    unittest.TestCase
):

    def test_present_absent_and_too_small(
        self,
    ):
        truth = build_ground_truth(
            ANNOTATIONS,
            SUBJECTS,
        )

        self.assertEqual(
            truth[1],
            {"person": True, "dog": True},
        )
        # A tiny dog is neither present nor absent: left out of scoring.
        self.assertEqual(
            truth[2],
            {"person": False, "dog": None},
        )
        self.assertEqual(
            truth[3],
            {"person": True, "dog": False},
        )
        self.assertEqual(
            truth[4],
            {"person": False, "dog": False},
        )

    def test_unknown_subject_is_an_error(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "unicorn",
        ):
            build_ground_truth(
                ANNOTATIONS,
                ["unicorn"],
            )


class TestSampling(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.truth = {
            image_id: {
                "person": image_id % 2 == 0,
                "dog": image_id % 5 == 0,
            }
            for image_id in range(1, 201)
        }

    def test_sample_is_reproducible_and_has_no_duplicates(
        self,
    ):
        first = sample_images(
            self.truth,
            SUBJECTS,
            per_subject=10,
            extra=5,
            seed=2026,
        )
        second = sample_images(
            self.truth,
            SUBJECTS,
            per_subject=10,
            extra=5,
            seed=2026,
        )

        self.assertEqual(
            first,
            second,
        )
        self.assertEqual(
            len(first),
            len(set(first)),
        )
        self.assertEqual(
            len(first),
            25,
        )

    def test_every_subject_gets_its_examples(
        self,
    ):
        sample = sample_images(
            self.truth,
            SUBJECTS,
            per_subject=10,
            extra=0,
            seed=2026,
        )

        for subject in SUBJECTS:
            self.assertGreaterEqual(
                sum(
                    1
                    for image_id in sample
                    if self.truth[image_id][subject]
                ),
                10,
            )


class TestPrediction(
    unittest.TestCase
):

    def test_exact_term_and_synonyms(
        self,
    ):
        man = photo(
            "a.jpg",
            "A man walking a puppy on a beach.",
            ["man", "puppy", "beach"],
        )

        self.assertFalse(
            predict_subject(man, "person", use_synonyms=False)
        )
        self.assertTrue(
            predict_subject(man, "person", use_synonyms=True)
        )
        self.assertFalse(
            predict_subject(man, "dog", use_synonyms=False)
        )
        self.assertTrue(
            predict_subject(man, "dog", use_synonyms=True)
        )

    def test_multi_word_subjects(
        self,
    ):
        phone = photo(
            "b.jpg",
            "A cell phone on a wooden table.",
            ["cell phone", "table"],
        )

        self.assertTrue(
            predict_subject(phone, "cell phone", use_synonyms=False)
        )

    def test_description_variants_ignore_detections(
        self,
    ):
        kitchen = photo(
            "k.jpg",
            "A kitchen counter.",
            ["counter"],
            detections=[("knife", 0.9)],
        )

        self.assertFalse(
            predict_subject(kitchen, "knife", use_synonyms=True)
        )
        self.assertTrue(
            predict_subject(
                kitchen,
                "knife",
                use_synonyms=False,
                use_descriptions=False,
                detection_score=0.35,
            )
        )

    def test_detector_score_cut_off(
        self,
    ):
        kitchen = photo(
            "k.jpg",
            "A kitchen counter.",
            ["counter"],
            detections=[("knife", 0.4)],
        )

        self.assertTrue(
            predict_subject(kitchen, "knife", False, use_descriptions=False, detection_score=0.35)
        )
        self.assertFalse(
            predict_subject(kitchen, "knife", False, use_descriptions=False, detection_score=0.5)
        )

    def test_combined_uses_either_source(
        self,
    ):
        described = photo("d.jpg", "A dog on grass.", ["dog"])
        detected = photo("e.jpg", "Grass.", ["grass"], detections=[("dog", 0.8)])

        for item in (described, detected):
            self.assertTrue(
                predict_subject(item, "dog", True, detection_score=0.35)
            )

    def test_agreement_needs_description_and_detector(
        self,
    ):
        raccoon = photo(
            "r.jpg",
            "Two raccoons in foliage.",
            ["raccoon"],
            detections=[("cat", 0.71)],
        )
        cat = photo(
            "c.jpg",
            "A cat on a sofa.",
            ["cat", "sofa"],
            detections=[("cat", 0.9)],
        )

        self.assertFalse(
            predict_subject(raccoon, "cat", True, detection_score=0.35, require_agreement=True)
        )
        self.assertTrue(
            predict_subject(cat, "cat", True, detection_score=0.35, require_agreement=True)
        )

    def test_people_count_predictor(
        self,
    ):
        crowd = photo(
            "c.jpg",
            "A busy street.",
            ["street"],
            people_count=4,
        )

        self.assertTrue(
            predict_subject(crowd, "person", use_synonyms=False, use_people_count=True)
        )


class TestMetrics(
    unittest.TestCase
):

    def test_counts_rates_and_excluded_images(
        self,
    ):
        predictions = [True, True, False, True, False, None]
        truths = [True, False, True, True, False, None]

        report = subject_metrics(
            predictions,
            truths,
        )

        self.assertEqual(
            (
                report["true_positives"],
                report["false_positives"],
                report["false_negatives"],
                report["true_negatives"],
                report["excluded"],
            ),
            (2, 1, 1, 1, 1),
        )
        self.assertAlmostEqual(
            report["precision"],
            2 / 3,
        )
        self.assertAlmostEqual(
            report["recall"],
            2 / 3,
        )
        self.assertIsNotNone(
            report["precision_ci"]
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

            descriptions = {
                "000000000001.jpg": ("A woman with her dog.", ["woman", "dog"], 1),
                "000000000003.jpg": ("A red car parked on a street.", ["car", "street"], 0),
                "000000000004.jpg": ("An empty kitchen.", ["kitchen"], 0),
            }

            for name, (text, objects, people) in descriptions.items():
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
                                "people_count": people,
                            },
                        }
                    ),
                    encoding="utf-8",
                )

            sample_path = root / "sample.json"
            sample_path.write_text(
                json.dumps(
                    {
                        "subjects": SUBJECTS,
                        "images": [
                            {"image_id": 1, "file_name": "000000000001.jpg", "truth": {"person": True, "dog": True}},
                            {"image_id": 3, "file_name": "000000000003.jpg", "truth": {"person": True, "dog": False}},
                            {"image_id": 4, "file_name": "000000000004.jpg", "truth": {"person": False, "dog": False}},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = score_benchmark(
                sample_path,
                records,
            )

        self.assertEqual(
            report["described_images"],
            3,
        )

        dog = report["subjects"]["dog"]["exact"]
        self.assertEqual(
            (dog["true_positives"], dog["false_positives"]),
            (1, 0),
        )

        person_exact = report["subjects"]["person"]["exact"]
        person_synonyms = report["subjects"]["person"]["with_synonyms"]

        # "woman" only counts as a person with synonyms; the person in
        # image 3 is not mentioned at all.
        self.assertEqual(
            person_exact["true_positives"],
            0,
        )
        self.assertEqual(
            person_synonyms["true_positives"],
            1,
        )
        self.assertEqual(
            person_synonyms["false_negatives"],
            1,
        )
        self.assertNotIn(
            "detector",
            report["subjects"]["dog"],
        )

    def test_detector_columns_appear_when_photos_have_detections(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records"
            records.mkdir()

            (records / "000000000003.jpg.json").write_text(
                json.dumps(
                    {
                        "file_name": "000000000003.jpg",
                        "relative_path": "000000000003.jpg",
                        "sha256": "3" * 64,
                        "exif": {},
                        "visual_description": {
                            "description": "A red car on a street.",
                            "objects": ["car", "street"],
                            "people_count": 0,
                        },
                        "object_detections": {
                            "detections": [
                                {"label": "person", "score": 0.6, "box": [0, 0, 1, 1]},
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )

            sample_path = root / "sample.json"
            sample_path.write_text(
                json.dumps(
                    {
                        "subjects": ["person"],
                        "images": [
                            {"image_id": 3, "file_name": "000000000003.jpg", "truth": {"person": True}},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            person = score_benchmark(
                sample_path,
                records,
            )["subjects"]["person"]

        self.assertEqual(
            person["with_synonyms"]["true_positives"],
            0,
        )
        self.assertEqual(
            person["detector"]["true_positives"],
            1,
        )
        self.assertEqual(
            person["combined"]["true_positives"],
            1,
        )
        # The description never mentions the person, so they disagree.
        self.assertEqual(
            person["both_agree"]["true_positives"],
            0,
        )
        self.assertEqual(
            person["detector_by_score"]["0.5"]["true_positives"],
            1,
        )
        self.assertEqual(
            person["detector_by_score"]["0.7"]["true_positives"],
            0,
        )


class TestChannelOrderCheck(
    unittest.TestCase
):

    def test_order_agreeing_with_labels_is_chosen(
        self,
    ):
        images = [
            {"file_name": "a.jpg", "truth": {"dog": True, "cat": False}},
            {"file_name": "b.jpg", "truth": {"dog": False, "cat": True}},
            {"file_name": "c.jpg", "truth": {"dog": None, "cat": False}},
        ]

        truth_labels = {
            "a.jpg": ["dog"],
            "b.jpg": ["cat"],
            "c.jpg": [],
        }

        def analyze(
            file_path,
            channel_order,
        ):
            labels = (
                truth_labels[file_path.name]
                if channel_order == "bgr"
                else ["cat"]
            )

            return [
                {"label": label, "score": 0.9}
                for label in labels
            ]

        best, agreement = compare_channel_orders(
            images,
            Path("images"),
            analyze,
        )

        self.assertEqual(
            best,
            "bgr",
        )
        self.assertEqual(
            agreement["bgr"],
            1.0,
        )
        self.assertLess(
            agreement["rgb"],
            1.0,
        )


class TestDownloads(
    unittest.TestCase
):

    def test_extract_single_member_from_zip(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "annotations.zip"

            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr(
                    "annotations/instances_val2017.json",
                    '{"images": []}',
                )
                handle.writestr(
                    "annotations/captions_val2017.json",
                    "{}",
                )

            target = extract_zip_member(
                archive,
                "annotations/instances_val2017.json",
                root / "instances_val2017.json",
            )

            self.assertEqual(
                target.read_text(),
                '{"images": []}',
            )
            self.assertFalse(
                (root / "annotations").exists()
            )


if __name__ == "__main__":
    unittest.main()
