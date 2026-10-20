import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.face_benchmark import (
    best_threshold,
    choose_central_face,
    clustering_metrics,
    embed_lfw_image,
    list_people_with_min_images,
    parse_lfw_pairs,
    pair_similarities,
    roc_auc,
    verification_metrics,
)


PAIRS_TEXT = """2\t2
Alice\t1\t2
Bob\t1\t3
Alice\t1\tBob\t2
Carol\t2\tDave\t1
Bob\t2\t3
Carol\t1\t2
Alice\t2\tCarol\t1
Dave\t1\tBob\t1
"""


class TestLfwFiles(
    unittest.TestCase
):

    def test_pairs_file_is_parsed_into_folds(
        self,
    ):
        pairs = parse_lfw_pairs(
            PAIRS_TEXT
        )

        self.assertEqual(
            len(pairs),
            8,
        )
        self.assertEqual(
            pairs[0],
            {
                "fold": 0,
                "same": True,
                "first": "Alice/Alice_0001.jpg",
                "second": "Alice/Alice_0002.jpg",
            },
        )
        self.assertEqual(
            pairs[2],
            {
                "fold": 0,
                "same": False,
                "first": "Alice/Alice_0001.jpg",
                "second": "Bob/Bob_0002.jpg",
            },
        )
        self.assertEqual(
            [pair["fold"] for pair in pairs],
            [0, 0, 0, 0, 1, 1, 1, 1],
        )

    def test_people_with_enough_images_are_listed(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for name, count in (("Alice", 3), ("Bob", 1), ("Carol", 2)):
                (root / name).mkdir()

                for number in range(1, count + 1):
                    (root / name / f"{name}_{number:04d}.jpg").write_bytes(
                        b""
                    )

            self.assertEqual(
                list_people_with_min_images(
                    root,
                    minimum_images=2,
                ),
                {
                    "Alice": [
                        "Alice/Alice_0001.jpg",
                        "Alice/Alice_0002.jpg",
                        "Alice/Alice_0003.jpg",
                    ],
                    "Carol": [
                        "Carol/Carol_0001.jpg",
                        "Carol/Carol_0002.jpg",
                    ],
                },
            )


class TestEmbedding(
    unittest.TestCase
):

    def test_face_nearest_the_centre_is_chosen(
        self,
    ):
        rows = np.array(
            [
                [0, 0, 40, 40, *([0] * 10), 0.99],
                [100, 100, 50, 50, *([0] * 10), 0.95],
                [200, 10, 40, 40, *([0] * 10), 0.98],
            ],
            dtype=np.float32,
        )

        self.assertEqual(
            choose_central_face(
                rows,
                width=250,
                height=250,
            )[0],
            100,
        )

    def test_image_without_a_face_gives_no_embedding(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "face.jpg"

            Image.new(
                "RGB",
                (250, 250),
                "gray",
            ).save(
                image_path
            )

            embedding = embed_lfw_image(
                image_path,
                detect=lambda image: np.zeros((0, 15), dtype=np.float32),
                embed=lambda image, row: np.ones(4, dtype=np.float32),
            )

            self.assertIsNone(
                embedding
            )

    def test_missing_embeddings_count_as_different(
        self,
    ):
        embeddings = {
            "a.jpg": np.array([1.0, 0.0], dtype=np.float32),
            "b.jpg": np.array([1.0, 0.0], dtype=np.float32),
            "c.jpg": None,
        }

        pairs = [
            {"fold": 0, "same": True, "first": "a.jpg", "second": "b.jpg"},
            {"fold": 0, "same": True, "first": "a.jpg", "second": "c.jpg"},
        ]

        similarities, failed = pair_similarities(
            pairs,
            embeddings,
        )

        self.assertEqual(
            similarities.tolist(),
            [1.0, -1.0],
        )
        self.assertEqual(
            failed,
            1,
        )


class TestVerificationMetrics(
    unittest.TestCase
):

    def test_best_threshold_separates_the_classes(
        self,
    ):
        similarities = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.4])
        same = np.array([True, True, True, False, False, False])

        threshold, accuracy = best_threshold(
            similarities,
            same,
        )

        self.assertGreater(
            threshold,
            0.4,
        )
        self.assertLessEqual(
            threshold,
            0.7,
        )
        self.assertEqual(
            accuracy,
            1.0,
        )

    def test_fixed_threshold_error_rates(
        self,
    ):
        # 4 same pairs (one missed), 4 different pairs (one false match).
        similarities = np.array([0.9, 0.8, 0.5, 0.1, 0.0, 0.2, 0.6, -0.1])
        same = np.array([True, True, True, True, False, False, False, False])
        folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])

        report = verification_metrics(
            similarities,
            same,
            folds,
            fixed_threshold=0.363,
        )

        fixed = report["fixed_threshold"]

        self.assertAlmostEqual(
            fixed["false_non_match_rate"],
            0.25,
        )
        self.assertAlmostEqual(
            fixed["false_match_rate"],
            0.25,
        )
        self.assertAlmostEqual(
            fixed["accuracy"],
            0.75,
        )

    def test_ten_fold_accuracy_uses_held_out_folds(
        self,
    ):
        rng = np.random.default_rng(0)
        same = np.tile(
            [True] * 30 + [False] * 30,
            10,
        )
        similarities = np.where(
            same,
            rng.normal(0.7, 0.05, same.size),
            rng.normal(0.1, 0.05, same.size),
        )
        folds = np.repeat(
            np.arange(10),
            60,
        )

        report = verification_metrics(
            similarities,
            same,
            folds,
        )

        self.assertEqual(
            len(report["fold_accuracies"]),
            10,
        )
        self.assertGreater(
            report["ten_fold_accuracy_mean"],
            0.99,
        )

    def test_roc_auc(
        self,
    ):
        self.assertEqual(
            roc_auc(
                np.array([0.9, 0.8, 0.1, 0.2]),
                np.array([True, True, False, False]),
            ),
            1.0,
        )
        self.assertEqual(
            roc_auc(
                np.array([0.5, 0.5]),
                np.array([True, False]),
            ),
            0.5,
        )


class TestClusteringMetrics(
    unittest.TestCase
):

    def test_perfect_grouping(
        self,
    ):
        report = clustering_metrics(
            ["g1", "g1", "g2", "g2"],
            ["Alice", "Alice", "Bob", "Bob"],
        )

        self.assertEqual(
            (
                report["pairwise_precision"],
                report["pairwise_recall"],
                report["groups"],
                report["people"],
            ),
            (1.0, 1.0, 2, 2),
        )

    def test_split_and_merged_groups(
        self,
    ):
        # Alice split across two groups; Bob and Carol merged.
        report = clustering_metrics(
            ["g1", "g1", "g2", "g3", "g3", "g3"],
            ["Alice", "Alice", "Alice", "Bob", "Bob", "Carol"],
        )

        # Same-group pairs: g1 has 1, g3 has 3 -> 4; correct: 1 + 1 = 2.
        self.assertAlmostEqual(
            report["pairwise_precision"],
            2 / 4,
        )
        # Same-person pairs: Alice 3, Bob 1 -> 4; found together: 2.
        self.assertAlmostEqual(
            report["pairwise_recall"],
            2 / 4,
        )
        self.assertEqual(
            report["pure_groups"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
