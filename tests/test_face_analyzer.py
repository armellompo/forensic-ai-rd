import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.ingestion.images.face_analyzer import (
    analyze_photo,
    cluster_embeddings,
    load_face_models,
    load_person_labels,
    process_faces,
)


def unit(
    vector,
):
    vector = np.asarray(
        vector,
        dtype=np.float32,
    )

    return vector / np.linalg.norm(vector)


# Two "people" whose face vectors are far apart.
ALICE = unit([1, 0.1, 0, 0])
BOB = unit([0, 0, 1, 0.1])

# Image colour decides which faces the fake detector "sees"; a face's
# x position decides whose face it is (left: Alice, right: Bob).
FACES_BY_COLOUR = {
    (255, 0, 0): [("alice", 40)],
    (0, 255, 0): [("alice", 40), ("bob", 200)],
    (0, 0, 255): [],
    (255, 255, 0): [("bob", 200)],
}


def fake_detect(
    image_bgr,
):
    """Return YuNet-style rows: x, y, w, h, 10 landmarks, score."""

    blue, green, red = (
        int(value)
        for value in image_bgr[0, 0]
    )

    rows = []

    for identity, x in FACES_BY_COLOUR[(red, green, blue)]:
        rows.append(
            [x, 30, 60, 60, *([0] * 10), 0.95]
        )

    return np.asarray(
        rows,
        dtype=np.float32,
    ).reshape(-1, 15)


def fake_embed(
    image_bgr,
    face_row,
):
    identity = ALICE if face_row[0] < 100 else BOB
    noise = np.random.default_rng(
        int(face_row[0])
    ).normal(0, 0.02, 4)

    return unit(
        identity + noise
    )


class TestClustering(
    unittest.TestCase
):

    def test_faces_of_the_same_person_are_grouped(
        self,
    ):
        embeddings = np.stack(
            [
                unit(ALICE + [0.02, 0, 0, 0]),
                unit(BOB),
                unit(ALICE),
                unit(ALICE + [0, 0.03, 0, 0]),
                unit(BOB + [0, 0, 0, 0.05]),
            ]
        )

        self.assertEqual(
            cluster_embeddings(
                embeddings
            ),
            [
                "person_001",
                "person_002",
                "person_001",
                "person_001",
                "person_002",
            ],
        )

    def test_largest_group_gets_the_first_number(
        self,
    ):
        embeddings = np.stack(
            [
                unit(BOB),
                unit(ALICE),
                unit(ALICE),
            ]
        )

        self.assertEqual(
            cluster_embeddings(
                embeddings
            ),
            ["person_002", "person_001", "person_001"],
        )

    def test_no_faces_gives_no_groups(
        self,
    ):
        self.assertEqual(
            cluster_embeddings(
                np.zeros((0, 128), dtype=np.float32)
            ),
            [],
        )


class TestFaceAnalyzer(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = (
            tempfile.TemporaryDirectory()
        )

        root = Path(
            self.temporary_directory.name
        )

        self.source_root = root / "Photo data"
        self.record_directory = root / "source_images"
        self.output_directory = root / "faces"

        self.source_root.mkdir()
        self.record_directory.mkdir()

        (self.record_directory / "photo_ingestion_summary.json").write_text(
            json.dumps(
                {
                    "source_root": str(self.source_root),
                }
            ),
            encoding="utf-8",
        )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def add_photo(
        self,
        name,
        colour,
        size=(320, 240),
        record_sha256=None,
    ):
        file_path = (
            self.source_root
            / name
        )

        Image.new(
            "RGB",
            size,
            colour,
        ).save(
            file_path,
            "PNG",
        )

        (self.record_directory / f"{name}.json").write_text(
            json.dumps(
                {
                    "file_name": name,
                    "relative_path": name,
                    "sha256": record_sha256 or hashlib.sha256(
                        file_path.read_bytes()
                    ).hexdigest(),
                }
            ),
            encoding="utf-8",
        )

        return file_path

    def process(
        self,
    ):
        return process_faces(
            record_directory=self.record_directory,
            output_directory=self.output_directory,
            detect=fake_detect,
            embed=fake_embed,
        )

    def load_faces(
        self,
    ):
        return json.loads(
            (self.output_directory / "faces.json").read_text(
                encoding="utf-8"
            )
        )

    # Single photo

    def test_boxes_are_fractions_of_the_photo(
        self,
    ):
        file_path = self.add_photo(
            "large.png",
            (0, 255, 0),
            size=(3200, 2400),
        )

        faces = analyze_photo(
            file_path,
            fake_detect,
            fake_embed,
            maximum_side=320,
        )

        self.assertEqual(
            len(faces),
            2,
        )

        # The detector ran on a 320x240 copy; x=40 there is 1/8 across.
        self.assertAlmostEqual(
            faces[0]["box"][0],
            40 / 320,
            places=4,
        )

        for face in faces:
            self.assertTrue(
                all(0 <= value <= 1 for value in face["box"])
            )
            self.assertEqual(
                face["embedding"].shape,
                (4,),
            )

    # Whole collection

    def test_faces_are_found_and_grouped_across_photos(
        self,
    ):
        self.add_photo("a.png", (255, 0, 0))
        self.add_photo("b.png", (0, 255, 0))
        self.add_photo("c.png", (0, 0, 255))
        self.add_photo("d.png", (255, 255, 0))

        summary = self.process()
        faces = self.load_faces()

        self.assertEqual(
            (
                summary["photos_checked"],
                summary["photos_with_faces"],
                summary["face_count"],
                summary["person_groups"],
            ),
            (4, 3, 4, 2),
        )

        groups = {
            face["relative_path"] + f"#{face['face_number']}": face["cluster_id"]
            for face in faces["faces"]
        }

        self.assertEqual(
            groups["a.png#1"],
            groups["b.png#1"],
        )
        self.assertEqual(
            groups["b.png#2"],
            groups["d.png#1"],
        )
        self.assertNotEqual(
            groups["a.png#1"],
            groups["d.png#1"],
        )

    def test_embeddings_are_saved_in_face_order(
        self,
    ):
        self.add_photo("a.png", (255, 0, 0))
        self.add_photo("b.png", (0, 255, 0))

        self.process()

        embeddings = np.load(
            self.output_directory / "face_embeddings.npy"
        )

        self.assertEqual(
            embeddings.shape[0],
            len(self.load_faces()["faces"]),
        )

    def test_contact_sheets_and_label_sheet_are_written(
        self,
    ):
        self.add_photo("a.png", (255, 0, 0))
        self.add_photo("b.png", (0, 255, 0))

        self.process()

        self.assertTrue(
            (self.output_directory / "groups" / "person_001.jpg").is_file()
        )
        self.assertTrue(
            (self.output_directory / "groups" / "person_002.jpg").is_file()
        )

        with (self.output_directory / "person_labels.csv").open(
            encoding="utf-8-sig",
        ) as file:
            rows = list(
                csv.DictReader(file)
            )

        self.assertEqual(
            [row["cluster_id"] for row in rows],
            ["person_001", "person_002"],
        )
        self.assertEqual(
            {row["label"] for row in rows},
            {""},
        )

    def test_existing_labels_are_never_overwritten(
        self,
    ):
        self.add_photo("a.png", (255, 0, 0))

        self.process()

        labels_path = self.output_directory / "person_labels.csv"
        labels_path.write_text(
            "cluster_id,label,face_ids\nperson_001,Alice,x\n",
            encoding="utf-8",
        )

        self.process()

        self.assertIn(
            "Alice",
            labels_path.read_text(
                encoding="utf-8"
            ),
        )

    def test_changed_photo_is_refused_and_others_continue(
        self,
    ):
        self.add_photo(
            "changed.png",
            (255, 0, 0),
            record_sha256="0" * 64,
        )
        self.add_photo(
            "fine.png",
            (255, 255, 0),
        )

        summary = self.process()

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertIn(
            "changed since",
            summary["failures"][0]["error"],
        )
        self.assertEqual(
            summary["face_count"],
            1,
        )

    # Labels

    def test_labels_attach_to_faces_not_group_numbers(
        self,
    ):
        labels_path = Path(
            self.temporary_directory.name
        ) / "person_labels.csv"

        labels_path.write_text(
            "cluster_id,label,face_ids\n"
            "person_001,Alice,aaa-01;bbb-01\n"
            "person_002,,ccc-01\n"
            "person_003,  Bob ,ddd-02\n",
            encoding="utf-8-sig",
        )

        self.assertEqual(
            load_person_labels(
                labels_path
            ),
            {
                "aaa-01": "Alice",
                "bbb-01": "Alice",
                "ddd-02": "Bob",
            },
        )

    def test_missing_label_sheet_means_no_labels(
        self,
    ):
        self.assertEqual(
            load_person_labels(
                Path(self.temporary_directory.name) / "none.csv"
            ),
            {},
        )

    # Models

    def test_missing_models_explain_how_to_download(
        self,
    ):
        with self.assertRaisesRegex(
            FileNotFoundError,
            "face_detection_yunet",
        ):
            load_face_models(
                Path(self.temporary_directory.name) / "no-models"
            )


if __name__ == "__main__":
    unittest.main()
