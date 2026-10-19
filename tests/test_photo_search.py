import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.search.photo_search import (
    attach_faces,
    build_photo_index,
    build_photo_text,
    load_described_photos,
    load_photo_index,
    save_photo_index,
    search_photos,
)


VOCABULARY = [
    "dog", "cat", "lizard", "iguana", "deer", "branch",
    "floor", "bed", "car", "street", "person", "phone",
]


def fake_encode(
    texts,
):
    """Bag-of-words vectors: enough to test ranking without a model."""

    vectors = np.zeros(
        (len(texts), len(VOCABULARY)),
        dtype=np.float32,
    )

    for row, text in enumerate(texts):
        words = re.findall(
            r"[a-z]+",
            text.lower(),
        )

        for column, term in enumerate(VOCABULARY):
            vectors[row, column] = words.count(term)

        norm = np.linalg.norm(
            vectors[row]
        )

        if norm:
            vectors[row] /= norm

    return vectors


def photo_record(
    relative_path,
    description,
    objects,
    capture_time=None,
    gps=None,
    people_count=0,
    visible_text="",
):
    return {
        "file_name": Path(relative_path).name,
        "relative_path": relative_path,
        "sha256": relative_path.ljust(64, "0")[:64],
        "exif": {
            "capture_time": capture_time,
            "camera_model": "iPhone 12",
            "gps": gps,
        },
        "visual_description": {
            "description": description,
            "visible_text": visible_text,
            "setting": "indoor",
            "objects": objects,
            "people_count": people_count,
            "model": "qwen2.5-vl-7b",
        },
    }


PHOTOS = [
    photo_record(
        "dog_and_cat.jpg",
        "A dog and a cat sleeping on the floor.",
        ["dog", "cat", "floor"],
        capture_time="2023-05-14T13:22:05",
        gps={"latitude": 33.4, "longitude": -112.0, "altitude_meters": None},
    ),
    photo_record(
        "dog_alone.jpg",
        "A dog lying on a bed.",
        ["dog", "bed"],
        capture_time="2023-06-01T09:00:00",
    ),
    photo_record(
        "iguana.jpg",
        "A large iguana on a branch with scattered leaves.",
        ["iguana", "branch"],
        capture_time="2017-12-13T14:08:23",
    ),
    photo_record(
        "street.jpg",
        "Two people walking past a car on a street.",
        ["person", "car", "street"],
        people_count=2,
    ),
]


class TestPhotoSearch(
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

        self.record_directory = root / "source_images"
        self.record_directory.mkdir()

        for record in PHOTOS:
            (self.record_directory / f"{record['file_name']}.json").write_text(
                json.dumps(record),
                encoding="utf-8",
            )

        self.photos = load_described_photos(
            self.record_directory
        )

        self.embeddings, self.metadata = build_photo_index(
            self.photos,
            fake_encode,
        )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def search(
        self,
        query="",
        **filters,
    ):
        return [
            result["relative_path"]
            for result in search_photos(
                query,
                self.embeddings,
                self.metadata,
                fake_encode,
                **filters,
            )
        ]

    # Index content

    def test_photo_text_combines_description_objects_and_visible_text(
        self,
    ):
        text = build_photo_text(
            photo_record(
                "sign.jpg",
                "A shop front.",
                ["sign", "door"],
                visible_text="OPEN 24 HOURS",
            )
        )

        self.assertIn(
            "A shop front.",
            text,
        )
        self.assertIn(
            "sign, door",
            text,
        )
        self.assertIn(
            "OPEN 24 HOURS",
            text,
        )

    def test_nan_gps_in_older_records_counts_as_no_gps(
        self,
    ):
        record = photo_record(
            "empty_gps.jpg",
            "A cat walking on a wooden deck.",
            ["cat", "deck"],
            gps={
                "latitude": float("nan"),
                "longitude": float("nan"),
                "altitude_meters": None,
            },
        )

        (self.record_directory / "empty_gps.jpg.json").write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        photos = {
            photo["relative_path"]: photo
            for photo in load_described_photos(
                self.record_directory
            )
        }

        self.assertIsNone(
            photos["empty_gps.jpg"]["gps"]
        )

    def test_undescribed_photos_and_summaries_are_not_indexed(
        self,
    ):
        (self.record_directory / "undescribed.jpg.json").write_text(
            json.dumps(
                {
                    "file_name": "undescribed.jpg",
                    "relative_path": "undescribed.jpg",
                    "sha256": "a" * 64,
                    "exif": {},
                }
            ),
            encoding="utf-8",
        )
        (self.record_directory / "photo_ingestion_summary.json").write_text(
            json.dumps({"results": []}),
            encoding="utf-8",
        )

        self.assertEqual(
            len(
                load_described_photos(
                    self.record_directory
                )
            ),
            4,
        )

    # Ranking

    def test_query_ranks_matching_photo_first(
        self,
    ):
        self.assertEqual(
            self.search("iguana on a branch")[0],
            "iguana.jpg",
        )

    def test_results_are_marked_as_model_descriptions(
        self,
    ):
        result = search_photos(
            "dog",
            self.embeddings,
            self.metadata,
            fake_encode,
        )[0]

        self.assertTrue(
            result["model_generated_description"]
        )
        self.assertEqual(
            result["description_model"],
            "qwen2.5-vl-7b",
        )

    # Filters

    def test_required_objects_must_all_be_present(
        self,
    ):
        self.assertEqual(
            self.search(
                "animals",
                required_objects=["dog", "cat"],
            ),
            ["dog_and_cat.jpg"],
        )

    def test_object_terms_match_whole_words_only(
        self,
    ):
        self.assertNotIn(
            "iguana.jpg",
            self.search(
                required_objects=["cat"],
            ),
        )

    def test_object_terms_match_plurals(
        self,
    ):
        self.assertEqual(
            self.search(
                required_objects=["cars"],
            ),
            ["street.jpg"],
        )

    def test_date_range_is_inclusive_and_skips_undated_photos(
        self,
    ):
        self.assertEqual(
            sorted(
                self.search(
                    start_date="2023-05-14",
                    end_date="2023-06-01",
                )
            ),
            ["dog_alone.jpg", "dog_and_cat.jpg"],
        )

    def test_gps_filter(
        self,
    ):
        self.assertEqual(
            self.search(
                require_gps=True,
            ),
            ["dog_and_cat.jpg"],
        )

    def test_minimum_people_filter(
        self,
    ):
        self.assertEqual(
            self.search(
                minimum_people=1,
            ),
            ["street.jpg"],
        )

    def test_filters_without_query_list_photos_by_capture_time(
        self,
    ):
        self.assertEqual(
            self.search(
                required_objects=["dog"],
            ),
            ["dog_and_cat.jpg", "dog_alone.jpg"],
        )

    # Faces

    def with_faces(
        self,
        labels=None,
    ):
        faces_document = {
            "faces": [
                {
                    "face_id": "aaa-01",
                    "relative_path": "dog_and_cat.jpg",
                    "cluster_id": "person_001",
                },
                {
                    "face_id": "bbb-01",
                    "relative_path": "street.jpg",
                    "cluster_id": "person_001",
                },
                {
                    "face_id": "bbb-02",
                    "relative_path": "street.jpg",
                    "cluster_id": "person_002",
                },
            ],
        }

        return attach_faces(
            self.metadata,
            faces_document,
            labels or {},
        )

    def search_with_faces(
        self,
        labels=None,
        query="",
        **filters,
    ):
        return [
            result["relative_path"]
            for result in search_photos(
                query,
                self.embeddings,
                self.with_faces(labels),
                fake_encode,
                **filters,
            )
        ]

    def test_faces_are_attached_with_names_or_group_ids(
        self,
    ):
        photos = {
            photo["relative_path"]: photo
            for photo in self.with_faces(
                {"aaa-01": "Alice", "bbb-01": "Alice"}
            )
        }

        self.assertEqual(
            photos["street.jpg"]["face_count"],
            2,
        )
        self.assertEqual(
            photos["street.jpg"]["persons"],
            ["Alice", "person_002"],
        )
        self.assertEqual(
            photos["iguana.jpg"]["face_count"],
            0,
        )

    def test_without_face_data_face_count_is_unknown(
        self,
    ):
        photos = attach_faces(
            self.metadata,
            None,
            {},
        )

        self.assertIsNone(
            photos[0]["face_count"]
        )

    def test_person_filter_ignores_case(
        self,
    ):
        self.assertEqual(
            self.search_with_faces(
                {"aaa-01": "Alice", "bbb-01": "Alice"},
                required_persons=["alice"],
            ),
            ["dog_and_cat.jpg", "street.jpg"],
        )

    def test_person_and_object_filters_combine(
        self,
    ):
        self.assertEqual(
            self.search_with_faces(
                {"aaa-01": "Alice", "bbb-01": "Alice"},
                required_persons=["Alice"],
                required_objects=["dog"],
            ),
            ["dog_and_cat.jpg"],
        )

    def test_unnamed_groups_can_be_searched_by_id(
        self,
    ):
        self.assertEqual(
            self.search_with_faces(
                required_persons=["person_002"],
            ),
            ["street.jpg"],
        )

    def test_minimum_faces_filter(
        self,
    ):
        self.assertEqual(
            self.search_with_faces(
                minimum_faces=2,
            ),
            ["street.jpg"],
        )

    # Saving

    def test_index_round_trips_through_disk(
        self,
    ):
        index_directory = Path(
            self.temporary_directory.name
        ) / "photo_semantic"

        save_photo_index(
            index_directory,
            self.embeddings,
            self.metadata,
            model_name="test-model",
        )

        embeddings, metadata = load_photo_index(
            index_directory
        )

        np.testing.assert_array_equal(
            embeddings,
            self.embeddings,
        )
        self.assertEqual(
            metadata,
            self.metadata,
        )


if __name__ == "__main__":
    unittest.main()
