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
    distance_km,
    find_recurring_places,
    load_described_photos,
    load_photo_index,
    matches_filters,
    parse_time_of_day,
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
    detections=None,
):
    record = {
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

    if detections is not None:
        record["object_detections"] = {
            "detections": [
                {"label": label, "score": score, "box": [0, 0, 1, 1]}
                for label, score in detections
            ],
        }

    return record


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

    # Time of day

    def test_time_of_day_presets_and_ranges(
        self,
    ):
        self.assertEqual(
            parse_time_of_day("night"),
            (20, 6),
        )
        self.assertEqual(
            parse_time_of_day("9-17"),
            (9, 17),
        )

        with self.assertRaises(
            ValueError
        ):
            parse_time_of_day("lunchtime")

    def test_time_of_day_filter_wraps_past_midnight(
        self,
    ):
        def photo_at(
            capture_time,
        ):
            return {
                "capture_time": capture_time,
                "objects": [],
                "description": "",
            }

        night = (20, 6)

        self.assertTrue(
            matches_filters(photo_at("2023-05-14T22:10:00"), hours=night)
        )
        self.assertTrue(
            matches_filters(photo_at("2023-05-14T03:00:00-07:00"), hours=night)
        )
        self.assertFalse(
            matches_filters(photo_at("2023-05-14T13:22:05"), hours=night)
        )
        self.assertFalse(
            matches_filters(photo_at(None), hours=night)
        )
        self.assertTrue(
            matches_filters(photo_at("2023-05-14T09:00:00"), hours=(9, 17))
        )
        self.assertFalse(
            matches_filters(photo_at("2023-05-14T17:00:00"), hours=(9, 17))
        )

    # Places

    def test_distance_between_points(
        self,
    ):
        # 0.01 degrees of latitude is about 1.11 km.
        self.assertAlmostEqual(
            distance_km(35.0, -111.0, 35.01, -111.0),
            1.112,
            places=2,
        )

    def test_near_filter(
        self,
    ):
        photos = {
            photo["relative_path"]: photo
            for photo in self.metadata
        }

        near_point = (33.4, -112.0)

        self.assertTrue(
            matches_filters(
                photos["dog_and_cat.jpg"],
                near=near_point,
                radius_km=1.0,
            )
        )
        self.assertFalse(
            matches_filters(
                photos["dog_and_cat.jpg"],
                near=(33.5, -112.0),
                radius_km=1.0,
            )
        )
        self.assertFalse(
            matches_filters(
                photos["dog_alone.jpg"],
                near=near_point,
                radius_km=1.0,
            )
        )

    def test_recurring_places_need_several_dates(
        self,
    ):
        def located(
            name,
            capture_time,
            latitude,
            longitude,
        ):
            return {
                "relative_path": name,
                "capture_time": capture_time,
                "gps": {"latitude": latitude, "longitude": longitude},
            }

        photos = [
            # The deck: three dates, a few metres apart.
            located("deck_2019.jpg", "2019-11-03T15:38:56", 35.185036, -111.583603),
            located("deck_2024.jpg", "2024-12-25T13:16:54-07:00", 35.184978, -111.584267),
            located("deck_2026.jpg", "2026-03-11T16:34:14-07:00", 35.185019, -111.584253),
            # A trip: two photos, same day.
            located("trip_a.jpg", "2025-12-09T08:05:50", -0.089217, -78.599992),
            located("trip_b.jpg", "2025-12-09T16:26:14", -0.089300, -78.600100),
            # No GPS.
            {"relative_path": "no_gps.jpg", "capture_time": "2020-01-01T00:00:00", "gps": None},
        ]

        places = find_recurring_places(
            photos,
            radius_km=0.15,
            minimum_dates=2,
        )

        self.assertEqual(
            len(places),
            1,
        )
        self.assertEqual(
            places[0]["photos"],
            ["deck_2019.jpg", "deck_2024.jpg", "deck_2026.jpg"],
        )
        self.assertEqual(
            places[0]["dates"],
            ["2019-11-03", "2024-12-25", "2026-03-11"],
        )

    # Object detections

    def detected_photo(
        self,
    ):
        (self.record_directory / "kitchen.jpg.json").write_text(
            json.dumps(
                photo_record(
                    "kitchen.jpg",
                    "A kitchen counter with a cutting board.",
                    ["counter", "cutting board"],
                    detections=[
                        ("knife", 0.81),
                        ("cell phone", 0.52),
                        ("backpack", 0.2),
                    ],
                )
            ),
            encoding="utf-8",
        )

        return {
            photo["relative_path"]: photo
            for photo in load_described_photos(
                self.record_directory
            )
        }["kitchen.jpg"]

    def test_detected_object_is_found_when_the_description_misses_it(
        self,
    ):
        self.assertTrue(
            matches_filters(
                self.detected_photo(),
                required_objects=["knife"],
            )
        )

    def test_weak_detections_are_ignored(
        self,
    ):
        photo = self.detected_photo()

        self.assertFalse(
            matches_filters(
                photo,
                required_objects=["backpack"],
            )
        )
        self.assertTrue(
            matches_filters(
                photo,
                required_objects=["backpack"],
                detection_score=0.1,
            )
        )

    def test_detections_can_be_switched_off(
        self,
    ):
        self.assertFalse(
            matches_filters(
                self.detected_photo(),
                required_objects=["knife"],
                detection_score=None,
            )
        )

    def test_descriptions_can_be_switched_off(
        self,
    ):
        photo = self.detected_photo()

        self.assertFalse(
            matches_filters(
                photo,
                required_objects=["counter"],
                use_descriptions=False,
            )
        )
        self.assertTrue(
            matches_filters(
                photo,
                required_objects=["knife"],
                use_descriptions=False,
            )
        )

    def test_short_words_match_detector_labels(
        self,
    ):
        self.assertTrue(
            matches_filters(
                self.detected_photo(),
                required_objects=["phone"],
            )
        )

    def raccoon_photo(
        self,
    ):
        (self.record_directory / "raccoons.jpg.json").write_text(
            json.dumps(
                photo_record(
                    "raccoons.jpg",
                    "Two raccoons in green foliage.",
                    ["raccoon", "foliage"],
                    detections=[("cat", 0.71), ("dog", 0.38)],
                )
            ),
            encoding="utf-8",
        )

        (self.record_directory / "dog_seen.jpg.json").write_text(
            json.dumps(
                photo_record(
                    "dog_seen.jpg",
                    "A dog on a couch.",
                    ["dog", "couch"],
                    detections=[("dog", 0.9)],
                )
            ),
            encoding="utf-8",
        )

        return {
            photo["relative_path"]: photo
            for photo in load_described_photos(
                self.record_directory
            )
        }

    def test_agreement_mode_needs_both_sources(
        self,
    ):
        photos = self.raccoon_photo()

        self.assertTrue(
            matches_filters(
                photos["raccoons.jpg"],
                required_objects=["cat"],
            )
        )
        self.assertFalse(
            matches_filters(
                photos["raccoons.jpg"],
                required_objects=["cat"],
                require_agreement=True,
            )
        )
        self.assertTrue(
            matches_filters(
                photos["dog_seen.jpg"],
                required_objects=["dog"],
                require_agreement=True,
            )
        )

    def test_results_say_where_each_match_came_from(
        self,
    ):
        photos = list(
            self.raccoon_photo().values()
        )

        embeddings, metadata = build_photo_index(
            photos,
            fake_encode,
        )

        results = {
            result["relative_path"]: result
            for result in search_photos(
                "",
                embeddings,
                metadata,
                fake_encode,
                required_objects=["dog"],
            )
        }

        self.assertEqual(
            results["raccoons.jpg"]["object_matches"],
            {"dog": "detector only"},
        )
        self.assertEqual(
            results["dog_seen.jpg"]["object_matches"],
            {"dog": "both"},
        )
        self.assertEqual(
            results["dog_and_cat.jpg"]["object_matches"],
            {"dog": "description only"},
        )

    def test_confident_detections_are_indexed_as_text(
        self,
    ):
        text = build_photo_text(
            photo_record(
                "kitchen.jpg",
                "A kitchen counter.",
                ["counter"],
                detections=[("knife", 0.81), ("backpack", 0.2)],
            )
        )

        self.assertIn(
            "Detected: knife",
            text,
        )
        self.assertNotIn(
            "backpack",
            text,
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
