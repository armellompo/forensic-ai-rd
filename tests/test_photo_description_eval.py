import csv
import tempfile
import unittest
from pathlib import Path

from src.evaluation.photo_description_eval import (
    GRADE_COLUMNS,
    read_review_sheet,
    sample_photos,
    score_reviews,
    wilson_interval,
    write_review_sheet,
)


def make_photos(
    count,
):
    return [
        {
            "relative_path": f"IMG_{number:04d}.jpg",
            "file_name": f"IMG_{number:04d}.jpg",
            "capture_time": None,
            "camera_model": "iPhone 12",
            "description": f"Photo number {number}.",
            "objects": ["dog"],
            "visible_text": "",
            "people_count": 0,
            "description_model": "qwen2.5-vl-7b",
        }
        for number in range(count)
    ]


def review_row(
    subject_correct="yes",
    grade="accurate",
    invented_details="0",
    wrong_details="0",
    missed_important="no",
):
    return {
        "subject_correct": subject_correct,
        "grade": grade,
        "invented_details": invented_details,
        "wrong_details": wrong_details,
        "missed_important": missed_important,
    }


class TestSampling(
    unittest.TestCase
):

    def test_same_seed_gives_same_sample(
        self,
    ):
        photos = make_photos(100)

        self.assertEqual(
            sample_photos(photos, size=30, seed=2026),
            sample_photos(photos, size=30, seed=2026),
        )

    def test_different_seed_gives_different_sample(
        self,
    ):
        photos = make_photos(100)

        self.assertNotEqual(
            sample_photos(photos, size=30, seed=2026),
            sample_photos(photos, size=30, seed=7),
        )

    def test_sample_does_not_depend_on_input_order(
        self,
    ):
        photos = make_photos(100)

        self.assertEqual(
            sample_photos(photos, size=30, seed=2026),
            sample_photos(list(reversed(photos)), size=30, seed=2026),
        )

    def test_sample_larger_than_collection_takes_everything(
        self,
    ):
        self.assertEqual(
            len(sample_photos(make_photos(5), size=30, seed=2026)),
            5,
        )


class TestReviewSheet(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = (
            tempfile.TemporaryDirectory()
        )

        self.sheet_path = Path(
            self.temporary_directory.name
        ) / "evaluation" / "photo_description_review.csv"

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_sheet_opens_in_excel_with_empty_grade_columns(
        self,
    ):
        write_review_sheet(
            sample_photos(make_photos(3), size=3, seed=1),
            self.sheet_path,
            seed=1,
        )

        # Excel needs the UTF-8 byte-order mark to show accents correctly.
        self.assertTrue(
            self.sheet_path.read_bytes().startswith(b"\xef\xbb\xbf")
        )

        rows = read_review_sheet(
            self.sheet_path
        )

        self.assertEqual(
            len(rows),
            3,
        )
        self.assertEqual(
            rows[0]["description"],
            "Photo number 0.",
        )

        for column in GRADE_COLUMNS:
            self.assertEqual(
                rows[0][column],
                "",
            )

    def test_existing_sheet_is_not_overwritten(
        self,
    ):
        photos = sample_photos(make_photos(3), size=3, seed=1)

        write_review_sheet(
            photos,
            self.sheet_path,
            seed=1,
        )

        with self.assertRaisesRegex(
            FileExistsError,
            "already graded",
        ):
            write_review_sheet(
                photos,
                self.sheet_path,
                seed=1,
            )

        write_review_sheet(
            photos,
            self.sheet_path,
            seed=1,
            overwrite=True,
        )

    def test_sheet_saved_by_excel_in_windows_encoding_still_reads(
        self,
    ):
        self.sheet_path.parent.mkdir(
            parents=True,
        )

        with self.sheet_path.open(
            "w",
            encoding="cp1252",
            newline="",
        ) as file:
            writer = csv.writer(
                file
            )
            writer.writerow(
                ["relative_path", "description", *GRADE_COLUMNS, "notes"]
            )
            writer.writerow(
                ["café.jpg", "A café sign.", "yes", "accurate", "0", "0", "no", ""]
            )

        rows = read_review_sheet(
            self.sheet_path
        )

        self.assertEqual(
            rows[0]["relative_path"],
            "café.jpg",
        )


class TestScoring(
    unittest.TestCase
):

    def test_scores_graded_rows(
        self,
    ):
        rows = [
            review_row(),
            review_row(),
            review_row(
                grade="partly",
                wrong_details="1",
            ),
            review_row(
                grade="partly",
                invented_details="2",
            ),
            review_row(
                subject_correct="no",
                grade="wrong",
                invented_details="1",
                missed_important="yes",
            ),
        ]

        report = score_reviews(
            rows
        )

        self.assertEqual(
            report["graded_photos"],
            5,
        )
        self.assertEqual(
            report["subject_correct"]["count"],
            4,
        )
        self.assertEqual(
            report["grades"],
            {"accurate": 2, "partly": 2, "wrong": 1},
        )
        self.assertEqual(
            report["fully_accurate"]["count"],
            2,
        )
        self.assertEqual(
            report["photos_with_invented_details"]["count"],
            2,
        )
        self.assertEqual(
            report["invented_details_total"],
            3,
        )
        self.assertAlmostEqual(
            report["invented_details_per_photo"],
            0.6,
        )
        self.assertEqual(
            report["missed_important"]["count"],
            1,
        )

    def test_blank_rows_are_counted_as_ungraded(
        self,
    ):
        rows = [
            review_row(),
            review_row(
                subject_correct="",
                grade="",
                invented_details="",
                wrong_details="",
                missed_important="",
            ),
        ]

        report = score_reviews(
            rows
        )

        self.assertEqual(
            (
                report["graded_photos"],
                report["ungraded_photos"],
            ),
            (1, 1),
        )

    def test_short_answers_are_accepted(
        self,
    ):
        report = score_reviews(
            [
                review_row(
                    subject_correct="Y",
                    grade="P",
                    missed_important="n",
                ),
                review_row(
                    subject_correct="No",
                    grade="Partial",
                ),
            ]
        )

        self.assertEqual(
            report["grades"],
            {"accurate": 0, "partly": 2, "wrong": 0},
        )

    def test_invalid_values_name_the_row(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "row 3.*grade",
        ):
            score_reviews(
                [
                    review_row(),
                    review_row(
                        grade="kind of",
                    ),
                ]
            )

    def test_half_filled_row_is_an_error(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "row 2",
        ):
            score_reviews(
                [
                    review_row(
                        grade="",
                    ),
                ]
            )

    def test_wilson_interval(
        self,
    ):
        low, high = wilson_interval(
            24,
            30,
        )

        self.assertAlmostEqual(
            low,
            0.627,
            places=2,
        )
        self.assertAlmostEqual(
            high,
            0.905,
            places=2,
        )

        low, high = wilson_interval(
            0,
            30,
        )

        self.assertEqual(
            low,
            0.0,
        )
        self.assertLess(
            high,
            0.15,
        )


if __name__ == "__main__":
    unittest.main()
