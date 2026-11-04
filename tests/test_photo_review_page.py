import json
import tempfile
import threading
import unittest
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.photo_description_eval import (
    accuracy_figure,
    read_review_sheet,
    score_reviews,
    write_review_sheet,
)
from src.evaluation.photo_review_page import (
    DISPLAY_SIDE,
    ReviewSession,
    make_server,
)


GRADES = {
    "subject_correct": "yes",
    "grade": "partly",
    "invented_details": "1",
    "wrong_details": "0",
    "missed_important": "no",
    "notes": "colour of the car is wrong",
}


class TestPhotoReviewPage(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.source_root = root / "photos"
        self.source_root.mkdir()

        rng = np.random.default_rng(0)
        Image.fromarray(rng.integers(0, 255, (1200, 2400, 3), dtype=np.uint8)).save(self.source_root / "wide.jpg")
        Image.fromarray(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)).save(self.source_root / "small.png")

        self.sheet = root / "review.csv"
        write_review_sheet(
            [
                {"relative_path": "small.png", "description": "A small test photo.", "objects": ["box"], "people_count": 0},
                {"relative_path": "wide.jpg", "description": "A wide test photo, été.", "objects": [], "people_count": 1},
            ],
            self.sheet,
        )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_answers_are_saved_into_the_sheet_and_grading_resumes(
        self,
    ):
        session = ReviewSession(self.sheet, self.source_root)
        self.assertEqual(session.first_ungraded(), 0)

        session.save(0, GRADES)

        rows = read_review_sheet(self.sheet)
        self.assertEqual(rows[0]["grade"], "partly")
        self.assertEqual(rows[0]["notes"], "colour of the car is wrong")
        self.assertEqual(rows[1]["description"], "A wide test photo, été.")
        self.assertEqual(ReviewSession(self.sheet, self.source_root).first_ungraded(), 1)

        # The score step reads what the page saved.
        report = score_reviews(rows)
        self.assertEqual((report["graded_photos"], report["ungraded_photos"]), (1, 1))

    def test_the_scores_are_drawn_as_a_chart(
        self,
    ):
        session = ReviewSession(self.sheet, self.source_root)
        session.save(0, GRADES)
        session.save(1, {**GRADES, "grade": "accurate", "invented_details": "0"})

        report = score_reviews(read_review_sheet(self.sheet))
        chart = accuracy_figure(report, Path(self.temporary_directory.name) / "chart.png")

        self.assertEqual(report["fully_accurate"]["count"], 1)
        self.assertTrue(chart.is_file())

    def test_incomplete_or_invalid_answers_are_refused(
        self,
    ):
        session = ReviewSession(self.sheet, self.source_root)

        with self.assertRaises(ValueError):
            session.save(0, {"subject_correct": "yes"})

        with self.assertRaises(ValueError):
            session.save(0, {**GRADES, "invented_details": "-2"})

        with self.assertRaises(ValueError):
            session.save(5, GRADES)

        self.assertEqual(read_review_sheet(self.sheet)[0]["grade"], "")

    def test_photos_are_shown_as_small_jpegs(
        self,
    ):
        session = ReviewSession(self.sheet, self.source_root)

        for index in (0, 1):
            with Image.open(BytesIO(session.photo(index))) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertLessEqual(max(image.size), DISPLAY_SIDE)

    def test_the_page_loads_saves_and_shows_photos(
        self,
    ):
        server = make_server(ReviewSession(self.sheet, self.source_root), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        address = f"http://127.0.0.1:{server.server_address[1]}"

        try:
            with urllib.request.urlopen(address + "/") as response:
                self.assertIn(b"Photo description grading", response.read())

            with urllib.request.urlopen(address + "/api/items") as response:
                body = json.loads(response.read())
                self.assertEqual((len(body["items"]), body["start"]), (2, 0))

            request = urllib.request.Request(
                address + "/api/grade",
                data=json.dumps({"index": 1, "grades": GRADES}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with urllib.request.urlopen(request) as response:
                self.assertTrue(json.loads(response.read())["items"][1]["graded"])

            with urllib.request.urlopen(address + "/photo/1") as response:
                self.assertEqual(response.headers["Content-Type"], "image/jpeg")

        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(read_review_sheet(self.sheet)[1]["grade"], "partly")


if __name__ == "__main__":
    unittest.main()
