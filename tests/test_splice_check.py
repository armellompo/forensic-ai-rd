import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.ingestion.images.splice_check import (
    process_splice_checks,
)
from tests.test_copy_move import texture


# The fake network recognises the "spliced" photo by its size.
SPLICED_SIZE = (200, 150)


def fake_scorer(
    image,
    level,
):
    spliced = image.size == SPLICED_SIZE
    score = 0.9 if spliced else 0.2

    return {
        "score": score,
        "peak": [32, 32, 96, 96],
        "windows": 12,
        "windows_above": 3 if spliced else 0,
        "top_scores": [score],
    }


class TestSpliceCheck(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()

        root = Path(self.temporary_directory.name)

        self.source_root = root / "Photo data"
        self.record_directory = root / "source_images"
        self.source_root.mkdir()
        self.record_directory.mkdir()

        (self.record_directory / "photo_ingestion_summary.json").write_text(
            json.dumps({"source_root": str(self.source_root)}),
            encoding="utf-8",
        )

        self.spliced = self.add_photo("spliced.jpg", "JPEG", SPLICED_SIZE)
        self.plain = self.add_photo("plain.jpg", "JPEG", (160, 120))
        self.screenshot = self.add_photo("screen.png", "PNG", (160, 120))

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def add_photo(
        self,
        name,
        image_format,
        size,
    ):
        path = self.source_root / name
        Image.fromarray(texture(*size)).save(path, image_format)

        record = {
            "file_name": name,
            "relative_path": name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "image_format": image_format,
            "visual_description": {"description": "kept"},
        }

        record_path = self.record_directory / f"{name}.json"
        record_path.write_text(json.dumps(record), encoding="utf-8")

        return record_path

    def load(
        self,
        record_path,
    ):
        return json.loads(record_path.read_text(encoding="utf-8"))

    def test_scores_are_saved_and_flags_counted_by_format(
        self,
    ):
        summary = process_splice_checks(
            self.record_directory,
            scorer=fake_scorer,
            flag_level=0.5,
        )

        check = self.load(self.spliced)["splice_check"]

        self.assertTrue(
            check["suspected"]
        )
        self.assertEqual(
            (check["score"], check["windows_above"], check["flag_level"]),
            (0.9, 3, 0.5),
        )
        self.assertFalse(
            self.load(self.plain)["splice_check"]["suspected"]
        )
        self.assertEqual(
            self.load(self.plain)["visual_description"]["description"],
            "kept",
        )
        self.assertEqual(
            (summary["by_format"]["JPEG"]["photos"], summary["by_format"]["JPEG"]["flagged"]),
            (2, 1),
        )
        self.assertEqual(
            (summary["by_format"]["other"]["photos"], summary["by_format"]["other"]["flagged"]),
            (1, 0),
        )
        self.assertEqual(
            [item["relative_path"] for item in summary["flagged"]],
            ["spliced.jpg"],
        )

    def test_without_a_flag_level_scores_are_kept_but_nothing_is_flagged(
        self,
    ):
        summary = process_splice_checks(
            self.record_directory,
            scorer=fake_scorer,
            flag_level=None,
        )

        self.assertEqual(
            summary["flagged"],
            [],
        )
        self.assertEqual(
            self.load(self.spliced)["splice_check"]["score"],
            0.9,
        )

    def test_changed_photo_is_refused(
        self,
    ):
        record = self.load(self.plain)
        record["sha256"] = "1" * 64
        self.plain.write_text(json.dumps(record), encoding="utf-8")

        summary = process_splice_checks(
            self.record_directory,
            scorer=fake_scorer,
            flag_level=0.5,
        )

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertNotIn(
            "splice_check",
            self.load(self.plain),
        )


if __name__ == "__main__":
    unittest.main()
