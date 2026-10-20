import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.comofod_benchmark import (
    false_alarm_spread,
    parse_name,
    prepare,
    score,
)


class TestParseName(
    unittest.TestCase
):

    def test_names_are_read(
        self,
    ):
        self.assertEqual(
            parse_name("001_F.png"),
            ("001", "F", "none"),
        )
        self.assertEqual(
            parse_name("017_O_JC3.jpg"),
            ("017", "O", "JC3"),
        )
        self.assertEqual(
            parse_name("200_B.png"),
            ("200", "B", "none"),
        )
        self.assertIsNone(
            parse_name("readme.txt")
        )


class TestComofodBenchmark(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)

        data = self.directory / "data" / "CoMoFoD_small"
        data.mkdir(parents=True)

        grey = Image.new("RGB", (64, 64), (128, 128, 128))

        for number in ("001", "002"):
            for kind in ("F", "O"):
                grey.save(data / f"{number}_{kind}.png")
                grey.save(data / f"{number}_{kind}_JC1.jpg")

            mask = Image.new("L", (64, 64), 0)
            mask.paste(255, (10, 10, 30, 30))
            mask.save(data / f"{number}_B.png")

        (data / "readme.txt").write_text("notes", encoding="utf-8")

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_prepare_pairs_photos_with_their_masks(
        self,
    ):
        prepared = prepare(
            self.directory
        )

        self.assertEqual(
            len(prepared["entries"]),
            8,
        )
        self.assertEqual(
            prepared["unmatched_files"],
            1,
        )

        for entry in prepared["entries"]:
            self.assertEqual(
                entry["forged"],
                entry["kind"] == "F",
            )

            if entry["forged"]:
                self.assertTrue(
                    entry["mask"].endswith("_B.png")
                )

    def test_score_counts_per_processing(
        self,
    ):
        prepare(
            self.directory
        )

        def fake_detector(
            path,
        ):
            name = Path(path).name

            if name == "001_F.png":
                return {"inliers": 25, "points": {"a": [[15, 15]] * 25, "b": [[50, 50]] * 25}}

            if name == "002_F.png":
                return {"inliers": 7, "points": {"a": [[50, 50]] * 7, "b": [[55, 55]] * 7}}

            if name == "001_O_JC1.jpg":
                return {"inliers": 12, "points": {"a": [[1, 1]] * 12, "b": [[60, 60]] * 12}}

            return {"inliers": 0, "points": {"a": [], "b": []}}

        report = score(
            self.directory,
            detector=fake_detector,
        )

        plain = report["processing"]["none"]
        jpeg = report["processing"]["JC1"]

        self.assertEqual(
            (plain["detected"]["count"], plain["false_alarms"]["count"]),
            (1, 0),
        )
        self.assertEqual(
            (plain["detected_weak"]["count"], plain["located"]),
            (2, 1),
        )
        self.assertEqual(
            (jpeg["detected"]["count"], jpeg["false_alarms"]["count"]),
            (0, 1),
        )
        self.assertEqual(
            (report["overall"]["forged"], report["overall"]["originals"]),
            (4, 4),
        )
        self.assertEqual(
            report["overall"]["detected"]["count"],
            1,
        )
        self.assertEqual(
            report["false_alarm_spread"]["flagged_ever"],
            1,
        )

    def test_false_alarms_are_traced_to_their_originals(
        self,
    ):
        def row(
            number,
            processing,
            inliers,
            forged=False,
        ):
            return {
                "number": number,
                "processing": processing,
                "forged": forged,
                "inliers": inliers,
                "located_share": None,
            }

        spread = false_alarm_spread(
            [
                row("001", "none", 12),
                row("001", "JC1", 15),
                row("001", "JC2", 0),
                row("002", "none", 11),
                row("002", "JC1", 0),
                row("003", "none", 0),
                row("001", "none", 30, forged=True),
            ]
        )

        self.assertEqual(
            spread,
            {
                "originals": 3,
                "flags": 3,
                "flagged_ever": 2,
                "flagged_in_most_versions": 1,
                "flags_from_those": 2,
            },
        )


if __name__ == "__main__":
    unittest.main()
