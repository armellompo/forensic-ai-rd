import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.casia_benchmark import (
    parse_casia_name,
    prepare,
    score,
    score_pscc,
)


# The fake detectors tell the kinds apart by image size.
SIZES = {
    "authentic": (60, 40),
    "splice": (70, 50),
    "copy_move": (80, 60),
}


class TestParseCasiaName(
    unittest.TestCase
):

    def test_names_are_read(
        self,
    ):
        self.assertEqual(
            parse_casia_name("Au_ani_00001.jpg"),
            ("authentic", "Au_ani_00001"),
        )
        self.assertEqual(
            parse_casia_name("Tp_D_CRN_S_N_cha00063_art00014_11818.tif"),
            ("splice", "Tp_D_CRN_S_N_cha00063_art00014_11818"),
        )
        self.assertEqual(
            parse_casia_name("Tp_S_NRN_S_N_arc00013_arc00013_01113.jpg"),
            ("copy_move", "Tp_S_NRN_S_N_arc00013_arc00013_01113"),
        )
        self.assertEqual(
            parse_casia_name("Tp_D_CRN_S_N_cha00063_art00014_11818_gt.png"),
            ("mask", "Tp_D_CRN_S_N_cha00063_art00014_11818"),
        )
        self.assertIsNone(
            parse_casia_name("readme.txt")
        )


class TestCasiaBenchmark(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)

        images = self.directory / "data" / "CASIA2"
        (images / "Au").mkdir(parents=True)
        (images / "Tp").mkdir()
        masks = self.directory / "data" / "groundtruth"
        masks.mkdir()

        def save(
            folder,
            name,
            kind,
            image_format,
        ):
            Image.new("RGB", SIZES[kind], (120, 120, 120)).save(
                folder / name,
                image_format,
            )

        save(images / "Au", "Au_ani_00001.jpg", "authentic", "JPEG")
        save(images / "Au", "Au_arc_00002.jpg", "authentic", "JPEG")
        save(images / "Tp", "Tp_D_xxx_00001.jpg", "splice", "JPEG")
        save(images / "Tp", "Tp_D_xxx_00002.tif", "splice", "TIFF")
        save(images / "Tp", "Tp_S_yyy_00003.jpg", "copy_move", "JPEG")
        save(images / "Tp", "Tp_S_yyy_00004.jpg", "copy_move", "JPEG")

        mask = Image.new("L", SIZES["splice"], 0)
        mask.paste(255, (10, 10, 40, 40))
        mask.save(masks / "Tp_D_xxx_00001_gt.png")

        (images / "readme.txt").write_text("notes", encoding="utf-8")

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_prepare_samples_each_kind_and_finds_masks(
        self,
    ):
        prepared = prepare(
            self.directory,
            seed=0,
            authentic=2,
            per_type=2,
        )

        kinds = sorted(entry["kind"] for entry in prepared["entries"])

        self.assertEqual(
            kinds,
            ["authentic", "authentic", "copy_move", "copy_move", "splice", "splice"],
        )
        self.assertEqual(
            prepared["available"],
            {"authentic": 2, "splice": 2, "copy_move": 2, "masks": 1},
        )
        self.assertEqual(
            prepared["unmatched_files"],
            1,
        )

        formats = {
            entry["path"].rsplit("/", 1)[-1]: entry["format"]
            for entry in prepared["entries"]
        }

        self.assertEqual(
            formats["Tp_D_xxx_00002.tif"],
            "TIFF",
        )

        with_mask = [entry for entry in prepared["entries"] if entry["mask"]]

        self.assertEqual(
            len(with_mask),
            1,
        )

    def test_missing_masks_are_warned_about(
        self,
    ):
        for mask in (self.directory / "data").rglob("*_gt.png"):
            mask.unlink()

        prepared = prepare(
            self.directory,
            seed=0,
            authentic=2,
            per_type=2,
        )

        self.assertEqual(
            len(prepared["warnings"]),
            1,
        )
        self.assertIn(
            "location",
            prepared["warnings"][0],
        )

    def test_score_measures_both_detectors(
        self,
    ):
        prepare(
            self.directory,
            seed=0,
            authentic=2,
            per_type=2,
        )

        def splice_scorer(
            image,
            level,
        ):
            spliced = image.size == SIZES["splice"]

            return {
                "score": 0.999 if spliced else 0.1,
                "peak": [12, 12, 30, 30] if spliced else [0, 0, 5, 5],
                "windows_above": 1 if spliced else 0,
            }

        def copy_move_detector(
            path,
        ):
            copied = Path(path).name.startswith("Tp_S_")
            count = 20 if copied else 0

            return {
                "inliers": count,
                "points": {"a": [[5, 5]] * count, "b": [[50, 30]] * count},
            }

        report = score(
            self.directory,
            splice_scorer=splice_scorer,
            copy_move_detector=copy_move_detector,
            flag_level=0.995,
        )

        network = report["splice_network"]

        self.assertEqual(
            network["all"]["auc"],
            1.0,
        )
        self.assertEqual(
            (network["all"]["detected"]["count"], network["all"]["false_alarms"]["count"]),
            (2, 0),
        )
        self.assertEqual(
            network["jpeg_only"]["spliced"],
            1,
        )
        self.assertEqual(
            network["all"]["located"],
            1,
        )
        self.assertEqual(
            network["on_copy_moves"]["count"],
            0,
        )

        copy_move = report["copy_move"]

        self.assertEqual(
            (copy_move["detected"]["count"], copy_move["false_alarms"]["count"]),
            (2, 0),
        )
        self.assertEqual(
            copy_move["on_splices"]["count"],
            0,
        )

    def test_pscc_is_scored_with_its_own_rule_and_the_masks(
        self,
    ):
        prepare(
            self.directory,
            seed=0,
            authentic=2,
            per_type=2,
        )

        def pscc_scorer(
            image,
        ):
            width, height = image.size
            edited = image.size != SIZES["authentic"]
            spliced = image.size == SIZES["splice"]
            mask = np.zeros((height, width))

            # Inside the true pasted region, which is (10, 10) to (40, 40).
            if spliced:
                mask[15:35, 15:35] = 0.9

            return {
                "score": 0.9 if edited else 0.1,
                "suspected": edited,
                "mask": mask,
                "peak": [20, 20] if spliced else [0, 0],
            }

        report = score_pscc(
            self.directory,
            scorer=pscc_scorer,
        )

        splices = report["splices"]

        self.assertEqual(report["flag_level"], 0.5)
        self.assertEqual(splices["all"]["auc"], 1.0)
        self.assertEqual(
            (splices["all"]["detected"]["count"], splices["all"]["false_alarms"]["count"]),
            (2, 0),
        )
        self.assertEqual(splices["jpeg_only"]["edited"], 1)
        self.assertEqual(report["copy_moves"]["all"]["detected"]["count"], 2)

        location = report["location"]

        # One splice has a mask; its peak is inside and its mask overlaps.
        self.assertEqual(location["with_mask"], 1)
        self.assertEqual(location["peak_inside"]["count"], 1)
        self.assertGreater(location["mean_f1"], 0.3)
        self.assertLess(location["by_luck"], 0.5)


if __name__ == "__main__":
    unittest.main()
