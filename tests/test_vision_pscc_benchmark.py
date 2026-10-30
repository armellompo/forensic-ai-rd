import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.vision_benchmark import (
    SAMPLE_FILE,
)
from src.evaluation.vision_pscc_benchmark import (
    choose_full_size,
    make_figures,
    run,
    run_sizes,
    sizes_figure,
)


# The fake network "flags" the first phone's photos, recognised by their size.
FLAGGED_SIZE = (80, 60)


def shrunk_scorer(
    image,
):
    flagged = image.size == FLAGGED_SIZE

    return {"score": 0.9 if flagged else 0.1, "suspected": flagged, "mask_share": 0.8 if flagged else 0.0}


def full_scorer(
    image,
):
    flagged = image.size == FLAGGED_SIZE

    return {
        "score": 0.95 if flagged else 0.2,
        "suspected": flagged,
        "mask_share": 0.9 if flagged else 0.0,
        "tiles": 4,
        "tiles_flagged": 3 if flagged else 0,
    }


class TestVisionPscc(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        rng = np.random.default_rng(0)
        files = {}

        for device, size in (("D01_Samsung_GalaxyS3Mini", FLAGGED_SIZE), ("D02_Apple_iPhone4s", (64, 48))):
            natives = []

            for number in range(3):
                path = Path("images") / device / "nat" / f"{device}_nat_{number}.jpg"
                (self.directory / path).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(self.directory / path)
                natives.append(str(path))

            files[device] = {"flat": [], "nat": natives, "natWA": []}

        self.sample = {"files": files}
        (self.directory / SAMPLE_FILE).write_text(json.dumps(self.sample), encoding="utf-8")

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_a_fixed_few_photos_per_phone_are_checked_at_full_size(
        self,
    ):
        chosen = choose_full_size(self.sample, per_phone=1, seed=7)

        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen, choose_full_size(self.sample, per_phone=1, seed=7))

    def test_every_flag_counts_as_a_false_alarm(
        self,
    ):
        report = run(self.directory, shrunk_scorer, full_scorer, per_phone=1)
        summary = report["summary"]

        self.assertEqual((summary["photos"], summary["shrunk"]["count"]), (6, 3))
        self.assertEqual((summary["full_size_photos"], summary["full_size"]["count"]), (2, 1))
        self.assertEqual(summary["full_size_tiles"]["count"], 3)
        self.assertEqual(summary["same_photos_shrunk"]["count"], 1)
        self.assertEqual(summary["by_phone"]["D01_Samsung_GalaxyS3Mini"]["count"], 3)
        self.assertEqual(summary["by_phone"]["D02_Apple_iPhone4s"]["count"], 0)
        self.assertEqual(summary["shrunk_median_marked_when_flagged"], 0.8)

    def test_charts_are_drawn_from_the_report(
        self,
    ):
        report = run(self.directory, shrunk_scorer, full_scorer, per_phone=1)
        saved = make_figures(report, self.directory / "figures")

        self.assertEqual(
            [path.name for path in saved],
            ["vision_false_alarms.png", "vision_by_phone.png", "vision_scores.png"],
        )
        self.assertTrue(all(path.is_file() for path in saved))

    def test_every_photo_is_scored_at_every_size(
        self,
    ):
        seen = []

        def scorer(
            image,
        ):
            seen.append(max(image.size))
            # "Flags" only the larger sizes, as if the scale caused the false alarms.
            flagged = max(image.size) > 40

            return {"score": 0.9 if flagged else 0.1, "suspected": flagged, "mask_share": 0.5 if flagged else 0.0}

        report = run_sizes(self.directory, scorer, sizes=(32, 64))

        self.assertEqual(sorted(set(seen)), [32, 64])
        self.assertEqual(len(seen), 6 * 2)
        self.assertEqual(report["summary"]["32"]["flagged"]["count"], 0)
        self.assertEqual(report["summary"]["64"]["flagged"]["count"], 6)
        self.assertTrue(sizes_figure(report, self.directory / "sizes.png").is_file())

    def test_photos_can_be_compressed_before_the_check(
        self,
    ):
        formats = []

        def scorer(
            image,
        ):
            formats.append(image.format)

            return {"score": 0.1, "suspected": False, "mask_share": 0.0}

        report = run_sizes(self.directory, scorer, sizes=(32,), jpeg_quality=75)

        self.assertEqual(set(formats), {"JPEG"})
        self.assertEqual(report["jpeg_quality"], 75)

        formats.clear()
        run_sizes(self.directory, scorer, sizes=(32,))

        self.assertEqual(set(formats), {None})


if __name__ == "__main__":
    unittest.main()
