import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.casia_benchmark import (
    PSCC_RESULTS_FILE,
    RESULTS_FILE,
    make_figures,
)
from src.evaluation.charts import (
    open_figures,
    roc_points,
    rule_point,
)


def made_up_results(
    seed=0,
):
    """Results files shaped like the CASIA ones, with made-up scores."""

    rng = np.random.default_rng(seed)
    pscc_rows = []
    own_rows = []

    for kind, formats in (
        ("authentic", {"JPEG": 60, "BMP": 4}),
        ("splice", {"JPEG": 40, "TIFF": 25}),
        ("copy_move", {"JPEG": 20, "TIFF": 30}),
    ):
        for image_format, count in formats.items():
            for _ in range(count):
                edited = kind != "authentic"
                score = float(rng.beta(2, 3) if edited else rng.beta(1, 8))

                pscc_rows.append(
                    {
                        "kind": kind,
                        "format": image_format,
                        "pscc_score": score,
                        "pscc_flagged": score >= 0.5,
                        "has_mask": kind == "splice",
                        "peak_inside": bool(rng.random() < 0.7),
                        "region_share": float(rng.uniform(0.05, 0.3)),
                    }
                )
                own_rows.append(
                    {
                        "kind": kind,
                        "format": image_format,
                        "splice_score": float(rng.random()),
                        "inliers": int(rng.integers(0, 30 if kind == "copy_move" else 8)),
                    }
                )

    return (
        {"flag_level": 0.5, "rows": pscc_rows},
        {"flag_level": 0.8, "minimum_inliers": 10, "rows": own_rows},
    )


class TestRocPoints(
    unittest.TestCase
):

    def test_a_perfect_ranking_goes_straight_up(
        self,
    ):
        false_alarms, caught = roc_points(np.array([0.9, 0.8, 0.2, 0.1]), np.array([True, True, False, False]))

        self.assertEqual(list(false_alarms), [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual(list(caught), [0.0, 0.5, 1.0, 1.0, 1.0])

    def test_tied_scores_move_together(
        self,
    ):
        false_alarms, caught = roc_points(np.array([0.5, 0.5, 0.5, 0.5]), np.array([True, False, True, False]))

        self.assertEqual(list(false_alarms), [0.0, 1.0])
        self.assertEqual(list(caught), [0.0, 1.0])

    def test_a_rule_gives_one_point(
        self,
    ):
        scores = np.array([0.9, 0.4, 0.6, 0.1])
        labels = np.array([True, True, False, False])

        self.assertEqual(rule_point(scores, labels, 0.5), (0.5, 0.5))


class TestCasiaFigures(
    unittest.TestCase
):

    def test_figures_are_drawn_from_the_saved_results(
        self,
    ):
        pscc, own = made_up_results()

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / PSCC_RESULTS_FILE).write_text(json.dumps(pscc), encoding="utf-8")
            (directory / RESULTS_FILE).write_text(json.dumps(own), encoding="utf-8")

            saved = make_figures(directory, directory / "figures")

            self.assertEqual(
                [path.name for path in saved],
                ["casia_roc.png", "casia_formats.png", "casia_location.png", "casia_scores.png"],
            )

            for path in saved:
                with Image.open(path) as image:
                    self.assertGreater(image.width, 600)

    def test_pscc_results_alone_are_enough(
        self,
    ):
        pscc, _ = made_up_results()

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / PSCC_RESULTS_FILE).write_text(json.dumps(pscc), encoding="utf-8")

            self.assertEqual(len(make_figures(directory, directory / "figures")), 4)


class TestOpenFigures(
    unittest.TestCase
):

    def test_every_chart_is_opened_and_a_failure_does_not_stop_the_rest(
        self,
    ):
        opened = []

        def opener(
            path,
        ):
            if path.name == "broken.png":
                raise OSError("no image viewer")

            opened.append(path.name)

        open_figures([Path("roc.png"), Path("broken.png"), Path("scores.png")], opener=opener)

        self.assertEqual(opened, ["roc.png", "scores.png"])


if __name__ == "__main__":
    unittest.main()
