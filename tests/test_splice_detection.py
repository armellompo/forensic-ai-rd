import io
import unittest

import cv2
import numpy as np
from PIL import Image

from src.ingestion.images.splice_detection import (
    detect_splicing,
    grid_check,
    noise_check,
)
from tests.test_copy_move import texture


def jpeg_round_trip(
    pixels,
    quality,
):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)

    return np.asarray(Image.open(buffer).convert("RGB"))


# The pasted square: top-left corner and side, in pixels. 101 and 75 are
# not multiples of 8, so the piece's old compression grid is shifted.
CORNER = (101, 75)
SIDE = 96


def peak_in_square(
    peak,
    tolerance=32,
):
    x0, y0, x1, y1 = peak
    centre_x = (x0 + x1) / 2
    centre_y = (y0 + y1) / 2
    left, top = CORNER

    return (
        left - tolerance <= centre_x <= left + SIDE + tolerance
        and top - tolerance <= centre_y <= top + SIDE + tolerance
    )


def paste(
    host,
    piece,
):
    spliced = host.copy()
    left, top = CORNER
    spliced[top : top + SIDE, left : left + SIDE] = piece[:SIDE, :SIDE]

    return spliced


class TestGridCheck(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        host = jpeg_round_trip(texture(480, 360, seed=0), 95)
        donor = jpeg_round_trip(texture(480, 360, seed=9), 50)

        self.untouched = Image.fromarray(jpeg_round_trip(host, 95))
        self.spliced = Image.fromarray(jpeg_round_trip(paste(host, donor), 95))

    def test_piece_with_a_shifted_grid_scores_higher(
        self,
    ):
        spliced = grid_check(self.spliced)
        untouched = grid_check(self.untouched)

        self.assertGreater(
            spliced["score"],
            1.5 * untouched["score"],
        )

    def test_peak_points_at_the_piece(
        self,
    ):
        self.assertTrue(
            peak_in_square(grid_check(self.spliced)["peak"])
        )


class TestNoiseCheck(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        rng = np.random.default_rng(4)

        smooth = cv2.GaussianBlur(
            texture(480, 360, seed=2).astype(np.float64),
            (0, 0),
            4.0,
        )

        def noisy(
            sigma,
        ):
            pixels = smooth + rng.normal(0, sigma, smooth.shape)

            return np.clip(pixels, 0, 255).astype(np.uint8)

        quiet = noisy(2)
        loud = noisy(12)

        self.untouched = Image.fromarray(quiet)
        self.spliced = Image.fromarray(paste(quiet, loud[CORNER[1]:, CORNER[0]:]))

    def test_piece_with_other_noise_scores_higher(
        self,
    ):
        self.assertGreater(
            noise_check(self.spliced)["score"],
            1.5 * noise_check(self.untouched)["score"],
        )

    def test_peak_points_at_the_piece(
        self,
    ):
        self.assertTrue(
            peak_in_square(noise_check(self.spliced)["peak"])
        )


class TestSpliceDetection(
    unittest.TestCase
):

    def test_flat_photo_scores_zero_without_error(
        self,
    ):
        flat = Image.new("RGB", (200, 150), (128, 128, 128))

        result = detect_splicing(
            flat
        )

        self.assertEqual(
            (result["grid"]["score"], result["noise"]["score"]),
            (0.0, 0.0),
        )

    def test_both_checks_are_reported(
        self,
    ):
        result = detect_splicing(
            Image.fromarray(texture())
        )

        self.assertEqual(
            sorted(result),
            ["grid", "noise"],
        )

        for check in result.values():
            self.assertEqual(
                len(check["peak"]),
                4,
            )
            self.assertNotIn(
                "map",
                check,
            )


if __name__ == "__main__":
    unittest.main()
