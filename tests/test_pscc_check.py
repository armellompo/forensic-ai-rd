import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.ingestion.images.pscc_check import (
    MAX_SIDE,
    build_networks,
    download_weights,
    load_networks,
    score_image,
)


def photo(
    width,
    height,
):
    rng = np.random.default_rng(0)

    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


class FakeNetworks:
    """Stand-ins for the three networks: a known mask and a known score."""

    def __init__(
        self,
        forged_probability,
        mask,
    ):
        self.inputs = []
        logit = np.log(forged_probability / (1 - forged_probability))
        self.logit = torch.tensor([[0.0, logit]], dtype=torch.float32)
        self.mask = torch.from_numpy(mask.astype(np.float32))[None, None]

    def as_dict(
        self,
    ):
        def backbone(
            tensor,
        ):
            self.inputs.append(tuple(tensor.shape))
            return ["features"]

        return {
            "HRNet": backbone,
            "NLCDetection": lambda features: (self.mask,),
            "DetectionHead": lambda features: self.logit,
        }


class TestWeights(
    unittest.TestCase
):

    def test_downloads_are_checked_against_their_hashes(
        self,
    ):
        good = b"weights"
        weights = {"HRNet": ("HRNet.pth", hashlib.sha256(good).hexdigest())}

        def fetch(
            url,
            path,
        ):
            Path(path).write_bytes(good)

        with tempfile.TemporaryDirectory() as directory:
            saved = download_weights(Path(directory), fetch=fetch, weights=weights)
            self.assertEqual([path.name for path in saved], ["HRNet.pth"])

            # Asking again uses the file already there.
            self.assertEqual(download_weights(Path(directory), fetch=None, weights=weights), saved)

        def tampered(
            url,
            path,
        ):
            Path(path).write_bytes(b"something else")

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_weights(Path(directory), fetch=tampered, weights=weights)

            self.assertFalse((Path(directory) / "HRNet.pth").exists())

    def test_missing_weights_say_how_to_get_them(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "pscc_check download"):
                load_networks(Path(directory))


class TestScoring(
    unittest.TestCase
):

    def test_the_networks_run_on_the_cpu(
        self,
    ):
        # Untrained weights: this only checks shapes and value ranges.
        result = score_image(build_networks(), photo(96, 64))

        self.assertTrue(0.0 <= result["score"] <= 1.0)
        self.assertEqual(result["mask"].shape, (64, 96))
        self.assertTrue(0.0 <= result["mask_share"] <= 1.0)

    def test_score_box_and_share_come_from_the_networks(
        self,
    ):
        mask = np.zeros((40, 80))
        mask[10:20, 40:60] = 0.9

        fake = FakeNetworks(0.8, mask)
        result = score_image(fake.as_dict(), photo(80, 40))

        self.assertAlmostEqual(result["score"], 0.8, places=3)
        self.assertTrue(result["suspected"])
        self.assertFalse(result["shrunk"])
        self.assertAlmostEqual(result["mask_share"], 200 / 3200, places=3)
        self.assertEqual(result["box"], [40, 10, 60, 20])
        self.assertTrue(40 <= result["peak"][0] < 60 and 10 <= result["peak"][1] < 20)

    def test_large_photos_are_shrunk_and_boxes_scaled_back(
        self,
    ):
        width, height = MAX_SIDE * 2, MAX_SIDE
        mask = np.zeros((height // 2, width // 2))
        mask[:, : width // 4] = 0.9

        fake = FakeNetworks(0.2, mask)
        result = score_image(fake.as_dict(), photo(width, height))

        self.assertEqual(fake.inputs[0], (1, 3, MAX_SIDE // 2, MAX_SIDE))
        self.assertFalse(result["suspected"])
        self.assertTrue(result["shrunk"])
        self.assertEqual(result["box"], [0, 0, width // 2, height])

    def test_boxes_never_pass_the_photo_edge(
        self,
    ):
        # 3000 x 2000 shrinks to 1024 x 683, and 683 rows scale back to 2001.
        width, height = 3000, 2000
        mask = np.ones((683, MAX_SIDE)) * 0.9

        result = score_image(FakeNetworks(0.9, mask).as_dict(), photo(width, height))

        self.assertEqual(result["box"], [0, 0, width, height])


if __name__ == "__main__":
    unittest.main()
