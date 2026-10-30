import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.ingestion.images.pscc_check import (
    MAX_SIDE,
    RECIPE_QUALITY,
    RECIPE_SIDE,
    build_networks,
    collection_stats,
    download_weights,
    load_networks,
    process_pscc_checks,
    recipe_image,
    score_image,
    score_recipe,
    score_tiled,
    stats_figure,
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

    def test_the_recipe_checks_a_small_jpeg_and_maps_back(
        self,
    ):
        width, height = 2048, 1536
        mask = np.zeros((384, 512))
        mask[96:192, 256:384] = 0.9

        fake = FakeNetworks(0.8, mask)
        result = score_recipe(fake.as_dict(), photo(width, height))

        # The network saw the photo at most RECIPE_SIDE pixels wide, after JPEG.
        self.assertEqual(fake.inputs[0], (1, 3, 384, 512))
        self.assertEqual(result["recipe"], {"side": RECIPE_SIDE, "jpeg_quality": RECIPE_QUALITY})
        self.assertTrue(result["suspected"])
        # Box and point are back in the photo's own pixels: 4 times larger.
        self.assertEqual(result["box"], [1024, 384, 1536, 768])
        self.assertTrue(1024 <= result["peak"][0] < 1536 and 384 <= result["peak"][1] < 768)

    def test_the_recipe_compresses_without_enlarging(
        self,
    ):
        prepared = recipe_image(photo(300, 200))

        self.assertEqual(prepared.format, "JPEG")
        self.assertEqual(prepared.size, (300, 200))

    def test_boxes_never_pass_the_photo_edge(
        self,
    ):
        # 3000 x 2000 shrinks to 1024 x 683, and 683 rows scale back to 2001.
        width, height = 3000, 2000
        mask = np.ones((683, MAX_SIDE)) * 0.9

        result = score_image(FakeNetworks(0.9, mask).as_dict(), photo(width, height))

        self.assertEqual(result["box"], [0, 0, width, height])


class BrightSpotNetworks:
    """Stand-ins that mark bright pixels as edited and score by them."""

    def __init__(
        self,
    ):
        self.inputs = []

    def as_dict(
        self,
    ):
        def backbone(
            tensor,
        ):
            self.inputs.append(tuple(tensor.shape))
            return [tensor]

        def mask(
            features,
        ):
            return ((features[0].mean(dim=1, keepdim=True) > 0.5).float() * 0.9,)

        def detection(
            features,
        ):
            bright = bool((features[0] > 0.5).any())
            return torch.tensor([[0.0, 2.2 if bright else -2.2]])

        return {"HRNet": backbone, "NLCDetection": mask, "DetectionHead": detection}


def dark_photo_with_spot(
    width,
    height,
    spot,
):
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    left, top, right, bottom = spot
    pixels[top:bottom, left:right] = 255

    return Image.fromarray(pixels)


class TestTiles(
    unittest.TestCase
):

    def test_small_photos_are_checked_whole(
        self,
    ):
        fake = BrightSpotNetworks()
        result = score_tiled(fake.as_dict(), dark_photo_with_spot(800, 600, (10, 10, 20, 20)))

        self.assertEqual(fake.inputs, [(1, 3, 600, 800)])
        self.assertEqual((result["tiles"], result["tiles_flagged"]), (1, 1))

    def test_large_photos_are_checked_in_full_resolution_tiles(
        self,
    ):
        # 2500 x 1100 in 1024-pixel tiles overlapping by 64: three across, two down.
        fake = BrightSpotNetworks()
        result = score_tiled(
            fake.as_dict(),
            dark_photo_with_spot(2500, 1100, (1500, 300, 1600, 400)),
        )

        self.assertEqual(fake.inputs, [(1, 3, MAX_SIDE, MAX_SIDE)] * 6)
        self.assertEqual(result["tiles"], 6)
        self.assertEqual(result["tiles_flagged"], 4)
        self.assertTrue(result["suspected"])
        self.assertFalse(result["shrunk"])
        self.assertEqual(result["box"], [1500, 300, 1600, 400])
        self.assertTrue(1500 <= result["peak"][0] < 1600 and 300 <= result["peak"][1] < 400)
        self.assertAlmostEqual(result["mask_share"], 100 * 100 / (2500 * 1100), places=5)

    def test_a_clean_large_photo_is_not_flagged(
        self,
    ):
        result = score_tiled(BrightSpotNetworks().as_dict(), dark_photo_with_spot(2100, 1500, (0, 0, 0, 0)))

        self.assertFalse(result["suspected"])
        self.assertEqual(result["tiles_flagged"], 0)
        self.assertIsNone(result["box"])


def fake_scorer(
    image,
):
    # The "spliced" photo is recognised by its size.
    spliced = image.size == (200, 150)

    return {
        "score": 0.97 if spliced else 0.01,
        "suspected": spliced,
        "flag_level": 0.5,
        "box": [20, 30, 80, 90] if spliced else None,
        "peak": [50, 60],
        "mask_share": 0.12 if spliced else 0.0,
        "mask": None,
        "tiles": 1,
        "tiles_flagged": int(spliced),
    }


class TestCollection(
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

        self.spliced = self.add_photo("spliced.png", "PNG", (200, 150))
        self.plain = self.add_photo("plain.jpg", "JPEG", (160, 120))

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
        photo(*size).save(path, image_format)

        record_path = self.record_directory / f"{name}.json"
        record_path.write_text(
            json.dumps(
                {
                    "relative_path": name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "image_format": image_format,
                    "visual_description": {"description": "kept"},
                }
            ),
            encoding="utf-8",
        )

        return record_path

    def load(
        self,
        record_path,
    ):
        return json.loads(record_path.read_text(encoding="utf-8"))

    def test_checks_are_saved_and_flags_counted_by_format(
        self,
    ):
        summary = process_pscc_checks(self.record_directory, scorer=fake_scorer)

        check = self.load(self.spliced)["pscc_check"]

        self.assertTrue(check["suspected"])
        self.assertFalse(check["jpeg"])
        self.assertEqual(check["box"], [20, 30, 80, 90])
        self.assertNotIn("mask", check)
        self.assertEqual(self.load(self.plain)["visual_description"]["description"], "kept")
        self.assertEqual(summary["by_format"], {"JPEG": {"photos": 1, "flagged": 0}, "other": {"photos": 1, "flagged": 1}})
        self.assertEqual([item["relative_path"] for item in summary["flagged"]], ["spliced.png"])

    def test_photos_already_checked_are_skipped(
        self,
    ):
        process_pscc_checks(self.record_directory, scorer=fake_scorer)

        def refuse(
            image,
        ):
            raise AssertionError("checked twice")

        summary = process_pscc_checks(self.record_directory, scorer=refuse)

        self.assertEqual((summary["checked"], summary["skipped"]), (0, 2))
        self.assertEqual(len(summary["flagged"]), 1)

    def test_changed_photo_is_refused(
        self,
    ):
        record = self.load(self.plain)
        record["sha256"] = "1" * 64
        self.plain.write_text(json.dumps(record), encoding="utf-8")

        summary = process_pscc_checks(self.record_directory, scorer=fake_scorer)

        self.assertEqual(summary["failed_files"], 1)
        self.assertNotIn("pscc_check", self.load(self.plain))

    def test_photos_larger_than_measured_are_left_out_unless_asked(
        self,
    ):
        record = self.load(self.plain)
        record.update({"width": MAX_SIDE * 4, "height": MAX_SIDE * 3})
        self.plain.write_text(json.dumps(record), encoding="utf-8")

        summary = process_pscc_checks(self.record_directory, scorer=fake_scorer)

        self.assertEqual((summary["checked"], summary["too_large"]), (1, 1))
        self.assertNotIn("pscc_check", self.load(self.plain))

        summary = process_pscc_checks(self.record_directory, scorer=fake_scorer, all_sizes=True)

        self.assertEqual((summary["checked"], summary["skipped"]), (1, 1))
        self.assertIn("pscc_check", self.load(self.plain))

    def test_stats_count_tiles_and_draw_a_chart(
        self,
    ):
        process_pscc_checks(self.record_directory, scorer=fake_scorer)

        record = self.load(self.plain)
        record["pscc_check"].update({"tiles": 12, "tiles_flagged": 2, "suspected": True})
        self.plain.write_text(json.dumps(record), encoding="utf-8")

        stats = collection_stats(self.record_directory)

        self.assertEqual((stats["photos"], stats["flagged"], stats["tiles"]), (2, 2, 13))
        self.assertEqual(stats["tiles_flagged"]["count"], 3)
        self.assertEqual(stats["one_tile"], {"photos": 1, "flagged": 1})
        self.assertEqual(stats["several_tiles"], {"photos": 1, "flagged": 1})
        self.assertEqual(
            stats["share_of_tiles_flagged"],
            {"none": 0, "up to 10%": 0, "10-25%": 1, "25-50%": 0, "over 50%": 1},
        )

        chart = stats_figure(stats, Path(self.temporary_directory.name) / "chart.png")
        self.assertTrue(chart.is_file())


if __name__ == "__main__":
    unittest.main()
