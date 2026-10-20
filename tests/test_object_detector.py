import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.ingestion.images.object_detector import (
    COCO_CLASSES,
    DEFAULT_CHANNEL_ORDER,
    INPUT_SIZE,
    analyze_photo_objects,
    decode_yolox_output,
    letterbox,
    load_object_detector,
    process_object_detections,
)


DOG = COCO_CLASSES.index("dog")
CAT = COCO_CLASSES.index("cat")


def anchor_index(
    x,
    y,
    stride=8,
):
    """Row of YOLOX's output for grid cell (x, y) at a given stride."""

    offset = 0

    for current in (8, 16, 32):
        size = INPUT_SIZE // current

        if current == stride:
            return offset + y * size + x

        offset += size * size

    raise ValueError(stride)


def output_with(
    *boxes,
):
    """Build a YOLOX-style output with the given stride-8 boxes.

    Each box: (grid_x, grid_y, width_px, height_px, objectness, class, prob).
    """

    rows = (INPUT_SIZE // 8) ** 2 + (INPUT_SIZE // 16) ** 2 + (INPUT_SIZE // 32) ** 2
    output = np.zeros((rows, 85), dtype=np.float32)

    for grid_x, grid_y, width, height, objectness, label, probability in boxes:
        row = anchor_index(grid_x, grid_y)
        output[row, 0:2] = 0.5
        output[row, 2] = math.log(width / 8)
        output[row, 3] = math.log(height / 8)
        output[row, 4] = objectness
        output[row, 5 + label] = probability

    return output


class TestPreprocessing(
    unittest.TestCase
):

    def test_letterbox_keeps_aspect_and_pads_grey(
        self,
    ):
        image = np.full(
            (320, 160, 3),
            200,
            dtype=np.uint8,
        )

        padded, ratio = letterbox(
            image
        )

        self.assertEqual(
            padded.shape,
            (INPUT_SIZE, INPUT_SIZE, 3),
        )
        self.assertAlmostEqual(
            ratio,
            2.0,
        )
        self.assertEqual(
            padded[0, 0, 0],
            200,
        )
        self.assertEqual(
            padded[0, INPUT_SIZE - 1, 0],
            114,
        )


class TestDecoding(
    unittest.TestCase
):

    def test_box_label_and_score_are_decoded(
        self,
    ):
        # Centre (10.5 * 8, 5.5 * 8) = (84, 44); 64x32 box.
        detections = decode_yolox_output(
            output_with((10, 5, 64, 32, 0.9, DOG, 0.8)),
            ratio=1.0,
            image_width=640,
            image_height=640,
        )

        self.assertEqual(
            len(detections),
            1,
        )

        detection = detections[0]

        self.assertEqual(
            detection["label"],
            "dog",
        )
        self.assertAlmostEqual(
            detection["score"],
            0.72,
            places=3,
        )

        for value, expected in zip(
            detection["box"],
            [52 / 640, 28 / 640, 64 / 640, 32 / 640],
        ):
            self.assertAlmostEqual(
                value,
                expected,
                places=4,
            )

    def test_boxes_are_scaled_back_to_the_photo(
        self,
    ):
        # Photo was shrunk by 2 before detection.
        detections = decode_yolox_output(
            output_with((10, 5, 64, 32, 0.9, DOG, 0.8)),
            ratio=0.5,
            image_width=1280,
            image_height=1280,
        )

        self.assertAlmostEqual(
            detections[0]["box"][0],
            104 / 1280,
            places=4,
        )

    def test_low_scores_are_dropped(
        self,
    ):
        self.assertEqual(
            decode_yolox_output(
                output_with((10, 5, 64, 32, 0.3, DOG, 0.2)),
                ratio=1.0,
                image_width=640,
                image_height=640,
                minimum_score=0.1,
            ),
            [],
        )

    def test_overlapping_duplicates_of_one_class_are_merged(
        self,
    ):
        detections = decode_yolox_output(
            output_with(
                (10, 5, 64, 32, 0.9, DOG, 0.8),
                (11, 5, 64, 32, 0.9, DOG, 0.7),
                # YOLOX gives each grid cell one label, so the cat
                # overlapping the dogs sits in the next cell.
                (11, 6, 64, 32, 0.9, CAT, 0.6),
            ),
            ratio=1.0,
            image_width=640,
            image_height=640,
        )

        self.assertEqual(
            sorted(
                detection["label"]
                for detection in detections
            ),
            ["cat", "dog"],
        )


class TestPhotos(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = (
            tempfile.TemporaryDirectory()
        )

        root = Path(
            self.temporary_directory.name
        )

        self.source_root = root / "photos"
        self.record_directory = root / "records"
        self.source_root.mkdir()
        self.record_directory.mkdir()

        (self.record_directory / "photo_ingestion_summary.json").write_text(
            json.dumps({"source_root": str(self.source_root)}),
            encoding="utf-8",
        )

        self.seen_blobs = []

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def forward(
        self,
        blob,
    ):
        self.seen_blobs.append(
            blob
        )

        return output_with(
            (10, 5, 64, 32, 0.9, DOG, 0.8)
        )

    def add_photo(
        self,
        name,
        record_sha256=None,
    ):
        file_path = self.source_root / name

        Image.new(
            "RGB",
            (640, 480),
            (255, 0, 0),
        ).save(
            file_path,
            "PNG",
        )

        record_path = self.record_directory / f"{name}.json"

        record_path.write_text(
            json.dumps(
                {
                    "file_name": name,
                    "relative_path": name,
                    "sha256": record_sha256 or hashlib.sha256(
                        file_path.read_bytes()
                    ).hexdigest(),
                    "visual_description": {"description": "A red wall."},
                }
            ),
            encoding="utf-8",
        )

        return file_path, record_path

    def test_network_gets_a_640_square_in_channel_first_order(
        self,
    ):
        file_path, _ = self.add_photo(
            "a.png"
        )

        analyze_photo_objects(
            file_path,
            self.forward,
            channel_order="rgb",
        )

        blob = self.seen_blobs[0]

        self.assertEqual(
            blob.shape,
            (1, 3, INPUT_SIZE, INPUT_SIZE),
        )
        # Red photo: in RGB order, channel 0 is full and channel 2 empty.
        self.assertEqual(
            (blob[0, 0, 0, 0], blob[0, 2, 0, 0]),
            (255, 0),
        )

        analyze_photo_objects(
            file_path,
            self.forward,
            channel_order="bgr",
        )

        self.assertEqual(
            (self.seen_blobs[1][0, 0, 0, 0], self.seen_blobs[1][0, 2, 0, 0]),
            (0, 255),
        )

    def test_detections_are_added_to_records(
        self,
    ):
        _, record_path = self.add_photo(
            "a.png"
        )

        summary = process_object_detections(
            record_directory=self.record_directory,
            forward=self.forward,
        )

        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            record["object_detections"]["detections"][0]["label"],
            "dog",
        )
        self.assertEqual(
            record["visual_description"]["description"],
            "A red wall.",
        )
        self.assertEqual(
            summary["label_counts"],
            {"dog": 1},
        )

    def test_changes_made_while_detecting_are_kept(
        self,
    ):
        _, record_path = self.add_photo(
            "a.png"
        )

        def describer_writes_meanwhile(
            blob,
        ):
            record = json.loads(
                record_path.read_text(
                    encoding="utf-8"
                )
            )
            record["visual_description"] = {"description": "Updated."}
            record_path.write_text(
                json.dumps(record),
                encoding="utf-8",
            )

            return self.forward(
                blob
            )

        process_object_detections(
            record_directory=self.record_directory,
            forward=describer_writes_meanwhile,
        )

        saved = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            saved["visual_description"]["description"],
            "Updated.",
        )
        self.assertEqual(
            saved["object_detections"]["detections"][0]["label"],
            "dog",
        )

    def test_changed_photo_is_refused(
        self,
    ):
        _, record_path = self.add_photo(
            "a.png",
            record_sha256="0" * 64,
        )

        summary = process_object_detections(
            record_directory=self.record_directory,
            forward=self.forward,
        )

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertNotIn(
            "object_detections",
            json.loads(record_path.read_text(encoding="utf-8")),
        )

    def test_default_colour_order_is_the_one_coco_confirmed(
        self,
    ):
        # The COCO benchmark's colour check chose BGR for this model.
        self.assertEqual(
            DEFAULT_CHANNEL_ORDER,
            "bgr",
        )

    def test_missing_model_explains_how_to_download(
        self,
    ):
        with self.assertRaisesRegex(
            FileNotFoundError,
            "object_detection_yolox",
        ):
            load_object_detector(
                Path(self.temporary_directory.name) / "no-models"
            )


if __name__ == "__main__":
    unittest.main()
