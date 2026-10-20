import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

from PIL import Image

from src.ingestion.images import photo_describer
from src.ingestion.images.photo_describer import (
    build_chat_request,
    build_description_blocks,
    describe_photo_record,
    parse_model_response,
    prepare_image_payload,
    process_photo_descriptions,
)
from src.ingestion.images.photo_reader import (
    extract_photo_record,
    save_photo_record,
)


def build_model_reply(
    description="A red car parked on a street.",
    visible_text="",
    setting="outdoor",
    objects=None,
    people_count=0,
):
    return json.dumps(
        {
            "description": description,
            "visible_text": visible_text,
            "setting": setting,
            "objects": (
                ["car", "street"]
                if objects is None
                else objects
            ),
            "people_count": people_count,
        }
    )


def build_server_response(
    content,
):
    return {
        "model": "qwen2.5-vl-3b-instruct-q4_k_m.gguf",
        "choices": [
            {
                "message": {
                    "content": content,
                },
            },
        ],
    }


class TestPhotoDescriber(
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

        self.source_root = root / "Photo data"
        self.source_root.mkdir()

        self.record_directory = root / "source_images"

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def save_photo(
        self,
        file_name,
        size=(320, 240),
    ):
        file_path = (
            self.source_root
            / file_name
        )

        Image.new(
            "RGB",
            size,
            (200, 30, 30),
        ).save(
            file_path,
            "JPEG",
        )

        return file_path

    def save_record(
        self,
        file_path,
    ):
        record = extract_photo_record(
            file_path=file_path,
            source_root=self.source_root,
        )

        save_photo_record(
            record,
            self.record_directory,
        )

        return record

    def save_stage_one_summary(
        self,
    ):
        (self.record_directory / "photo_ingestion_summary.json").write_text(
            json.dumps(
                {
                    "source_root": str(
                        self.source_root
                    ),
                }
            ),
            encoding="utf-8",
        )

    def load_saved_record(
        self,
        file_name,
    ):
        return json.loads(
            (self.record_directory / f"{file_name}.json").read_text(
                encoding="utf-8"
            )
        )

    # Request building

    def test_request_sends_image_as_jpeg_data_url_with_prompt(
        self,
    ):
        request = build_chat_request(
            "abc123"
        )

        content = request["messages"][0]["content"]

        text_parts = [
            part
            for part in content
            if part["type"] == "text"
        ]
        image_parts = [
            part
            for part in content
            if part["type"] == "image_url"
        ]

        self.assertEqual(
            len(text_parts),
            1,
        )
        self.assertEqual(
            image_parts[0]["image_url"]["url"],
            "data:image/jpeg;base64,abc123",
        )
        self.assertEqual(
            request["temperature"],
            0,
        )

    def test_large_photo_is_downscaled_before_sending(
        self,
    ):
        file_path = self.save_photo(
            "large.jpg",
            size=(4000, 3000),
        )

        payload = prepare_image_payload(
            file_path
        )

        image = Image.open(
            io.BytesIO(
                base64.b64decode(
                    payload
                )
            )
        )

        self.assertEqual(
            image.format,
            "JPEG",
        )
        self.assertLessEqual(
            max(image.size),
            photo_describer.MAXIMUM_IMAGE_SIDE,
        )

    def test_preparing_payload_does_not_modify_source_file(
        self,
    ):
        file_path = self.save_photo(
            "photo.jpg",
            size=(2000, 1500),
        )

        bytes_before = file_path.read_bytes()

        prepare_image_payload(
            file_path
        )

        self.assertEqual(
            file_path.read_bytes(),
            bytes_before,
        )

    # Response parsing

    def test_parse_accepts_json_inside_code_fence(
        self,
    ):
        parsed = parse_model_response(
            "```json\n"
            + build_model_reply()
            + "\n```"
        )

        self.assertEqual(
            parsed["description"],
            "A red car parked on a street.",
        )

    def test_parse_rejects_reply_without_description(
        self,
    ):
        with self.assertRaises(
            ValueError
        ):
            parse_model_response(
                build_model_reply(
                    description="   "
                )
            )

        with self.assertRaises(
            ValueError
        ):
            parse_model_response(
                "I cannot help with that."
            )

    def test_parse_normalises_field_types(
        self,
    ):
        parsed = parse_model_response(
            json.dumps(
                {
                    "description": "Two people at a table.",
                    "visible_text": None,
                    "setting": "INDOOR",
                    "objects": "table",
                    "people_count": "2",
                }
            )
        )

        self.assertEqual(
            parsed["visible_text"],
            "",
        )
        self.assertEqual(
            parsed["setting"],
            "indoor",
        )
        self.assertEqual(
            parsed["objects"],
            ["table"],
        )
        self.assertEqual(
            parsed["people_count"],
            2,
        )

    def test_parse_maps_unexpected_setting_to_unknown(
        self,
    ):
        parsed = parse_model_response(
            build_model_reply(
                setting="on a boat"
            )
        )

        self.assertEqual(
            parsed["setting"],
            "unknown",
        )

    # Blocks

    def test_description_block_is_marked_model_generated(
        self,
    ):
        blocks = build_description_blocks(
            parse_model_response(
                build_model_reply()
            ),
            model_name="qwen",
        )

        self.assertEqual(
            len(blocks),
            1,
        )
        self.assertEqual(
            blocks[0]["block_type"],
            "image_description",
        )
        self.assertEqual(
            blocks[0]["normalized_text"],
            "A red car parked on a street.",
        )
        self.assertTrue(
            blocks[0]["model_generated"]
        )
        self.assertEqual(
            blocks[0]["extraction_method"],
            "vision-model",
        )

    def test_visible_text_gets_its_own_block(
        self,
    ):
        blocks = build_description_blocks(
            parse_model_response(
                build_model_reply(
                    visible_text="STOP",
                )
            ),
            model_name="qwen",
        )

        self.assertEqual(
            [block["block_type"] for block in blocks],
            ["image_description", "image_visible_text"],
        )
        self.assertEqual(
            [block["block_number"] for block in blocks],
            [1, 2],
        )
        self.assertEqual(
            blocks[1]["normalized_text"],
            "STOP",
        )

    # Describing records

    def test_describe_record_adds_description_and_blocks(
        self,
    ):
        file_path = self.save_photo(
            "photo.jpg"
        )
        record = self.save_record(
            file_path
        )

        with mock.patch.object(
            photo_describer,
            "send_chat_request",
            return_value=build_server_response(
                build_model_reply()
            ),
        ):
            described = describe_photo_record(
                record,
                source_root=self.source_root,
            )

        self.assertEqual(
            described["visual_description"]["description"],
            "A red car parked on a street.",
        )
        self.assertEqual(
            described["visual_description"]["model"],
            "qwen2.5-vl-3b-instruct-q4_k_m.gguf",
        )
        self.assertEqual(
            len(described["blocks"]),
            1,
        )
        self.assertEqual(
            described["exif"],
            record["exif"],
        )

    def test_changed_source_file_is_refused(
        self,
    ):
        file_path = self.save_photo(
            "photo.jpg"
        )
        record = self.save_record(
            file_path
        )

        Image.new(
            "RGB",
            (320, 240),
            (0, 0, 255),
        ).save(
            file_path,
            "JPEG",
        )

        with mock.patch.object(
            photo_describer,
            "send_chat_request",
        ) as send:
            with self.assertRaisesRegex(
                ValueError,
                "changed since",
            ):
                describe_photo_record(
                    record,
                    source_root=self.source_root,
                )

        send.assert_not_called()

    def test_unreachable_server_says_how_to_start_it(
        self,
    ):
        with mock.patch.object(
            photo_describer,
            "urlopen",
            side_effect=URLError("refused"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "llama-server",
            ):
                photo_describer.send_chat_request(
                    build_chat_request("abc"),
                )

    # Directory processing

    def test_process_uses_source_root_from_stage_one_summary(
        self,
    ):
        self.save_record(
            self.save_photo("photo.jpg")
        )
        self.save_stage_one_summary()

        with mock.patch.object(
            photo_describer,
            "send_chat_request",
            return_value=build_server_response(
                build_model_reply()
            ),
        ):
            summary = process_photo_descriptions(
                record_directory=self.record_directory,
            )

        self.assertEqual(
            summary["described_files"],
            1,
        )
        self.assertEqual(
            self.load_saved_record("photo.jpg")["visual_description"]["description"],
            "A red car parked on a street.",
        )

    def test_process_skips_records_already_described(
        self,
    ):
        self.save_record(
            self.save_photo("first.jpg")
        )
        self.save_record(
            self.save_photo("second.jpg")
        )
        self.save_stage_one_summary()

        with mock.patch.object(
            photo_describer,
            "send_chat_request",
            return_value=build_server_response(
                build_model_reply()
            ),
        ) as send:
            process_photo_descriptions(
                record_directory=self.record_directory,
                maximum_files=1,
            )

            summary = process_photo_descriptions(
                record_directory=self.record_directory,
            )

        self.assertEqual(
            send.call_count,
            2,
        )
        self.assertEqual(
            summary["skipped_files"],
            1,
        )
        self.assertEqual(
            summary["described_files"],
            1,
        )

    def test_changes_made_while_describing_are_kept(
        self,
    ):
        self.save_record(
            self.save_photo("photo.jpg")
        )
        self.save_stage_one_summary()

        record_path = self.record_directory / "photo.jpg.json"

        def detector_writes_meanwhile(
            request,
            server_url=None,
        ):
            # Another program saves detections while the model works.
            record = json.loads(
                record_path.read_text(
                    encoding="utf-8"
                )
            )
            record["object_detections"] = {
                "detections": [{"label": "car", "score": 0.9}],
            }
            record_path.write_text(
                json.dumps(record),
                encoding="utf-8",
            )

            return build_server_response(
                build_model_reply()
            )

        with mock.patch.object(
            photo_describer,
            "send_chat_request",
            side_effect=detector_writes_meanwhile,
        ):
            process_photo_descriptions(
                record_directory=self.record_directory,
            )

        saved = self.load_saved_record(
            "photo.jpg"
        )

        self.assertEqual(
            saved["object_detections"]["detections"][0]["label"],
            "car",
        )
        self.assertEqual(
            saved["visual_description"]["description"],
            "A red car parked on a street.",
        )

    def test_process_reports_bad_reply_and_continues(
        self,
    ):
        self.save_record(
            self.save_photo("first.jpg")
        )
        self.save_record(
            self.save_photo("second.jpg")
        )
        self.save_stage_one_summary()

        with mock.patch.object(
            photo_describer,
            "send_chat_request",
            side_effect=[
                build_server_response(
                    "not json at all"
                ),
                build_server_response(
                    build_model_reply()
                ),
            ],
        ):
            summary = process_photo_descriptions(
                record_directory=self.record_directory,
            )

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertEqual(
            summary["described_files"],
            1,
        )
        self.assertNotIn(
            "visual_description",
            self.load_saved_record("first.jpg"),
        )


if __name__ == "__main__":
    unittest.main()
