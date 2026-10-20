import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from unittest import mock

from PIL import Image, ImageDraw
from PIL.TiffImagePlugin import IFDRational

from src.ingestion.images import photo_reader
from src.ingestion.images.photo_reader import (
    classify_software,
    convert_gps_coordinate,
    extract_photo_record,
    find_duplicate_groups,
    find_image_files,
    hamming_distance,
    parse_exif_datetime,
    process_photo_directory,
    save_photo_record,
)


EXIF_IFD = 0x8769
GPS_IFD = 0x8825


class TestPhotoReader(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = (
            tempfile.TemporaryDirectory()
        )

        self.source_root = Path(
            self.temporary_directory.name
        ) / "source_files"

        self.source_root.mkdir()

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def build_pattern_image(
        self,
        seed,
        size=(320, 240),
    ):
        generator = random.Random(
            seed
        )

        image = Image.new(
            "RGB",
            size,
            (255, 255, 255),
        )

        draw = ImageDraw.Draw(
            image
        )

        for _ in range(12):
            left = generator.randint(
                0,
                size[0] - 40,
            )
            top = generator.randint(
                0,
                size[1] - 40,
            )

            draw.rectangle(
                (
                    left,
                    top,
                    left + generator.randint(20, 120),
                    top + generator.randint(20, 120),
                ),
                fill=(
                    generator.randint(0, 255),
                    generator.randint(0, 255),
                    generator.randint(0, 255),
                ),
            )

        return image

    def build_exif(
        self,
        capture_time=None,
        capture_offset=None,
        modified_time=None,
        make=None,
        model=None,
        software=None,
        gps=None,
    ):
        exif = Image.Exif()

        if make is not None:
            exif[271] = make

        if model is not None:
            exif[272] = model

        if software is not None:
            exif[305] = software

        if modified_time is not None:
            exif[306] = modified_time

        if capture_time is not None:
            exif_ifd = exif.get_ifd(
                EXIF_IFD
            )

            exif_ifd[36867] = capture_time

            if capture_offset is not None:
                exif_ifd[36881] = capture_offset

        if gps is not None:
            gps_ifd = exif.get_ifd(
                GPS_IFD
            )

            for tag, value in gps.items():
                gps_ifd[tag] = value

        return exif

    def save_image(
        self,
        relative_path,
        image,
        exif=None,
        image_format="JPEG",
    ):
        file_path = (
            self.source_root
            / relative_path
        )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if exif is None:
            image.save(
                file_path,
                image_format,
            )
        else:
            image.save(
                file_path,
                image_format,
                exif=exif,
            )

        return file_path

    def extract(
        self,
        file_path,
    ):
        return extract_photo_record(
            file_path=file_path,
            source_root=self.source_root,
        )

    # Integrity

    def test_record_sha256_matches_file_bytes(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["sha256"],
            hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest(),
        )

    def test_reading_does_not_modify_source_file(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
            ),
        )

        bytes_before = file_path.read_bytes()
        modified_before = (
            file_path.stat().st_mtime_ns
        )

        self.extract(
            file_path
        )

        self.assertEqual(
            file_path.read_bytes(),
            bytes_before,
        )
        self.assertEqual(
            file_path.stat().st_mtime_ns,
            modified_before,
        )

    def test_record_keeps_relative_path_and_dimensions(
        self,
    ):
        file_path = self.save_image(
            "phone/IMG_0001.jpg",
            self.build_pattern_image(1),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            Path(record["relative_path"]),
            Path("phone/IMG_0001.jpg"),
        )
        self.assertEqual(
            record["file_type"],
            "image",
        )
        self.assertEqual(
            (record["width"], record["height"]),
            (320, 240),
        )

    # EXIF timestamps

    def test_capture_time_comes_from_date_time_original(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["exif"]["capture_time"],
            "2023-05-14T13:22:05",
        )

    def test_capture_time_includes_offset_when_present(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
                capture_offset="+02:00",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["exif"]["capture_time"],
            "2023-05-14T13:22:05+02:00",
        )

    def test_placeholder_exif_datetime_is_not_a_time(
        self,
    ):
        self.assertIsNone(
            parse_exif_datetime(
                "0000:00:00 00:00:00"
            )
        )
        self.assertIsNone(
            parse_exif_datetime(
                "    :  :     :  :  "
            )
        )

    # Camera and GPS

    def test_camera_make_and_model_are_recorded(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                make="Apple\x00",
                model=" iPhone 12 ",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["exif"]["camera_make"],
            "Apple",
        )
        self.assertEqual(
            record["exif"]["camera_model"],
            "iPhone 12",
        )

    def test_gps_is_converted_to_signed_decimal_degrees(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                gps={
                    1: "S",
                    2: (33.0, 52.0, 4.0),
                    3: "W",
                    4: (151.0, 12.0, 36.0),
                    6: 58.5,
                },
            ),
        )

        record = self.extract(
            file_path
        )

        gps = record["exif"]["gps"]

        self.assertAlmostEqual(
            gps["latitude"],
            -33.867778,
            places=5,
        )
        self.assertAlmostEqual(
            gps["longitude"],
            -151.21,
            places=5,
        )
        self.assertAlmostEqual(
            gps["altitude_meters"],
            58.5,
            places=3,
        )

    def test_empty_gps_values_mean_no_gps(
        self,
    ):
        # Some cameras write 0/0 rationals, which read as NaN.
        self.assertIsNone(
            convert_gps_coordinate(
                (float("nan"), 0.0, 0.0),
                "N",
            )
        )

        empty = IFDRational(0, 0)

        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                gps={
                    1: "N",
                    2: (empty, empty, empty),
                    3: "W",
                    4: (empty, empty, empty),
                },
            ),
        )

        self.assertIsNone(
            self.extract(file_path)["exif"]["gps"]
        )

    def test_photo_without_gps_has_no_gps(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                make="Canon",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertIsNone(
            record["exif"]["gps"]
        )

    # Metadata flags

    def test_photo_without_exif_is_flagged(
        self,
    ):
        file_path = self.save_image(
            "screenshot.png",
            self.build_pattern_image(1),
            image_format="PNG",
        )

        record = self.extract(
            file_path
        )

        self.assertIn(
            "NO_EXIF",
            record["metadata_flags"],
        )

    def test_editing_software_is_flagged(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
                software="Adobe Photoshop 25.0",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["exif"]["software"],
            "Adobe Photoshop 25.0",
        )
        self.assertEqual(
            record["exif"]["software_kind"],
            "editor",
        )
        self.assertIn(
            "EDITING_SOFTWARE_TAG",
            record["metadata_flags"],
        )

    def test_phone_firmware_is_not_flagged(
        self,
    ):
        for software in (
            "I605VRAMC3",
            "G928VVRS3CQK1",
            "G998USQSEGXK3",
            "16.5.1",
            "Firmware Version 1.0.2",
        ):
            with self.subTest(
                software=software
            ):
                self.assertEqual(
                    classify_software(
                        software
                    ),
                    "firmware",
                )

        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
                software="G998USQSEGXK3",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertNotIn(
            "EDITING_SOFTWARE_TAG",
            record["metadata_flags"],
        )

    def test_known_editors_are_classified_as_editors(
        self,
    ):
        for software in (
            "GIMP 2.10.34",
            "Adobe Photoshop Lightroom Classic 12.0 (Windows)",
            "Snapseed 2.0",
            "Paint.NET 5.0",
        ):
            with self.subTest(
                software=software
            ):
                self.assertEqual(
                    classify_software(
                        software
                    ),
                    "editor",
                )

    def test_software_starting_with_camera_model_is_firmware(
        self,
    ):
        self.assertEqual(
            classify_software(
                "COOLPIX AW110V1.0",
                camera_model="COOLPIX AW110",
            ),
            "firmware",
        )
        self.assertEqual(
            classify_software(
                "COOLPIX AW110V1.0",
            ),
            "unknown",
        )
        self.assertEqual(
            classify_software(
                "QuickTime 7.7.1",
                camera_model="iPhone 4S",
            ),
            "unknown",
        )

        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                model="COOLPIX AW110",
                software="COOLPIX AW110V1.0",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["exif"]["software_kind"],
            "firmware",
        )

    def test_unrecognised_software_is_unknown_and_listed(
        self,
    ):
        self.assertEqual(
            classify_software(
                "HDR+ 1.0.540104767zd"
            ),
            "unknown",
        )
        self.assertIsNone(
            classify_software(
                None
            )
        )

        self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                software="HDR+ 1.0.540104767zd",
            ),
        )

        summary = process_photo_directory(
            source_root=self.source_root,
            output_directory=Path(
                self.temporary_directory.name
            ) / "source_images",
        )

        self.assertEqual(
            summary["unknown_software_values"],
            ["HDR+ 1.0.540104767zd"],
        )
        self.assertEqual(
            summary["metadata_flag_counts"],
            {},
        )

    def test_modified_after_capture_is_flagged(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
                modified_time="2023:06:01 09:00:00",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertIn(
            "MODIFIED_AFTER_CAPTURE",
            record["metadata_flags"],
        )

    def test_unedited_camera_photo_has_no_flags(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
                modified_time="2023:05:14 13:22:05",
                make="Apple",
                model="iPhone 12",
            ),
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["metadata_flags"],
            [],
        )

    # HEIC

    @unittest.skipUnless(
        photo_reader.HEIF_SUPPORTED,
        "pillow-heif is not installed",
    )
    def test_heic_photo_is_read_with_exif(
        self,
    ):
        file_path = self.save_image(
            "IMG_0001.HEIC",
            self.build_pattern_image(1),
            exif=self.build_exif(
                capture_time="2023:05:14 13:22:05",
                model="iPhone 12",
            ),
            image_format="HEIF",
        )

        record = self.extract(
            file_path
        )

        self.assertEqual(
            record["image_format"],
            "HEIF",
        )
        self.assertEqual(
            record["exif"]["capture_time"],
            "2023-05-14T13:22:05",
        )
        self.assertEqual(
            record["exif"]["camera_model"],
            "iPhone 12",
        )

    def test_heic_without_plugin_says_how_to_fix(
        self,
    ):
        file_path = (
            self.source_root
            / "IMG_0001.HEIC"
        )
        file_path.write_bytes(
            b"not readable without a HEIF plugin"
        )

        with mock.patch.object(
            photo_reader,
            "HEIF_SUPPORTED",
            False,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "pip install pillow-heif",
            ):
                self.extract(
                    file_path
                )

    # Duplicates

    def test_resized_copy_has_close_difference_hash(
        self,
    ):
        original = self.build_pattern_image(1)

        original_path = self.save_image(
            "original.jpg",
            original,
        )
        resized_path = self.save_image(
            "resized.jpg",
            original.resize(
                (160, 120)
            ),
        )

        distance = hamming_distance(
            self.extract(original_path)["difference_hash"],
            self.extract(resized_path)["difference_hash"],
        )

        self.assertLessEqual(
            distance,
            6,
        )

    def test_different_photos_have_distant_difference_hash(
        self,
    ):
        first_path = self.save_image(
            "first.jpg",
            self.build_pattern_image(1),
        )
        second_path = self.save_image(
            "second.jpg",
            self.build_pattern_image(2),
        )

        distance = hamming_distance(
            self.extract(first_path)["difference_hash"],
            self.extract(second_path)["difference_hash"],
        )

        self.assertGreater(
            distance,
            6,
        )

    def test_duplicate_groups_separate_exact_and_near_copies(
        self,
    ):
        original = self.build_pattern_image(1)

        original_path = self.save_image(
            "original.jpg",
            original,
        )

        copy_path = (
            self.source_root
            / "copy.jpg"
        )
        copy_path.write_bytes(
            original_path.read_bytes()
        )

        resized_path = self.save_image(
            "resized.jpg",
            original.resize(
                (160, 120)
            ),
        )

        unrelated_path = self.save_image(
            "unrelated.jpg",
            self.build_pattern_image(2),
        )

        records = [
            self.extract(file_path)
            for file_path in (
                original_path,
                copy_path,
                resized_path,
                unrelated_path,
            )
        ]

        groups = find_duplicate_groups(
            records
        )

        self.assertEqual(
            [
                sorted(
                    Path(path).name
                    for path in group["relative_paths"]
                )
                for group in groups["exact_duplicate_groups"]
            ],
            [
                ["copy.jpg", "original.jpg"],
            ],
        )

        near_pairs = {
            frozenset(
                Path(path).name
                for path in pair["relative_paths"]
            )
            for pair in groups["near_duplicate_pairs"]
        }

        self.assertIn(
            frozenset(
                {"original.jpg", "resized.jpg"}
            ),
            near_pairs,
        )
        self.assertNotIn(
            frozenset(
                {"original.jpg", "copy.jpg"}
            ),
            near_pairs,
        )
        self.assertFalse(
            any(
                "unrelated.jpg" in pair
                for pair in near_pairs
            )
        )

    # Directory processing

    def test_find_image_files_ignores_other_files(
        self,
    ):
        self.save_image(
            "a/photo.jpg",
            self.build_pattern_image(1),
        )
        self.save_image(
            "b/photo.PNG",
            self.build_pattern_image(2),
            image_format="PNG",
        )

        (self.source_root / "notes.pdf").write_bytes(
            b"%PDF-1.4"
        )

        found = [
            file_path.relative_to(
                self.source_root
            ).as_posix()
            for file_path in find_image_files(
                self.source_root
            )
        ]

        self.assertEqual(
            found,
            ["a/photo.jpg", "b/photo.PNG"],
        )

    def test_unreadable_image_is_reported_not_skipped(
        self,
    ):
        self.save_image(
            "good.jpg",
            self.build_pattern_image(1),
        )

        (self.source_root / "broken.jpg").write_bytes(
            b"not an image"
        )

        output_directory = Path(
            self.temporary_directory.name
        ) / "source_images"

        summary = process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        self.assertEqual(
            summary["files_selected"],
            2,
        )
        self.assertEqual(
            summary["successful_files"],
            1,
        )
        self.assertEqual(
            summary["failed_files"],
            1,
        )

        failed = [
            result
            for result in summary["results"]
            if result["status"] == "failed"
        ]

        self.assertEqual(
            failed[0]["relative_path"],
            "broken.jpg",
        )

    def add_description(
        self,
        record_path,
    ):
        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        record["visual_description"] = {
            "description": "A dog on a bed.",
        }
        record["blocks"] = [
            {
                "block_number": 1,
                "normalized_text": "A dog on a bed.",
                "model_generated": True,
            },
        ]

        record_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

    def test_rerun_keeps_descriptions_of_unchanged_photos(
        self,
    ):
        self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
        )

        output_directory = Path(
            self.temporary_directory.name
        ) / "source_images"

        process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        record_path = output_directory / "photo.jpg.json"

        self.add_description(
            record_path
        )

        process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            record["visual_description"]["description"],
            "A dog on a bed.",
        )
        self.assertEqual(
            len(record["blocks"]),
            1,
        )

    def test_rerun_keeps_object_detections_without_a_description(
        self,
    ):
        self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
        )

        output_directory = Path(
            self.temporary_directory.name
        ) / "source_images"

        process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        record_path = output_directory / "photo.jpg.json"

        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )
        record["object_detections"] = {
            "detections": [{"label": "dog", "score": 0.9}],
        }
        record_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        self.assertEqual(
            json.loads(
                record_path.read_text(
                    encoding="utf-8"
                )
            )["object_detections"]["detections"][0]["label"],
            "dog",
        )

    def test_rerun_drops_descriptions_when_the_photo_changed(
        self,
    ):
        file_path = self.save_image(
            "photo.jpg",
            self.build_pattern_image(1),
        )

        output_directory = Path(
            self.temporary_directory.name
        ) / "source_images"

        process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        record_path = output_directory / "photo.jpg.json"

        self.add_description(
            record_path
        )

        self.build_pattern_image(2).save(
            file_path,
            "JPEG",
        )

        process_photo_directory(
            source_root=self.source_root,
            output_directory=output_directory,
        )

        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        self.assertNotIn(
            "visual_description",
            record,
        )
        self.assertEqual(
            record["blocks"],
            [],
        )

    def test_saved_records_do_not_collide_across_extensions(
        self,
    ):
        jpg_path = self.save_image(
            "IMG_0001.jpg",
            self.build_pattern_image(1),
        )
        png_path = self.save_image(
            "IMG_0001.png",
            self.build_pattern_image(2),
            image_format="PNG",
        )

        output_directory = Path(
            self.temporary_directory.name
        ) / "source_images"

        jpg_output = save_photo_record(
            self.extract(jpg_path),
            output_directory,
        )
        png_output = save_photo_record(
            self.extract(png_path),
            output_directory,
        )

        self.assertNotEqual(
            jpg_output,
            png_output,
        )

        saved = json.loads(
            jpg_output.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            saved["sha256"],
            hashlib.sha256(
                jpg_path.read_bytes()
            ).hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
