import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.ingestion.images.jpeg_structure import (
    read_jpeg_structure,
)
from src.ingestion.images.resave_check import (
    process_resave_checks,
)


class TestResaveCheck(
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

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def add_photo(
        self,
        name,
        model,
        image_format="JPEG",
        quality=95,
        exif=True,
        software_kind=None,
        pixels_from=None,
    ):
        sha256 = "0" * 64

        # Distinct pixels per photo, so only deliberate copies share a hash.
        shade = sum((pixels_from or name).encode()) * 37 % 256

        if image_format == "JPEG":
            path = self.source_root / name
            image = Image.new("RGB", (64, 48), (90, 140, shade))
            options = {"quality": quality}

            if exif:
                data = Image.Exif()
                data[272] = model or "unknown"
                options["exif"] = data

            image.save(path, "JPEG", **options)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

        record = {
            "file_name": name,
            "relative_path": name,
            "sha256": sha256,
            "image_format": image_format,
            "exif": {
                "camera_make": "Maker" if model else None,
                "camera_model": model,
                "software_kind": software_kind,
            },
            "visual_description": {"description": "kept"},
        }

        path = self.record_directory / f"{name}.json"
        path.write_text(json.dumps(record), encoding="utf-8")

        return path

    def load(
        self,
        record_path,
    ):
        return json.loads(record_path.read_text(encoding="utf-8"))

    def test_photo_unlike_its_camera_siblings_is_flagged(
        self,
    ):
        originals = [
            self.add_photo(f"a{number}.jpg", "Phone A")
            for number in range(4)
        ]
        edited = self.add_photo(
            "a_edited.jpg",
            "Phone A",
            quality=75,
            exif=False,
        )

        process_resave_checks(
            self.record_directory
        )

        check = self.load(edited)["resave_check"]

        self.assertEqual(
            check["status"],
            "checked",
        )
        self.assertEqual(
            check["references"],
            4,
        )
        self.assertIn(
            "TABLES_NOT_FROM_CAMERA",
            check["flags"],
        )
        self.assertTrue(
            check["resave_suspected"]
        )

        for path in originals:
            original = self.load(path)["resave_check"]

            self.assertEqual(
                (original["status"], original["references"]),
                ("checked", 4),
            )
            self.assertFalse(
                original["resave_suspected"]
            )

    def test_jpeg_from_a_camera_that_shoots_heic_is_flagged(
        self,
    ):
        for number in range(3):
            self.add_photo(f"i{number}.heic", "iPhone 12", image_format="HEIF")

        exported = self.add_photo(
            "IMG_0001(Edited).jpg",
            "iPhone 12",
        )

        summary = process_resave_checks(
            self.record_directory
        )

        check = self.load(exported)["resave_check"]

        self.assertIn(
            "FORMAT_DIFFERS_FROM_CAMERA",
            check["flags"],
        )
        self.assertEqual(
            check["status"],
            "too few references",
        )
        self.assertTrue(
            check["resave_suspected"]
        )
        self.assertIn(
            "IMG_0001(Edited).jpg",
            [item["relative_path"] for item in summary["flagged"]],
        )

    def test_unknown_or_rare_cameras_are_not_guessed(
        self,
    ):
        rare = self.add_photo("rare.jpg", "Rare Camera")
        nameless = self.add_photo("nameless.jpg", None)
        heic = self.add_photo("x.heic", "Rare Camera", image_format="HEIF")

        summary = process_resave_checks(
            self.record_directory
        )

        self.assertEqual(
            self.load(rare)["resave_check"]["status"],
            "too few references",
        )
        self.assertFalse(
            self.load(rare)["resave_check"]["resave_suspected"]
        )
        self.assertEqual(
            self.load(nameless)["resave_check"]["status"],
            "no camera model",
        )
        self.assertEqual(
            self.load(heic)["resave_check"]["status"],
            "not a JPEG",
        )
        self.assertEqual(
            summary["status_counts"],
            {"no camera model": 1, "not a JPEG": 1, "too few references": 1},
        )

    def test_editor_named_in_exif_is_flagged(
        self,
    ):
        path = self.add_photo(
            "a.jpg",
            "Phone A",
            software_kind="editor",
        )

        process_resave_checks(
            self.record_directory
        )

        check = self.load(path)["resave_check"]

        self.assertEqual(
            check["flags"],
            ["EDITOR_IN_EXIF"],
        )
        self.assertTrue(
            check["resave_suspected"]
        )

    def test_exact_copies_do_not_vouch_for_each_other(
        self,
    ):
        for number in range(3):
            self.add_photo(f"a{number}.jpg", "Phone A")

        first = self.add_photo("edit.jpg", "Phone A", quality=75, exif=False)
        copy = self.add_photo(
            "edit copy.jpg",
            "Phone A",
            quality=75,
            exif=False,
            pixels_from="edit.jpg",
        )

        process_resave_checks(
            self.record_directory
        )

        for path in (first, copy):
            check = self.load(path)["resave_check"]

            self.assertEqual(
                check["references"],
                3,
            )
            self.assertTrue(
                check["resave_suspected"]
            )

    def test_summary_shows_how_varied_each_camera_is(
        self,
    ):
        for number in range(3):
            self.add_photo(f"a{number}.jpg", "Phone A")

        self.add_photo("a_low.jpg", "Phone A", quality=80)
        self.add_photo("i.heic", "Phone A", image_format="HEIF")

        summary = process_resave_checks(
            self.record_directory
        )

        camera = summary["cameras"]["maker phone a"]

        self.assertEqual(
            (camera["jpegs"], camera["heif"], camera["table_variants"], camera["flagged"]),
            (4, 1, 2, 1),
        )
        self.assertEqual(
            camera["qualities"],
            {95: 3, 80: 1},
        )
        self.assertEqual(
            [(item["relative_path"], item["quality"]) for item in summary["flagged"]],
            [("a_low.jpg", 80)],
        )

    def test_other_fields_of_the_record_are_kept(
        self,
    ):
        path = self.add_photo(
            "a.jpg",
            "Phone A",
        )

        process_resave_checks(
            self.record_directory
        )

        self.assertEqual(
            self.load(path)["visual_description"]["description"],
            "kept",
        )

    def test_changed_photo_is_refused(
        self,
    ):
        path = self.add_photo(
            "a.jpg",
            "Phone A",
        )

        record = self.load(path)
        record["sha256"] = "1" * 64
        path.write_text(json.dumps(record), encoding="utf-8")

        summary = process_resave_checks(
            self.record_directory
        )

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertNotIn(
            "resave_check",
            self.load(path),
        )


class TestMpo(
    unittest.TestCase
):

    def test_multi_picture_jpeg_is_still_read_as_jpeg(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "iphone.jpg"
            first = Image.new("RGB", (64, 48), (10, 20, 30))
            second = Image.new("RGB", (32, 24), (40, 50, 60))

            first.save(
                path,
                "MPO",
                save_all=True,
                append_images=[second],
            )

            structure = read_jpeg_structure(
                path
            )

        self.assertTrue(
            structure["is_jpeg"]
        )
        self.assertEqual(
            structure["container"],
            "MPO",
        )


if __name__ == "__main__":
    unittest.main()
