import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.ingestion.images.jpeg_structure import (
    build_camera_profile,
    check_against_profile,
    estimate_quality,
    read_jpeg_structure,
)


def jpeg_bytes(
    quality,
    exif=False,
    size=(64, 48),
):
    image = Image.new("RGB", size, (120, 80, 40))
    buffer = io.BytesIO()

    options = {"quality": quality}

    if exif:
        data = Image.Exif()
        data[272] = "iPhone 12"
        options["exif"] = data

    image.save(buffer, "JPEG", **options)

    return buffer.getvalue()


def with_segment(
    data,
    marker,
    payload,
):
    """Insert a raw APPn segment right after the start-of-image marker."""

    length = (len(payload) + 2).to_bytes(2, "big")

    return data[:2] + bytes([0xFF, marker]) + length + payload + data[2:]


class TestJpegStructure(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def write(
        self,
        name,
        data,
    ):
        path = self.directory / name
        path.write_bytes(data)

        return path

    def test_reads_tables_quality_sampling_and_sections(
        self,
    ):
        structure = read_jpeg_structure(
            self.write("a.jpg", jpeg_bytes(90))
        )

        self.assertTrue(
            structure["is_jpeg"]
        )
        self.assertEqual(
            structure["estimated_quality"],
            90,
        )
        self.assertEqual(
            structure["subsampling"],
            "4:2:0",
        )
        self.assertIn(
            "APP0:JFIF",
            structure["segments"],
        )
        self.assertEqual(
            structure["table_count"],
            2,
        )

    def test_exif_section_is_named(
        self,
    ):
        structure = read_jpeg_structure(
            self.write("a.jpg", jpeg_bytes(90, exif=True))
        )

        self.assertIn(
            "APP1:Exif",
            structure["segments"],
        )

    def test_editor_traces_in_xmp_are_found(
        self,
    ):
        xmp = (
            b"http://ns.adobe.com/xap/1.0/\x00"
            b"<x:xmpmeta><rdf:Description xmp:CreatorTool='Adobe Photoshop 25.0'/></x:xmpmeta>"
        )

        structure = read_jpeg_structure(
            self.write("a.jpg", with_segment(jpeg_bytes(90), 0xE1, xmp))
        )

        self.assertIn(
            "APP1:XMP",
            structure["segments"],
        )
        self.assertEqual(
            structure["editor_hint"],
            "photoshop",
        )

    def test_png_is_reported_as_not_jpeg(
        self,
    ):
        path = self.directory / "a.png"
        Image.new("RGB", (8, 8)).save(path, "PNG")

        self.assertFalse(
            read_jpeg_structure(path)["is_jpeg"]
        )

    def test_quality_estimate_across_the_range(
        self,
    ):
        for quality in (30, 50, 75, 95):
            with self.subTest(quality=quality):
                with Image.open(io.BytesIO(jpeg_bytes(quality))) as image:
                    table = image.quantization[0]

                self.assertEqual(
                    estimate_quality(table),
                    quality,
                )

    # Profiles

    def camera_profile(
        self,
    ):
        return build_camera_profile(
            [
                read_jpeg_structure(
                    self.write(f"cam{number}.jpg", jpeg_bytes(95, exif=True))
                )
                for number in range(5)
            ]
        )

    def test_photo_straight_from_the_camera_is_not_flagged(
        self,
    ):
        check = check_against_profile(
            read_jpeg_structure(
                self.write("test.jpg", jpeg_bytes(95, exif=True))
            ),
            self.camera_profile(),
        )

        self.assertEqual(
            check["flags"],
            [],
        )
        self.assertFalse(
            check["resave_suspected"]
        )

    def test_resaved_photo_is_flagged(
        self,
    ):
        check = check_against_profile(
            read_jpeg_structure(
                self.write("test.jpg", jpeg_bytes(75))
            ),
            self.camera_profile(),
        )

        self.assertIn(
            "TABLES_NOT_FROM_CAMERA",
            check["flags"],
        )
        self.assertIn(
            "STRUCTURE_DIFFERS",
            check["flags"],
        )
        self.assertTrue(
            check["resave_suspected"]
        )

    def test_profile_counts_what_the_camera_writes(
        self,
    ):
        profile = self.camera_profile()

        self.assertEqual(
            profile["photos"],
            5,
        )
        self.assertEqual(
            len(profile["table_signatures"]),
            1,
        )


if __name__ == "__main__":
    unittest.main()
