import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

from src.ingestion.documents import image_text_reader
from src.ingestion.documents.image_text_reader import (
    build_text_blocks,
    extract_image_text_record,
    find_image_documents,
    process_image_documents,
    save_image_text_record,
)


TESSERACT_AVAILABLE = (
    shutil.which("tesseract") is not None
)


class TestImageTextReader(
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

        self.source_root = root / "source_files"
        self.source_root.mkdir()

        self.output_directory = root / "source_documents"

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def save_text_image(
        self,
        relative_path,
        lines=(),
        size=(900, 260),
    ):
        image = Image.new(
            "RGB",
            size,
            "white",
        )

        draw = ImageDraw.Draw(
            image
        )

        font = ImageFont.load_default(
            size=48
        )

        for index, line in enumerate(lines):
            draw.text(
                (30, 40 + index * 100),
                line,
                fill="black",
                font=font,
            )

        file_path = (
            self.source_root
            / relative_path
        )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        image.save(
            file_path,
            "PNG",
        )

        return file_path

    def extract_with_fake_ocr(
        self,
        file_path,
        text,
    ):
        with mock.patch.object(
            image_text_reader,
            "ocr_image",
            return_value=text,
        ):
            return extract_image_text_record(
                file_path=file_path,
                source_root=self.source_root,
            )

    # Finding files

    def test_finds_images_but_not_documents(
        self,
    ):
        self.save_text_image("maps/11-WestSectors.png")
        self.save_text_image("maps/26-A.PNG")

        (self.source_root / "report.pdf").write_bytes(
            b"%PDF-1.4"
        )
        (self.source_root / "letter.doc").write_bytes(
            b"doc"
        )

        found = [
            file_path.relative_to(
                self.source_root
            ).as_posix()
            for file_path in find_image_documents(
                self.source_root
            )
        ]

        self.assertEqual(
            found,
            ["maps/11-WestSectors.png", "maps/26-A.PNG"],
        )

    # Blocks

    def test_paragraphs_become_numbered_blocks(
        self,
    ):
        blocks = build_text_blocks(
            "SECTOR 11 WEST\nAzimuth 270\n\n\nTower 2201"
        )

        self.assertEqual(
            [
                (block["block_number"], block["normalized_text"])
                for block in blocks
            ],
            [
                (1, "SECTOR 11 WEST\nAzimuth 270"),
                (2, "Tower 2201"),
            ],
        )
        self.assertEqual(
            blocks[0]["block_type"],
            "ocr_paragraph",
        )
        self.assertEqual(
            blocks[0]["extraction_method"],
            "tesseract-ocr",
        )

    def test_whitespace_only_text_gives_no_blocks(
        self,
    ):
        self.assertEqual(
            build_text_blocks(
                "  \n\n \n"
            ),
            [],
        )

    # Records

    def test_record_keeps_identity_and_hash(
        self,
    ):
        file_path = self.save_text_image(
            "maps/11-WestSectors.png"
        )

        record = self.extract_with_fake_ocr(
            file_path,
            "SECTOR 11 WEST",
        )

        self.assertEqual(
            record["file_name"],
            "11-WestSectors.png",
        )
        self.assertEqual(
            Path(record["relative_path"]),
            Path("maps/11-WestSectors.png"),
        )
        self.assertEqual(
            record["file_type"],
            "png",
        )
        self.assertEqual(
            record["sha256"],
            hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest(),
        )
        self.assertEqual(
            (record["image_width"], record["image_height"]),
            (900, 260),
        )
        self.assertEqual(
            record["text_status"],
            "text_found",
        )
        self.assertEqual(
            record["normalized_text"],
            "SECTOR 11 WEST",
        )

    def test_image_without_text_is_marked_no_text(
        self,
    ):
        file_path = self.save_text_image(
            "blank.png"
        )

        record = self.extract_with_fake_ocr(
            file_path,
            "\n \n",
        )

        self.assertEqual(
            record["text_status"],
            "no_text",
        )
        self.assertEqual(
            record["blocks"],
            [],
        )

    def test_reading_does_not_modify_source_file(
        self,
    ):
        file_path = self.save_text_image(
            "map.png",
            lines=["SECTOR 11 WEST"],
        )

        bytes_before = file_path.read_bytes()

        self.extract_with_fake_ocr(
            file_path,
            "SECTOR 11 WEST",
        )

        self.assertEqual(
            file_path.read_bytes(),
            bytes_before,
        )

    @unittest.skipUnless(
        TESSERACT_AVAILABLE,
        "Tesseract is not installed",
    )
    def test_real_ocr_reads_rendered_text(
        self,
    ):
        file_path = self.save_text_image(
            "map.png",
            lines=["SECTOR 11 WEST", "Tower 2201 Main St"],
        )

        record = extract_image_text_record(
            file_path=file_path,
            source_root=self.source_root,
        )

        self.assertIn(
            "SECTOR 11 WEST",
            record["normalized_text"],
        )
        self.assertIn(
            "Tower 2201 Main St",
            record["normalized_text"],
        )

    @unittest.skipUnless(
        TESSERACT_AVAILABLE,
        "Tesseract is not installed",
    )
    def test_real_ocr_reads_small_text(
        self,
    ):
        image = Image.new(
            "RGB",
            (420, 60),
            "white",
        )

        ImageDraw.Draw(image).text(
            (10, 15),
            "SECTOR 13 SOUTHEAST",
            fill="black",
            font=ImageFont.load_default(
                size=20
            ),
        )

        file_path = (
            self.source_root
            / "small.png"
        )
        image.save(
            file_path,
            "PNG",
        )

        record = extract_image_text_record(
            file_path=file_path,
            source_root=self.source_root,
        )

        self.assertIn(
            "SECTOR 13 SOUTHEAST",
            record["normalized_text"],
        )

    @unittest.skipUnless(
        TESSERACT_AVAILABLE,
        "Tesseract is not installed",
    )
    def test_real_ocr_reads_text_on_transparent_background(
        self,
    ):
        image = Image.new(
            "RGBA",
            (900, 160),
            (0, 0, 0, 0),
        )

        ImageDraw.Draw(image).text(
            (30, 40),
            "SECTOR 25 EAST",
            fill=(0, 0, 0, 255),
            font=ImageFont.load_default(
                size=48
            ),
        )

        file_path = (
            self.source_root
            / "transparent.png"
        )
        image.save(
            file_path,
            "PNG",
        )

        record = extract_image_text_record(
            file_path=file_path,
            source_root=self.source_root,
        )

        self.assertIn(
            "SECTOR 25 EAST",
            record["normalized_text"],
        )

    # Saving and directory processing

    def test_output_path_keeps_image_extension(
        self,
    ):
        output_path = save_image_text_record(
            {
                "file_name": "26-A.png",
                "relative_path": "maps/26-A.png",
                "sha256": "a" * 64,
            },
            self.output_directory,
        )

        self.assertEqual(
            output_path,
            self.output_directory / "maps" / "26-A.png.json",
        )

    def test_process_reports_failures_and_images_without_text(
        self,
    ):
        self.save_text_image(
            "a-text.png"
        )
        self.save_text_image(
            "b-blank.png"
        )

        (self.source_root / "c-broken.png").write_bytes(
            b"not an image"
        )

        def fake_ocr(
            file_path,
            language="eng",
        ):
            if file_path.name == "a-text.png":
                return "SECTOR 11 WEST"

            return ""

        with mock.patch.object(
            image_text_reader,
            "ocr_image",
            side_effect=fake_ocr,
        ):
            summary = process_image_documents(
                source_root=self.source_root,
                output_directory=self.output_directory,
            )

        self.assertEqual(
            (
                summary["files_selected"],
                summary["successful_files"],
                summary["failed_files"],
            ),
            (3, 2, 1),
        )
        self.assertEqual(
            summary["images_without_text"],
            ["b-blank.png"],
        )


if __name__ == "__main__":
    unittest.main()
