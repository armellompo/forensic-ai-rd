import json
import tempfile
import unittest
from pathlib import Path

from src.analysis.duplicate_audit import (
    build_duplicate_audit,
    extract_record_text,
    text_fingerprint,
)


LONG_TEXT = (
    "The defendant's phone connected to sector 11 of the west tower "
    "between 9:00 PM and 11:30 PM. Records obtained from the carrier "
    "show repeated activity consistent with the device remaining in "
    "the coverage area for most of the evening."
)


class TestDuplicateAudit(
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

        self.document_directory = root / "source_documents"
        self.photo_directory = root / "source_images"

        self.document_directory.mkdir()
        self.photo_directory.mkdir()

        self.directories = {
            "documents": self.document_directory,
            "photos": self.photo_directory,
        }

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def write_record(
        self,
        directory,
        record_name,
        relative_path,
        sha256,
        text=None,
        blocks=None,
        pages=None,
    ):
        record = {
            "file_name": Path(relative_path).name,
            "relative_path": relative_path,
            "sha256": sha256,
        }

        if text is not None:
            record["blocks"] = [
                {
                    "block_number": 1,
                    "normalized_text": text,
                },
            ]

        if blocks is not None:
            record["blocks"] = blocks

        if pages is not None:
            record["pages"] = pages

        record_path = (
            directory
            / record_name
        )

        record_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        record_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        return record_path

    def audit(
        self,
    ):
        return build_duplicate_audit(
            self.directories
        )

    # Identical files

    def test_identical_files_under_different_names_are_grouped(
        self,
    ):
        self.write_record(
            self.document_directory,
            "maps/11-WestSectors.png.json",
            "maps/11-WestSectors.png",
            "a" * 64,
        )
        self.write_record(
            self.document_directory,
            "maps/Screen Shot.png.json",
            "maps/Screen Shot.png",
            "a" * 64,
        )
        self.write_record(
            self.document_directory,
            "maps/26-A.png.json",
            "maps/26-A.png",
            "b" * 64,
        )

        report = self.audit()

        self.assertEqual(
            len(report["identical_file_groups"]),
            1,
        )

        group = report["identical_file_groups"][0]

        self.assertEqual(
            group["sha256"],
            "a" * 64,
        )
        self.assertEqual(
            [
                file["relative_path"]
                for file in group["files"]
            ],
            ["maps/11-WestSectors.png", "maps/Screen Shot.png"],
        )

    def test_identical_file_across_collections_is_reported(
        self,
    ):
        self.write_record(
            self.document_directory,
            "exhibit.jpg.json",
            "exhibits/exhibit.jpg",
            "c" * 64,
        )
        self.write_record(
            self.photo_directory,
            "IMG_0001.jpg.json",
            "IMG_0001.jpg",
            "c" * 64,
        )

        group = self.audit()["identical_file_groups"][0]

        self.assertEqual(
            sorted(
                file["collection"]
                for file in group["files"]
            ),
            ["documents", "photos"],
        )

    # Stale records

    def test_same_file_recorded_twice_is_a_stale_record_not_a_duplicate(
        self,
    ):
        self.write_record(
            self.document_directory,
            "report-0123456789ab.json",
            "case/report.pdf",
            "d" * 64,
        )
        self.write_record(
            self.document_directory,
            "case/report.pdf.json",
            "case/report.pdf",
            "d" * 64,
        )

        report = self.audit()

        self.assertEqual(
            report["identical_file_groups"],
            [],
        )
        self.assertEqual(
            len(report["stale_record_groups"]),
            1,
        )
        self.assertEqual(
            report["stale_record_groups"][0]["relative_path"],
            "case/report.pdf",
        )
        self.assertEqual(
            len(report["stale_record_groups"][0]["record_files"]),
            2,
        )

    # Same text

    def test_same_text_in_different_files_is_grouped(
        self,
    ):
        self.write_record(
            self.document_directory,
            "letter.doc.json",
            "case/letter.doc",
            "e" * 64,
            text=LONG_TEXT,
        )
        self.write_record(
            self.document_directory,
            "letter.docx.json",
            "case/letter.docx",
            "f" * 64,
            text=LONG_TEXT,
        )

        report = self.audit()

        self.assertEqual(
            report["identical_file_groups"],
            [],
        )
        self.assertEqual(
            len(report["same_text_groups"]),
            1,
        )
        self.assertEqual(
            [
                file["relative_path"]
                for file in report["same_text_groups"][0]["files"]
            ],
            ["case/letter.doc", "case/letter.docx"],
        )

    def test_same_text_groups_show_annotation_counts(
        self,
    ):
        for name, sha256, count in (
            ("Reynolds.pdf", "e" * 64, 0),
            ("Reynolds-Reviewed.pdf", "f" * 64, 13),
        ):
            record_path = self.write_record(
                self.document_directory,
                f"{name}.json",
                name,
                sha256,
                pages=[
                    {"page_number": 1, "normalized_text": LONG_TEXT},
                ],
            )

            record = json.loads(
                record_path.read_text(
                    encoding="utf-8"
                )
            )
            record["annotation_count"] = count
            record_path.write_text(
                json.dumps(record),
                encoding="utf-8",
            )

        files = self.audit()["same_text_groups"][0]["files"]

        self.assertEqual(
            [
                (file["relative_path"], file["annotation_count"])
                for file in files
            ],
            [
                ("Reynolds-Reviewed.pdf", 13),
                ("Reynolds.pdf", 0),
            ],
        )

    def test_identical_files_are_not_repeated_as_same_text(
        self,
    ):
        for name in ("one.docx", "two.docx"):
            self.write_record(
                self.document_directory,
                f"{name}.json",
                name,
                "a" * 64,
                text=LONG_TEXT,
            )

        report = self.audit()

        self.assertEqual(
            len(report["identical_file_groups"]),
            1,
        )
        self.assertEqual(
            report["same_text_groups"],
            [],
        )

    def test_text_comparison_ignores_spacing_and_case(
        self,
    ):
        self.assertEqual(
            text_fingerprint(
                LONG_TEXT
            ),
            text_fingerprint(
                "  " + LONG_TEXT.upper().replace(" ", "\n  ") + "\n"
            ),
        )

    def test_short_text_is_not_compared(
        self,
    ):
        self.assertIsNone(
            text_fingerprint(
                "Page 1"
            )
        )

        for name, sha256 in (("a.png", "1" * 64), ("b.png", "2" * 64)):
            self.write_record(
                self.document_directory,
                f"{name}.json",
                name,
                sha256,
                text="SECTOR 11",
            )

        self.assertEqual(
            self.audit()["same_text_groups"],
            [],
        )

    def test_model_generated_text_is_not_compared(
        self,
    ):
        description = {
            "block_number": 1,
            "normalized_text": LONG_TEXT,
            "model_generated": True,
        }

        for name, sha256 in (("dog1.jpg", "1" * 64), ("dog2.jpg", "2" * 64)):
            self.write_record(
                self.photo_directory,
                f"{name}.json",
                name,
                sha256,
                blocks=[description],
            )

        self.assertEqual(
            self.audit()["same_text_groups"],
            [],
        )

    def test_page_text_is_used_for_pdf_records(
        self,
    ):
        record = {
            "pages": [
                {"page_number": 1, "normalized_text": "First page."},
                {"page_number": 2, "normalized_text": "Second page."},
            ],
        }

        self.assertEqual(
            extract_record_text(
                record
            ),
            "First page.\n\nSecond page.",
        )

    # Loading and summary

    def test_summary_files_and_missing_folders_are_skipped(
        self,
    ):
        (self.document_directory / "ingestion_summary.json").write_text(
            json.dumps({"results": []}),
            encoding="utf-8",
        )
        (self.document_directory / "broken.json").write_text(
            "{not json",
            encoding="utf-8",
        )

        self.write_record(
            self.document_directory,
            "a.pdf.json",
            "a.pdf",
            "a" * 64,
        )

        report = build_duplicate_audit(
            {
                "documents": self.document_directory,
                "missing": self.photo_directory / "does-not-exist",
            }
        )

        self.assertEqual(
            report["records_checked"],
            1,
        )
        self.assertEqual(
            report["unreadable_files"],
            [str(self.document_directory / "broken.json")],
        )

    def test_summary_counts_distinct_files_and_extra_copies(
        self,
    ):
        for name in ("a.png", "b.png", "c.png"):
            self.write_record(
                self.document_directory,
                f"{name}.json",
                name,
                "a" * 64,
            )

        self.write_record(
            self.document_directory,
            "d.png.json",
            "d.png",
            "d" * 64,
        )

        report = self.audit()

        self.assertEqual(
            report["records_checked"],
            4,
        )
        self.assertEqual(
            report["distinct_files"],
            2,
        )
        self.assertEqual(
            report["extra_identical_copies"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
