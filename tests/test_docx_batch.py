import tempfile
import unittest
from pathlib import Path

from docx import Document

from src.ingestion.documents.docx_reader import (
    find_docx_files,
    process_docx_directory,
)


class TestDocxBatch(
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

    def save_docx(
        self,
        relative_path,
        text="Statement of Karl Epps.",
    ):
        file_path = (
            self.source_root
            / relative_path
        )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        document = Document()
        document.add_paragraph(
            text
        )
        document.save(
            file_path
        )

        return file_path

    def test_finds_docx_files_and_skips_word_lock_files(
        self,
    ):
        self.save_docx("a/report.docx")
        self.save_docx("b/notes.DOCX")

        (self.source_root / "a" / "~$report.docx").write_bytes(
            b"lock"
        )
        (self.source_root / "letter.doc").write_bytes(
            b"doc"
        )

        found = [
            file_path.relative_to(
                self.source_root
            ).as_posix()
            for file_path in find_docx_files(
                self.source_root
            )
        ]

        self.assertEqual(
            found,
            ["a/report.docx", "b/notes.DOCX"],
        )

    def test_directory_processing_saves_every_record(
        self,
    ):
        self.save_docx("a/report.docx")
        self.save_docx("b/notes.docx")

        summary = process_docx_directory(
            source_root=self.source_root,
            output_directory=self.output_directory,
        )

        self.assertEqual(
            (
                summary["files_selected"],
                summary["successful_files"],
                summary["failed_files"],
            ),
            (2, 2, 0),
        )
        self.assertTrue(
            (self.output_directory / "a" / "report.docx.json").is_file()
        )
        self.assertTrue(
            (self.output_directory / "b" / "notes.docx.json").is_file()
        )

    def test_directory_processing_reports_broken_file_and_continues(
        self,
    ):
        self.save_docx("good.docx")

        (self.source_root / "broken.docx").write_bytes(
            b"not a docx"
        )

        summary = process_docx_directory(
            source_root=self.source_root,
            output_directory=self.output_directory,
        )

        self.assertEqual(
            (
                summary["successful_files"],
                summary["failed_files"],
            ),
            (1, 1),
        )

        failed = [
            result
            for result in summary["results"]
            if result["status"] == "failed"
        ]

        self.assertEqual(
            failed[0]["relative_path"],
            "broken.docx",
        )


if __name__ == "__main__":
    unittest.main()
