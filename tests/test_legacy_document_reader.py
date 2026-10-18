import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from docx import Document

from src.ingestion.documents import legacy_document_reader
from src.ingestion.documents.docx_reader import (
    build_output_path as build_docx_output_path,
)
from src.ingestion.documents.legacy_document_reader import (
    build_soffice_command,
    convert_to_docx,
    extract_legacy_document_record,
    find_legacy_documents,
    find_soffice,
    process_legacy_documents,
    save_legacy_document_record,
)


def fake_converter(
    paragraph_text,
):
    """Return a convert_to_docx stand-in that writes a real DOCX."""

    def convert(
        source_path,
        work_directory,
        soffice_path,
        expected_sha256,
    ):
        output_path = (
            work_directory
            / f"{source_path.stem}.docx"
        )

        document = Document()
        document.add_paragraph(
            paragraph_text
        )
        document.save(
            output_path
        )

        return output_path

    return convert


class TestLegacyDocumentReader(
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

    def write_source(
        self,
        relative_path,
        content=b"{\\rtf1\\ansi Statement of Karl Epps.}",
    ):
        file_path = (
            self.source_root
            / relative_path
        )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        file_path.write_bytes(
            content
        )

        return file_path

    # Finding files

    def test_finds_doc_and_rtf_but_not_docx_or_pdf(
        self,
    ):
        self.write_source("a/letter.DOC")
        self.write_source("b/notes.rtf")
        self.write_source("c/report.docx")
        self.write_source("d/scan.pdf")

        found = [
            file_path.relative_to(
                self.source_root
            ).as_posix()
            for file_path in find_legacy_documents(
                self.source_root
            )
        ]

        self.assertEqual(
            found,
            ["a/letter.DOC", "b/notes.rtf"],
        )

    # Records

    def test_record_keeps_original_identity_and_hash(
        self,
    ):
        file_path = self.write_source(
            "case/letter.doc"
        )

        with mock.patch.object(
            legacy_document_reader,
            "convert_to_docx",
            side_effect=fake_converter(
                "Statement of Karl Epps."
            ),
        ):
            record = extract_legacy_document_record(
                file_path=file_path,
                source_root=self.source_root,
                soffice_path=Path("soffice"),
            )

        self.assertEqual(
            record["file_name"],
            "letter.doc",
        )
        self.assertEqual(
            Path(record["relative_path"]),
            Path("case/letter.doc"),
        )
        self.assertEqual(
            record["file_type"],
            "doc",
        )
        self.assertEqual(
            record["sha256"],
            hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest(),
        )
        self.assertEqual(
            record["extraction_method"],
            "libreoffice-docx+python-docx",
        )
        self.assertEqual(
            record["conversion"]["intermediate_format"],
            "docx",
        )

    def test_record_contains_text_blocks_from_conversion(
        self,
    ):
        file_path = self.write_source(
            "notes.rtf"
        )

        with mock.patch.object(
            legacy_document_reader,
            "convert_to_docx",
            side_effect=fake_converter(
                "Statement of Karl Epps."
            ),
        ):
            record = extract_legacy_document_record(
                file_path=file_path,
                source_root=self.source_root,
                soffice_path=Path("soffice"),
            )

        self.assertEqual(
            record["file_type"],
            "rtf",
        )
        self.assertEqual(
            [
                block["normalized_text"]
                for block in record["blocks"]
            ],
            ["Statement of Karl Epps."],
        )

    # Conversion

    def test_soffice_command_is_headless_with_isolated_profile(
        self,
    ):
        work_directory = Path(
            self.temporary_directory.name
        ) / "work"

        command = build_soffice_command(
            soffice_path=Path("soffice.exe"),
            input_path=work_directory / "input" / "letter.doc",
            output_directory=work_directory / "output",
            profile_directory=work_directory / "profile",
        )

        self.assertEqual(
            command[0],
            "soffice.exe",
        )
        self.assertIn(
            "--headless",
            command,
        )
        self.assertEqual(
            command[
                command.index("--convert-to") + 1
            ],
            "docx",
        )
        self.assertTrue(
            any(
                argument.startswith(
                    "-env:UserInstallation=file:"
                )
                for argument in command
            )
        )

    def test_conversion_runs_on_a_copy_not_the_evidence_file(
        self,
    ):
        file_path = self.write_source(
            "letter.doc"
        )
        bytes_before = file_path.read_bytes()

        work_directory = Path(
            self.temporary_directory.name
        ) / "work"
        work_directory.mkdir()

        def run_soffice(
            command,
            **keyword_arguments,
        ):
            input_path = Path(
                command[-1]
            )

            self.assertNotEqual(
                input_path.resolve(),
                file_path.resolve(),
            )
            self.assertFalse(
                input_path.resolve().is_relative_to(
                    self.source_root.resolve()
                )
            )

            output_directory = Path(
                command[
                    command.index("--outdir") + 1
                ]
            )

            fake_converter("text")(
                input_path,
                output_directory,
                None,
                None,
            )

            return subprocess.CompletedProcess(
                command,
                0,
                "",
                "",
            )

        with mock.patch.object(
            legacy_document_reader.subprocess,
            "run",
            side_effect=run_soffice,
        ) as run:
            converted = convert_to_docx(
                source_path=file_path,
                work_directory=work_directory,
                soffice_path=Path("soffice"),
                expected_sha256=hashlib.sha256(
                    bytes_before
                ).hexdigest(),
            )

        run.assert_called_once()
        self.assertTrue(
            converted.is_file()
        )
        self.assertEqual(
            file_path.read_bytes(),
            bytes_before,
        )
        self.assertEqual(
            sorted(
                path.name
                for path in self.source_root.iterdir()
            ),
            ["letter.doc"],
        )

    def test_missing_conversion_output_raises_with_details(
        self,
    ):
        file_path = self.write_source(
            "letter.doc"
        )

        work_directory = Path(
            self.temporary_directory.name
        ) / "work"
        work_directory.mkdir()

        with mock.patch.object(
            legacy_document_reader.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(
                [],
                1,
                "",
                "source file could not be loaded",
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "could not be loaded",
            ):
                convert_to_docx(
                    source_path=file_path,
                    work_directory=work_directory,
                    soffice_path=Path("soffice"),
                    expected_sha256=hashlib.sha256(
                        file_path.read_bytes()
                    ).hexdigest(),
                )

    # Saving

    def test_doc_record_does_not_overwrite_docx_record_of_same_name(
        self,
    ):
        legacy_output = save_legacy_document_record(
            {
                "file_name": "letter.doc",
                "relative_path": "case/letter.doc",
                "sha256": "a" * 64,
            },
            self.output_directory,
        )

        docx_output = build_docx_output_path(
            {
                "relative_path": "case/letter.docx",
            },
            self.output_directory,
        )

        self.assertNotEqual(
            legacy_output,
            docx_output,
        )
        self.assertEqual(
            legacy_output.name,
            "letter.doc.json",
        )

    # Directory processing

    def test_missing_libreoffice_says_how_to_install(
        self,
    ):
        self.write_source(
            "letter.doc"
        )

        with mock.patch.object(
            legacy_document_reader,
            "find_soffice",
            return_value=None,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "winget install",
            ):
                process_legacy_documents(
                    source_root=self.source_root,
                    output_directory=self.output_directory,
                )

    def test_process_reports_failure_and_continues(
        self,
    ):
        self.write_source(
            "a.doc"
        )
        self.write_source(
            "b.rtf"
        )

        converter = fake_converter(
            "Statement."
        )

        def convert_or_fail(
            source_path,
            work_directory,
            soffice_path,
            expected_sha256,
        ):
            if source_path.name == "a.doc":
                raise RuntimeError(
                    "conversion failed"
                )

            return converter(
                source_path,
                work_directory,
                soffice_path,
                expected_sha256,
            )

        with mock.patch.object(
            legacy_document_reader,
            "convert_to_docx",
            side_effect=convert_or_fail,
        ):
            summary = process_legacy_documents(
                source_root=self.source_root,
                output_directory=self.output_directory,
                soffice_path=Path("soffice"),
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
        self.assertTrue(
            (self.output_directory / "b.rtf.json").is_file()
        )

    # Real LibreOffice, when installed

    @unittest.skipUnless(
        find_soffice(),
        "LibreOffice is not installed",
    )
    def test_real_rtf_conversion_extracts_text(
        self,
    ):
        file_path = self.write_source(
            "notes.rtf",
            content=(
                b"{\\rtf1\\ansi\\deff0 "
                b"Statement of Karl Epps.\\par}"
            ),
        )

        record = extract_legacy_document_record(
            file_path=file_path,
            source_root=self.source_root,
            soffice_path=find_soffice(),
        )

        self.assertIn(
            "Statement of Karl Epps.",
            record["normalized_text"],
        )


if __name__ == "__main__":
    unittest.main()
