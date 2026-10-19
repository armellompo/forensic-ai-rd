import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from src.analysis.entities.source_fingerprint import (
    source_text_sha256,
)
from src.ingestion.documents import pdf_annotation_reader
from src.ingestion.documents.pdf_annotation_reader import (
    add_annotations_to_record,
    build_annotation_blocks,
    extract_pdf_annotations,
    parse_pdf_date,
    process_pdf_annotations,
)


class TestPdfDates(
    unittest.TestCase
):

    def test_full_date_with_offset(
        self,
    ):
        self.assertEqual(
            parse_pdf_date(
                "D:20231129103000-07'00'"
            ),
            "2023-11-29T10:30:00-07:00",
        )

    def test_date_only(
        self,
    ):
        self.assertEqual(
            parse_pdf_date(
                "D:20231130"
            ),
            "2023-11-30",
        )

    def test_utc_marker(
        self,
    ):
        self.assertEqual(
            parse_pdf_date(
                "D:20231129103000Z"
            ),
            "2023-11-29T10:30:00+00:00",
        )

    def test_missing_or_invalid_dates(
        self,
    ):
        for value in ("", None, "yesterday", "D:20231345"):
            with self.subTest(
                value=value
            ):
                self.assertIsNone(
                    parse_pdf_date(
                        value
                    )
                )


class TestPdfAnnotationReader(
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
        self.record_directory = root / "source_documents"

        self.source_root.mkdir()
        self.record_directory.mkdir()

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def create_pdf(
        self,
        relative_path,
        highlight=None,
        note=None,
        highlight_comment="",
    ):
        file_path = (
            self.source_root
            / relative_path
        )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        document = pymupdf.open()
        page = document.new_page()

        page.insert_text(
            (72, 100),
            "The witness testified about tower sector eleven.",
            fontsize=12,
        )

        if highlight is not None:
            annotation = page.add_highlight_annot(
                page.search_for(
                    highlight,
                    quads=True,
                )
            )
            annotation.set_info(
                title="KE",
                content=highlight_comment,
                creationDate="D:20231129103000-07'00'",
            )
            annotation.update()

        if note is not None:
            annotation = page.add_text_annot(
                (300, 200),
                note,
            )
            annotation.set_info(
                title="KE",
                creationDate="D:20231130",
            )
            annotation.update()

        document.save(
            file_path
        )
        document.close()

        return file_path

    def write_pdf_record(
        self,
        file_path,
        sha256=None,
    ):
        relative_path = file_path.relative_to(
            self.source_root
        )

        record = {
            "file_name": file_path.name,
            "relative_path": str(relative_path),
            "file_extension": ".pdf",
            "sha256": sha256 or hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest(),
            "page_count": 1,
            "pages": [
                {
                    "page_number": 1,
                    "normalized_text": (
                        "The witness testified about "
                        "tower sector eleven."
                    ),
                },
            ],
        }

        record_path = (
            self.record_directory
            / f"{file_path.stem}-0123456789ab.json"
        )

        record_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        return record_path

    def load(
        self,
        record_path,
    ):
        return json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

    def process(
        self,
    ):
        return process_pdf_annotations(
            record_directory=self.record_directory,
            source_root=self.source_root,
        )

    # Extraction

    def test_highlight_records_marked_words_author_and_date(
        self,
    ):
        file_path = self.create_pdf(
            "reviewed.pdf",
            highlight="tower sector eleven",
        )

        annotations = extract_pdf_annotations(
            file_path
        )

        self.assertEqual(
            len(annotations),
            1,
        )

        highlight = annotations[0]

        self.assertEqual(
            highlight["type"],
            "Highlight",
        )
        self.assertEqual(
            highlight["page_number"],
            1,
        )
        self.assertEqual(
            highlight["marked_text"],
            "tower sector eleven.",
        )
        self.assertEqual(
            highlight["author"],
            "KE",
        )
        self.assertEqual(
            highlight["created"],
            "2023-11-29T10:30:00-07:00",
        )

    def test_sticky_note_records_its_comment(
        self,
    ):
        file_path = self.create_pdf(
            "notes.pdf",
            note="Ask about the azimuth.",
        )

        note = extract_pdf_annotations(
            file_path
        )[0]

        self.assertEqual(
            note["type"],
            "Text",
        )
        self.assertEqual(
            note["content"],
            "Ask about the azimuth.",
        )
        self.assertIsNone(
            note["marked_text"]
        )

    # Blocks

    def test_only_comments_become_text_blocks(
        self,
    ):
        file_path = self.create_pdf(
            "both.pdf",
            highlight="tower sector eleven",
            note="Ask about the azimuth.",
        )

        blocks = build_annotation_blocks(
            extract_pdf_annotations(
                file_path
            )
        )

        self.assertEqual(
            [
                block["normalized_text"]
                for block in blocks
            ],
            ["Ask about the azimuth."],
        )
        self.assertEqual(
            blocks[0]["block_type"],
            "pdf_annotation",
        )
        self.assertEqual(
            blocks[0]["annotation_type"],
            "Text",
        )
        self.assertEqual(
            blocks[0]["author"],
            "KE",
        )

    def test_comment_on_a_highlight_becomes_a_block(
        self,
    ):
        file_path = self.create_pdf(
            "commented.pdf",
            highlight="tower sector eleven",
            highlight_comment="Check this sector.",
        )

        blocks = build_annotation_blocks(
            extract_pdf_annotations(
                file_path
            )
        )

        self.assertEqual(
            [
                block["normalized_text"]
                for block in blocks
            ],
            ["Check this sector."],
        )

    def test_adding_annotations_twice_does_not_duplicate_blocks(
        self,
    ):
        annotations = extract_pdf_annotations(
            self.create_pdf(
                "notes.pdf",
                note="Ask about the azimuth.",
            )
        )

        record = {
            "pages": [],
            "blocks": [
                {
                    "block_number": 1,
                    "block_type": "paragraph",
                    "normalized_text": "Existing block.",
                },
            ],
        }

        once = add_annotations_to_record(
            record,
            annotations,
        )
        twice = add_annotations_to_record(
            once,
            annotations,
        )

        self.assertEqual(
            once,
            twice,
        )
        self.assertEqual(
            [
                (block["block_number"], block["normalized_text"])
                for block in twice["blocks"]
            ],
            [
                (1, "Existing block."),
                (2, "Ask about the azimuth."),
            ],
        )
        self.assertEqual(
            twice["annotation_count"],
            1,
        )

    def test_page_stamps_are_counted_apart_from_reviewer_marks(
        self,
    ):
        annotations = [
            {
                "annotation_number": number,
                "page_number": number,
                "type": "Watermark",
                "author": None,
                "subject": None,
                "content": "",
                "created": None,
                "modified": None,
                "marked_text": None,
            }
            for number in (1, 2, 3)
        ] + [
            {
                "annotation_number": 4,
                "page_number": 1,
                "type": "Highlight",
                "author": "KE",
                "subject": None,
                "content": "",
                "created": None,
                "modified": None,
                "marked_text": "tower sector eleven.",
            },
        ]

        record = add_annotations_to_record(
            {"pages": []},
            annotations,
        )

        self.assertEqual(
            record["annotation_count"],
            1,
        )
        self.assertEqual(
            record["annotation_types"],
            {"Highlight": 1},
        )
        self.assertEqual(
            record["page_stamp_count"],
            3,
        )
        self.assertEqual(
            len(record["annotations"]),
            4,
        )

    def test_pdf_with_only_page_stamps_is_not_listed_as_annotated(
        self,
    ):
        self.write_pdf_record(
            self.create_pdf(
                "stamped.pdf"
            )
        )

        stamps = [
            {
                "annotation_number": 1,
                "page_number": 1,
                "type": "Watermark",
                "author": None,
                "subject": None,
                "content": "",
                "created": None,
                "modified": None,
                "marked_text": None,
            },
        ]

        with mock.patch.object(
            pdf_annotation_reader,
            "extract_pdf_annotations",
            return_value=stamps,
        ):
            summary = self.process()

        self.assertEqual(
            summary["pdfs_with_annotations"],
            [],
        )
        self.assertEqual(
            summary["annotation_type_counts"],
            {},
        )
        self.assertEqual(
            summary["page_stamps"],
            1,
        )
        self.assertEqual(
            summary["pdfs_with_page_stamps"],
            1,
        )

    # Directory processing

    def test_process_adds_annotations_to_pdf_records(
        self,
    ):
        record_path = self.write_pdf_record(
            self.create_pdf(
                "case/notes.pdf",
                highlight="tower sector eleven",
                note="Ask about the azimuth.",
            )
        )

        summary = self.process()

        record = self.load(
            record_path
        )

        self.assertEqual(
            record["annotation_count"],
            2,
        )
        self.assertEqual(
            record["annotation_types"],
            {"Highlight": 1, "Text": 1},
        )
        self.assertEqual(
            summary["pdfs_with_annotations"][0]["relative_path"],
            str(Path("case/notes.pdf")),
        )
        self.assertEqual(
            summary["comment_blocks"],
            1,
        )

    def test_pdf_without_annotations_gets_zero_count(
        self,
    ):
        record_path = self.write_pdf_record(
            self.create_pdf(
                "plain.pdf"
            )
        )

        summary = self.process()

        self.assertEqual(
            self.load(record_path)["annotation_count"],
            0,
        )
        self.assertEqual(
            summary["pdfs_checked"],
            1,
        )
        self.assertEqual(
            summary["pdfs_with_annotations"],
            [],
        )

    def test_changed_source_pdf_is_refused_and_record_left_alone(
        self,
    ):
        record_path = self.write_pdf_record(
            self.create_pdf(
                "changed.pdf",
                note="Ask about the azimuth.",
            ),
            sha256="0" * 64,
        )

        before = record_path.read_text(
            encoding="utf-8"
        )

        summary = self.process()

        self.assertEqual(
            summary["failed_files"],
            1,
        )
        self.assertIn(
            "changed since",
            summary["failures"][0]["error"],
        )
        self.assertEqual(
            record_path.read_text(
                encoding="utf-8"
            ),
            before,
        )

    def test_source_pdf_is_not_modified(
        self,
    ):
        file_path = self.create_pdf(
            "notes.pdf",
            highlight="tower sector eleven",
            note="Ask about the azimuth.",
        )

        bytes_before = file_path.read_bytes()

        self.write_pdf_record(
            file_path
        )
        self.process()

        self.assertEqual(
            file_path.read_bytes(),
            bytes_before,
        )

    def test_non_pdf_records_and_summaries_are_skipped(
        self,
    ):
        (self.record_directory / "letter.docx.json").write_text(
            json.dumps(
                {
                    "file_name": "letter.docx",
                    "relative_path": "letter.docx",
                    "sha256": "a" * 64,
                    "blocks": [],
                }
            ),
            encoding="utf-8",
        )
        (self.record_directory / "ingestion_summary.json").write_text(
            json.dumps({"results": []}),
            encoding="utf-8",
        )

        self.assertEqual(
            self.process()["pdfs_checked"],
            0,
        )

    def test_added_note_changes_the_entity_fingerprint(
        self,
    ):
        record_path = self.write_pdf_record(
            self.create_pdf(
                "notes.pdf",
                note="Ask about the azimuth.",
            )
        )

        before = source_text_sha256(
            self.load(record_path)
        )

        self.process()

        self.assertNotEqual(
            source_text_sha256(
                self.load(record_path)
            ),
            before,
        )


if __name__ == "__main__":
    unittest.main()
