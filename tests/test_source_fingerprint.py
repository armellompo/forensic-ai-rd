import importlib.util
import unittest

from src.analysis.entities.source_fingerprint import (
    can_reuse,
    collect_source_texts,
    source_text_sha256,
)


# entity_extractor imports spaCy and, through search, sentence-transformers.
EXTRACTOR_AVAILABLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("spacy", "sentence_transformers")
)


PDF_RECORD = {
    "pages": [
        {"page_number": 1, "normalized_text": "Page one text."},
        {"page_number": 2, "normalized_text": "   "},
        {"page_number": 3, "normalized_text": "Page three text."},
    ],
    "blocks": [
        {"block_number": 1, "normalized_text": "A reviewer note."},
    ],
}


class TestSourceFingerprint(
    unittest.TestCase
):

    def test_collects_page_then_block_text_skipping_empty(
        self,
    ):
        self.assertEqual(
            collect_source_texts(
                PDF_RECORD
            ),
            [
                "Page one text.",
                "Page three text.",
                "A reviewer note.",
            ],
        )

    def test_fingerprint_changes_when_a_note_is_added(
        self,
    ):
        without_note = {
            "pages": PDF_RECORD["pages"],
        }

        self.assertNotEqual(
            source_text_sha256(
                without_note
            ),
            source_text_sha256(
                PDF_RECORD
            ),
        )

    def test_fingerprint_ignores_fields_that_are_not_text(
        self,
    ):
        with_metadata = dict(
            PDF_RECORD
        )
        with_metadata["annotation_count"] = 4
        with_metadata["file_type"] = "PDF"

        self.assertEqual(
            source_text_sha256(
                with_metadata
            ),
            source_text_sha256(
                PDF_RECORD
            ),
        )

    def test_reuse_only_when_fingerprint_matches(
        self,
    ):
        current = source_text_sha256(
            PDF_RECORD
        )

        self.assertTrue(
            can_reuse(
                {"source_text_sha256": current},
                current,
            )
        )
        self.assertFalse(
            can_reuse(
                {"source_text_sha256": "0" * 64},
                current,
            )
        )
        self.assertFalse(
            can_reuse(
                {},
                current,
            )
        )
        self.assertFalse(
            can_reuse(
                None,
                current,
            )
        )

    @unittest.skipUnless(
        EXTRACTOR_AVAILABLE,
        "spaCy or sentence-transformers is not installed",
    )
    def test_matches_the_text_the_entity_extractor_reads(
        self,
    ):
        from src.analysis.entities.entity_extractor import (
            iter_record_locations,
        )

        self.assertEqual(
            collect_source_texts(
                PDF_RECORD
            ),
            [
                location["text"]
                for location in iter_record_locations(
                    PDF_RECORD
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
