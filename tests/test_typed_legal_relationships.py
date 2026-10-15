import unittest

from src.analysis.relationships.relationship_builder import (
    build_relationship_store,
)


class TestTypedLegalRelationships(
    unittest.TestCase
):

    def build_entity(
        self,
        entity_id,
        entity_type,
        canonical_value,
        sentence_text,
        sentence_number=1,
        usable_for_relationships=True,
        is_boilerplate=False,
    ):
        return {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "canonical_value": canonical_value,
            "normalized_value": canonical_value.casefold(),
            "occurrences": [
                {
                    "relative_path": "test_document.txt",
                    "file_type": "txt",
                    "sha256": "test_sha256",
                    "location_type": "text",
                    "location_label": "body",
                    "sentence_number": sentence_number,
                    "sentence_text": sentence_text,
                    "usable_for_relationships": usable_for_relationships,
                    "is_boilerplate": is_boilerplate,
                }
            ],
        }

    def test_legal_case_links_to_case_identifier(
        self,
    ):
        sentence_text = (
            "State v. Morgan, Case No. CR20281234-001."
        )

        store = {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_case",
                    "LEGAL_CASE",
                    "State v. Morgan",
                    sentence_text,
                ),
                self.build_entity(
                    "entity_case_id",
                    "CASE_IDENTIFIER",
                    "CR20281234-001",
                    sentence_text,
                ),
            ],
        }

        result = build_relationship_store(
            store
        )

        typed = [
            relationship
            for relationship in result["relationships"]
            if relationship["relationship_type"]
            == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(typed),
            1,
        )

        relationship = typed[0]

        self.assertEqual(
            relationship[
                "source_entity"
            ][
                "entity_type"
            ],
            "LEGAL_CASE",
        )

        self.assertEqual(
            relationship[
                "target_entity"
            ][
                "entity_type"
            ],
            "CASE_IDENTIFIER",
        )

    def test_person_does_not_link_to_case_identifier(
        self,
    ):
        sentence_text = (
            "Christopher Morgan appeared in case CR20281234-001."
        )

        store = {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_person",
                    "PERSON",
                    "Christopher Morgan",
                    sentence_text,
                ),
                self.build_entity(
                    "entity_case_id",
                    "CASE_IDENTIFIER",
                    "CR20281234-001",
                    sentence_text,
                ),
            ],
        }

        result = build_relationship_store(
            store
        )

        typed = [
            relationship
            for relationship in result["relationships"]
            if relationship["relationship_type"]
            == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(typed),
            0,
        )

    def test_case_and_identifier_must_share_sentence(
        self,
    ):
        store = {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_case",
                    "LEGAL_CASE",
                    "State v. Morgan",
                    "State v. Morgan was scheduled for hearing.",
                    sentence_number=1,
                ),
                self.build_entity(
                    "entity_case_id",
                    "CASE_IDENTIFIER",
                    "CR20281234-001",
                    "Case No. CR20281234-001.",
                    sentence_number=2,
                ),
            ],
        }

        result = build_relationship_store(
            store
        )

        typed = [
            relationship
            for relationship in result["relationships"]
            if relationship["relationship_type"]
            == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(typed),
            0,
        )

    def test_unusable_identifier_does_not_form_typed_relationship(
        self,
    ):
        sentence_text = (
            "State v. Morgan, Case No. CR20281234-001."
        )

        store = {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_case",
                    "LEGAL_CASE",
                    "State v. Morgan",
                    sentence_text,
                ),
                self.build_entity(
                    "entity_case_id",
                    "CASE_IDENTIFIER",
                    "CR20281234-001",
                    sentence_text,
                    usable_for_relationships=False,
                ),
            ],
        }

        result = build_relationship_store(
            store
        )

        typed = [
            relationship
            for relationship in result["relationships"]
            if relationship["relationship_type"]
            == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(typed),
            0,
        )

    def test_boilerplate_identifier_does_not_form_typed_relationship(
        self,
    ):
        sentence_text = (
            "State v. Morgan, Case No. CR20281234-001."
        )

        store = {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_case",
                    "LEGAL_CASE",
                    "State v. Morgan",
                    sentence_text,
                ),
                self.build_entity(
                    "entity_case_id",
                    "CASE_IDENTIFIER",
                    "CR20281234-001",
                    sentence_text,
                    is_boilerplate=True,
                ),
            ],
        }

        result = build_relationship_store(
            store
        )

        typed = [
            relationship
            for relationship in result["relationships"]
            if relationship["relationship_type"]
            == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(typed),
            0,
        )


if __name__ == "__main__":
    unittest.main()
