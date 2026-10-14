import unittest

from src.analysis.relationships.relationship_builder import (
    build_relationship_store,
)


class TestLegalRelationshipEntities(
    unittest.TestCase
):

    def build_entity(
        self,
        entity_id,
        entity_type,
        canonical_value,
        sentence_text,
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
                    "sentence_number": 1,
                    "sentence_text": sentence_text,
                    "usable_for_relationships": True,
                    "is_boilerplate": False,
                }
            ],
        }

    def build_test_store(
        self,
        legal_type,
        legal_value,
    ):
        sentence_text = (
            f"Detective Miller discussed {legal_value}."
        )

        return {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_person",
                    "PERSON",
                    "Detective Miller",
                    sentence_text,
                ),
                self.build_entity(
                    "entity_legal",
                    legal_type,
                    legal_value,
                    sentence_text,
                ),
            ],
        }

    def test_legal_case_can_form_relationship(
        self,
    ):
        store = self.build_test_store(
            "LEGAL_CASE",
            "Smith v. Jones",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            1,
        )

        relationship = result[
            "relationships"
        ][0]

        entity_types = {
            relationship[
                "source_entity"
            ][
                "entity_type"
            ],
            relationship[
                "target_entity"
            ][
                "entity_type"
            ],
        }

        self.assertEqual(
            entity_types,
            {
                "PERSON",
                "LEGAL_CASE",
            },
        )

    def test_legal_proceeding_can_form_relationship(
        self,
    ):
        store = self.build_test_store(
            "LEGAL_PROCEEDING",
            "suppression hearing",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            1,
        )

        relationship = result[
            "relationships"
        ][0]

        entity_types = {
            relationship[
                "source_entity"
            ][
                "entity_type"
            ],
            relationship[
                "target_entity"
            ][
                "entity_type"
            ],
        }

        self.assertEqual(
            entity_types,
            {
                "PERSON",
                "LEGAL_PROCEEDING",
            },
        )

    def test_legal_standard_can_form_relationship(
        self,
    ):
        store = self.build_test_store(
            "LEGAL_STANDARD",
            "probable cause",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            1,
        )

        relationship = result[
            "relationships"
        ][0]

        entity_types = {
            relationship[
                "source_entity"
            ][
                "entity_type"
            ],
            relationship[
                "target_entity"
            ][
                "entity_type"
            ],
        }

        self.assertEqual(
            entity_types,
            {
                "PERSON",
                "LEGAL_STANDARD",
            },
        )

    def test_case_identifier_does_not_form_generic_relationship(
        self,
    ):
        store = self.build_test_store(
            "CASE_IDENTIFIER",
            "24-CR-001234",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            0,
        )


if __name__ == "__main__":
    unittest.main()