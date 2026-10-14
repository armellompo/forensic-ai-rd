import unittest

from src.analysis.relationships.relationship_builder import (
    build_relationship_store,
)


class TestRelationshipPolicyScalability(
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
        second_type,
        second_value,
    ):
        sentence_text = (
            f"Detective Miller discussed {second_value}."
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
                    "entity_second",
                    second_type,
                    second_value,
                    sentence_text,
                ),
            ],
        }

    def test_co_occurrence_entity_still_forms_relationship(
        self,
    ):
        store = self.build_test_store(
            "ORGANIZATION",
            "Example Corporation",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            1,
        )

    def test_typed_only_entity_does_not_form_generic_relationship(
        self,
    ):
        store = self.build_test_store(
            "EMAIL",
            "detective@example.com",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            0,
        )

        self.assertEqual(
            result["entity_type_policies"]["EMAIL"],
            "TYPED_ONLY",
        )

    def test_metadata_entity_does_not_form_generic_relationship(
        self,
    ):
        store = self.build_test_store(
            "DATE",
            "October 14, 2026",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            0,
        )

        self.assertEqual(
            result["entity_type_policies"]["DATE"],
            "METADATA",
        )

    def test_known_forensic_identifier_is_typed_only(
        self,
    ):
        store = self.build_test_store(
            "CRYPTO_WALLET",
            "0x123456789abcdef",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            0,
        )

        self.assertEqual(
            result["entity_type_policies"]["CRYPTO_WALLET"],
            "TYPED_ONLY",
        )

        self.assertNotIn(
            "CRYPTO_WALLET",
            result["unclassified_entity_types"],
        )

    def test_unknown_entity_type_does_not_form_relationship(
        self,
    ):
        store = self.build_test_store(
            "BIOMETRIC_IDENTIFIER",
            "biometric-sample-001",
        )

        result = build_relationship_store(
            store
        )

        self.assertEqual(
            result["relationship_count"],
            0,
        )

        self.assertEqual(
            result[
                "entity_type_policies"
            ][
                "BIOMETRIC_IDENTIFIER"
            ],
            "UNKNOWN",
        )

    def test_unknown_entity_type_is_reported(
        self,
    ):
        store = self.build_test_store(
            "BIOMETRIC_IDENTIFIER",
            "biometric-sample-001",
        )

        result = build_relationship_store(
            store
        )

        unknown = result[
            "unclassified_entity_types"
        ]

        self.assertIn(
            "BIOMETRIC_IDENTIFIER",
            unknown,
        )

        self.assertEqual(
            unknown[
                "BIOMETRIC_IDENTIFIER"
            ][
                "entity_count"
            ],
            1,
        )

        self.assertEqual(
            unknown[
                "BIOMETRIC_IDENTIFIER"
            ][
                "occurrence_count"
            ],
            1,
        )


if __name__ == "__main__":
    unittest.main()
