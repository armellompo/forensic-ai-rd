import unittest

import src.analysis.relationships.relationship_builder as relationship_builder


class TestTypedRelationshipFramework(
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

    def build_case_store(
        self,
    ):
        sentence_text = (
            "State v. Morgan, "
            "Case No. CR20281234-001."
        )

        return {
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

    def test_typed_relationship_rule_registry_exists(
        self,
    ):
        self.assertTrue(
            hasattr(
                relationship_builder,
                "TYPED_RELATIONSHIP_RULES",
            )
        )

    def test_case_identifier_rule_is_registered(
        self,
    ):
        rules = relationship_builder.TYPED_RELATIONSHIP_RULES

        self.assertIn(
            "HAS_CASE_IDENTIFIER",
            rules,
        )

        rule = rules[
            "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            rule[
                "source_types"
            ],
            {
                "LEGAL_CASE",
            },
        )

        self.assertEqual(
            rule[
                "target_types"
            ],
            {
                "CASE_IDENTIFIER",
            },
        )

        self.assertEqual(
            rule[
                "context"
            ],
            "SAME_SENTENCE",
        )

    def test_generic_typed_builder_exists(
        self,
    ):
        self.assertTrue(
            hasattr(
                relationship_builder,
                "build_typed_relationships",
            )
        )

    def test_generic_builder_creates_case_identifier_relationship(
        self,
    ):
        store = self.build_case_store()

        relationships = (
            relationship_builder.build_typed_relationships(
                store
            )
        )

        matching = [
            relationship
            for relationship in relationships.values()
            if relationship[
                "relationship_type"
            ] == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(
                matching
            ),
            1,
        )

    def test_relationship_store_uses_framework_result(
        self,
    ):
        store = self.build_case_store()

        result = relationship_builder.build_relationship_store(
            store
        )

        matching = [
            relationship
            for relationship in result[
                "relationships"
            ]
            if relationship[
                "relationship_type"
            ] == "HAS_CASE_IDENTIFIER"
        ]

        self.assertEqual(
            len(
                matching
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()