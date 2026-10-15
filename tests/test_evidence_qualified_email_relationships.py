import unittest

from src.analysis.relationships.relationship_builder import (
    build_relationship_store,
)


class TestEvidenceQualifiedEmailRelationships(
    unittest.TestCase
):

    def build_entity(
        self,
        entity_id,
        entity_type,
        canonical_value,
        sentence_text,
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
                    "sentence_number": 1,
                    "sentence_text": sentence_text,
                    "usable_for_relationships": usable_for_relationships,
                    "is_boilerplate": is_boilerplate,
                }
            ],
        }

    def build_store(
        self,
        sentence_text,
        person_value="John Smith",
        email_value="john@example.com",
        email_usable=True,
        email_boilerplate=False,
    ):
        return {
            "normalized_unique_entity_count": 2,
            "entities": [
                self.build_entity(
                    "entity_person",
                    "PERSON",
                    person_value,
                    sentence_text,
                ),
                self.build_entity(
                    "entity_email",
                    "EMAIL",
                    email_value,
                    sentence_text,
                    usable_for_relationships=email_usable,
                    is_boilerplate=email_boilerplate,
                ),
            ],
        }

    def get_has_email_relationships(
        self,
        result,
    ):
        return [
            relationship
            for relationship in result[
                "relationships"
            ]
            if relationship[
                "relationship_type"
            ] == "HAS_EMAIL"
        ]

    def test_possessive_email_statement_forms_relationship(
        self,
    ):
        store = self.build_store(
            "John Smith's email is john@example.com."
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            1,
        )

        relationship = relationships[0]

        self.assertEqual(
            relationship[
                "source_entity"
            ][
                "entity_type"
            ],
            "PERSON",
        )

        self.assertEqual(
            relationship[
                "target_entity"
            ][
                "entity_type"
            ],
            "EMAIL",
        )

    def test_contact_at_statement_forms_relationship(
        self,
    ):
        store = self.build_store(
            "Contact John Smith at john@example.com."
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            1,
        )

    def test_generic_cooccurrence_does_not_form_relationship(
        self,
    ):
        store = self.build_store(
            "John Smith mentioned john@example.com during the interview."
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            0,
        )

    def test_email_from_statement_does_not_link_wrong_person(
        self,
    ):
        store = self.build_store(
            "Detective John Smith reviewed an email from john@example.com.",
            person_value="John Smith",
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            0,
        )

    def test_unusable_email_does_not_form_relationship(
        self,
    ):
        store = self.build_store(
            "John Smith's email is john@example.com.",
            email_usable=False,
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            0,
        )

    def test_boilerplate_email_does_not_form_relationship(
        self,
    ):
        store = self.build_store(
            "John Smith's email is john@example.com.",
            email_boilerplate=True,
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            0,
        )

    def test_contact_email_address_for_person_forms_relationship(
        self,
    ):
        store = self.build_store(
            (
                "It also provides a contact email address for "
                "John Smith -- john@example.com."
            )
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            1,
        )

    def test_contact_person_with_phone_or_email_forms_relationship(
        self,
    ):
        store = self.build_store(
            (
                "For more information, contact John Smith at: "
                "602.463.5544 or john@example.com."
            )
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            1,
        )

    def test_person_can_be_reached_by_phone_or_email_forms_relationship(
        self,
    ):
        store = self.build_store(
            (
                "John Smith can be reached at "
                "602-463-5544 or john@example.com."
            )
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            1,
        )

    def test_corresponding_author_email_forms_relationship(
        self,
    ):
        store = self.build_store(
            (
                "Corresponding author: John Smith "
                "(john@example.com)."
            )
        )

        result = build_relationship_store(
            store
        )

        relationships = (
            self.get_has_email_relationships(
                result
            )
        )

        self.assertEqual(
            len(relationships),
            1,
        )
if __name__ == "__main__":
    unittest.main()