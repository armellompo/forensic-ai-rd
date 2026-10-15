import unittest

from src.analysis.entities.person_alias_resolver import (
    build_person_alias_candidates,
)


class TestPersonAliasResolution(
    unittest.TestCase
):

    def build_email_relationship(
        self,
        relationship_id,
        person_id,
        person_name,
        email_id,
        email_value,
    ):
        return {
            "relationship_id": relationship_id,
            "relationship_type": "HAS_EMAIL",
            "source_entity": {
                "entity_id": person_id,
                "entity_type": "PERSON",
                "canonical_value": person_name,
            },
            "target_entity": {
                "entity_id": email_id,
                "entity_type": "EMAIL",
                "canonical_value": email_value,
            },
            "unique_evidence_count": 1,
        }

    def test_shared_email_and_compatible_names_create_candidate(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_karl",
                    "Karl",
                    "email_karl",
                    "karl@epps4n6.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_karl",
                    "karl@epps4n6.com",
                ),
            ]
        }

        candidates = build_person_alias_candidates(
            store
        )

        self.assertEqual(
            len(candidates),
            1,
        )

        candidate = candidates[0]

        self.assertEqual(
            {
                candidate["entity_a"]["canonical_value"],
                candidate["entity_b"]["canonical_value"],
            },
            {
                "Karl",
                "Karl Epps",
            },
        )

        self.assertEqual(
            candidate["shared_email"],
            "karl@epps4n6.com",
        )

    def test_shared_email_with_unrelated_names_does_not_create_candidate(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_alice",
                    "Alice Morgan",
                    "email_shared",
                    "shared@example.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_bob",
                    "Bob Thompson",
                    "email_shared",
                    "shared@example.com",
                ),
            ]
        }

        candidates = build_person_alias_candidates(
            store
        )

        self.assertEqual(
            len(candidates),
            0,
        )

    def test_compatible_names_with_different_emails_do_not_create_candidate(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_karl",
                    "Karl",
                    "email_1",
                    "karl@example.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_2",
                    "kepps@example.com",
                ),
            ]
        }

        candidates = build_person_alias_candidates(
            store
        )

        self.assertEqual(
            len(candidates),
            0,
        )

    def test_case_difference_does_not_block_candidate(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_karl",
                    "KARL",
                    "email_karl",
                    "karl@epps4n6.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_karl",
                    "karl@epps4n6.com",
                ),
            ]
        }

        candidates = build_person_alias_candidates(
            store
        )

        self.assertEqual(
            len(candidates),
            1,
        )

    def test_generic_relationships_are_not_alias_evidence(
        self,
    ):
        store = {
            "relationships": [
                {
                    "relationship_id": "relationship_1",
                    "relationship_type": "CO_OCCURS_WITH",
                    "source_entity": {
                        "entity_id": "person_karl",
                        "entity_type": "PERSON",
                        "canonical_value": "Karl",
                    },
                    "target_entity": {
                        "entity_id": "person_karl_epps",
                        "entity_type": "PERSON",
                        "canonical_value": "Karl Epps",
                    },
                }
            ]
        }

        candidates = build_person_alias_candidates(
            store
        )

        self.assertEqual(
            len(candidates),
            0,
        )

    def test_candidate_records_supporting_relationships(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_karl",
                    "Karl",
                    "email_karl",
                    "karl@epps4n6.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_karl",
                    "karl@epps4n6.com",
                ),
            ]
        }

        candidates = build_person_alias_candidates(
            store
        )

        candidate = candidates[0]

        self.assertEqual(
            set(
                candidate[
                    "supporting_relationship_ids"
                ]
            ),
            {
                "relationship_1",
                "relationship_2",
            },
        )

        self.assertEqual(
            candidate[
                "evidence_type"
            ],
            "SHARED_EMAIL",
        )


if __name__ == "__main__":
    unittest.main()