import unittest

from src.analysis.entities.person_alias_resolver import (
    build_person_alias_candidates,
    normalize_person_name,
    person_names_are_compatible,
)


class TestPersonAliasEdgeCases(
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

    def build_two_email_store(
        self,
    ):
        return {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_karl",
                    "Karl",
                    "email_a",
                    "karl@a.example.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_a",
                    "karl@a.example.com",
                ),
                self.build_email_relationship(
                    "relationship_3",
                    "person_karl",
                    "Karl",
                    "email_b",
                    "karl@b.example.com",
                ),
                self.build_email_relationship(
                    "relationship_4",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_b",
                    "karl@b.example.com",
                ),
            ]
        }

    def test_pair_sharing_two_emails_is_one_candidate(
        self,
    ):
        candidates = build_person_alias_candidates(
            self.build_two_email_store()
        )

        self.assertEqual(
            len(candidates),
            1,
        )

    def test_pair_sharing_two_emails_keeps_all_supporting_relationships(
        self,
    ):
        candidates = build_person_alias_candidates(
            self.build_two_email_store()
        )

        self.assertEqual(
            set(
                candidates[0][
                    "supporting_relationship_ids"
                ]
            ),
            {
                "relationship_1",
                "relationship_2",
                "relationship_3",
                "relationship_4",
            },
        )

    def test_pair_sharing_two_emails_lists_every_shared_email(
        self,
    ):
        candidates = build_person_alias_candidates(
            self.build_two_email_store()
        )

        candidate = candidates[0]

        self.assertEqual(
            candidate["shared_emails"],
            [
                "karl@a.example.com",
                "karl@b.example.com",
            ],
        )

        self.assertEqual(
            candidate["shared_email"],
            "karl@a.example.com",
        )

    def test_same_email_with_different_case_is_listed_once(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_karl",
                    "Karl",
                    "email_lower",
                    "karl@a.example.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_karl_epps",
                    "Karl Epps",
                    "email_upper",
                    "KARL@A.EXAMPLE.COM",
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

        self.assertEqual(
            len(
                candidates[0][
                    "shared_emails"
                ]
            ),
            1,
        )

    def test_normalize_person_name_removes_accents(
        self,
    ):
        self.assertEqual(
            normalize_person_name(
                "José García"
            ),
            "jose garcia",
        )

    def test_accented_and_plain_names_are_compatible(
        self,
    ):
        self.assertTrue(
            person_names_are_compatible(
                "Jose Garcia",
                "José García",
            )
        )

    def test_accented_names_create_candidate_with_shared_email(
        self,
    ):
        store = {
            "relationships": [
                self.build_email_relationship(
                    "relationship_1",
                    "person_jose",
                    "Jose Garcia",
                    "email_jose",
                    "jose@example.com",
                ),
                self.build_email_relationship(
                    "relationship_2",
                    "person_jose_accent",
                    "José García",
                    "email_jose",
                    "jose@example.com",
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

    def test_letters_that_do_not_decompose_still_match(
        self,
    ):
        self.assertTrue(
            person_names_are_compatible(
                "Soren Larsen",
                "Søren Larsen",
            )
        )

    def test_different_accented_names_are_still_incompatible(
        self,
    ):
        self.assertFalse(
            person_names_are_compatible(
                "José García",
                "Maria Lopez",
            )
        )


if __name__ == "__main__":
    unittest.main()
