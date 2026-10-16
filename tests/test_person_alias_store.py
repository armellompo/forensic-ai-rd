import json
import tempfile
import unittest
from pathlib import Path

from src.analysis.entities.person_alias_resolver import (
    build_person_alias_store,
    save_person_alias_store,
)


class TestPersonAliasStore(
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

    def build_relationship_store(
        self,
    ):
        return {
            "relationship_count": 2,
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
            ],
        }

    def test_alias_store_contains_candidate_count(
        self,
    ):
        relationship_store = (
            self.build_relationship_store()
        )

        alias_store = build_person_alias_store(
            relationship_store
        )

        self.assertEqual(
            alias_store["candidate_count"],
            1,
        )

    def test_alias_store_contains_candidates(
        self,
    ):
        relationship_store = (
            self.build_relationship_store()
        )

        alias_store = build_person_alias_store(
            relationship_store
        )

        self.assertEqual(
            len(alias_store["candidates"]),
            1,
        )

        candidate = alias_store[
            "candidates"
        ][0]

        self.assertEqual(
            candidate["shared_email"],
            "karl@epps4n6.com",
        )

    def test_alias_store_counts_evidence_types(
        self,
    ):
        relationship_store = (
            self.build_relationship_store()
        )

        alias_store = build_person_alias_store(
            relationship_store
        )

        self.assertEqual(
            alias_store[
                "evidence_type_counts"
            ],
            {
                "SHARED_EMAIL": 1,
            },
        )

    def test_alias_store_records_source_relationship_count(
        self,
    ):
        relationship_store = (
            self.build_relationship_store()
        )

        alias_store = build_person_alias_store(
            relationship_store
        )

        self.assertEqual(
            alias_store[
                "source_relationship_count"
            ],
            2,
        )

    def test_alias_store_can_be_saved_as_json(
        self,
    ):
        relationship_store = (
            self.build_relationship_store()
        )

        alias_store = build_person_alias_store(
            relationship_store
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = (
                Path(temp_dir)
                / "person_alias_candidates.json"
            )

            save_person_alias_store(
                alias_store,
                output_path,
            )

            self.assertTrue(
                output_path.exists()
            )

            loaded = json.loads(
                output_path.read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(
                loaded,
                alias_store,
            )


if __name__ == "__main__":
    unittest.main()