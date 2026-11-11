import unittest
from pathlib import Path

from src.analysis.entities.entity_disambiguator import (
    DEFAULT_INPUT_STORE,
    build_disambiguated_store,
    load_store,
)

from src.analysis.entities.entity_relationship_filter import (
    build_relationship_ready_store,
)


# The counts below were recorded on this corpus size. Adding documents
# legitimately changes them; see assert_baseline_corpus.
# They include the 9 entity occurrences found in PDF annotation comments.
# E-mail records (2026-11-11, Experiment 47) are kept apart: the counts are
# checked on the documents alone, with e-mail occurrences removed, since the
# disambiguation rules apply to one occurrence at a time.
BASELINE_DOCUMENT_COUNT = 104

EMAIL_RECORDS_DIRECTORY = DEFAULT_INPUT_STORE.parent / "source_documents" / "emails"


def is_email(
    occurrence: dict[str, object],
) -> bool:
    return str(occurrence.get("file_type") or "").strip().lower() == "email"


def documents_only(
    store: dict[str, object],
    email_record_count: int,
) -> dict[str, object]:
    """The store without e-mail: e-mail occurrences removed, and entities left with none dropped."""

    entities = []

    for entity in store.get("entities", []):
        occurrences = [occurrence for occurrence in entity.get("occurrences", []) if not is_email(occurrence)]

        if occurrences:
            entities.append({**entity, "occurrences": occurrences})

    return {
        **store,
        "entities": entities,
        "document_count": (store.get("document_count") or 0) - email_record_count,
    }

EXPECTED_RULE_COUNTS = {
    "CONFLICT_2010_DATE": 43,
    "CONFLICT_ARIZONA_LOCATION": 63,
    "CONFLICT_COLORADO_LOCATION": 45,
    "CONFLICT_DECOSTE_PERSON": 82,
    "CONFLICT_FORT_COLLINS_LOCATION": 28,
    "CONFLICT_HASTINGS_PERSON": 27,
    "CONFLICT_IPHONE_DEVICE": 91,
    "CONFLICT_LAWS_REPORTING_ORG": 299,
    "CONFLICT_LTE_TECHNOLOGY": 27,
    "CONFLICT_PHOENIX_LOCATION": 43,
    "CONFLICT_REID_PERSON": 58,
    "CONFLICT_RINTALA_PERSON": 24,
    "CONFLICT_WIFI_TECHNOLOGY": 121,
    "GILBERT_CONTEXT_LOCATION": 2,
    "GILBERT_CONTEXT_POLICE": 2,
    "GILBERT_PD_ALIAS": 9,
    "LEGAL_CASE_IDENTIFIER_PATTERN": 2,
    "LEGAL_CASE_METADATA_REPAIR": 10,
    "LEGAL_CASE_NAMED_CASE_PATTERN": 4,
    "LEGAL_CASE_VERSUS_PATTERN": 93,
    "LEGAL_PROCEEDING_PATTERN": 50,
    "LEGAL_STANDARD_CONTEXT": 4,
    "RAY_PERSON_CORRECTION": 3,
    "UNCHANGED": 18140,
    "ZETX_COMPANY": 54,
    "ZETX_TRAX_SOFTWARE": 3,
}


class TestEntityPipelineRegression(
    unittest.TestCase
):

    @classmethod
    def setUpClass(
        cls,
    ):
        full_store = load_store(
            DEFAULT_INPUT_STORE
        )

        cls.email_record_count = len(list(Path(EMAIL_RECORDS_DIRECTORY).rglob("*.email.json"))) if Path(EMAIL_RECORDS_DIRECTORY).is_dir() else 0
        cls.full_store = full_store
        source_store = documents_only(full_store, cls.email_record_count)

        cls.document_count = source_store.get(
            "document_count"
        )

        cls.disambiguated_store = (
            build_disambiguated_store(
                source_store
            )
        )

        cls.relationship_ready_store = (
            build_relationship_ready_store(
                cls.disambiguated_store
            )
        )

    def assert_baseline_corpus(
        self,
    ):
        if self.document_count != BASELINE_DOCUMENT_COUNT:
            self.fail(
                "Baseline was recorded on "
                f"{BASELINE_DOCUMENT_COUNT} documents, but the entity "
                f"store now has {self.document_count}. If documents were "
                "added on purpose: rerun the pipeline, check that the "
                "changed counts are explained by the new documents, then "
                "update the numbers in this file."
            )

    def test_email_occurrences_are_kept_apart_and_the_whole_store_holds_together(
        self,
    ):
        email_occurrences = sum(
            is_email(occurrence)
            for entity in self.full_store.get("entities", [])
            for occurrence in entity.get("occurrences", [])
        )
        full = build_disambiguated_store(self.full_store)["disambiguation_summary"]

        self.assertEqual(self.full_store.get("document_count"), BASELINE_DOCUMENT_COUNT + self.email_record_count)
        self.assertEqual(self.email_record_count > 0, email_occurrences > 0)
        self.assertTrue(full["integrity_ok"])

    def test_disambiguation_baseline(
        self,
    ):
        self.assert_baseline_corpus()

        summary = (
            self.disambiguated_store[
                "disambiguation_summary"
            ]
        )

        self.assertEqual(
            summary[
                "source_entity_count"
            ],
            4600,
        )

        self.assertEqual(
            summary[
                "output_entity_count"
            ],
            4570,
        )

        self.assertEqual(
            summary[
                "source_occurrence_count"
            ],
            19327,
        )

        self.assertEqual(
            summary[
                "output_occurrence_count"
            ],
            19327,
        )

        self.assertEqual(
            summary[
                "source_relationship_safe_count"
            ],
            17867,
        )

        self.assertEqual(
            summary[
                "output_relationship_safe_count"
            ],
            17867,
        )

        self.assertEqual(
            summary[
                "changed_occurrence_count"
            ],
            349,
        )

        self.assertEqual(
            summary[
                "changed_type_count"
            ],
            257,
        )

        self.assertEqual(
            summary[
                "changed_canonical_count"
            ],
            154,
        )

        self.assertTrue(
            summary[
                "integrity_ok"
            ]
        )

    def test_rule_counts(
        self,
    ):
        self.assert_baseline_corpus()

        summary = (
            self.disambiguated_store[
                "disambiguation_summary"
            ]
        )

        self.assertEqual(
            summary[
                "rule_counts"
            ],
            EXPECTED_RULE_COUNTS,
        )

        self.assertEqual(
            summary[
                "deterministic_rule_match_count"
            ],
            1187,
        )

        self.assertEqual(
            sum(
                summary[
                    "rule_scope_counts"
                ].values()
            ),
            1187,
        )

        self.assertEqual(
            sum(
                summary[
                    "rule_kind_counts"
                ].values()
            ),
            1187,
        )

        self.assertEqual(
            summary[
                "rule_set_counts"
            ],
            {
                "domain_rules": 1024,
                "legal_rules": 163,
            },
        )

    def test_rule_provenance(
        self,
    ):
        self.assert_baseline_corpus()

        occurrence_count = 0
        deterministic_count = 0
        changed_count = 0

        for entity in self.disambiguated_store.get(
            "entities",
            [],
        ):
            for occurrence in entity.get(
                "occurrences",
                [],
            ):
                occurrence_count += 1

                provenance = occurrence.get(
                    "disambiguation_provenance"
                )

                self.assertIsInstance(
                    provenance,
                    dict,
                )

                self.assertEqual(
                    provenance[
                        "rule_id"
                    ],
                    occurrence[
                        "disambiguation_rule"
                    ],
                )

                self.assertEqual(
                    provenance[
                        "changed"
                    ],
                    occurrence[
                        "disambiguation_changed"
                    ],
                )

                self.assertEqual(
                    provenance[
                        "engine_version"
                    ],
                    "1.2.0",
                )

                if provenance[
                    "rule_id"
                ] != "UNCHANGED":
                    deterministic_count += 1

                    self.assertIsNotNone(
                        provenance[
                            "rule_set"
                        ]
                    )

                    self.assertIsNotNone(
                        provenance[
                            "scope"
                        ]
                    )

                    self.assertIsNotNone(
                        provenance[
                            "kind"
                        ]
                    )

                    self.assertIsNotNone(
                        provenance[
                            "reason"
                        ]
                    )

                    self.assertEqual(
                        provenance[
                            "confidence"
                        ],
                        1.0,
                    )

                if provenance[
                    "changed"
                ]:
                    changed_count += 1

        self.assertEqual(
            occurrence_count,
            19327,
        )

        self.assertEqual(
            deterministic_count,
            1187,
        )

        self.assertEqual(
            changed_count,
            349,
        )

    def test_relationship_filter_baseline(
        self,
    ):
        self.assert_baseline_corpus()

        summary = (
            self.relationship_ready_store[
                "relationship_filter_summary"
            ]
        )

        self.assertEqual(
            summary[
                "source_occurrence_count"
            ],
            19327,
        )

        self.assertEqual(
            summary[
                "output_occurrence_count"
            ],
            19327,
        )

        self.assertEqual(
            summary[
                "source_relationship_safe_count"
            ],
            17867,
        )

        self.assertEqual(
            summary[
                "output_relationship_safe_count"
            ],
            17282,
        )

        self.assertEqual(
            summary[
                "newly_excluded_occurrences"
            ],
            585,
        )

        self.assertTrue(
            summary[
                "occurrence_integrity"
            ]
        )

        self.assertTrue(
            summary[
                "relationship_reconciliation"
            ]
        )

        self.assertEqual(
            summary[
                "exclusion_counts"
            ],
            {
                "STANDALONE_TITLE_NOISE": 286,
                "TRANSCRIPT_PROVIDER_BOILERPLATE": 299,
            },
        )


if __name__ == "__main__":
    unittest.main()