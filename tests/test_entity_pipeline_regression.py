import unittest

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
BASELINE_DOCUMENT_COUNT = 104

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
        source_store = load_store(
            DEFAULT_INPUT_STORE
        )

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