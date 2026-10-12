import unittest

from src.analysis.entities.entity_rule_engine import (
    apply_entity_rules,
)


def run_rule(
    value,
    entity_type="PERSON",
    context="",
):
    entity = {
        "canonical_value": value,
        "normalized_value": value,
        "entity_type": entity_type,
    }

    occurrence = {
        "sentence_text": context,
        "usable_for_relationships": True,
    }

    return apply_entity_rules(
        entity,
        occurrence,
    )


class TestLegalRuleGeneralization(
    unittest.TestCase
):

    def test_unseen_versus_cases(
        self,
    ):
        cases = [
            "State v. Henderson",
            "People v. Ramirez",
            "United States v. Morgan",
            "Johnson v. Michigan",
        ]

        for value in cases:
            with self.subTest(
                value=value,
            ):
                result = run_rule(
                    value,
                )

                self.assertEqual(
                    result[
                        "entity_type"
                    ],
                    "LEGAL_CASE",
                )

                self.assertEqual(
                    result[
                        "canonical_value"
                    ],
                    value,
                )

                self.assertEqual(
                    result[
                        "rule"
                    ],
                    "LEGAL_CASE_VERSUS_PATTERN",
                )

                self.assertEqual(
                    result[
                        "rule_scope"
                    ],
                    "UNIVERSAL",
                )

                self.assertEqual(
                    result[
                        "rule_kind"
                    ],
                    "STRUCTURAL",
                )

                self.assertEqual(
                    result[
                        "rule_set"
                    ],
                    "legal_rules",
                )

    def test_in_re_case(
        self,
    ):
        result = run_rule(
            "In re Patterson",
        )

        self.assertEqual(
            result[
                "entity_type"
            ],
            "LEGAL_CASE",
        )

        self.assertEqual(
            result[
                "rule"
            ],
            "LEGAL_CASE_IN_RE_PATTERN",
        )

    def test_named_case_pattern(
        self,
    ):
        result = run_rule(
            "Morgan's Case",
        )

        self.assertEqual(
            result[
                "entity_type"
            ],
            "LEGAL_CASE",
        )

        self.assertEqual(
            result[
                "rule"
            ],
            "LEGAL_CASE_NAMED_CASE_PATTERN",
        )

    def test_role_label_is_not_case(
        self,
    ):
        result = run_rule(
            "Appellant V. VICTOR ARRINGTON",
        )

        self.assertNotEqual(
            result[
                "entity_type"
            ],
            "LEGAL_CASE",
        )

        self.assertEqual(
            result[
                "rule"
            ],
            "UNCHANGED",
        )

    def test_initials_are_not_case(
        self,
    ):
        result = run_rule(
            "V. M. Jovanovic",
        )

        self.assertNotEqual(
            result[
                "entity_type"
            ],
            "LEGAL_CASE",
        )

        self.assertEqual(
            result[
                "rule"
            ],
            "UNCHANGED",
        )

    def test_legal_proceedings(
        self,
    ):
        proceedings = [
            (
                "Daubert Hearing",
                "PERSON",
            ),
            (
                "Final Pretrial Conference - 4/16/2027",
                "DATE",
            ),
            (
                "Preliminary Hearing",
                "PERSON",
            ),
            (
                "Evidentiary Hearing",
                "PERSON",
            ),
        ]

        for value, entity_type in proceedings:
            with self.subTest(
                value=value,
            ):
                result = run_rule(
                    value,
                    entity_type,
                )

                self.assertEqual(
                    result[
                        "entity_type"
                    ],
                    "LEGAL_PROCEEDING",
                )

                self.assertEqual(
                    result[
                        "rule"
                    ],
                    "LEGAL_PROCEEDING_PATTERN",
                )

                self.assertEqual(
                    result[
                        "rule_scope"
                    ],
                    "DOMAIN",
                )

                self.assertEqual(
                    result[
                        "rule_kind"
                    ],
                    "STRUCTURAL",
                )

    def test_daubert_standard_context(
        self,
    ):
        result = run_rule(
            "Daubert",
            "PERSON",
            (
                "The court evaluated the methodology "
                "using the Daubert factors."
            ),
        )

        self.assertEqual(
            result[
                "entity_type"
            ],
            "LEGAL_STANDARD",
        )

        self.assertEqual(
            result[
                "rule"
            ],
            "LEGAL_STANDARD_CONTEXT",
        )

        self.assertEqual(
            result[
                "rule_scope"
            ],
            "DOMAIN",
        )

        self.assertEqual(
            result[
                "rule_kind"
            ],
            "CONTEXTUAL",
        )

    def test_daubert_case_context_not_forced_to_standard(
        self,
    ):
        result = run_rule(
            "Daubert",
            "PERSON",
            (
                "See Daubert v. Merrell Dow "
                "Pharmaceuticals, Inc., 509 U.S. 579."
            ),
        )

        self.assertNotEqual(
            result[
                "entity_type"
            ],
            "LEGAL_STANDARD",
        )

    def test_case_metadata_contamination_repair(
        self,
    ):
        result = run_rule(
            "Christopher Morgan CR20281234",
            "PERSON",
            (
                "State v. Christopher Morgan "
                "CR20281234-001"
            ),
        )

        self.assertEqual(
            result[
                "canonical_value"
            ],
            "Christopher Morgan",
        )

        self.assertEqual(
            result[
                "entity_type"
            ],
            "PERSON",
        )

        self.assertEqual(
            result[
                "rule"
            ],
            "LEGAL_CASE_METADATA_REPAIR",
        )

        self.assertEqual(
            result[
                "rule_scope"
            ],
            "DOMAIN",
        )

        self.assertEqual(
            result[
                "rule_kind"
            ],
            "SPAN_REPAIR",
        )


if __name__ == "__main__":
    unittest.main()