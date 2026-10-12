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


class TestCaseIdentifierGeneralization(
    unittest.TestCase
):

    def test_cr_case_identifier(
        self,
    ):
        result = run_rule(
            "CR20183978",
            "DATE",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["canonical_value"],
            "CR20183978",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

        self.assertEqual(
            result["rule_scope"],
            "DOMAIN",
        )

        self.assertEqual(
            result["rule_kind"],
            "STRUCTURAL",
        )

        self.assertEqual(
            result["rule_set"],
            "legal_rules",
        )

    def test_prefixed_cr_case_identifier(
        self,
    ):
        result = run_rule(
            "1684CR00824",
            "DATE",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["canonical_value"],
            "1684CR00824",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

    def test_sjc_case_identifier(
        self,
    ):
        result = run_rule(
            "SJC-13499",
            "ORGANIZATION",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["canonical_value"],
            "SJC-13499",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

    def test_unseen_cr_identifier(
        self,
    ):
        result = run_rule(
            "CR20281234",
            "DATE",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

    def test_unseen_prefixed_cr_identifier(
        self,
    ):
        result = run_rule(
            "2045CR01987",
            "PERSON",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

    def test_unseen_sjc_identifier(
        self,
    ):
        result = run_rule(
            "SJC-14567",
            "ORGANIZATION",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

    def test_hyphenated_cr_identifier(
        self,
    ):
        result = run_rule(
            "05-18-00118-CR",
            "PERSON",
        )

        self.assertEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

        self.assertEqual(
            result["canonical_value"],
            "05-18-00118-CR",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_IDENTIFIER_PATTERN",
        )

    def test_year_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "2010",
            "DATE",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_full_date_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "November 28, 2022",
            "DATE",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_phone_number_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "305.358.2700",
            "PHONE",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_legal_citation_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "509 U.S. 579",
            "LEGAL_INSTITUTION",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_cr_alone_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "CR",
            "PERSON",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_sjc_alone_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "SJC",
            "ORGANIZATION",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_generic_alphanumeric_code_is_not_case_identifier(
        self,
    ):
        result = run_rule(
            "AB12345",
            "PERSON",
        )

        self.assertNotEqual(
            result["entity_type"],
            "CASE_IDENTIFIER",
        )

    def test_contaminated_person_span_still_repairs_person(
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
            result["entity_type"],
            "PERSON",
        )

        self.assertEqual(
            result["canonical_value"],
            "Christopher Morgan",
        )

        self.assertEqual(
            result["rule"],
            "LEGAL_CASE_METADATA_REPAIR",
        )


if __name__ == "__main__":
    unittest.main()