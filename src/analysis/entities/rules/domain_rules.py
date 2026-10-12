"""Trusted domain and corpus-specific entity disambiguation rules."""

import re


EXACT_CORRECTIONS = {
    "laws reporting inc": {
        "canonical_value": "Laws Reporting, Inc.",
        "entity_type": "ORGANIZATION",
        "rule_id": "CONFLICT_LAWS_REPORTING_ORG",
        "scope": "CORPUS",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated organization name in the current forensic corpus.",
    },
    "decoste": {
        "canonical_value": "DeCoste",
        "entity_type": "PERSON",
        "rule_id": "CONFLICT_DECOSTE_PERSON",
        "scope": "CORPUS",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated person surname in the current forensic corpus.",
    },
    "reid": {
        "canonical_value": "Reid",
        "entity_type": "PERSON",
        "rule_id": "CONFLICT_REID_PERSON",
        "scope": "CORPUS",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated person surname in the current forensic corpus.",
    },
    "arizona": {
        "canonical_value": "Arizona",
        "entity_type": "LOCATION",
        "rule_id": "CONFLICT_ARIZONA_LOCATION",
        "scope": "DOMAIN",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated geographic entity.",
    },
    "colorado": {
        "canonical_value": "Colorado",
        "entity_type": "LOCATION",
        "rule_id": "CONFLICT_COLORADO_LOCATION",
        "scope": "DOMAIN",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated geographic entity.",
    },
    "2010": {
        "canonical_value": "2010",
        "entity_type": "DATE",
        "rule_id": "CONFLICT_2010_DATE",
        "scope": "CORPUS",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated year mention in the current corpus.",
    },
    "phoenix": {
        "canonical_value": "Phoenix",
        "entity_type": "LOCATION",
        "rule_id": "CONFLICT_PHOENIX_LOCATION",
        "scope": "DOMAIN",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated geographic entity.",
    },
    "fort collins": {
        "canonical_value": "Fort Collins",
        "entity_type": "LOCATION",
        "rule_id": "CONFLICT_FORT_COLLINS_LOCATION",
        "scope": "DOMAIN",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated geographic entity.",
    },
    "hastings": {
        "canonical_value": "Hastings",
        "entity_type": "PERSON",
        "rule_id": "CONFLICT_HASTINGS_PERSON",
        "scope": "CORPUS",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated person surname in the current forensic corpus.",
    },
    "lte": {
        "canonical_value": "LTE",
        "entity_type": "TECHNOLOGY",
        "rule_id": "CONFLICT_LTE_TECHNOLOGY",
        "scope": "DOMAIN",
        "kind": "KNOWN_DOMAIN_TERM",
        "reason": "LTE is a telecommunications technology term.",
    },
    "wifi": {
        "canonical_value": "WiFi",
        "entity_type": "TECHNOLOGY",
        "rule_id": "CONFLICT_WIFI_TECHNOLOGY",
        "scope": "DOMAIN",
        "kind": "KNOWN_DOMAIN_TERM",
        "reason": "WiFi is a communications technology term.",
    },
    "iphone": {
        "canonical_value": "iPhone",
        "entity_type": "DEVICE",
        "rule_id": "CONFLICT_IPHONE_DEVICE",
        "scope": "DOMAIN",
        "kind": "KNOWN_DOMAIN_TERM",
        "reason": "iPhone refers to a mobile device product.",
    },
    "rintala": {
        "canonical_value": "Rintala",
        "entity_type": "PERSON",
        "rule_id": "CONFLICT_RINTALA_PERSON",
        "scope": "CORPUS",
        "kind": "EXACT_CORRECTION",
        "reason": "Validated person surname in the current forensic corpus.",
    },
}


def _decision(
    canonical_value: str,
    entity_type: str,
    rule_id: str,
    scope: str,
    kind: str,
    reason: str,
) -> dict[str, object]:
    return {
        "canonical_value": canonical_value,
        "entity_type": entity_type,
        "rule_id": rule_id,
        "scope": scope,
        "kind": kind,
        "reason": reason,
        "confidence": 1.0,
        "rule_set": "domain_rules",
    }


def apply_domain_rules(
    value_key: str,
    entity_type: str,
    context: str,
) -> dict[str, object] | None:
    """Apply existing trusted domain/corpus rules in baseline order."""

    if value_key in {
        "zetx",
        "zetx inc",
    }:
        return _decision(
            "ZetX, Inc.",
            "ORGANIZATION",
            "ZETX_COMPANY",
            "CORPUS",
            "KNOWN_ENTITY",
            "Bare ZetX refers to ZetX, Inc. in the validated corpus.",
        )

    if (
        "zetx trax" in value_key
        or value_key == "the zetx trax investigative suite"
    ):
        return _decision(
            "ZetX Trax",
            "FORENSIC_SOFTWARE",
            "ZETX_TRAX_SOFTWARE",
            "DOMAIN",
            "KNOWN_PRODUCT",
            "ZetX Trax refers to the forensic software product.",
        )

    if value_key in {
        "gilbert pd",
        "gilbert p d",
        "gilbert police department",
        "the gilbert police department",
    }:
        return _decision(
            "Gilbert Police Department",
            "LAW_ENFORCEMENT_AGENCY",
            "GILBERT_PD_ALIAS",
            "CORPUS",
            "KNOWN_ENTITY_ALIAS",
            "Validated aliases refer to Gilbert Police Department.",
        )

    if value_key == "gilbert":
        police_context = (
            re.search(
                r"\bgilbert"
                r"(?:\s+\d+)?"
                r"\s+police"
                r"(?:\s+\d+)?"
                r"\s+department\b",
                context,
            )
            is not None
            or re.search(
                r"\bgilbert\s+p\s*d\b",
                context,
            )
            is not None
        )

        employment_context = (
            re.search(
                r"\bleft\s+gilbert\b",
                context,
            )
            is not None
            or re.search(
                r"\bworked\s+(?:at|for|with|in)\s+gilbert\b",
                context,
            )
            is not None
            or re.search(
                r"\btransferred\s+to\s+gilbert\b",
                context,
            )
            is not None
        )

        location_context = (
            "homicide unit in gilbert" in context
            or "chandler and gilbert" in context
            or "gilbert share the same" in context
        )

        if police_context or employment_context:
            return _decision(
                "Gilbert Police Department",
                "LAW_ENFORCEMENT_AGENCY",
                "GILBERT_CONTEXT_POLICE",
                "CORPUS",
                "CONTEXTUAL_DISAMBIGUATION",
                "Context refers to employment with or the named police department.",
            )

        if location_context:
            return _decision(
                "Gilbert",
                "LOCATION",
                "GILBERT_CONTEXT_LOCATION",
                "CORPUS",
                "CONTEXTUAL_DISAMBIGUATION",
                "Validated context uses Gilbert as a geographic reference.",
            )

    if value_key == "ray" and entity_type == "FORENSIC_SOFTWARE":
        return _decision(
            "Ray",
            "PERSON",
            "RAY_PERSON_CORRECTION",
            "CORPUS",
            "TYPE_CORRECTION",
            "Validated Ray occurrences were incorrectly typed as forensic software.",
        )

    exact = EXACT_CORRECTIONS.get(value_key)

    if exact is not None:
        return _decision(
            str(exact["canonical_value"]),
            str(exact["entity_type"]),
            str(exact["rule_id"]),
            str(exact["scope"]),
            str(exact["kind"]),
            str(exact["reason"]),
        )

    return None
