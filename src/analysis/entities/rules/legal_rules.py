"""General legal-entity rules for forensic entity disambiguation.

These rules are intentionally structural/contextual rather than case-name
memorization so they can generalize to previously unseen legal documents.
"""

import re


LEGAL_ROLE_WORDS = {
    "appellant",
    "appellee",
    "claimant",
    "defendant",
    "defendant-appellant",
    "defendant-appellee",
    "petitioner",
    "plaintiff",
    "respondent",
}


VERSUS_PATTERN = re.compile(
    r"^(?P<left>.+?)\s+(?:v\.?|vs\.?)\s+(?P<right>.+?)$",
    flags=re.IGNORECASE,
)

IN_RE_PATTERN = re.compile(
    r"^in\s+re\s+.+$",
    flags=re.IGNORECASE,
)

NAMED_CASE_PATTERN = re.compile(
    r"^.+(?:'s|’s)\s+case$",
    flags=re.IGNORECASE,
)

CASE_METADATA_SUFFIX = re.compile(
    r"^(?P<name>.+?)\s+CR[-\s]?\d{5,}(?:-\d+)?$",
    flags=re.IGNORECASE,
)

CASE_IDENTIFIER_PATTERNS = (
    re.compile(
        r"^CR[-\s]?\d{5,}(?:-\d+)?$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^\d{2,6}CR\d{4,}(?:-\d+)?$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^SJC-\d{3,}$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^\d{2,4}-\d{2,4}-\d{3,}-CR$",
        flags=re.IGNORECASE,
    ),
)

PROCEEDING_PATTERNS = (
    re.compile(r"\bdaubert\s+hearing\b", re.IGNORECASE),
    re.compile(r"\bfinal\s+pretrial\s+conference\b", re.IGNORECASE),
    re.compile(r"\bpre[-\s]?trial\s+conference\b", re.IGNORECASE),
    re.compile(r"\bpreliminary\s+hearing\b", re.IGNORECASE),
    re.compile(r"\bevidentiary\s+hearing\b", re.IGNORECASE),
    re.compile(r"\bsuppression\s+hearing\b", re.IGNORECASE),
    re.compile(r"\bmotion\s+hearing\b", re.IGNORECASE),
    re.compile(r"\bsentencing\s+hearing\b", re.IGNORECASE),
)

LEGAL_STANDARD_CONTEXT_PATTERNS = {
    "daubert": (
        re.compile(r"\bdaubert\s+standard\b", re.IGNORECASE),
        re.compile(r"\bdaubert\s+factors\b", re.IGNORECASE),
        re.compile(r"\bdaubert\s+test\b", re.IGNORECASE),
        re.compile(r"\bdaubert\s+analysis\b", re.IGNORECASE),
    ),
    "frye": (
        re.compile(r"\bfrye\s+standard\b", re.IGNORECASE),
        re.compile(r"\bfrye\s+test\b", re.IGNORECASE),
        re.compile(r"\bfrye\s+analysis\b", re.IGNORECASE),
    ),
}


def _decision(
    canonical_value: str,
    entity_type: str,
    rule_id: str,
    scope: str,
    kind: str,
    reason: str,
) -> dict[str, object]:
    """Build a standard legal-rule decision."""

    return {
        "canonical_value": canonical_value,
        "entity_type": entity_type,
        "rule_id": rule_id,
        "scope": scope,
        "kind": kind,
        "reason": reason,
        "confidence": 1.0,
        "rule_set": "legal_rules",
    }


def _normalize_party(
    value: str,
) -> str:
    """Normalize a case party for role-label checks."""

    return " ".join(
        re.sub(
            r"[^a-z0-9-]+",
            " ",
            str(value or "").casefold(),
        ).split()
    )


def _contains_role_boundary(
    party: str,
) -> bool:
    """Return True when a party span begins or ends with a legal role label."""

    normalized = _normalize_party(
        party
    )

    if not normalized:
        return True

    tokens = normalized.split()

    return (
        tokens[0] in LEGAL_ROLE_WORDS
        or tokens[-1] in LEGAL_ROLE_WORDS
    )


def _is_case_identifier(
    value_text: str,
) -> bool:
    """Return True when the full entity span matches a supported case identifier."""

    return any(
        pattern.fullmatch(
            value_text
        )
        is not None
        for pattern in CASE_IDENTIFIER_PATTERNS
    )


def apply_legal_structural_rules(
    value_text: str,
    value_key: str,
    entity_type: str,
    context: str,
) -> dict[str, object] | None:
    """Apply span-repair and full-span structural legal rules.

    Precedence inside this function is intentional:
    1. Repair contaminated PERSON spans.
    2. Recognize standalone legal case identifiers.
    3. Recognize complete legal-case spans.
    4. Recognize legal-proceeding spans.
    """

    value_text = " ".join(
        str(value_text or "").split()
    ).strip()

    if not value_text:
        return None

    # PERSON span contaminated by a trailing criminal-case identifier.
    if entity_type == "PERSON":
        metadata_match = CASE_METADATA_SUFFIX.match(
            value_text
        )

        if metadata_match is not None:
            repaired_name = metadata_match.group(
                "name"
            ).strip()

            if repaired_name:
                return _decision(
                    repaired_name,
                    "PERSON",
                    "LEGAL_CASE_METADATA_REPAIR",
                    "DOMAIN",
                    "SPAN_REPAIR",
                    (
                        "Removed an adjacent criminal-case identifier from a "
                        "PERSON entity span while preserving the original "
                        "evidence occurrence."
                    ),
                )

    if _is_case_identifier(
        value_text
    ):
        return _decision(
            value_text,
            "CASE_IDENTIFIER",
            "LEGAL_CASE_IDENTIFIER_PATTERN",
            "DOMAIN",
            "STRUCTURAL",
            (
                "The complete entity span matches a supported legal case or "
                "docket identifier pattern."
            ),
        )

    versus_match = VERSUS_PATTERN.match(
        value_text
    )

    if versus_match is not None:
        left_party = versus_match.group(
            "left"
        ).strip()
        right_party = versus_match.group(
            "right"
        ).strip()

        if (
            left_party
            and right_party
            and not _contains_role_boundary(
                left_party
            )
            and not _contains_role_boundary(
                right_party
            )
        ):
            return _decision(
                value_text,
                "LEGAL_CASE",
                "LEGAL_CASE_VERSUS_PATTERN",
                "UNIVERSAL",
                "STRUCTURAL",
                (
                    "The complete entity span matches the structural legal "
                    "case-name pattern 'party v. party'."
                ),
            )

    if IN_RE_PATTERN.match(
        value_text
    ):
        return _decision(
            value_text,
            "LEGAL_CASE",
            "LEGAL_CASE_IN_RE_PATTERN",
            "UNIVERSAL",
            "STRUCTURAL",
            "The complete entity span matches the legal case form 'In re ...'.",
        )

    if NAMED_CASE_PATTERN.match(
        value_text
    ):
        return _decision(
            value_text,
            "LEGAL_CASE",
            "LEGAL_CASE_NAMED_CASE_PATTERN",
            "UNIVERSAL",
            "STRUCTURAL",
            "The complete entity span matches the named legal-case form \"...’s Case\".",
        )

    if any(
        pattern.search(
            value_text
        )
        for pattern in PROCEEDING_PATTERNS
    ):
        return _decision(
            value_text,
            "LEGAL_PROCEEDING",
            "LEGAL_PROCEEDING_PATTERN",
            "DOMAIN",
            "STRUCTURAL",
            "The entity span contains a recognized legal-proceeding phrase.",
        )

    return None


def apply_legal_contextual_rules(
    value_text: str,
    value_key: str,
    entity_type: str,
    context: str,
) -> dict[str, object] | None:
    """Apply legal rules whose meaning depends on occurrence context."""

    patterns = LEGAL_STANDARD_CONTEXT_PATTERNS.get(
        value_key
    )

    if patterns is None:
        return None

    if any(
        pattern.search(
            context
        )
        for pattern in patterns
    ):
        canonical_value = (
            "Daubert"
            if value_key == "daubert"
            else "Frye"
        )

        return _decision(
            canonical_value,
            "LEGAL_STANDARD",
            "LEGAL_STANDARD_CONTEXT",
            "DOMAIN",
            "CONTEXTUAL",
            (
                "Occurrence context refers to the named legal standard, "
                "test, analysis, or factors rather than merely a case name."
            ),
        )

    return None