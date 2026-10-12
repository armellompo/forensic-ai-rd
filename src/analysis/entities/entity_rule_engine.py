"""Central deterministic rule engine for forensic entity disambiguation."""

import re

from .rules.domain_rules import apply_domain_rules
from .rules.legal_rules import (
    apply_legal_contextual_rules,
    apply_legal_structural_rules,
)


RULE_ENGINE_VERSION = "1.1.0"


def comparison_key(
    value: str,
) -> str:
    """Build punctuation-insensitive comparison key."""

    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(
                value or ""
            ).casefold(),
        ).split()
    )


def normalize_context(
    value: str,
) -> str:
    """Normalize evidence context for deterministic rule matching."""

    return " ".join(
        str(
            value or ""
        )
        .casefold()
        .split()
    )


def _apply_decision(
    result: dict[str, object],
    decision: dict[str, object],
) -> None:
    """Copy a rule decision into the engine result."""

    result[
        "canonical_value"
    ] = decision[
        "canonical_value"
    ]

    result[
        "entity_type"
    ] = decision[
        "entity_type"
    ]

    result[
        "rule"
    ] = decision[
        "rule_id"
    ]

    result[
        "rule_scope"
    ] = decision[
        "scope"
    ]

    result[
        "rule_kind"
    ] = decision[
        "kind"
    ]

    result[
        "rule_reason"
    ] = decision[
        "reason"
    ]

    result[
        "rule_confidence"
    ] = decision[
        "confidence"
    ]

    result[
        "rule_set"
    ] = decision.get(
        "rule_set"
    )


def apply_entity_rules(
    entity: dict[str, object],
    occurrence: dict[str, object],
) -> dict[str, object]:
    """Apply deterministic rules to one entity occurrence.

    Rule precedence is deliberate:
    1. Legal span-repair / full-span structural rules.
    2. Trusted domain and corpus rules.
    3. Contextual legal disambiguation rules.
    4. Existing normalized/model interpretation.
    """

    canonical = str(
        entity.get(
            "canonical_value",
            "",
        )
    )

    entity_type = str(
        entity.get(
            "entity_type",
            "",
        )
    )

    normalized = str(
        entity.get(
            "normalized_value",
            canonical,
        )
    )

    value_key = comparison_key(
        normalized
    )

    context = normalize_context(
        occurrence.get(
            "sentence_text",
            "",
        )
    )

    result = {
        "canonical_value": canonical,
        "entity_type": entity_type,
        "rule": "UNCHANGED",
        "changed": False,
        "rule_scope": None,
        "rule_kind": None,
        "rule_reason": (
            "No deterministic rule matched; retained normalized interpretation."
        ),
        "rule_confidence": None,
        "rule_set": None,
        "rule_engine_version": RULE_ENGINE_VERSION,
    }

    decision = apply_legal_structural_rules(
        canonical,
        value_key,
        entity_type,
        context,
    )

    if decision is None:
        decision = apply_domain_rules(
            value_key,
            entity_type,
            context,
        )

    if decision is None:
        decision = apply_legal_contextual_rules(
            canonical,
            value_key,
            entity_type,
            context,
        )

    if decision is not None:
        _apply_decision(
            result,
            decision,
        )

    result[
        "changed"
    ] = (
        result[
            "canonical_value"
        ]
        != canonical
        or result[
            "entity_type"
        ]
        != entity_type
    )

    return result
