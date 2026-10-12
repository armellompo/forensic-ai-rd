"""Central deterministic rule engine for forensic entity disambiguation."""

import re

from .rules.domain_rules import apply_domain_rules


RULE_ENGINE_VERSION = "1.0.0"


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


def apply_entity_rules(
    entity: dict[str, object],
    occurrence: dict[str, object],
) -> dict[str, object]:
    """Apply deterministic rules to one entity occurrence.

    Stage A preserves the exact behavior and rule precedence of the existing
    disambiguator. Rich rule metadata is returned by the engine but is not yet
    written into the output store; that will be enabled after regression checks.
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

    decision = apply_domain_rules(
        value_key,
        entity_type,
        context,
    )

    if decision is not None:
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
