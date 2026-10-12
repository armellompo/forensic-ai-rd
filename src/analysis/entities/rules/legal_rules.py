"""General legal-entity rules.

Stage A intentionally contains no active rules. Legal behavior will be added only
once the rule-engine refactor reproduces the current baseline exactly.
"""


def apply_legal_rules(
    value_key: str,
    entity_type: str,
    context: str,
) -> dict[str, object] | None:
    """Return no decision until the legal-ontology stage is enabled."""

    return None
