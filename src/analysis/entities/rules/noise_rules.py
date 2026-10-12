"""Extraction-noise rules reserved for later span/noise handling.

Relationship usefulness remains intentionally separate in
entity_relationship_filter.py.
"""


def apply_noise_rules(
    value_key: str,
    entity_type: str,
    context: str,
) -> dict[str, object] | None:
    """Return no decision during the behavior-preserving refactor."""

    return None
