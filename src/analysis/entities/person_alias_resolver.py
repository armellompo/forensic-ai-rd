"""Identify evidence-supported person alias candidates."""
import re
from collections import defaultdict
from itertools import combinations


def normalize_person_name(
    name: str,
) -> str:
    """Normalize a person name for conservative comparison."""

    name = str(
        name or ""
    ).casefold()

    name = re.sub(
        r"[^a-z0-9\s'-]",
        " ",
        name,
    )

    name = re.sub(
        r"\s+",
        " ",
        name,
    ).strip()

    return name


def get_name_tokens(
    name: str,
) -> list[str]:
    """Return normalized name tokens."""

    normalized = normalize_person_name(
        name
    )

    if not normalized:
        return []

    return normalized.split()


def person_names_are_compatible(
    name_a: str,
    name_b: str,
) -> bool:
    """
    Determine whether two names are compatible enough
    to become an alias candidate when strong external
    evidence is also present.
    """

    normalized_a = normalize_person_name(
        name_a
    )

    normalized_b = normalize_person_name(
        name_b
    )

    if not normalized_a:
        return False

    if not normalized_b:
        return False

    if normalized_a == normalized_b:
        return True

    tokens_a = get_name_tokens(
        name_a
    )

    tokens_b = get_name_tokens(
        name_b
    )

    if not tokens_a:
        return False

    if not tokens_b:
        return False

    set_a = set(
        tokens_a
    )

    set_b = set(
        tokens_b
    )

    if set_a.issubset(
        set_b
    ):
        return True

    if set_b.issubset(
        set_a
    ):
        return True

    return False


def build_person_alias_candidates(
    relationship_store: dict[str, object],
) -> list[dict[str, object]]:
    """
    Build conservative PERSON alias candidates from
    evidence-qualified HAS_EMAIL relationships.

    Shared email is supporting evidence, not an
    automatic identity merge.
    """

    email_groups = defaultdict(
        list
    )

    for relationship in relationship_store.get(
        "relationships",
        [],
    ):
        if not isinstance(
            relationship,
            dict,
        ):
            continue

        if relationship.get(
            "relationship_type"
        ) != "HAS_EMAIL":
            continue

        source_entity = relationship.get(
            "source_entity",
            {},
        )

        target_entity = relationship.get(
            "target_entity",
            {},
        )

        if not isinstance(
            source_entity,
            dict,
        ):
            continue

        if not isinstance(
            target_entity,
            dict,
        ):
            continue

        if source_entity.get(
            "entity_type"
        ) != "PERSON":
            continue

        if target_entity.get(
            "entity_type"
        ) != "EMAIL":
            continue

        person_id = source_entity.get(
            "entity_id"
        )

        person_name = source_entity.get(
            "canonical_value"
        )

        email_value = target_entity.get(
            "canonical_value"
        )

        relationship_id = relationship.get(
            "relationship_id"
        )

        if not person_id:
            continue

        if not person_name:
            continue

        if not email_value:
            continue

        normalized_email = str(
            email_value
        ).strip().casefold()

        if not normalized_email:
            continue

        email_groups[
            normalized_email
        ].append(
            {
                "person": source_entity,
                "email": target_entity,
                "relationship_id": relationship_id,
            }
        )

    candidates = []

    seen_pairs = set()

    for normalized_email, records in (
        email_groups.items()
    ):
        people_by_id = {}

        for record in records:
            person = record[
                "person"
            ]

            person_id = person.get(
                "entity_id"
            )

            if not person_id:
                continue

            if person_id not in people_by_id:
                people_by_id[
                    person_id
                ] = {
                    "person": person,
                    "relationship_ids": set(),
                    "email_values": set(),
                }

            relationship_id = record.get(
                "relationship_id"
            )

            if relationship_id:
                people_by_id[
                    person_id
                ][
                    "relationship_ids"
                ].add(
                    relationship_id
                )

            email_value = record[
                "email"
            ].get(
                "canonical_value"
            )

            if email_value:
                people_by_id[
                    person_id
                ][
                    "email_values"
                ].add(
                    str(
                        email_value
                    ).strip()
                )

        people = list(
            people_by_id.values()
        )

        if len(
            people
        ) < 2:
            continue

        for person_a, person_b in combinations(
            people,
            2,
        ):
            entity_a = person_a[
                "person"
            ]

            entity_b = person_b[
                "person"
            ]

            entity_a_id = entity_a.get(
                "entity_id"
            )

            entity_b_id = entity_b.get(
                "entity_id"
            )

            if not entity_a_id:
                continue

            if not entity_b_id:
                continue

            if entity_a_id == entity_b_id:
                continue

            if not person_names_are_compatible(
                entity_a.get(
                    "canonical_value",
                    "",
                ),
                entity_b.get(
                    "canonical_value",
                    "",
                ),
            ):
                continue

            pair_key = tuple(
                sorted(
                    [
                        entity_a_id,
                        entity_b_id,
                    ]
                )
            )

            if pair_key in seen_pairs:
                continue

            seen_pairs.add(
                pair_key
            )

            supporting_relationship_ids = sorted(
                person_a[
                    "relationship_ids"
                ]
                | person_b[
                    "relationship_ids"
                ]
            )

            display_emails = sorted(
                person_a[
                    "email_values"
                ]
                | person_b[
                    "email_values"
                ]
            )

            if display_emails:
                shared_email = (
                    display_emails[0]
                )
            else:
                shared_email = (
                    normalized_email
                )

            candidates.append(
                {
                    "entity_a": (
                        entity_a
                    ),
                    "entity_b": (
                        entity_b
                    ),
                    "evidence_type": (
                        "SHARED_EMAIL"
                    ),
                    "shared_email": (
                        shared_email
                    ),
                    "supporting_relationship_ids": (
                        supporting_relationship_ids
                    ),
                    "status": (
                        "ALIAS_CANDIDATE"
                    ),
                }
            )

    candidates.sort(
        key=lambda candidate: (
            str(
                candidate[
                    "shared_email"
                ]
            ).casefold(),
            str(
                candidate[
                    "entity_a"
                ].get(
                    "canonical_value",
                    "",
                )
            ).casefold(),
            str(
                candidate[
                    "entity_b"
                ].get(
                    "canonical_value",
                    "",
                )
            ).casefold(),
        )
    )

    return candidates