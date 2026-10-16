"""Identify and persist evidence-supported person alias candidates."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_RELATIONSHIP_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "relationship_store.json"
)

DEFAULT_ALIAS_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "person_alias_candidates.json"
)


NON_DECOMPOSING_LETTERS = str.maketrans(
    {
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "æ": "ae",
        "œ": "oe",
        "ı": "i",
    }
)


def strip_accents(
    text: str,
) -> str:
    """Remove accents so José and Jose compare as equal."""

    text = text.translate(
        NON_DECOMPOSING_LETTERS
    )

    return "".join(
        character
        for character in unicodedata.normalize(
            "NFKD",
            text,
        )
        if not unicodedata.combining(
            character
        )
    )


def normalize_person_name(
    name: str,
) -> str:
    """Normalize a person name for conservative comparison."""

    name = strip_accents(
        str(
            name or ""
        ).casefold()
    )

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

    # One entry per person pair, accumulated across EVERY shared email,
    # so evidence from a second shared email is never dropped.
    pairs = {}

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

            if pair_key not in pairs:
                pairs[pair_key] = {
                    "entity_a": entity_a,
                    "entity_b": entity_b,
                    "relationship_ids": set(),
                    "emails": {},
                }

            pair = pairs[pair_key]

            pair["relationship_ids"].update(
                person_a["relationship_ids"]
                | person_b["relationship_ids"]
            )

            display_emails = sorted(
                person_a["email_values"]
                | person_b["email_values"]
            )

            # Keyed by normalized email so the same address in a
            # different case is listed once.
            pair["emails"].setdefault(
                normalized_email,
                (
                    display_emails[0]
                    if display_emails
                    else normalized_email
                ),
            )

    candidates = []

    for pair in pairs.values():
        shared_emails = sorted(
            pair["emails"].values(),
            key=lambda value: (
                value.casefold(),
                value,
            ),
        )

        candidates.append(
            {
                "entity_a": pair["entity_a"],
                "entity_b": pair["entity_b"],
                "evidence_type": "SHARED_EMAIL",
                "shared_email": shared_emails[0],
                "shared_emails": shared_emails,
                "supporting_relationship_ids": sorted(
                    pair["relationship_ids"]
                ),
                "status": "ALIAS_CANDIDATE",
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


def build_person_alias_store(
    relationship_store: dict[str, object],
) -> dict[str, object]:
    """Build the persistent person alias candidate store."""

    candidates = build_person_alias_candidates(
        relationship_store
    )

    evidence_type_counts = Counter()

    for candidate in candidates:
        evidence_type = candidate.get(
            "evidence_type"
        )

        if evidence_type:
            evidence_type_counts[
                evidence_type
            ] += 1

    relationships = relationship_store.get(
        "relationships",
        [],
    )

    if not isinstance(
        relationships,
        list,
    ):
        relationships = []

    source_relationship_count = (
        relationship_store.get(
            "relationship_count"
        )
    )

    if not isinstance(
        source_relationship_count,
        int,
    ):
        source_relationship_count = len(
            relationships
        )

    return {
        "source_relationship_count": (
            source_relationship_count
        ),
        "candidate_count": (
            len(
                candidates
            )
        ),
        "evidence_type_counts": dict(
            sorted(
                evidence_type_counts.items()
            )
        ),
        "candidates": (
            candidates
        ),
    }


def load_relationship_store(
    path: Path,
) -> dict[str, object]:
    """Load the relationship store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def save_person_alias_store(
    alias_store: dict[str, object],
    path: Path,
) -> None:
    """Save the person alias candidate store."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            alias_store,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def print_summary(
    alias_store: dict[str, object],
) -> None:
    """Print alias candidate statistics."""

    print(
        "\nPERSON ALIAS STORE SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Source relationships:",
        alias_store[
            "source_relationship_count"
        ],
    )

    print(
        "Alias candidates:",
        alias_store[
            "candidate_count"
        ],
    )

    print(
        "\nEvidence types:"
    )

    evidence_type_counts = alias_store.get(
        "evidence_type_counts",
        {},
    )

    if not evidence_type_counts:
        print(
            "  None"
        )

    for evidence_type, count in (
        evidence_type_counts.items()
    ):
        print(
            f"  {evidence_type}: {count}"
        )

    candidates = alias_store.get(
        "candidates",
        [],
    )

    if candidates:
        print(
            "\nCandidates:"
        )

        for candidate in candidates:
            entity_a = candidate.get(
                "entity_a",
                {},
            )

            entity_b = candidate.get(
                "entity_b",
                {},
            )

            print(
                "  "
                f"{entity_a.get('canonical_value')} "
                "↔ "
                f"{entity_b.get('canonical_value')}"
            )

            print(
                "    Evidence:",
                candidate.get(
                    "evidence_type"
                ),
            )

            print(
                "    Shared email:",
                candidate.get(
                    "shared_email"
                ),
            )

            print(
                "    Status:",
                candidate.get(
                    "status"
                ),
            )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Build evidence-supported "
            "person alias candidates."
        )
    )

    parser.add_argument(
        "--relationship-store",
        type=Path,
        default=(
            DEFAULT_RELATIONSHIP_STORE
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            DEFAULT_ALIAS_STORE
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Build and save the person alias candidate store."""

    args = parse_arguments()

    print(
        "Loading relationship store..."
    )

    relationship_store = (
        load_relationship_store(
            args.relationship_store
        )
    )

    print(
        "Building person alias candidates..."
    )

    alias_store = (
        build_person_alias_store(
            relationship_store
        )
    )

    save_person_alias_store(
        alias_store,
        args.output,
    )

    print_summary(
        alias_store
    )

    print(
        f"\nOutput: {args.output}"
    )


if __name__ == "__main__":
    main()