"""Search evidence-backed forensic entity relationships."""

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_RELATIONSHIP_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "relationship_store.json"
)


def normalize_query(
    value: str,
) -> str:
    """Normalize search text."""

    return (
        " ".join(
            value.split()
        )
        .strip()
        .strip(".,;:()[]{}")
        .casefold()
    )


def load_json(
    path: Path,
) -> dict[str, object]:
    """Load JSON."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def find_entities(
    entity_store: dict[str, object],
    query: str,
) -> list[dict[str, object]]:
    """Find entities matching a query."""

    normalized_query = normalize_query(
        query
    )

    exact = []
    partial = []

    for entity in entity_store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        normalized_value = str(
            entity.get(
                "normalized_value",
                "",
            )
        )

        canonical_value = str(
            entity.get(
                "canonical_value",
                "",
            )
        )

        if normalized_value == normalized_query:
            exact.append(
                entity
            )

            continue

        matched = (
            normalized_query
            in normalized_value
        )

        if not matched:
            surface_forms = entity.get(
                "surface_forms",
                {}
            )

            if isinstance(
                surface_forms,
                dict,
            ):
                matched = any(
                    normalized_query
                    in normalize_query(
                        str(surface)
                    )
                    for surface in surface_forms
                )

        if matched:
            partial.append(
                entity
            )

    if exact:
        return exact

    partial.sort(
        key=lambda entity: (
            -entity.get(
                "relationship_usable_occurrence_count",
                0,
            ),
            -entity.get(
                "occurrence_count",
                0,
            ),
        )
    )

    return partial


def find_relationships(
    relationship_store: dict[str, object],
    entity_id: str,
) -> list[dict[str, object]]:
    """Find all relationships involving one entity."""

    results = []

    for relationship in relationship_store.get(
        "relationships",
        []
    ):
        if not isinstance(
            relationship,
            dict,
        ):
            continue

        source = relationship.get(
            "source_entity",
            {},
        )

        target = relationship.get(
            "target_entity",
            {},
        )

        source_id = source.get(
            "entity_id"
        )

        target_id = target.get(
            "entity_id"
        )

        if entity_id == source_id:
            related_entity = target

        elif entity_id == target_id:
            related_entity = source

        else:
            continue

        result = dict(
            relationship
        )

        result[
            "related_entity"
        ] = related_entity

        results.append(
            result
        )

    results.sort(
        key=lambda relationship: (
            -relationship.get(
                "unique_evidence_count",
                0,
            ),
            -relationship.get(
                "document_count",
                0,
            ),
            -relationship.get(
                "sentence_count",
                0,
            ),
            str(
                relationship.get(
                    "related_entity",
                    {},
                ).get(
                    "canonical_value",
                    "",
                )
            ).casefold(),
        )
    )

    return results

def print_relationship(
    relationship: dict[str, object],
    number: int,
    evidence_limit: int,
) -> None:
    """Print one evidence-backed association."""

    related = relationship[
        "related_entity"
    ]

    print(
        f"\n[{number}] "
        f"{related.get('canonical_value')}"
    )

    print(
        "-" * 80
    )

    print(
        "Type:",
        related.get(
            "entity_type"
        ),
    )

    print(
        "Relationship:",
        relationship.get(
            "relationship_type"
        ),
    )

    print(
        "Supporting sentences:",
        relationship.get(
            "sentence_count"
        ),
    )

    print(
        "Unique evidence statements:",
        relationship.get(
            "unique_evidence_count"
        ),
    )

    print(
        "Duplicate evidence occurrences:",
        relationship.get(
            "duplicate_evidence_count"
        ),
    )

    print(
        "Supporting locations:",
        relationship.get(
            "location_count"
        ),
    )

    print(
        "Supporting documents:",
        relationship.get(
            "document_count"
        ),
    )

    evidence = relationship.get(
        "unique_evidence",
        relationship.get(
            "evidence",
            [],
        ),
    )

    if not isinstance(
        evidence,
        list,
    ):
        return

    if evidence_limit <= 0:
        return

    print(
        "\nEvidence:"
    )

    shown = 0
    seen = set()

    for item in evidence:
        if not isinstance(
            item,
            dict,
        ):
            continue

        key = (
            item.get(
                "relative_path"
            ),
            item.get(
                "location_label"
            ),
            item.get(
                "sentence_text"
            ),
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        print()

        print(
            "  Source:",
            item.get(
                "relative_path"
            ),
        )

        print(
            "  Location:",
            item.get(
                "location_label"
            ),
        )

        print(
            "  SHA-256:",
            item.get(
                "sha256"
            ),
        )

        occurrence_count = item.get(
            "occurrence_count"
        )

        if (
            isinstance(
                occurrence_count,
                int,
            )
            and occurrence_count > 1
        ):
            print(
                "  Repeated copies:",
                occurrence_count,
            )

        sentence = item.get(
            "sentence_text"
        )

        if isinstance(
            sentence,
            str,
        ):
            print(
                "  Context:",
                sentence.strip(),
            )

        shown += 1

        if shown >= evidence_limit:
            break

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Search evidence-backed "
            "forensic relationships."
        )
    )

    parser.add_argument(
        "query",
    )

    parser.add_argument(
        "--entity-store",
        type=Path,
        default=(
            DEFAULT_ENTITY_STORE
        ),
    )

    parser.add_argument(
        "--relationship-store",
        type=Path,
        default=(
            DEFAULT_RELATIONSHIP_STORE
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--show-evidence",
        type=int,
        default=2,
    )

    return parser.parse_args()


def main() -> None:
    """Search relationships."""

    args = parse_arguments()

    entity_store = load_json(
        args.entity_store
    )

    relationship_store = load_json(
        args.relationship_store
    )

    matches = find_entities(
        entity_store,
        args.query,
    )

    print(
        "RELATIONSHIP SEARCH"
    )

    print(
        "=" * 80
    )

    print(
        "Query:",
        args.query,
    )

    if not matches:
        print(
            "\nNo matching entity found."
        )

        return

    entity = matches[
        0
    ]

    print(
        "Matched entity:",
        entity.get(
            "canonical_value"
        ),
    )

    print(
        "Entity type:",
        entity.get(
            "entity_type"
        ),
    )

    if len(matches) > 1:
        print(
            "Other possible entity matches:",
            len(matches) - 1,
        )

    relationships = find_relationships(
        relationship_store,
        entity.get(
            "entity_id"
        ),
    )

    print(
        "Associations found:",
        len(
            relationships
        ),
    )

    if not relationships:
        return

    for number, relationship in enumerate(
        relationships[
            :args.limit
        ],
        start=1,
    ):
        print_relationship(
            relationship,
            number,
            args.show_evidence,
        )


if __name__ == "__main__":
    main()
