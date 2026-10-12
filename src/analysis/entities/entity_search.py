"""Search the consolidated forensic entity store."""

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_STORE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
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


def load_entity_store(
    path: Path,
) -> dict[str, object]:
    """Load the consolidated entity store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def search_entities(
    store: dict[str, object],
    query: str,
    entity_type: str | None = None,
    relationship_only: bool = False,
    limit: int = 20,
) -> list[dict[str, object]]:
    """Search entities by canonical value and surface forms."""

    normalized_query = normalize_query(
        query
    )

    requested_type = (
        entity_type.upper()
        if entity_type
        else None
    )

    results = []

    for entity in store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        current_type = entity.get(
            "entity_type"
        )

        if (
            requested_type
            and current_type
            != requested_type
        ):
            continue

        if (
            relationship_only
            and not entity.get(
                "relationship_usable"
            )
        ):
            continue

        canonical_value = str(
            entity.get(
                "canonical_value",
                "",
            )
        )

        normalized_value = str(
            entity.get(
                "normalized_value",
                "",
            )
        )

        surface_forms = entity.get(
            "surface_forms",
            {},
        )

        matched_surface = False

        if isinstance(
            surface_forms,
            dict,
        ):
            for surface in (
                surface_forms.keys()
            ):
                if (
                    normalized_query
                    in normalize_query(
                        str(surface)
                    )
                ):
                    matched_surface = True
                    break

        exact_match = (
            normalized_query
            == normalized_value
        )

        canonical_contains = (
            normalized_query
            in normalized_value
        )

        if not (
            exact_match
            or canonical_contains
            or matched_surface
        ):
            continue

        if exact_match:
            match_score = 3

        elif normalized_value.startswith(
            normalized_query
        ):
            match_score = 2

        else:
            match_score = 1

        result = dict(
            entity
        )

        result[
            "match_score"
        ] = match_score

        results.append(
            result
        )

    results.sort(
        key=lambda entity: (
            -entity[
                "match_score"
            ],
            -entity.get(
                "relationship_usable_occurrence_count",
                0,
            ),
            -entity.get(
                "occurrence_count",
                0,
            ),
            str(
                entity.get(
                    "canonical_value",
                    "",
                )
            ).casefold(),
        )
    )

    return results[
        :limit
    ]


def print_entity_result(
    entity: dict[str, object],
    result_number: int,
    show_occurrences: int,
) -> None:
    """Print one entity and selected occurrences."""

    print(
        f"\n[{result_number}] "
        f"{entity.get('canonical_value')}"
    )

    print(
        "-" * 80
    )

    print(
        "Entity ID:",
        entity.get(
            "entity_id"
        ),
    )

    print(
        "Type:",
        entity.get(
            "entity_type"
        ),
    )

    print(
        "Occurrences:",
        entity.get(
            "occurrence_count"
        ),
    )

    print(
        "Relationship-safe occurrences:",
        entity.get(
            "relationship_usable_occurrence_count"
        ),
    )

    print(
        "Boilerplate occurrences:",
        entity.get(
            "boilerplate_occurrence_count"
        ),
    )

    print(
        "Documents:",
        entity.get(
            "document_count"
        ),
    )

    print(
        "Surface forms:",
        ", ".join(
            entity.get(
                "surface_forms",
                {}
            ).keys()
        ),
    )

    occurrences = entity.get(
        "occurrences",
        [],
    )

    if not isinstance(
        occurrences,
        list,
    ):
        return

    relationship_occurrences = [
        occurrence
        for occurrence in occurrences
        if occurrence.get(
            "usable_for_relationships"
        )
    ]

    other_occurrences = [
        occurrence
        for occurrence in occurrences
        if not occurrence.get(
            "usable_for_relationships"
        )
    ]

    ordered_occurrences = (
        relationship_occurrences
        + other_occurrences
    )

    if (
        show_occurrences <= 0
        or not ordered_occurrences
    ):
        return

    print(
        "\nExample occurrences:"
    )

    shown = 0
    seen_locations = set()

    for occurrence in (
        ordered_occurrences
    ):
        relative_path = occurrence.get(
            "relative_path"
        )

        location = occurrence.get(
            "location_label"
        )

        key = (
            relative_path,
            location,
        )

        if key in seen_locations:
            continue

        seen_locations.add(
            key
        )

        print()

        print(
            "  Source:",
            relative_path,
        )

        print(
            "  Location:",
            location,
        )

        print(
            "  SHA-256:",
            occurrence.get(
                "sha256"
            ),
        )

        print(
            "  Relationship-safe:",
            occurrence.get(
                "usable_for_relationships"
            ),
        )

        print(
            "  Boilerplate:",
            occurrence.get(
                "is_boilerplate"
            ),
        )

        sentence = occurrence.get(
            "sentence_text"
        )

        if isinstance(
            sentence,
            str,
        ) and sentence.strip():
            print(
                "  Context:",
                sentence.strip(),
            )

        shown += 1

        if shown >= show_occurrences:
            break


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Search consolidated "
            "forensic entities."
        )
    )

    parser.add_argument(
        "query",
    )

    parser.add_argument(
        "--store",
        type=Path,
        default=(
            DEFAULT_STORE_PATH
        ),
    )

    parser.add_argument(
        "--type",
        dest="entity_type",
        default=None,
    )

    parser.add_argument(
        "--relationship-only",
        action="store_true",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--show-occurrences",
        type=int,
        default=3,
    )

    return parser.parse_args()


def main() -> None:
    """Search the forensic entity store."""

    args = parse_arguments()

    store = load_entity_store(
        args.store
    )

    results = search_entities(
        store=store,
        query=args.query,
        entity_type=(
            args.entity_type
        ),
        relationship_only=(
            args.relationship_only
        ),
        limit=args.limit,
    )

    print(
        "ENTITY SEARCH"
    )

    print(
        "=" * 80
    )

    print(
        "Query:",
        args.query,
    )

    if args.entity_type:
        print(
            "Type filter:",
            args.entity_type.upper(),
        )

    print(
        "Relationship only:",
        args.relationship_only,
    )

    print(
        "Results:",
        len(results),
    )

    if not results:
        print(
            "\nNo matching entities found."
        )

        return

    for number, entity in enumerate(
        results,
        start=1,
    ):
        print_entity_result(
            entity=entity,
            result_number=number,
            show_occurrences=(
                args.show_occurrences
            ),
        )


if __name__ == "__main__":
    main()
