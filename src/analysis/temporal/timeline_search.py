"""Search evidence-backed forensic timeline events."""

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_TIMELINE_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "timeline_store.json"
)


def normalize_query(
    value: str,
) -> str:
    """Normalize text for searching."""

    return (
        " ".join(
            str(
                value or ""
            ).split()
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
                ""
            )
        )

        canonical_value = str(
            entity.get(
                "canonical_value",
                ""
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
                        str(
                            surface
                        )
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


def event_contains_entity(
    event: dict[str, object],
    entity_id: str,
) -> bool:
    """Check whether a timeline event contains an entity."""

    for entity in event.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        if entity.get(
            "entity_id"
        ) == entity_id:
            return True

    return False


def build_sort_key(
    event: dict[str, object],
) -> tuple:
    """Build chronological sorting key."""

    temporal = event.get(
        "temporal",
        {}
    )

    year = temporal.get(
        "year"
    )

    if not isinstance(
        year,
        int,
    ):
        year = temporal.get(
            "start_year"
        )

    if not isinstance(
        year,
        int,
    ):
        year = 9999

    month = temporal.get(
        "month"
    )

    if not isinstance(
        month,
        int,
    ):
        month = 0

    day = temporal.get(
        "day"
    )

    if not isinstance(
        day,
        int,
    ):
        day = 0

    time_value = str(
        temporal.get(
            "normalized_time",
            ""
        )
        or ""
    )

    return (
        year,
        month,
        day,
        time_value,
    )


def find_timeline_events(
    timeline_store: dict[str, object],
    entity_id: str,
) -> list[dict[str, object]]:
    """Find timeline events involving an entity."""

    results = []

    for event in timeline_store.get(
        "timeline_events",
        []
    ):
        if not isinstance(
            event,
            dict,
        ):
            continue

        if event_contains_entity(
            event,
            entity_id,
        ):
            results.append(
                event
            )

    results.sort(
        key=build_sort_key
    )

    return results


def format_temporal_value(
    temporal: dict[str, object],
) -> str:
    """Format a temporal value for display."""

    normalized_date = temporal.get(
        "normalized_date"
    )

    normalized_time = temporal.get(
        "normalized_time"
    )

    if normalized_date:
        if normalized_time:
            return (
                f"{normalized_date} "
                f"{normalized_time}"
            )

        return str(
            normalized_date
        )

    start_year = temporal.get(
        "start_year"
    )

    end_year = temporal.get(
        "end_year"
    )

    if (
        start_year is not None
        and end_year is not None
    ):
        return (
            f"{start_year}"
            f"â€“"
            f"{end_year}"
        )

    year = temporal.get(
        "year"
    )

    if year is not None:
        return str(
            year
        )

    return str(
        temporal.get(
            "original_value",
            "Unknown date"
        )
    )


def print_event(
    event: dict[str, object],
    number: int,
    evidence_limit: int,
) -> None:
    """Print one timeline event."""

    temporal = event.get(
        "temporal",
        {}
    )

    print(
        f"\n[{number}] "
        f"{format_temporal_value(temporal)}"
    )

    print(
        "-" * 80
    )

    print(
        "Original date expression:",
        temporal.get(
            "original_value"
        ),
    )

    print(
        "Temporal type:",
        temporal.get(
            "temporal_type"
        ),
    )

    print(
        "Confidence:",
        temporal.get(
            "confidence"
        ),
    )

    print(
        "Occurrences:",
        event.get(
            "occurrence_count"
        ),
    )

    print(
        "Duplicate occurrences:",
        event.get(
            "duplicate_occurrence_count"
        ),
    )

    print(
        "Supporting documents:",
        event.get(
            "document_count"
        ),
    )

    print(
        "\nEntities:"
    )

    for entity in event.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        print(
            f"  - "
            f"{entity.get('canonical_value')} "
            f"[{entity.get('entity_type')}]"
        )

    evidence = event.get(
        "evidence",
        []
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

        sentence = str(
            item.get(
                "sentence_text",
                ""
            )
        ).strip()

        print(
            "  Context:",
            sentence,
        )

        shown += 1

        if shown >= evidence_limit:
            break


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Search evidence-backed "
            "forensic timeline events."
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
        "--timeline-store",
        type=Path,
        default=(
            DEFAULT_TIMELINE_STORE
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
    """Search timeline."""

    args = parse_arguments()

    entity_store = load_json(
        args.entity_store
    )

    timeline_store = load_json(
        args.timeline_store
    )

    matches = find_entities(
        entity_store,
        args.query,
    )

    print(
        "TIMELINE SEARCH"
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
            "Other possible matches:",
            len(matches) - 1,
        )

    events = find_timeline_events(
        timeline_store,
        entity.get(
            "entity_id"
        ),
    )

    print(
        "Timeline events found:",
        len(
            events
        ),
    )

    for number, event in enumerate(
        events[
            :args.limit
        ],
        start=1,
    ):
        print_event(
            event,
            number,
            args.show_evidence,
        )


if __name__ == "__main__":
    main()
