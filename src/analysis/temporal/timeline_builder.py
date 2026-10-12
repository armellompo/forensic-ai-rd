"""Build evidence-backed forensic timeline events."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_TEMPORAL_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "temporal_store.json"
)

DEFAULT_TIMELINE_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "timeline_store.json"
)


TIMELINE_ENTITY_TYPES = {
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "LAW_ENFORCEMENT_AGENCY",
    "LEGAL_INSTITUTION",
    "TELECOMMUNICATIONS_COMPANY",
    "FORENSIC_SOFTWARE",
    "TECHNOLOGY",
    "DEVICE",
    "TELECOMMUNICATIONS_DATA",
    "VEHICLE",
}


def load_json(
    path: Path,
) -> dict[str, object]:
    """Load JSON data."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def normalize_text(
    text: str,
) -> str:
    """Normalize text for duplicate comparison."""

    return re.sub(
        r"\s+",
        " ",
        str(
            text or ""
        ).casefold(),
    ).strip()


def build_context_key(
    occurrence: dict[str, object],
) -> tuple:
    """Build a source-specific sentence context key."""

    return (
        occurrence.get(
            "sha256"
        ),
        occurrence.get(
            "relative_path"
        ),
        occurrence.get(
            "location_label"
        ),
        occurrence.get(
            "sentence_number"
        ),
        str(
            occurrence.get(
                "sentence_text",
                ""
            )
        ).strip(),
    )


def build_entity_contexts(
    entity_store: dict[str, object],
) -> dict[tuple, dict[str, object]]:
    """Group relationship-safe entities by sentence."""

    contexts = {}

    for entity in entity_store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        entity_type = entity.get(
            "entity_type"
        )

        if entity_type not in TIMELINE_ENTITY_TYPES:
            continue

        entity_id = entity.get(
            "entity_id"
        )

        if not entity_id:
            continue

        occurrences = entity.get(
            "occurrences",
            []
        )

        if not isinstance(
            occurrences,
            list,
        ):
            continue

        for occurrence in occurrences:
            if not isinstance(
                occurrence,
                dict,
            ):
                continue

            if not occurrence.get(
                "usable_for_relationships"
            ):
                continue

            if occurrence.get(
                "is_boilerplate"
            ):
                continue

            sentence_text = str(
                occurrence.get(
                    "sentence_text",
                    ""
                )
            ).strip()

            if not sentence_text:
                continue

            key = build_context_key(
                occurrence
            )

            if key not in contexts:
                contexts[
                    key
                ] = {
                    "entities": {},
                }

            contexts[
                key
            ][
                "entities"
            ][
                entity_id
            ] = {
                "entity_id": (
                    entity_id
                ),
                "canonical_value": (
                    entity.get(
                        "canonical_value"
                    )
                ),
                "normalized_value": (
                    entity.get(
                        "normalized_value"
                    )
                ),
                "entity_type": (
                    entity_type
                ),
            }

    return contexts


def build_event_id(
    temporal_entity: dict[str, object],
    occurrence: dict[str, object],
    occurrence_index: int,
) -> str:
    """Create a stable ID for one raw timeline occurrence."""

    value = "|".join(
        [
            str(
                temporal_entity.get(
                    "source_entity_id",
                    ""
                )
            ),
            str(
                occurrence.get(
                    "sha256",
                    ""
                )
            ),
            str(
                occurrence.get(
                    "relative_path",
                    ""
                )
            ),
            str(
                occurrence.get(
                    "location_label",
                    ""
                )
            ),
            str(
                occurrence.get(
                    "sentence_number",
                    ""
                )
            ),
            str(
                occurrence_index
            ),
        ]
    )

    return hashlib.sha256(
        value.encode(
            "utf-8"
        )
    ).hexdigest()[:16]


def build_event_fingerprint(
    temporal: dict[str, object],
    sentence_text: str,
    entities: list[dict[str, object]],
) -> str:
    """Fingerprint an event independently of source-document copies."""

    entity_ids = sorted(
        str(
            entity.get(
                "entity_id",
                ""
            )
        )
        for entity in entities
    )

    temporal_value = "|".join(
        [
            str(
                temporal.get(
                    "normalized_date",
                    ""
                )
            ),
            str(
                temporal.get(
                    "normalized_time",
                    ""
                )
            ),
            str(
                temporal.get(
                    "year",
                    ""
                )
            ),
            str(
                temporal.get(
                    "month",
                    ""
                )
            ),
            str(
                temporal.get(
                    "day",
                    ""
                )
            ),
            str(
                temporal.get(
                    "start_year",
                    ""
                )
            ),
            str(
                temporal.get(
                    "end_year",
                    ""
                )
            ),
        ]
    )

    value = (
        temporal_value
        + "|"
        + normalize_text(
            sentence_text
        )
        + "|"
        + "|".join(
            entity_ids
        )
    )

    return hashlib.sha256(
        value.encode(
            "utf-8"
        )
    ).hexdigest()


def build_sort_key(
    event: dict[str, object],
) -> tuple:
    """Build chronological sort key."""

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

    normalized_time = str(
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
        normalized_time,
        str(
            temporal.get(
                "original_value",
                ""
            )
        ).casefold(),
    )


def build_timeline_store(
    entity_store: dict[str, object],
    temporal_store: dict[str, object],
) -> dict[str, object]:
    """Build evidence-backed timeline events."""

    entity_contexts = build_entity_contexts(
        entity_store
    )

    raw_events = []

    timeline_occurrences_considered = 0
    linked_occurrences = 0
    unlinked_occurrences = 0

    temporal_type_counts = Counter()
    linked_entity_type_counts = Counter()

    for temporal_entity in temporal_store.get(
        "temporal_entities",
        []
    ):
        if not isinstance(
            temporal_entity,
            dict,
        ):
            continue

        if not temporal_entity.get(
            "chronology_usable"
        ):
            continue

        occurrences = temporal_entity.get(
            "occurrences",
            []
        )

        if not isinstance(
            occurrences,
            list,
        ):
            continue

        for occurrence_index, occurrence in enumerate(
            occurrences
        ):
            if not isinstance(
                occurrence,
                dict,
            ):
                continue

            if not occurrence.get(
                "timeline_usable"
            ):
                continue

            timeline_occurrences_considered += 1

            key = build_context_key(
                occurrence
            )

            context = entity_contexts.get(
                key
            )

            if not context:
                unlinked_occurrences += 1
                continue

            entities = list(
                context[
                    "entities"
                ].values()
            )

            if not entities:
                unlinked_occurrences += 1
                continue

            entities.sort(
                key=lambda entity: (
                    str(
                        entity.get(
                            "entity_type",
                            ""
                        )
                    ),
                    str(
                        entity.get(
                            "canonical_value",
                            ""
                        )
                    ).casefold(),
                )
            )

            linked_occurrences += 1

            temporal_type = temporal_entity.get(
                "temporal_type"
            )

            temporal_type_counts[
                temporal_type
            ] += 1

            for entity in entities:
                linked_entity_type_counts[
                    entity.get(
                        "entity_type"
                    )
                ] += 1

            temporal = {
                "source_entity_id": (
                    temporal_entity.get(
                        "source_entity_id"
                    )
                ),
                "original_value": (
                    temporal_entity.get(
                        "original_value"
                    )
                ),
                "temporal_type": (
                    temporal_type
                ),
                "normalized_date": (
                    temporal_entity.get(
                        "normalized_date"
                    )
                ),
                "normalized_time": (
                    temporal_entity.get(
                        "normalized_time"
                    )
                ),
                "year": (
                    temporal_entity.get(
                        "year"
                    )
                ),
                "month": (
                    temporal_entity.get(
                        "month"
                    )
                ),
                "day": (
                    temporal_entity.get(
                        "day"
                    )
                ),
                "start_year": (
                    temporal_entity.get(
                        "start_year"
                    )
                ),
                "end_year": (
                    temporal_entity.get(
                        "end_year"
                    )
                ),
                "confidence": (
                    temporal_entity.get(
                        "confidence"
                    )
                ),
            }

            sentence_text = str(
                occurrence.get(
                    "sentence_text",
                    ""
                )
            ).strip()

            event_id = build_event_id(
                temporal_entity,
                occurrence,
                occurrence_index,
            )

            fingerprint = (
                build_event_fingerprint(
                    temporal,
                    sentence_text,
                    entities,
                )
            )

            raw_events.append(
                {
                    "event_id": (
                        event_id
                    ),
                    "event_fingerprint": (
                        fingerprint
                    ),
                    "temporal": (
                        temporal
                    ),
                    "entity_count": (
                        len(
                            entities
                        )
                    ),
                    "entities": (
                        entities
                    ),
                    "evidence": {
                        "relative_path": (
                            occurrence.get(
                                "relative_path"
                            )
                        ),
                        "file_type": (
                            occurrence.get(
                                "file_type"
                            )
                        ),
                        "sha256": (
                            occurrence.get(
                                "sha256"
                            )
                        ),
                        "location_type": (
                            occurrence.get(
                                "location_type"
                            )
                        ),
                        "location_label": (
                            occurrence.get(
                                "location_label"
                            )
                        ),
                        "sentence_number": (
                            occurrence.get(
                                "sentence_number"
                            )
                        ),
                        "sentence_text": (
                            sentence_text
                        ),
                    },
                }
            )

    event_groups = {}

    for event in raw_events:
        fingerprint = event[
            "event_fingerprint"
        ]

        event_groups.setdefault(
            fingerprint,
            [],
        ).append(
            event
        )

    timeline_events = []

    duplicate_event_count = 0

    for fingerprint, group in event_groups.items():
        representative = group[
            0
        ]

        evidence = [
            event[
                "evidence"
            ]
            for event in group
        ]

        documents = {
            item.get(
                "relative_path"
            )
            for item in evidence
            if item.get(
                "relative_path"
            )
        }

        locations = {
            (
                item.get(
                    "relative_path"
                ),
                item.get(
                    "location_label"
                ),
            )
            for item in evidence
        }

        occurrence_count = len(
            group
        )

        duplicate_count = (
            occurrence_count - 1
        )

        duplicate_event_count += (
            duplicate_count
        )

        timeline_events.append(
            {
                "event_fingerprint": (
                    fingerprint
                ),
                "temporal": (
                    representative[
                        "temporal"
                    ]
                ),
                "entity_count": (
                    representative[
                        "entity_count"
                    ]
                ),
                "entities": (
                    representative[
                        "entities"
                    ]
                ),
                "occurrence_count": (
                    occurrence_count
                ),
                "duplicate_occurrence_count": (
                    duplicate_count
                ),
                "document_count": (
                    len(
                        documents
                    )
                ),
                "location_count": (
                    len(
                        locations
                    )
                ),
                "documents": sorted(
                    documents
                ),
                "raw_event_ids": [
                    event[
                        "event_id"
                    ]
                    for event in group
                ],
                "evidence": (
                    evidence
                ),
            }
        )

    raw_events.sort(
        key=build_sort_key
    )

    timeline_events.sort(
        key=build_sort_key
    )

    return {
        "source_document_count": (
            entity_store.get(
                "document_count",
                0,
            )
        ),
        "chronological_occurrences_considered": (
            timeline_occurrences_considered
        ),
        "linked_temporal_occurrence_count": (
            linked_occurrences
        ),
        "unlinked_temporal_occurrence_count": (
            unlinked_occurrences
        ),
        "raw_timeline_event_count": (
            len(
                raw_events
            )
        ),
        "unique_timeline_event_count": (
            len(
                timeline_events
            )
        ),
        "duplicate_timeline_event_count": (
            duplicate_event_count
        ),
        "temporal_type_counts": dict(
            sorted(
                temporal_type_counts.items()
            )
        ),
        "linked_entity_type_counts": dict(
            sorted(
                linked_entity_type_counts.items()
            )
        ),
        "timeline_events": (
            timeline_events
        ),
        "raw_events": (
            raw_events
        ),
    }


def save_timeline_store(
    store: dict[str, object],
    path: Path,
) -> None:
    """Save timeline store."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            store,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def print_summary(
    store: dict[str, object],
) -> None:
    """Print timeline summary."""

    print(
        "\nTIMELINE STORE SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Documents:",
        store[
            "source_document_count"
        ],
    )

    print(
        "Chronological occurrences considered:",
        store[
            "chronological_occurrences_considered"
        ],
    )

    print(
        "Linked temporal occurrences:",
        store[
            "linked_temporal_occurrence_count"
        ],
    )

    print(
        "Unlinked temporal occurrences:",
        store[
            "unlinked_temporal_occurrence_count"
        ],
    )

    print(
        "Raw timeline events:",
        store[
            "raw_timeline_event_count"
        ],
    )

    print(
        "Unique timeline events:",
        store[
            "unique_timeline_event_count"
        ],
    )

    print(
        "Duplicate timeline occurrences:",
        store[
            "duplicate_timeline_event_count"
        ],
    )

    print(
        "\nTemporal types:"
    )

    for temporal_type, count in (
        store[
            "temporal_type_counts"
        ].items()
    ):
        print(
            f"  {temporal_type}: "
            f"{count}"
        )

    print(
        "\nLinked entity types:"
    )

    for entity_type, count in (
        store[
            "linked_entity_type_counts"
        ].items()
    ):
        print(
            f"  {entity_type}: "
            f"{count}"
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Build evidence-backed "
            "forensic timeline events."
        )
    )

    parser.add_argument(
        "--entity-store",
        type=Path,
        default=(
            DEFAULT_ENTITY_STORE
        ),
    )

    parser.add_argument(
        "--temporal-store",
        type=Path,
        default=(
            DEFAULT_TEMPORAL_STORE
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            DEFAULT_TIMELINE_STORE
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Build timeline store."""

    args = parse_arguments()

    print(
        "Loading normalized entity store..."
    )

    entity_store = load_json(
        args.entity_store
    )

    print(
        "Loading temporal store..."
    )

    temporal_store = load_json(
        args.temporal_store
    )

    print(
        "Building evidence-backed timeline..."
    )

    timeline_store = (
        build_timeline_store(
            entity_store,
            temporal_store,
        )
    )

    save_timeline_store(
        timeline_store,
        args.output,
    )

    print_summary(
        timeline_store
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()
