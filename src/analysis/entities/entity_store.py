"""Build a consolidated searchable entity store."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.analysis.entities.entity_validator import (
    normalize_value,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_VALIDATED_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "validated_entities"
)

DEFAULT_STORE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store.json"
)


def load_validated_records(
    directory: Path,
) -> list[dict[str, object]]:
    """Load all validated entity records."""

    records = []

    for path in sorted(
        directory.rglob(
            "*.validated.json"
        )
    ):
        try:
            record = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            records.append(
                record
            )

        except Exception as error:
            print(
                f"Skipping {path}: "
                f"{error}"
            )

    return records


def build_entity_id(
    entity_type: str,
    normalized_value: str,
) -> str:
    """Create a stable entity identifier."""

    source = (
        f"{entity_type}|"
        f"{normalized_value}"
    )

    digest = hashlib.sha256(
        source.encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "entity_"
        + digest[:16]
    )


def build_occurrence(
    entity: dict[str, object],
    record: dict[str, object],
) -> dict[str, object]:
    """Create one traceable entity occurrence."""

    return {
        "value": (
            entity.get(
                "value"
            )
        ),
        "raw_type": (
            entity.get(
                "raw_type"
            )
        ),
        "final_type": (
            entity.get(
                "final_type"
            )
        ),
        "validation_status": (
            entity.get(
                "validation_status"
            )
        ),
        "validator": (
            entity.get(
                "validator"
            )
        ),
        "validator_score": (
            entity.get(
                "validator_score"
            )
        ),
        "is_boilerplate": bool(
            entity.get(
                "is_boilerplate",
                False,
            )
        ),
        "usable_for_relationships": bool(
            entity.get(
                "usable_for_relationships",
                False,
            )
        ),
        "file_name": (
            record.get(
                "file_name"
            )
        ),
        "file_type": (
            record.get(
                "file_type"
            )
        ),
        "relative_path": (
            record.get(
                "relative_path"
            )
        ),
        "sha256": (
            record.get(
                "sha256"
            )
        ),
        "location_type": (
            entity.get(
                "location_type"
            )
        ),
        "location_label": (
            entity.get(
                "location_label"
            )
        ),
        "page_number": (
            entity.get(
                "page_number"
            )
        ),
        "block_number": (
            entity.get(
                "block_number"
            )
        ),
        "paragraph_number": (
            entity.get(
                "paragraph_number"
            )
        ),
        "table_number": (
            entity.get(
                "table_number"
            )
        ),
        "row_number": (
            entity.get(
                "row_number"
            )
        ),
        "sentence_number": (
            entity.get(
                "sentence_number"
            )
        ),
        "sentence_text": (
            entity.get(
                "sentence_text"
            )
        ),
        "extraction_method": (
            entity.get(
                "extraction_method"
            )
        ),
    }


def build_entity_store(
    records: list[dict[str, object]],
) -> dict[str, object]:
    """Consolidate validated occurrences into unique entities."""

    groups: dict[
        tuple[str, str],
        dict[str, object],
    ] = {}

    searchable_occurrences = 0
    relationship_occurrences = 0
    boilerplate_occurrences = 0

    for record in records:
        entities = record.get(
            "entities",
            []
        )

        if not isinstance(
            entities,
            list,
        ):
            continue

        for entity in entities:
            if not isinstance(
                entity,
                dict,
            ):
                continue

            final_type = entity.get(
                "final_type"
            )

            value = entity.get(
                "value"
            )

            if (
                not isinstance(
                    final_type,
                    str,
                )
                or not final_type.strip()
            ):
                continue

            if (
                not isinstance(
                    value,
                    str,
                )
                or not value.strip()
            ):
                continue

            normalized_value = (
                normalize_value(
                    value
                )
            )

            if not normalized_value:
                continue

            searchable_occurrences += 1

            if entity.get(
                "usable_for_relationships"
            ):
                relationship_occurrences += 1

            if entity.get(
                "is_boilerplate"
            ):
                boilerplate_occurrences += 1

            key = (
                final_type,
                normalized_value,
            )

            if key not in groups:
                groups[
                    key
                ] = {
                    "entity_id": (
                        build_entity_id(
                            final_type,
                            normalized_value,
                        )
                    ),
                    "entity_type": (
                        final_type
                    ),
                    "normalized_value": (
                        normalized_value
                    ),
                    "surface_forms": Counter(),
                    "documents": set(),
                    "sha256_values": set(),
                    "occurrences": [],
                }

            group = groups[
                key
            ]

            group[
                "surface_forms"
            ][value.strip()] += 1

            relative_path = record.get(
                "relative_path"
            )

            if isinstance(
                relative_path,
                str,
            ):
                group[
                    "documents"
                ].add(
                    relative_path
                )

            sha256 = record.get(
                "sha256"
            )

            if isinstance(
                sha256,
                str,
            ):
                group[
                    "sha256_values"
                ].add(
                    sha256
                )

            occurrence = (
                build_occurrence(
                    entity,
                    record,
                )
            )

            group[
                "occurrences"
            ].append(
                occurrence
            )

    final_entities = []

    type_counts = Counter()

    relationship_entity_count = 0

    for group in groups.values():
        surface_forms = group[
            "surface_forms"
        ]

        canonical_value = (
            surface_forms.most_common(
                1
            )[0][0]
        )

        occurrences = group[
            "occurrences"
        ]

        relationship_count = sum(
            1
            for occurrence in occurrences
            if occurrence.get(
                "usable_for_relationships"
            )
        )

        boilerplate_count = sum(
            1
            for occurrence in occurrences
            if occurrence.get(
                "is_boilerplate"
            )
        )

        if relationship_count:
            relationship_entity_count += 1

        entity_type = group[
            "entity_type"
        ]

        type_counts[
            entity_type
        ] += 1

        final_entities.append(
            {
                "entity_id": (
                    group[
                        "entity_id"
                    ]
                ),
                "canonical_value": (
                    canonical_value
                ),
                "normalized_value": (
                    group[
                        "normalized_value"
                    ]
                ),
                "entity_type": (
                    entity_type
                ),
                "occurrence_count": (
                    len(
                        occurrences
                    )
                ),
                "relationship_usable_occurrence_count": (
                    relationship_count
                ),
                "boilerplate_occurrence_count": (
                    boilerplate_count
                ),
                "relationship_usable": (
                    relationship_count > 0
                ),
                "document_count": (
                    len(
                        group[
                            "documents"
                        ]
                    )
                ),
                "documents": sorted(
                    group[
                        "documents"
                    ]
                ),
                "sha256_values": sorted(
                    group[
                        "sha256_values"
                    ]
                ),
                "surface_forms": dict(
                    surface_forms.most_common()
                ),
                "occurrences": (
                    occurrences
                ),
            }
        )

    final_entities.sort(
        key=lambda entity: (
            -entity[
                "occurrence_count"
            ],
            entity[
                "entity_type"
            ],
            entity[
                "canonical_value"
            ].casefold(),
        )
    )

    return {
        "document_count": (
            len(
                records
            )
        ),
        "searchable_occurrence_count": (
            searchable_occurrences
        ),
        "relationship_occurrence_count": (
            relationship_occurrences
        ),
        "boilerplate_occurrence_count": (
            boilerplate_occurrences
        ),
        "unique_entity_count": (
            len(
                final_entities
            )
        ),
        "relationship_entity_count": (
            relationship_entity_count
        ),
        "unique_entity_types": dict(
            sorted(
                type_counts.items()
            )
        ),
        "entities": (
            final_entities
        ),
    }


def save_entity_store(
    store: dict[str, object],
    output_path: Path,
) -> None:
    """Save the consolidated entity store."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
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
    """Print entity-store statistics."""

    print(
        "\nENTITY STORE SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        f"Documents: "
        f"{store['document_count']}"
    )

    print(
        f"Searchable occurrences: "
        f"{store['searchable_occurrence_count']}"
    )

    print(
        f"Relationship-safe occurrences: "
        f"{store['relationship_occurrence_count']}"
    )

    print(
        f"Boilerplate occurrences: "
        f"{store['boilerplate_occurrence_count']}"
    )

    print(
        f"Unique entities: "
        f"{store['unique_entity_count']}"
    )

    print(
        f"Unique relationship-safe entities: "
        f"{store['relationship_entity_count']}"
    )

    print(
        "\nUnique entities by type:"
    )

    for entity_type, count in (
        store[
            "unique_entity_types"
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
            "Build a consolidated "
            "forensic entity store."
        )
    )

    parser.add_argument(
        "--validated-directory",
        type=Path,
        default=(
            DEFAULT_VALIDATED_DIRECTORY
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            DEFAULT_STORE_PATH
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Build the forensic entity store."""

    args = parse_arguments()

    print(
        "Loading validated "
        "entity records..."
    )

    records = (
        load_validated_records(
            args.validated_directory
        )
    )

    print(
        f"Validated records loaded: "
        f"{len(records)}"
    )

    store = build_entity_store(
        records
    )

    save_entity_store(
        store,
        args.output,
    )

    print_summary(
        store
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()