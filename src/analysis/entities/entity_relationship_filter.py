"""Filter low-value entities from relationship analysis without deleting evidence."""

import argparse
import copy
import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_OUTPUT_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_relationship_ready.json"
)


def load_store(
    path: Path,
) -> dict[str, object]:
    """Load disambiguated entity store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def normalize_key(
    value: str,
) -> str:
    """Normalize an entity value for rule matching."""

    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(
                value or ""
            ).casefold(),
        ).split()
    )


def get_exclusion_reason(
    entity: dict[str, object],
) -> str | None:
    """Return relationship-exclusion reason when appropriate."""

    value_key = normalize_key(
        entity.get(
            "canonical_value",
            ""
        )
    )

    # Standalone honorific extracted as an entity.
    if value_key == "mr":
        return (
            "STANDALONE_TITLE_NOISE"
        )

    # Repeated transcript-provider metadata.
    if value_key == "laws reporting inc":
        return (
            "TRANSCRIPT_PROVIDER_BOILERPLATE"
        )

    return None


def build_relationship_ready_store(
    source_store: dict[str, object],
) -> dict[str, object]:
    """Create relationship-ready store without deleting occurrences."""

    store = copy.deepcopy(
        source_store
    )

    source_occurrences = 0
    output_occurrences = 0

    source_relationship_safe = 0
    output_relationship_safe = 0

    newly_excluded = 0

    exclusion_counts = Counter()

    affected_entities = set()

    for entity in store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        reason = get_exclusion_reason(
            entity
        )

        occurrences = entity.get(
            "occurrences",
            []
        )

        if not isinstance(
            occurrences,
            list,
        ):
            continue

        relationship_safe_count = 0
        boilerplate_count = 0

        for occurrence in occurrences:

            if not isinstance(
                occurrence,
                dict,
            ):
                continue

            source_occurrences += 1

            was_relationship_safe = bool(
                occurrence.get(
                    "usable_for_relationships"
                )
            )

            if was_relationship_safe:
                source_relationship_safe += 1

            if (
                reason is not None
                and was_relationship_safe
            ):
                occurrence[
                    "usable_for_relationships"
                ] = False

                occurrence[
                    "relationship_excluded_reason"
                ] = reason

                newly_excluded += 1

                exclusion_counts[
                    reason
                ] += 1

                affected_entities.add(
                    entity.get(
                        "entity_id"
                    )
                )

                if (
                    reason
                    == "TRANSCRIPT_PROVIDER_BOILERPLATE"
                ):
                    occurrence[
                        "is_boilerplate"
                    ] = True

            output_occurrences += 1

            if occurrence.get(
                "usable_for_relationships"
            ):
                output_relationship_safe += 1
                relationship_safe_count += 1

            if occurrence.get(
                "is_boilerplate"
            ):
                boilerplate_count += 1

        entity[
            "relationship_usable_occurrence_count"
        ] = relationship_safe_count

        entity[
            "boilerplate_occurrence_count"
        ] = boilerplate_count

        entity[
            "relationship_usable"
        ] = (
            relationship_safe_count > 0
        )

        if reason is not None:
            entity[
                "relationship_filter_reason"
            ] = reason

    relationship_safe_unique = sum(
        1
        for entity in store.get(
            "entities",
            []
        )
        if isinstance(
            entity,
            dict,
        )
        and entity.get(
            "relationship_usable_occurrence_count",
            0,
        ) > 0
    )

    occurrence_integrity = (
        source_occurrences
        == output_occurrences
    )

    reconciliation_ok = (
        source_relationship_safe
        == (
            output_relationship_safe
            + newly_excluded
        )
    )

    store[
        "searchable_occurrence_count"
    ] = output_occurrences

    store[
        "relationship_safe_occurrence_count"
    ] = output_relationship_safe

    store[
        "relationship_safe_unique_entity_count"
    ] = relationship_safe_unique

    store[
        "relationship_filter_summary"
    ] = {
        "source_occurrence_count": (
            source_occurrences
        ),
        "output_occurrence_count": (
            output_occurrences
        ),
        "source_relationship_safe_count": (
            source_relationship_safe
        ),
        "output_relationship_safe_count": (
            output_relationship_safe
        ),
        "newly_excluded_occurrences": (
            newly_excluded
        ),
        "affected_entities": (
            len(
                affected_entities
            )
        ),
        "occurrence_integrity": (
            occurrence_integrity
        ),
        "relationship_reconciliation": (
            reconciliation_ok
        ),
        "exclusion_counts": dict(
            sorted(
                exclusion_counts.items()
            )
        ),
    }

    return store


def save_store(
    store: dict[str, object],
    path: Path,
) -> None:
    """Save relationship-ready entity store."""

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
    """Print filtering summary."""

    summary = store[
        "relationship_filter_summary"
    ]

    print(
        "\nRELATIONSHIP QUALITY FILTER SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Input occurrences:",
        summary[
            "source_occurrence_count"
        ],
    )

    print(
        "Output occurrences:",
        summary[
            "output_occurrence_count"
        ],
    )

    print(
        "Input relationship-safe occurrences:",
        summary[
            "source_relationship_safe_count"
        ],
    )

    print(
        "Output relationship-safe occurrences:",
        summary[
            "output_relationship_safe_count"
        ],
    )

    print(
        "Newly excluded occurrences:",
        summary[
            "newly_excluded_occurrences"
        ],
    )

    print(
        "Affected entities:",
        summary[
            "affected_entities"
        ],
    )

    print(
        "Occurrence integrity:",
        (
            "PASS"
            if summary[
                "occurrence_integrity"
            ]
            else "FAIL"
        ),
    )

    print(
        "Relationship reconciliation:",
        (
            "PASS"
            if summary[
                "relationship_reconciliation"
            ]
            else "FAIL"
        ),
    )

    print(
        "\nExclusion reasons:"
    )

    for reason, count in (
        summary[
            "exclusion_counts"
        ].items()
    ):
        print(
            f"  {reason}: {count}"
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Exclude audited low-value entities "
            "from relationship analysis while "
            "preserving all evidence occurrences."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=(
            DEFAULT_INPUT_STORE
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            DEFAULT_OUTPUT_STORE
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Run relationship-quality filtering."""

    args = parse_arguments()

    print(
        "Loading disambiguated entity store..."
    )

    source_store = load_store(
        args.input
    )

    print(
        "Applying relationship-quality filters..."
    )

    output_store = (
        build_relationship_ready_store(
            source_store
        )
    )

    save_store(
        output_store,
        args.output,
    )

    print_summary(
        output_store
    )

    print(
        f"\nOutput: {args.output}"
    )


if __name__ == "__main__":
    main()