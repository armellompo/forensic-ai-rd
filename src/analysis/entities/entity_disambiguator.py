"""Context-aware disambiguation of normalized forensic entities."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .entity_rule_engine import apply_entity_rules


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_normalized.json"
)

DEFAULT_OUTPUT_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)


def load_store(
    path: Path,
) -> dict[str, object]:
    """Load normalized entity store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def normalize_value(
    value: str,
) -> str:
    """Normalize a value for entity grouping."""

    value = " ".join(
        str(
            value or ""
        ).split()
    )

    return (
        value.strip()
        .strip(".,;:()[]{}")
        .casefold()
    )


def comparison_key(
    value: str,
) -> str:
    """Build punctuation-insensitive comparison key."""

    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(
                value or ""
            ).casefold(),
        ).split()
    )


def normalize_context(
    value: str,
) -> str:
    """Normalize evidence context for rule matching."""

    return " ".join(
        str(
            value or ""
        )
        .casefold()
        .split()
    )


def build_entity_id(
    canonical_value: str,
    entity_type: str,
) -> str:
    """Create stable entity ID."""

    value = (
        entity_type
        + "|"
        + normalize_value(
            canonical_value
        )
    )

    digest = hashlib.sha256(
        value.encode(
            "utf-8"
        )
    ).hexdigest()[:16]

    return (
        "disambiguated_entity_"
        + digest
    )


def occurrence_surface(
    entity: dict[str, object],
    occurrence: dict[str, object],
) -> str:
    """Get best available original surface form."""

    possible_keys = [
        "value",
        "text",
        "surface_form",
        "entity_value",
        "matched_text",
    ]

    for key in possible_keys:
        value = occurrence.get(
            key
        )

        if isinstance(
            value,
            str,
        ) and value.strip():
            return value.strip()

    return str(
        entity.get(
            "canonical_value",
            ""
        )
    ).strip()


def disambiguate_occurrence(
    entity: dict[str, object],
    occurrence: dict[str, object],
) -> dict[str, object]:
    """Determine the best entity interpretation for one occurrence."""

    return apply_entity_rules(
        entity,
        occurrence,
    )

def build_disambiguated_store(
    source_store: dict[str, object],
) -> dict[str, object]:
    """Apply occurrence-level disambiguation and regroup entities."""

    groups = {}

    rule_counts = Counter()
    rule_scope_counts = Counter()
    rule_kind_counts = Counter()
    rule_set_counts = Counter()

    source_occurrence_count = 0
    output_occurrence_count = 0

    source_relationship_safe_count = 0
    output_relationship_safe_count = 0

    changed_occurrence_count = 0

    changed_type_count = 0
    changed_canonical_count = 0

    source_entity_count = len(
        source_store.get(
            "entities",
            []
        )
    )

    for entity in source_store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        source_entity_id = entity.get(
            "entity_id"
        )

        source_type = str(
            entity.get(
                "entity_type",
                ""
            )
        )

        source_canonical = str(
            entity.get(
                "canonical_value",
                ""
            )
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

        for occurrence in occurrences:
            if not isinstance(
                occurrence,
                dict,
            ):
                continue

            source_occurrence_count += 1

            if occurrence.get(
                "usable_for_relationships"
            ):
                source_relationship_safe_count += 1

            decision = (
                disambiguate_occurrence(
                    entity,
                    occurrence,
                )
            )

            rule_counts[
                decision[
                    "rule"
                ]
            ] += 1

            if decision[
                "rule"
            ] != "UNCHANGED":
                rule_scope = decision.get(
                    "rule_scope"
                )

                rule_kind = decision.get(
                    "rule_kind"
                )

                rule_set = decision.get(
                    "rule_set"
                )

                if rule_scope:
                    rule_scope_counts[
                        str(
                            rule_scope
                        )
                    ] += 1

                if rule_kind:
                    rule_kind_counts[
                        str(
                            rule_kind
                        )
                    ] += 1

                if rule_set:
                    rule_set_counts[
                        str(
                            rule_set
                        )
                    ] += 1

            if decision[
                "changed"
            ]:
                changed_occurrence_count += 1

            if (
                decision[
                    "entity_type"
                ]
                != source_type
            ):
                changed_type_count += 1

            if (
                decision[
                    "canonical_value"
                ]
                != source_canonical
            ):
                changed_canonical_count += 1

            canonical = str(
                decision[
                    "canonical_value"
                ]
            )

            final_type = str(
                decision[
                    "entity_type"
                ]
            )

            normalized = normalize_value(
                canonical
            )

            group_key = (
                final_type,
                normalized,
            )

            if group_key not in groups:
                groups[
                    group_key
                ] = {
                    "entity_id": (
                        build_entity_id(
                            canonical,
                            final_type,
                        )
                    ),
                    "canonical_value": (
                        canonical
                    ),
                    "normalized_value": (
                        normalized
                    ),
                    "entity_type": (
                        final_type
                    ),
                    "surface_forms": (
                        Counter()
                    ),
                    "source_entity_ids": (
                        set()
                    ),
                    "disambiguation_rules": (
                        Counter()
                    ),
                    "documents": set(),
                    "sha256_values": set(),
                    "occurrences": [],
                }

            group = groups[
                group_key
            ]

            if source_entity_id:
                group[
                    "source_entity_ids"
                ].add(
                    source_entity_id
                )

            group[
                "disambiguation_rules"
            ][
                decision[
                    "rule"
                ]
            ] += 1

            surface = occurrence_surface(
                entity,
                occurrence,
            )

            if surface:
                group[
                    "surface_forms"
                ][
                    surface
                ] += 1

            relative_path = occurrence.get(
                "relative_path"
            )

            if relative_path:
                group[
                    "documents"
                ].add(
                    relative_path
                )

            sha256 = occurrence.get(
                "sha256"
            )

            if sha256:
                group[
                    "sha256_values"
                ].add(
                    sha256
                )

            new_occurrence = dict(
                occurrence
            )

            new_occurrence[
                "source_entity_id_before_disambiguation"
            ] = (
                source_entity_id
            )

            new_occurrence[
                "source_canonical_before_disambiguation"
            ] = (
                source_canonical
            )

            new_occurrence[
                "source_type_before_disambiguation"
            ] = (
                source_type
            )

            new_occurrence[
                "disambiguation_rule"
            ] = (
                decision[
                    "rule"
                ]
            )

            new_occurrence[
                "disambiguation_changed"
            ] = (
                decision[
                    "changed"
                ]
            )

            new_occurrence[
                "disambiguation_provenance"
            ] = {
                "rule_id": decision[
                    "rule"
                ],
                "rule_set": decision.get(
                    "rule_set"
                ),
                "scope": decision.get(
                    "rule_scope"
                ),
                "kind": decision.get(
                    "rule_kind"
                ),
                "reason": decision.get(
                    "rule_reason"
                ),
                "confidence": decision.get(
                    "rule_confidence"
                ),
                "engine_version": decision.get(
                    "rule_engine_version"
                ),
                "changed": decision[
                    "changed"
                ],
            }

            group[
                "occurrences"
            ].append(
                new_occurrence
            )

            output_occurrence_count += 1

            if new_occurrence.get(
                "usable_for_relationships"
            ):
                output_relationship_safe_count += 1

    entities = []

    for group in groups.values():
        occurrences = group[
            "occurrences"
        ]

        relationship_safe_count = sum(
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

        entity = {
            "entity_id": (
                group[
                    "entity_id"
                ]
            ),
            "canonical_value": (
                group[
                    "canonical_value"
                ]
            ),
            "normalized_value": (
                group[
                    "normalized_value"
                ]
            ),
            "entity_type": (
                group[
                    "entity_type"
                ]
            ),
            "occurrence_count": (
                len(
                    occurrences
                )
            ),
            "relationship_usable_occurrence_count": (
                relationship_safe_count
            ),
            "boilerplate_occurrence_count": (
                boilerplate_count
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
                group[
                    "surface_forms"
                ]
            ),
            "source_entity_ids": sorted(
                group[
                    "source_entity_ids"
                ]
            ),
            "disambiguation_rules": dict(
                group[
                    "disambiguation_rules"
                ]
            ),
            "occurrences": (
                occurrences
            ),
        }

        entities.append(
            entity
        )

    entities.sort(
        key=lambda entity: (
            entity[
                "entity_type"
            ],
            entity[
                "canonical_value"
            ].casefold(),
        )
    )

    relationship_safe_unique_count = sum(
        1
        for entity in entities
        if entity[
            "relationship_usable_occurrence_count"
        ]
        > 0
    )

    integrity_ok = (
        source_occurrence_count
        == output_occurrence_count
        and source_relationship_safe_count
        == output_relationship_safe_count
    )

    result = dict(
        source_store
    )

    result[
        "source_normalized_unique_entity_count"
    ] = (
        source_entity_count
    )

    result[
        "normalized_unique_entity_count"
    ] = (
        len(
            entities
        )
    )

    result[
        "disambiguated_unique_entity_count"
    ] = (
        len(
            entities
        )
    )

    result[
        "relationship_safe_unique_entity_count"
    ] = (
        relationship_safe_unique_count
    )

    result[
        "searchable_occurrence_count"
    ] = (
        output_occurrence_count
    )

    result[
        "relationship_safe_occurrence_count"
    ] = (
        output_relationship_safe_count
    )

    result[
        "disambiguation_summary"
    ] = {
        "source_entity_count": (
            source_entity_count
        ),
        "output_entity_count": (
            len(
                entities
            )
        ),
        "source_occurrence_count": (
            source_occurrence_count
        ),
        "output_occurrence_count": (
            output_occurrence_count
        ),
        "source_relationship_safe_count": (
            source_relationship_safe_count
        ),
        "output_relationship_safe_count": (
            output_relationship_safe_count
        ),
        "changed_occurrence_count": (
            changed_occurrence_count
        ),
        "changed_type_count": (
            changed_type_count
        ),
        "changed_canonical_count": (
            changed_canonical_count
        ),
        "integrity_ok": (
            integrity_ok
        ),
        "rule_counts": dict(
            sorted(
                rule_counts.items()
            )
        ),
        "deterministic_rule_match_count": (
            source_occurrence_count
            - rule_counts.get(
                "UNCHANGED",
                0,
            )
        ),
        "rule_scope_counts": dict(
            sorted(
                rule_scope_counts.items()
            )
        ),
        "rule_kind_counts": dict(
            sorted(
                rule_kind_counts.items()
            )
        ),
        "rule_set_counts": dict(
            sorted(
                rule_set_counts.items()
            )
        ),
    }

    result[
        "entities"
    ] = (
        entities
    )

    return result


def save_store(
    store: dict[str, object],
    path: Path,
) -> None:
    """Save disambiguated entity store."""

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
    """Print disambiguation summary."""

    summary = store[
        "disambiguation_summary"
    ]

    print(
        "\nENTITY DISAMBIGUATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Input entities:",
        summary[
            "source_entity_count"
        ],
    )

    print(
        "Output entities:",
        summary[
            "output_entity_count"
        ],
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
        "Changed occurrences:",
        summary[
            "changed_occurrence_count"
        ],
    )

    print(
        "Type corrections:",
        summary[
            "changed_type_count"
        ],
    )

    print(
        "Canonical-value corrections:",
        summary[
            "changed_canonical_count"
        ],
    )

    print(
        "Integrity check:",
        (
            "PASS"
            if summary[
                "integrity_ok"
            ]
            else "FAIL"
        ),
    )

    print(
        "\nDisambiguation rules:"
    )

    for rule, count in (
        summary[
            "rule_counts"
        ].items()
    ):
        print(
            f"  {rule}: {count}"
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Apply context-aware entity "
            "disambiguation."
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
    """Run entity disambiguation."""

    args = parse_arguments()

    print(
        "Loading normalized entity store..."
    )

    source_store = load_store(
        args.input
    )

    print(
        "Applying occurrence-level "
        "entity disambiguation..."
    )

    output_store = (
        build_disambiguated_store(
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
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()