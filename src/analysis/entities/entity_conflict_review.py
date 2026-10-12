"""Review cross-type entity conflicts with evidence contexts."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "entity_conflict_review.json"
)


def load_json(
    path: Path,
) -> dict[str, object]:
    """Load JSON file."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def normalize_text(
    value: str,
) -> str:
    """Normalize text for comparison."""

    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(
                value or ""
            ).casefold(),
        ).split()
    )


def get_occurrence_context(
    occurrence: dict[str, object],
) -> str:
    """Get the best available evidence text."""

    for key in (
        "sentence_text",
        "context",
        "text",
    ):
        value = occurrence.get(
            key
        )

        if isinstance(
            value,
            str,
        ) and value.strip():
            return value.strip()

    return ""


def build_conflict_groups(
    store: dict[str, object],
) -> dict[
    str,
    list[dict[str, object]]
]:
    """Group entities with the same normalized value."""

    groups = defaultdict(
        list
    )

    for entity in store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        canonical = str(
            entity.get(
                "canonical_value",
                ""
            )
        )

        normalized = normalize_text(
            canonical
        )

        if not normalized:
            continue

        groups[
            normalized
        ].append(
            entity
        )

    return groups


def classify_conflict(
    dominant_ratio: float,
    dominant_count: int,
    competing_type_count: int,
) -> str:
    """Assign review priority without making corrections."""

    if (
        dominant_count >= 10
        and dominant_ratio >= 0.95
    ):
        return "STRONG_DOMINANT_TYPE"

    if (
        dominant_count >= 10
        and dominant_ratio >= 0.80
    ):
        return "DOMINANT_TYPE"

    if (
        competing_type_count >= 4
    ):
        return "HIGH_AMBIGUITY"

    return "REVIEW"


def build_conflict_review(
    store: dict[str, object],
    examples_per_type: int,
) -> dict[str, object]:
    """Build evidence-backed conflict review."""

    groups = build_conflict_groups(
        store
    )

    conflicts = []

    for normalized_value, entities in groups.items():

        entity_types = {
            str(
                entity.get(
                    "entity_type",
                    ""
                )
            )
            for entity in entities
        }

        if len(
            entity_types
        ) <= 1:
            continue

        type_groups = defaultdict(
            list
        )

        for entity in entities:
            entity_type = str(
                entity.get(
                    "entity_type",
                    ""
                )
            )

            type_groups[
                entity_type
            ].append(
                entity
            )

        type_summaries = []

        total_occurrences = 0

        for entity_type, type_entities in type_groups.items():

            type_occurrence_count = sum(
                int(
                    entity.get(
                        "occurrence_count",
                        0,
                    )
                    or 0
                )
                for entity in type_entities
            )

            total_occurrences += (
                type_occurrence_count
            )

            documents = set()

            examples = []

            seen_examples = set()

            for entity in type_entities:

                for document in entity.get(
                    "documents",
                    []
                ):
                    documents.add(
                        document
                    )

                for occurrence in entity.get(
                    "occurrences",
                    []
                ):
                    if not isinstance(
                        occurrence,
                        dict,
                    ):
                        continue

                    context = (
                        get_occurrence_context(
                            occurrence
                        )
                    )

                    if not context:
                        continue

                    example_key = (
                        occurrence.get(
                            "relative_path"
                        ),
                        occurrence.get(
                            "location_label"
                        ),
                        context,
                    )

                    if example_key in seen_examples:
                        continue

                    seen_examples.add(
                        example_key
                    )

                    examples.append(
                        {
                            "canonical_value": (
                                entity.get(
                                    "canonical_value"
                                )
                            ),
                            "entity_id": (
                                entity.get(
                                    "entity_id"
                                )
                            ),
                            "source": (
                                occurrence.get(
                                    "relative_path"
                                )
                            ),
                            "location": (
                                occurrence.get(
                                    "location_label"
                                )
                            ),
                            "sha256": (
                                occurrence.get(
                                    "sha256"
                                )
                            ),
                            "context": (
                                context
                            ),
                        }
                    )

                    if (
                        len(
                            examples
                        )
                        >= examples_per_type
                    ):
                        break

                if (
                    len(
                        examples
                    )
                    >= examples_per_type
                ):
                    break

            type_summaries.append(
                {
                    "entity_type": (
                        entity_type
                    ),
                    "occurrence_count": (
                        type_occurrence_count
                    ),
                    "document_count": (
                        len(
                            documents
                        )
                    ),
                    "entity_count": (
                        len(
                            type_entities
                        )
                    ),
                    "canonical_values": sorted(
                        {
                            str(
                                entity.get(
                                    "canonical_value",
                                    ""
                                )
                            )
                            for entity in type_entities
                        }
                    ),
                    "examples": examples,
                }
            )

        type_summaries.sort(
            key=lambda item: (
                -item[
                    "occurrence_count"
                ],
                item[
                    "entity_type"
                ],
            )
        )

        dominant = (
            type_summaries[
                0
            ]
        )

        dominant_count = (
            dominant[
                "occurrence_count"
            ]
        )

        dominant_ratio = (
            dominant_count
            / total_occurrences
            if total_occurrences
            else 0.0
        )

        second_count = (
            type_summaries[
                1
            ][
                "occurrence_count"
            ]
            if len(
                type_summaries
            ) > 1
            else 0
        )

        classification = (
            classify_conflict(
                dominant_ratio,
                dominant_count,
                len(
                    type_summaries
                ),
            )
        )

        conflicts.append(
            {
                "normalized_value": (
                    normalized_value
                ),
                "total_occurrences": (
                    total_occurrences
                ),
                "type_count": (
                    len(
                        type_summaries
                    )
                ),
                "dominant_type": (
                    dominant[
                        "entity_type"
                    ]
                ),
                "dominant_occurrences": (
                    dominant_count
                ),
                "second_occurrences": (
                    second_count
                ),
                "dominant_ratio": round(
                    dominant_ratio,
                    4,
                ),
                "classification": (
                    classification
                ),
                "types": (
                    type_summaries
                ),
            }
        )

    priority_order = {
        "STRONG_DOMINANT_TYPE": 0,
        "DOMINANT_TYPE": 1,
        "HIGH_AMBIGUITY": 2,
        "REVIEW": 3,
    }

    conflicts.sort(
        key=lambda conflict: (
            priority_order.get(
                conflict[
                    "classification"
                ],
                9,
            ),
            -conflict[
                "total_occurrences"
            ],
            -conflict[
                "dominant_ratio"
            ],
            conflict[
                "normalized_value"
            ],
        )
    )

    classification_counts = (
        defaultdict(
            int
        )
    )

    for conflict in conflicts:
        classification_counts[
            conflict[
                "classification"
            ]
        ] += 1

    return {
        "conflict_count": (
            len(
                conflicts
            )
        ),
        "classification_counts": dict(
            sorted(
                classification_counts.items()
            )
        ),
        "examples_per_type": (
            examples_per_type
        ),
        "conflicts": (
            conflicts
        ),
    }


def save_review(
    review: dict[str, object],
    path: Path,
) -> None:
    """Save conflict review."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            review,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def print_summary(
    review: dict[str, object],
    limit: int,
) -> None:
    """Print ranked conflict review."""

    print(
        "\nENTITY CONFLICT REVIEW"
    )

    print(
        "=" * 80
    )

    print(
        "Cross-type conflicts:",
        review[
            "conflict_count"
        ],
    )

    print(
        "\nClassifications:"
    )

    for classification, count in (
        review[
            "classification_counts"
        ].items()
    ):
        print(
            f"  {classification}: "
            f"{count}"
        )

    print(
        "\nTOP CONFLICTS"
    )

    print(
        "=" * 80
    )

    for number, conflict in enumerate(
        review[
            "conflicts"
        ][:limit],
        start=1,
    ):
        print()

        print(
            f"[{number}] "
            f"{conflict['normalized_value']}"
        )

        print(
            "-" * 80
        )

        print(
            "Classification:",
            conflict[
                "classification"
            ],
        )

        print(
            "Total occurrences:",
            conflict[
                "total_occurrences"
            ],
        )

        print(
            "Competing types:",
            conflict[
                "type_count"
            ],
        )

        print(
            "Dominant type:",
            conflict[
                "dominant_type"
            ],
        )

        print(
            "Dominant occurrences:",
            conflict[
                "dominant_occurrences"
            ],
        )

        print(
            "Second-place occurrences:",
            conflict[
                "second_occurrences"
            ],
        )

        print(
            "Dominant ratio:",
            f"{conflict['dominant_ratio']:.1%}",
        )

        for type_info in conflict[
            "types"
        ]:
            print()

            print(
                " ",
                type_info[
                    "entity_type"
                ],
                "| occurrences:",
                type_info[
                    "occurrence_count"
                ],
                "| documents:",
                type_info[
                    "document_count"
                ],
            )

            print(
                "  Canonical values:",
                ", ".join(
                    type_info[
                        "canonical_values"
                    ]
                ),
            )

            for example in type_info[
                "examples"
            ]:
                print()

                print(
                    "    Source:",
                    example[
                        "source"
                    ],
                )

                print(
                    "    Location:",
                    example[
                        "location"
                    ],
                )

                print(
                    "    Context:",
                    example[
                        "context"
                    ],
                )


def parse_arguments() -> argparse.Namespace:
    """Parse arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Review cross-type forensic "
            "entity conflicts."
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
        "--output",
        type=Path,
        default=(
            DEFAULT_OUTPUT
        ),
    )

    parser.add_argument(
        "--examples-per-type",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=25,
    )

    return parser.parse_args()


def main() -> None:
    """Run conflict review."""

    args = parse_arguments()

    print(
        "Loading disambiguated entity store..."
    )

    store = load_json(
        args.entity_store
    )

    print(
        "Analyzing cross-type conflicts..."
    )

    review = build_conflict_review(
        store,
        max(
            1,
            args.examples_per_type,
        ),
    )

    save_review(
        review,
        args.output,
    )

    print_summary(
        review,
        max(
            1,
            args.limit,
        ),
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()