"""Normalize, clean, and conservatively merge forensic entities."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.analysis.entities.entity_validator import (
    normalize_value,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_STORE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store.json"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_normalized.json"
)


# Strong domain-specific corrections that we can
# reasonably make from the evidence and testing.
DOMAIN_RULES = {
    "zetx, inc": {
        "canonical_value": "ZetX, Inc.",
        "entity_type": "ORGANIZATION",
    },

    "zetx trax": {
        "canonical_value": "ZetX Trax",
        "entity_type": "FORENSIC_SOFTWARE",
    },

    "the zetx trax investigative suite": {
        "canonical_value": "ZetX Trax",
        "entity_type": "FORENSIC_SOFTWARE",
    },

    "zetx trax investigative suite": {
        "canonical_value": "ZetX Trax",
        "entity_type": "FORENSIC_SOFTWARE",
    },
}


DOMAIN_PATTERN = re.compile(
    r"^(?:https?://)?"
    r"(?:www\.)?"
    r"[a-z0-9]"
    r"[a-z0-9.-]*"
    r"\."
    r"(?:com|org|net|edu|gov|mil|io|co|us)"
    r"(?:/.*)?$",
    re.IGNORECASE,
)


def load_store(
    path: Path,
) -> dict[str, object]:
    """Load the entity store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def build_entity_id(
    entity_type: str,
    normalized_value: str,
) -> str:
    """Create a stable normalized entity ID."""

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
        "normalized_entity_"
        + digest[:16]
    )


def clean_display_value(
    value: str,
) -> str:
    """Clean whitespace without changing evidence meaning."""

    return " ".join(
        value.split()
    ).strip()


def looks_like_domain(
    value: str,
) -> bool:
    """Return True when a value resembles a web domain."""

    cleaned = clean_display_value(
        value
    )

    return bool(
        DOMAIN_PATTERN.match(
            cleaned
        )
    )


def looks_like_person_header_noise(
    value: str,
    entity_type: str,
) -> bool:
    """Detect obvious page/header text misclassified as a person."""

    if entity_type != "PERSON":
        return False

    normalized = normalize_value(
        value
    )

    words = normalized.split()

    if len(words) < 5:
        return False

    header_terms = {
        "page",
        "questions",
        "consideration",
        "presentation",
        "testimony",
    }

    matches = sum(
        1
        for word in words
        if word in header_terms
    )

    return matches >= 2


def looks_like_fragment_noise(
    value: str,
) -> bool:
    """Detect obvious OCR or transcript fragments."""

    cleaned = clean_display_value(
        value
    )

    normalized = normalize_value(
        cleaned
    )

    if not normalized:
        return True

    lowered = cleaned.casefold()

    if lowered.startswith(
        "q. "
    ):
        return True

    if lowered.startswith(
        "a. "
    ):
        return True

    if normalized == "data zetx":
        return True

    if (
        normalized.startswith(
            "the zetx"
        )
        and cleaned.rstrip().endswith(
            "'"
        )
    ):
        return True

    return False


def normalize_entity(
    entity: dict[str, object],
) -> dict[str, object]:
    """Determine the normalized identity of one stored entity."""

    canonical_value = str(
        entity.get(
            "canonical_value",
            "",
        )
    )

    source_type = str(
        entity.get(
            "entity_type",
            "",
        )
    )

    cleaned_value = clean_display_value(
        canonical_value
    )

    normalized = normalize_value(
        cleaned_value
    )

    decision = {
        "action": "keep",
        "canonical_value": cleaned_value,
        "entity_type": source_type,
        "rule": "original_entity",
        "reason": (
            "No strong normalization "
            "correction was required."
        ),
    }

    if not normalized:
        decision[
            "action"
        ] = "reject"

        decision[
            "rule"
        ] = "empty_value"

        decision[
            "reason"
        ] = (
            "Entity has no usable "
            "normalized value."
        )

        return decision

    # ----------------------------------------
    # Known domain rules
    # ----------------------------------------

    domain_rule = DOMAIN_RULES.get(
        normalized
    )

    if domain_rule:
        new_value = domain_rule[
            "canonical_value"
        ]

        new_type = domain_rule[
            "entity_type"
        ]

        if (
            new_value != cleaned_value
            or new_type != source_type
        ):
            decision[
                "action"
            ] = "correct"

        decision[
            "canonical_value"
        ] = new_value

        decision[
            "entity_type"
        ] = new_type

        decision[
            "rule"
        ] = "domain_rule"

        decision[
            "reason"
        ] = (
            "Matched a conservative "
            "forensic-domain normalization rule."
        )

        return decision

    # ----------------------------------------
    # Web domains misclassified as something
    # else
    # ----------------------------------------

    if (
        source_type != "URL"
        and looks_like_domain(
            cleaned_value
        )
    ):
        decision[
            "action"
        ] = "correct"

        decision[
            "entity_type"
        ] = "URL"

        decision[
            "rule"
        ] = "domain_detection"

        decision[
            "reason"
        ] = (
            "Value resembles a web domain "
            "rather than the original entity type."
        )

        return decision

    # ----------------------------------------
    # Obvious person/header noise
    # ----------------------------------------

    if looks_like_person_header_noise(
        cleaned_value,
        source_type,
    ):
        decision[
            "action"
        ] = "reject"

        decision[
            "rule"
        ] = "person_header_noise"

        decision[
            "reason"
        ] = (
            "Long page/header text was "
            "misclassified as a person."
        )

        return decision

    # ----------------------------------------
    # Obvious transcript/OCR fragments
    # ----------------------------------------

    if looks_like_fragment_noise(
        canonical_value
    ):
        decision[
            "action"
        ] = "reject"

        decision[
            "rule"
        ] = "fragment_noise"

        decision[
            "reason"
        ] = (
            "Entity appears to be an OCR "
            "or transcript fragment."
        )

        return decision

    return decision


def occurrence_key(
    occurrence: dict[str, object],
) -> tuple:
    """Build a conservative duplicate-occurrence key."""

    return (
        occurrence.get(
            "relative_path"
        ),
        occurrence.get(
            "location_label"
        ),
        occurrence.get(
            "sentence_text"
        ),
        str(
            occurrence.get(
                "value",
                "",
            )
        ).strip(),
    )


def normalize_store(
    store: dict[str, object],
) -> dict[str, object]:
    """Normalize and merge entities while preserving every source occurrence."""

    groups = {}

    rejected_entities = []

    corrected_source_entities = 0
    rejected_source_entities = 0

    original_entities = store.get(
        "entities",
        []
    )

    for entity in original_entities:
        if not isinstance(
            entity,
            dict,
        ):
            continue

        decision = normalize_entity(
            entity
        )

        action = decision[
            "action"
        ]

        if action == "reject":
            rejected_source_entities += 1

            rejected_entities.append(
                {
                    "source_entity_id": (
                        entity.get(
                            "entity_id"
                        )
                    ),
                    "canonical_value": (
                        entity.get(
                            "canonical_value"
                        )
                    ),
                    "entity_type": (
                        entity.get(
                            "entity_type"
                        )
                    ),
                    "occurrence_count": (
                        entity.get(
                            "occurrence_count",
                            0,
                        )
                    ),
                    "relationship_usable_occurrence_count": (
                        entity.get(
                            "relationship_usable_occurrence_count",
                            0,
                        )
                    ),
                    "boilerplate_occurrence_count": (
                        entity.get(
                            "boilerplate_occurrence_count",
                            0,
                        )
                    ),
                    "rule": (
                        decision[
                            "rule"
                        ]
                    ),
                    "reason": (
                        decision[
                            "reason"
                        ]
                    ),
                }
            )

            continue

        if action == "correct":
            corrected_source_entities += 1

        normalized_type = str(
            decision[
                "entity_type"
            ]
        )

        canonical_value = str(
            decision[
                "canonical_value"
            ]
        )

        normalized_value = normalize_value(
            canonical_value
        )

        key = (
            normalized_type,
            normalized_value,
        )

        if key not in groups:
            groups[
                key
            ] = {
                "entity_id": (
                    build_entity_id(
                        normalized_type,
                        normalized_value,
                    )
                ),
                "canonical_value": (
                    canonical_value
                ),
                "normalized_value": (
                    normalized_value
                ),
                "entity_type": (
                    normalized_type
                ),
                "source_entity_ids": [],
                "normalization_rules": Counter(),
                "surface_forms": Counter(),
                "documents": set(),
                "sha256_values": set(),
                "occurrences": [],
            }

        group = groups[
            key
        ]

        source_entity_id = entity.get(
            "entity_id"
        )

        if isinstance(
            source_entity_id,
            str,
        ):
            group[
                "source_entity_ids"
            ].append(
                source_entity_id
            )

        group[
            "normalization_rules"
        ][
            decision[
                "rule"
            ]
        ] += 1

        surface_forms = entity.get(
            "surface_forms",
            {}
        )

        if isinstance(
            surface_forms,
            dict,
        ):
            for surface, count in (
                surface_forms.items()
            ):
                group[
                    "surface_forms"
                ][str(surface)] += int(
                    count
                )

        for document in entity.get(
            "documents",
            []
        ):
            if isinstance(
                document,
                str,
            ):
                group[
                    "documents"
                ].add(
                    document
                )

        for sha256 in entity.get(
            "sha256_values",
            []
        ):
            if isinstance(
                sha256,
                str,
            ):
                group[
                    "sha256_values"
                ].add(
                    sha256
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

            normalized_occurrence = dict(
                occurrence
            )

            normalized_occurrence[
                "source_entity_id"
            ] = source_entity_id

            normalized_occurrence[
                "source_entity_type"
            ] = entity.get(
                "entity_type"
            )

            normalized_occurrence[
                "normalized_entity_type"
            ] = normalized_type

            normalized_occurrence[
                "normalized_canonical_value"
            ] = canonical_value

            normalized_occurrence[
                "normalization_action"
            ] = action

            normalized_occurrence[
                "normalization_rule"
            ] = decision[
                "rule"
            ]

            group[
                "occurrences"
            ].append(
                normalized_occurrence
            )

    normalized_entities = []

    unique_type_counts = Counter()

    relationship_entity_count = 0

    normalized_searchable_occurrences = 0
    normalized_relationship_occurrences = 0
    normalized_boilerplate_occurrences = 0

    merged_entity_groups = 0

    for group in groups.values():
        occurrences = group[
            "occurrences"
        ]

        unique_source_ids = set(
            group[
                "source_entity_ids"
            ]
        )

        if len(
            unique_source_ids
        ) > 1:
            merged_entity_groups += 1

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

        normalized_searchable_occurrences += (
            len(
                occurrences
            )
        )

        normalized_relationship_occurrences += (
            relationship_count
        )

        normalized_boilerplate_occurrences += (
            boilerplate_count
        )

        if relationship_count:
            relationship_entity_count += 1

        entity_type = group[
            "entity_type"
        ]

        unique_type_counts[
            entity_type
        ] += 1

        normalized_entities.append(
            {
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
                    entity_type
                ),
                "source_entity_ids": sorted(
                    unique_source_ids
                ),
                "source_entity_count": (
                    len(
                        unique_source_ids
                    )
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
                    group[
                        "surface_forms"
                    ].most_common()
                ),
                "normalization_rules": dict(
                    group[
                        "normalization_rules"
                    ]
                ),
                "occurrences": (
                    occurrences
                ),
            }
        )

    normalized_entities.sort(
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

    rejected_occurrences = sum(
        int(
            entity.get(
                "occurrence_count",
                0,
            )
        )
        for entity in rejected_entities
    )

    rejected_relationship_occurrences = sum(
        int(
            entity.get(
                "relationship_usable_occurrence_count",
                0,
            )
        )
        for entity in rejected_entities
    )

    rejected_boilerplate_occurrences = sum(
        int(
            entity.get(
                "boilerplate_occurrence_count",
                0,
            )
        )
        for entity in rejected_entities
    )

    return {
        "document_count": (
            store.get(
                "document_count",
                0,
            )
        ),
        "source_unique_entity_count": (
            len(
                original_entities
            )
        ),
        "normalized_unique_entity_count": (
            len(
                normalized_entities
            )
        ),
        "normalized_relationship_entity_count": (
            relationship_entity_count
        ),
        "source_searchable_occurrence_count": (
            store.get(
                "searchable_occurrence_count",
                0,
            )
        ),
        "normalized_searchable_occurrence_count": (
            normalized_searchable_occurrences
        ),
        "normalized_relationship_occurrence_count": (
            normalized_relationship_occurrences
        ),
        "normalized_boilerplate_occurrence_count": (
            normalized_boilerplate_occurrences
        ),
        "corrected_source_entity_count": (
            corrected_source_entities
        ),
        "rejected_source_entity_count": (
            rejected_source_entities
        ),
        "rejected_occurrence_count": (
            rejected_occurrences
        ),
        "rejected_relationship_occurrence_count": (
            rejected_relationship_occurrences
        ),
        "rejected_boilerplate_occurrence_count": (
            rejected_boilerplate_occurrences
        ),
        "merged_entity_group_count": (
            merged_entity_groups
        ),
        "unique_entity_types": dict(
            sorted(
                unique_type_counts.items()
            )
        ),
        "rejected_entities": (
            rejected_entities
        ),
        "entities": (
            normalized_entities
        ),
    }
    
def save_store(
    store: dict[str, object],
    path: Path,
) -> None:
    """Save normalized entity store."""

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
    """Print normalization summary."""

    print(
        "\nENTITY NORMALIZATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Documents:",
        store[
            "document_count"
        ],
    )

    print(
        "Source unique entities:",
        store[
            "source_unique_entity_count"
        ],
    )

    print(
        "Normalized unique entities:",
        store[
            "normalized_unique_entity_count"
        ],
    )

    print(
        "Relationship-safe unique entities:",
        store[
            "normalized_relationship_entity_count"
        ],
    )

    print(
        "\nSource searchable occurrences:",
        store[
            "source_searchable_occurrence_count"
        ],
    )

    print(
        "Normalized searchable occurrences:",
        store[
            "normalized_searchable_occurrence_count"
        ],
    )

    print(
        "Relationship-safe occurrences:",
        store[
            "normalized_relationship_occurrence_count"
        ],
    )

    print(
        "Boilerplate occurrences:",
        store[
            "normalized_boilerplate_occurrence_count"
        ],
    )

    print(
        "\nCorrected source entities:",
        store[
            "corrected_source_entity_count"
        ],
    )

    print(
        "Rejected source entities:",
        store[
            "rejected_source_entity_count"
        ],
    )

    print(
        "Rejected occurrences:",
        store[
            "rejected_occurrence_count"
        ],
    )

    print(
        "Merged normalized groups:",
        store[
            "merged_entity_group_count"
        ],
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
            "Normalize and clean "
            "the forensic entity store."
        )
    )

    parser.add_argument(
        "--store",
        type=Path,
        default=(
            DEFAULT_STORE_PATH
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            DEFAULT_OUTPUT_PATH
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Normalize the forensic entity store."""

    args = parse_arguments()

    print(
        "Loading entity store..."
    )

    store = load_store(
        args.store
    )

    normalized_store = normalize_store(
        store
    )

    save_store(
        normalized_store,
        args.output,
    )

    print_summary(
        normalized_store
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()