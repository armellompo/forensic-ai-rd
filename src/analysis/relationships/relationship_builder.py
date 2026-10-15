"""Build evidence-backed entity relationships from shared sentence context."""
import re
import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_relationship_ready.json"
)

DEFAULT_RELATIONSHIP_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "relationship_store.json"
)


CO_OCCURRENCE = "CO_OCCURRENCE"
TYPED_ONLY = "TYPED_ONLY"
METADATA = "METADATA"
UNKNOWN = "UNKNOWN"


RELATIONSHIP_POLICIES = {
    "PERSON": CO_OCCURRENCE,
    "ORGANIZATION": CO_OCCURRENCE,
    "LOCATION": CO_OCCURRENCE,
    "LAW_ENFORCEMENT_AGENCY": CO_OCCURRENCE,
    "LEGAL_INSTITUTION": CO_OCCURRENCE,
    "TELECOMMUNICATIONS_COMPANY": CO_OCCURRENCE,
    "FORENSIC_SOFTWARE": CO_OCCURRENCE,
    "TECHNOLOGY": CO_OCCURRENCE,
    "DEVICE": CO_OCCURRENCE,
    "TELECOMMUNICATIONS_DATA": CO_OCCURRENCE,
    "VEHICLE": CO_OCCURRENCE,
    "LEGAL_CASE": CO_OCCURRENCE,
    "LEGAL_PROCEEDING": CO_OCCURRENCE,
    "LEGAL_STANDARD": CO_OCCURRENCE,

    "PHONE": TYPED_ONLY,
    "EMAIL": TYPED_ONLY,
    "IP_ADDRESS": TYPED_ONLY,
    "CASE_IDENTIFIER": TYPED_ONLY,

    "SOCIAL_MEDIA_ACCOUNT": TYPED_ONLY,
    "CRYPTO_WALLET": TYPED_ONLY,
    "DOMAIN_NAME": TYPED_ONLY,
    "FILE_HASH": TYPED_ONLY,
    "USERNAME": TYPED_ONLY,
    "LICENSE_PLATE": TYPED_ONLY,
    "BANK_ACCOUNT": TYPED_ONLY,

    "DATE": METADATA,
    "URL": METADATA,
}


RELATIONSHIP_ENTITY_TYPES = {
    entity_type
    for entity_type, policy in RELATIONSHIP_POLICIES.items()
    if policy == CO_OCCURRENCE
}


TYPED_RELATIONSHIP_RULES = {
    "HAS_CASE_IDENTIFIER": {
        "source_types": {
            "LEGAL_CASE",
        },
        "target_types": {
            "CASE_IDENTIFIER",
        },
        "context": "SAME_SENTENCE",
    },

    "HAS_EMAIL": {
        "source_types": {
            "PERSON",
        },
        "target_types": {
            "EMAIL",
        },
        "context": "SAME_SENTENCE",
        "evidence_matcher": (
            "PERSON_EMAIL_ASSOCIATION"
        ),
    },
}


MAX_ENTITIES_PER_SENTENCE = 20


def get_relationship_policy(
    entity_type: str,
) -> str:
    """Return the relationship policy for an entity type."""

    return RELATIONSHIP_POLICIES.get(
        entity_type,
        UNKNOWN,
    )


def build_entity_type_policy_summary(
    store: dict[str, object],
) -> tuple[
    dict[str, str],
    dict[str, dict[str, int]],
]:
    """Summarize relationship policies and unknown entity types."""

    entity_type_policies = {}
    unclassified_entity_types = {}

    for entity in store.get(
        "entities",
        [],
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        entity_type = entity.get(
            "entity_type"
        )

        if not isinstance(
            entity_type,
            str,
        ):
            continue

        policy = get_relationship_policy(
            entity_type
        )

        entity_type_policies[
            entity_type
        ] = policy

        if policy != UNKNOWN:
            continue

        if entity_type not in unclassified_entity_types:
            unclassified_entity_types[
                entity_type
            ] = {
                "entity_count": 0,
                "occurrence_count": 0,
            }

        summary = unclassified_entity_types[
            entity_type
        ]

        summary[
            "entity_count"
        ] += 1

        occurrences = entity.get(
            "occurrences",
            []
        )

        if isinstance(
            occurrences,
            list,
        ):
            summary[
                "occurrence_count"
            ] += len(
                occurrences
            )

    return (
        dict(
            sorted(
                entity_type_policies.items()
            )
        ),
        dict(
            sorted(
                unclassified_entity_types.items()
            )
        ),
    )


def load_entity_store(
    path: Path,
) -> dict[str, object]:
    """Load the normalized entity store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def build_relationship_id(
    entity_a: str,
    entity_b: str,
) -> str:
    """Create a stable generic relationship ID."""

    first, second = sorted(
        [
            entity_a,
            entity_b,
        ]
    )

    source = (
        f"{first}|{second}"
    )

    digest = hashlib.sha256(
        source.encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "relationship_"
        + digest[:16]
    )


def build_typed_relationship_id(
    relationship_type: str,
    source_entity_id: str,
    target_entity_id: str,
) -> str:
    """Create a stable directional typed relationship ID."""

    source = (
        f"{relationship_type}|"
        f"{source_entity_id}|"
        f"{target_entity_id}"
    )

    digest = hashlib.sha256(
        source.encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "relationship_"
        + digest[:16]
    )


def build_context_key(
    occurrence: dict[str, object],
) -> tuple:
    """Create a stable key for one evidence sentence."""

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


def build_sentence_contexts(
    store: dict[str, object],
) -> dict[tuple, dict[str, object]]:
    """Group relationship-safe co-occurrence entities by sentence."""

    contexts = {}

    for entity in store.get(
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

        if get_relationship_policy(
            entity_type
        ) != CO_OCCURRENCE:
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

            context_key = build_context_key(
                occurrence
            )

            if context_key not in contexts:
                contexts[
                    context_key
                ] = {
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
                    "entities": {},
                }

            contexts[
                context_key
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


def get_typed_relationship_entity_types() -> set[str]:
    """Return every entity type used by typed relationship rules."""

    entity_types = set()

    for rule in TYPED_RELATIONSHIP_RULES.values():
        entity_types.update(
            rule.get(
                "source_types",
                set(),
            )
        )

        entity_types.update(
            rule.get(
                "target_types",
                set(),
            )
        )

    return entity_types


def build_typed_relationship_contexts(
    store: dict[str, object],
) -> dict[tuple, dict[str, object]]:
    """Group entities used by typed relationship rules by sentence."""

    contexts = {}

    allowed_types = (
        get_typed_relationship_entity_types()
    )

    for entity in store.get(
        "entities",
        [],
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        entity_type = entity.get(
            "entity_type"
        )

        if entity_type not in allowed_types:
            continue

        entity_id = entity.get(
            "entity_id"
        )

        if not entity_id:
            continue

        occurrences = entity.get(
            "occurrences",
            [],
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

            context_key = build_context_key(
                occurrence
            )

            if context_key not in contexts:
                contexts[
                    context_key
                ] = {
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
                    "entities": {},
                }

            contexts[
                context_key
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


def build_value_pattern(
    value: str,
) -> str:
    """Build a regex-safe pattern for an entity value."""

    value = str(
        value or ""
    ).strip()

    escaped = re.escape(
        value
    )

    return escaped.replace(
        r"\ ",
        r"\s+",
    )


def match_person_email_association(
    source_entity: dict[str, object],
    target_entity: dict[str, object],
    context: dict[str, object],
) -> bool:
    """Match strong PERSON -> EMAIL ownership or contact language."""

    person_value = str(
        source_entity.get(
            "canonical_value",
            "",
        )
    ).strip()

    email_value = str(
        target_entity.get(
            "canonical_value",
            "",
        )
    ).strip()

    sentence_text = re.sub(
        r"\s+",
        " ",
        str(
            context.get(
                "sentence_text",
                "",
            )
        ),
    ).strip()

    if not person_value:
        return False

    if not email_value:
        return False

    if not sentence_text:
        return False

    person_pattern = build_value_pattern(
        person_value
    )

    email_pattern = build_value_pattern(
        email_value
    )

    phone_before_email = (
        r"(?:"
        r"[()+\d.\-\s]+"
        r"(?:or|and)\s+"
        r")?"
    )

    patterns = [
        # John Smith's email is john@example.com
        (
            rf"{person_pattern}"
            rf"(?:'s|’s)\s+"
            rf"(?:email|e-mail)"
            rf"(?:\s+address)?"
            rf"\s*(?:is|:|=)\s*"
            rf"{email_pattern}"
        ),

        # Contact John Smith at john@example.com
        #
        # Also:
        # Contact John Smith at:
        # 602.463.5544 or john@example.com
        (
            rf"(?:contact|email)\s+"
            rf"{person_pattern}"
            rf"\s+(?:at|via)"
            rf"\s*:?\s*"
            rf"{phone_before_email}"
            rf"{email_pattern}"
        ),

        # John Smith can be reached at john@example.com
        #
        # Also:
        # John Smith can be reached at
        # 602-463-5544 or john@example.com
        (
            rf"{person_pattern}"
            rf"\s+can\s+be\s+reached"
            rf"\s+(?:at|via)"
            rf"\s*:?\s*"
            rf"{phone_before_email}"
            rf"{email_pattern}"
        ),

        # Email address for John Smith: john@example.com
        #
        # Also:
        # Contact email address for John Smith --
        # john@example.com
        (
            rf"(?:contact\s+)?"
            rf"(?:email|e-mail)"
            rf"(?:\s+address)?"
            rf"\s+(?:for|of)\s+"
            rf"{person_pattern}"
            rf"\s*"
            rf"(?:is|:|=|--|[-–—])"
            rf"\s*"
            rf"{email_pattern}"
        ),

        # Corresponding author:
        # John Smith (john@example.com)
        (
            rf"corresponding\s+author"
            rf"\s*:\s*"
            rf"{person_pattern}"
            rf"\s*"
            rf"\(\s*"
            rf"{email_pattern}"
            rf"\s*\)"
        ),
    ]

    for pattern in patterns:
        if re.search(
            pattern,
            sentence_text,
            flags=re.IGNORECASE,
        ):
            return True

    return False


def typed_relationship_evidence_matches(
    rule: dict[str, object],
    source_entity: dict[str, object],
    target_entity: dict[str, object],
    context: dict[str, object],
) -> bool:
    """Evaluate an optional evidence matcher for a typed rule."""

    matcher = rule.get(
        "evidence_matcher"
    )

    if matcher is None:
        return True

    if matcher == "PERSON_EMAIL_ASSOCIATION":
        return match_person_email_association(
            source_entity,
            target_entity,
            context,
        )

    return False


def add_relationship_evidence(
    relationship: dict[str, object],
    context: dict[str, object],
) -> None:
    """Add one evidence context to a relationship."""

    relative_path = context.get(
        "relative_path"
    )

    if isinstance(
        relative_path,
        str,
    ):
        relationship[
            "documents"
        ].add(
            relative_path
        )

    sha256 = context.get(
        "sha256"
    )

    if isinstance(
        sha256,
        str,
    ):
        relationship[
            "sha256_values"
        ].add(
            sha256
        )

    relationship[
        "locations"
    ].add(
        (
            relative_path,
            context.get(
                "location_label"
            ),
        )
    )

    relationship[
        "evidence"
    ].append(
        {
            "relative_path": (
                relative_path
            ),
            "file_type": (
                context.get(
                    "file_type"
                )
            ),
            "sha256": (
                sha256
            ),
            "location_type": (
                context.get(
                    "location_type"
                )
            ),
            "location_label": (
                context.get(
                    "location_label"
                )
            ),
            "sentence_number": (
                context.get(
                    "sentence_number"
                )
            ),
            "sentence_text": (
                context.get(
                    "sentence_text"
                )
            ),
        }
    )


def build_typed_relationships(
    store: dict[str, object],
) -> dict[tuple, dict[str, object]]:
    """Build typed relationships from registered rules."""

    contexts = build_typed_relationship_contexts(
        store
    )

    relationships = {}

    for relationship_type, rule in (
        TYPED_RELATIONSHIP_RULES.items()
    ):
        source_types = rule.get(
            "source_types",
            set(),
        )

        target_types = rule.get(
            "target_types",
            set(),
        )

        context_type = rule.get(
            "context"
        )

        if context_type != "SAME_SENTENCE":
            continue

        for context in contexts.values():
            entities = list(
                context[
                    "entities"
                ].values()
            )

            source_entities = [
                entity
                for entity in entities
                if entity[
                    "entity_type"
                ] in source_types
            ]

            target_entities = [
                entity
                for entity in entities
                if entity[
                    "entity_type"
                ] in target_types
            ]

            if not source_entities:
                continue

            if not target_entities:
                continue

            for source_entity in source_entities:
                for target_entity in target_entities:
                    source_id = source_entity[
                        "entity_id"
                    ]

                    target_id = target_entity[
                        "entity_id"
                    ]

                    if source_id == target_id:
                        continue

                    if not typed_relationship_evidence_matches(
                        rule,
                        source_entity,
                        target_entity,
                        context,
                    ):
                        continue

                    relationship_key = (
                        relationship_type,
                        source_id,
                        target_id,
                    )

                    if relationship_key not in relationships:
                        relationships[
                            relationship_key
                        ] = {
                            "relationship_id": (
                                build_typed_relationship_id(
                                    relationship_type,
                                    source_id,
                                    target_id,
                                )
                            ),
                            "relationship_type": (
                                relationship_type
                            ),
                            "source_entity": (
                                source_entity
                            ),
                            "target_entity": (
                                target_entity
                            ),
                            "documents": set(),
                            "sha256_values": set(),
                            "locations": set(),
                            "evidence": [],
                        }

                    add_relationship_evidence(
                        relationships[
                            relationship_key
                        ],
                        context,
                    )

    return relationships


def normalize_evidence_text(
    text: str,
) -> str:
    """Normalize evidence text for duplicate detection."""

    return re.sub(
        r"\s+",
        " ",
        str(
            text or ""
        ).casefold(),
    ).strip()


def build_evidence_fingerprint(
    text: str,
) -> str:
    """Create a stable fingerprint for one evidence statement."""

    normalized = normalize_evidence_text(
        text
    )

    return hashlib.sha256(
        normalized.encode(
            "utf-8"
        )
    ).hexdigest()


def build_relationship_store(
    entity_store: dict[str, object],
) -> dict[str, object]:
    """Build evidence-backed generic and typed relationships."""

    (
        entity_type_policies,
        unclassified_entity_types,
    ) = build_entity_type_policy_summary(
        entity_store
    )

    contexts = build_sentence_contexts(
        entity_store
    )

    relationships = {}

    usable_context_count = 0
    single_entity_context_count = 0
    dense_context_count = 0

    for context in contexts.values():
        entities = list(
            context[
                "entities"
            ].values()
        )

        if len(
            entities
        ) < 2:
            single_entity_context_count += 1
            continue

        if len(
            entities
        ) > MAX_ENTITIES_PER_SENTENCE:
            dense_context_count += 1
            continue

        usable_context_count += 1

        entities.sort(
            key=lambda entity: (
                entity[
                    "entity_id"
                ]
            )
        )

        for entity_a, entity_b in combinations(
            entities,
            2,
        ):
            entity_a_id = entity_a[
                "entity_id"
            ]

            entity_b_id = entity_b[
                "entity_id"
            ]

            pair_key = tuple(
                sorted(
                    [
                        entity_a_id,
                        entity_b_id,
                    ]
                )
            )

            if pair_key not in relationships:
                relationships[
                    pair_key
                ] = {
                    "relationship_id": (
                        build_relationship_id(
                            entity_a_id,
                            entity_b_id,
                        )
                    ),
                    "relationship_type": (
                        "CO_OCCURS_WITH"
                    ),
                    "source_entity": (
                        entity_a
                    ),
                    "target_entity": (
                        entity_b
                    ),
                    "documents": set(),
                    "sha256_values": set(),
                    "locations": set(),
                    "evidence": [],
                }

            add_relationship_evidence(
                relationships[
                    pair_key
                ],
                context,
            )

    typed_relationships = (
        build_typed_relationships(
            entity_store
        )
    )

    relationships.update(
        typed_relationships
    )

    final_relationships = []

    relationship_type_counts = Counter()

    total_raw_evidence = 0
    total_unique_evidence = 0
    total_duplicate_evidence = 0

    for relationship in relationships.values():
        source_type = relationship[
            "source_entity"
        ][
            "entity_type"
        ]

        target_type = relationship[
            "target_entity"
        ][
            "entity_type"
        ]

        type_pair = " ↔ ".join(
            sorted(
                [
                    source_type,
                    target_type,
                ]
            )
        )

        relationship_type_counts[
            type_pair
        ] += 1

        evidence = relationship[
            "evidence"
        ]

        evidence_groups = {}

        for item in evidence:
            fingerprint = (
                build_evidence_fingerprint(
                    item.get(
                        "sentence_text",
                        ""
                    )
                )
            )

            if fingerprint not in evidence_groups:
                evidence_groups[
                    fingerprint
                ] = {
                    "fingerprint": (
                        fingerprint
                    ),
                    "occurrence_count": 0,
                    "documents": set(),
                    "locations": set(),
                    "representative": (
                        item
                    ),
                }

            group = evidence_groups[
                fingerprint
            ]

            group[
                "occurrence_count"
            ] += 1

            relative_path = item.get(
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

            group[
                "locations"
            ].add(
                (
                    relative_path,
                    item.get(
                        "location_label"
                    ),
                )
            )

        unique_evidence = []

        for group in evidence_groups.values():
            representative = dict(
                group[
                    "representative"
                ]
            )

            representative[
                "evidence_fingerprint"
            ] = group[
                "fingerprint"
            ]

            representative[
                "occurrence_count"
            ] = group[
                "occurrence_count"
            ]

            representative[
                "supporting_document_count"
            ] = len(
                group[
                    "documents"
                ]
            )

            representative[
                "supporting_documents"
            ] = sorted(
                group[
                    "documents"
                ]
            )

            representative[
                "supporting_location_count"
            ] = len(
                group[
                    "locations"
                ]
            )

            unique_evidence.append(
                representative
            )

        unique_evidence.sort(
            key=lambda item: (
                -item[
                    "supporting_document_count"
                ],
                -item[
                    "occurrence_count"
                ],
                str(
                    item.get(
                        "relative_path",
                        "",
                    )
                ).casefold(),
            )
        )

        sentence_count = len(
            evidence
        )

        unique_evidence_count = len(
            unique_evidence
        )

        duplicate_evidence_count = (
            sentence_count
            - unique_evidence_count
        )

        total_raw_evidence += (
            sentence_count
        )

        total_unique_evidence += (
            unique_evidence_count
        )

        total_duplicate_evidence += (
            duplicate_evidence_count
        )

        final_relationships.append(
            {
                "relationship_id": (
                    relationship[
                        "relationship_id"
                    ]
                ),
                "relationship_type": (
                    relationship[
                        "relationship_type"
                    ]
                ),
                "source_entity": (
                    relationship[
                        "source_entity"
                    ]
                ),
                "target_entity": (
                    relationship[
                        "target_entity"
                    ]
                ),
                "sentence_count": (
                    sentence_count
                ),
                "unique_evidence_count": (
                    unique_evidence_count
                ),
                "duplicate_evidence_count": (
                    duplicate_evidence_count
                ),
                "document_count": (
                    len(
                        relationship[
                            "documents"
                        ]
                    )
                ),
                "location_count": (
                    len(
                        relationship[
                            "locations"
                        ]
                    )
                ),
                "documents": sorted(
                    relationship[
                        "documents"
                    ]
                ),
                "sha256_values": sorted(
                    relationship[
                        "sha256_values"
                    ]
                ),
                "unique_evidence": (
                    unique_evidence
                ),
                "evidence": (
                    evidence
                ),
            }
        )

    final_relationships.sort(
        key=lambda relationship: (
            -relationship[
                "unique_evidence_count"
            ],
            -relationship[
                "document_count"
            ],
            -relationship[
                "sentence_count"
            ],
            str(
                relationship[
                    "source_entity"
                ].get(
                    "canonical_value",
                    "",
                )
            ).casefold(),
            str(
                relationship[
                    "target_entity"
                ].get(
                    "canonical_value",
                    "",
                )
            ).casefold(),
        )
    )

    typed_relationship_count = sum(
        1
        for relationship in final_relationships
        if relationship[
            "relationship_type"
        ] != "CO_OCCURS_WITH"
    )

    return {
        "source_entity_count": (
            entity_store.get(
                "normalized_unique_entity_count",
                0,
            )
        ),
        "relationship_entity_types": sorted(
            RELATIONSHIP_ENTITY_TYPES
        ),
        "typed_relationship_rules": sorted(
            TYPED_RELATIONSHIP_RULES
        ),
        "entity_type_policies": (
            entity_type_policies
        ),
        "unclassified_entity_types": (
            unclassified_entity_types
        ),
        "sentence_context_count": (
            len(
                contexts
            )
        ),
        "usable_sentence_context_count": (
            usable_context_count
        ),
        "single_entity_context_count": (
            single_entity_context_count
        ),
        "skipped_dense_context_count": (
            dense_context_count
        ),
        "relationship_count": (
            len(
                final_relationships
            )
        ),
        "typed_relationship_count": (
            typed_relationship_count
        ),
        "raw_evidence_count": (
            total_raw_evidence
        ),
        "unique_evidence_count": (
            total_unique_evidence
        ),
        "duplicate_evidence_count": (
            total_duplicate_evidence
        ),
        "relationship_type_counts": dict(
            sorted(
                relationship_type_counts.items()
            )
        ),
        "relationships": (
            final_relationships
        ),
    }


def save_relationship_store(
    store: dict[str, object],
    path: Path,
) -> None:
    """Save relationship store."""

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
    """Print relationship-building statistics."""

    print(
        "\nRELATIONSHIP STORE SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Normalized entities:",
        store[
            "source_entity_count"
        ],
    )

    print(
        "Sentence contexts:",
        store[
            "sentence_context_count"
        ],
    )

    print(
        "Contexts with 2+ entities:",
        store[
            "usable_sentence_context_count"
        ],
    )

    print(
        "Single-entity contexts:",
        store[
            "single_entity_context_count"
        ],
    )

    print(
        "Dense contexts skipped:",
        store[
            "skipped_dense_context_count"
        ],
    )

    print(
        "Unique relationships:",
        store[
            "relationship_count"
        ],
    )

    print(
        "Typed relationships:",
        store[
            "typed_relationship_count"
        ],
    )

    print(
        "Raw evidence occurrences:",
        store[
            "raw_evidence_count"
        ],
    )

    print(
        "Unique evidence statements:",
        store[
            "unique_evidence_count"
        ],
    )

    print(
        "Duplicate evidence occurrences:",
        store[
            "duplicate_evidence_count"
        ],
    )

    if store[
        "unclassified_entity_types"
    ]:
        print(
            "\nUnclassified entity types:"
        )

        for entity_type, summary in (
            store[
                "unclassified_entity_types"
            ].items()
        ):
            print(
                f"  {entity_type}: "
                f"{summary['entity_count']} entities, "
                f"{summary['occurrence_count']} occurrences"
            )

    print(
        "\nRelationship type pairs:"
    )

    for type_pair, count in (
        store[
            "relationship_type_counts"
        ].items()
    ):
        print(
            f"  {type_pair}: "
            f"{count}"
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Build evidence-backed "
            "forensic entity relationships."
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
            DEFAULT_RELATIONSHIP_STORE
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Build the relationship store."""

    args = parse_arguments()

    print(
        "Loading normalized "
        "entity store..."
    )

    entity_store = (
        load_entity_store(
            args.entity_store
        )
    )

    print(
        "Building sentence-level "
        "relationships..."
    )

    relationship_store = (
        build_relationship_store(
            entity_store
        )
    )

    save_relationship_store(
        relationship_store,
        args.output,
    )

    print_summary(
        relationship_store
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()