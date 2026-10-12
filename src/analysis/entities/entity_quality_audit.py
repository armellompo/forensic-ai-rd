"""Audit entity quality without modifying forensic evidence."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_AUDIT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "entity_quality_audit.json"
)


def load_store(
    path: Path,
) -> dict[str, object]:
    """Load entity store."""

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


def add_issue(
    issues: list[dict[str, object]],
    entity: dict[str, object],
    issue_type: str,
    reason: str,
    severity: str,
) -> None:
    """Add one audit issue."""

    issues.append(
        {
            "issue_type": issue_type,
            "severity": severity,
            "entity_id": entity.get(
                "entity_id"
            ),
            "canonical_value": entity.get(
                "canonical_value"
            ),
            "entity_type": entity.get(
                "entity_type"
            ),
            "occurrence_count": entity.get(
                "occurrence_count",
                0,
            ),
            "document_count": entity.get(
                "document_count",
                0,
            ),
            "reason": reason,
        }
    )


def find_cross_type_conflicts(
    entities: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Find identical normalized values assigned multiple entity types."""

    groups = defaultdict(
        list
    )

    for entity in entities:
        normalized = normalize_text(
            entity.get(
                "canonical_value",
                ""
            )
        )

        if not normalized:
            continue

        groups[
            normalized
        ].append(
            entity
        )

    conflicts = []

    for normalized, group in groups.items():
        types = {
            str(
                entity.get(
                    "entity_type",
                    ""
                )
            )
            for entity in group
        }

        if len(types) <= 1:
            continue

        conflicts.append(
            {
                "normalized_value": normalized,
                "entity_types": sorted(
                    types
                ),
                "entities": [
                    {
                        "entity_id": entity.get(
                            "entity_id"
                        ),
                        "canonical_value": entity.get(
                            "canonical_value"
                        ),
                        "entity_type": entity.get(
                            "entity_type"
                        ),
                        "occurrence_count": entity.get(
                            "occurrence_count",
                            0,
                        ),
                        "document_count": entity.get(
                            "document_count",
                            0,
                        ),
                    }
                    for entity in group
                ],
            }
        )

    conflicts.sort(
        key=lambda conflict: (
            -sum(
                entity[
                    "occurrence_count"
                ]
                for entity in conflict[
                    "entities"
                ]
            ),
            conflict[
                "normalized_value"
            ],
        )
    )

    return conflicts


def audit_person_entity(
    entity: dict[str, object],
    issues: list[dict[str, object]],
) -> None:
    """Audit PERSON entities for common extraction noise."""

    value = str(
        entity.get(
            "canonical_value",
            ""
        )
    ).strip()

    normalized = normalize_text(
        value
    )

    if not value:
        return

    # ---------------------------------------------------------
    # LEGAL CASE NAMES
    #
    # Require text on BOTH sides of v./vs.
    #
    # This avoids false positives such as:
    #
    # V. M. Jovanovic
    #
    # while still detecting:
    #
    # Cochran v. State
    # Roper v. Simmons
    # United v. Bonds
    # ---------------------------------------------------------

    legal_case_pattern = re.compile(
        r"\b"
        r"[A-Za-z0-9][A-Za-z0-9'’.\-]*"
        r"\s+"
        r"(?:v\.?|vs\.?)"
        r"\s+"
        r"[A-Za-z0-9][A-Za-z0-9'’.\-]*"
        r"\b",
        flags=re.IGNORECASE,
    )

    if legal_case_pattern.search(
        value
    ):
        add_issue(
            issues,
            entity,
            "PERSON_LEGAL_CASE_NAME",
            (
                "PERSON value appears to contain "
                "a legal case-name pattern."
            ),
            "high",
        )

    # ---------------------------------------------------------
    # DOCKET / CASE IDENTIFIERS
    # ---------------------------------------------------------

    if re.search(
        r"\bCR[-\s]?\d{5,}\b",
        value,
        flags=re.IGNORECASE,
    ):
        add_issue(
            issues,
            entity,
            "PERSON_DOCKET_NUMBER",
            (
                "PERSON value contains a docket "
                "or case identifier."
            ),
            "high",
        )

    # ---------------------------------------------------------
    # CASE METADATA
    #
    # Require Case or Docket to be complete words.
    #
    # This prevents:
    #
    # Brenna Casey
    #
    # from matching "Case".
    # ---------------------------------------------------------

    if re.search(
        r"\b(?:case|docket)\b"
        r"(?:\s+no\.?)?",
        value,
        flags=re.IGNORECASE,
    ):
        add_issue(
            issues,
            entity,
            "PERSON_CASE_METADATA",
            (
                "PERSON value appears to contain "
                "case metadata."
            ),
            "high",
        )

    # ---------------------------------------------------------
    # EXCESSIVE DIGITS
    # ---------------------------------------------------------

    digit_count = sum(
        character.isdigit()
        for character in value
    )

    if digit_count >= 4:
        add_issue(
            issues,
            entity,
            "PERSON_EXCESSIVE_DIGITS",
            (
                "PERSON value contains several digits "
                "and may include case/page metadata."
            ),
            "medium",
        )

    # ---------------------------------------------------------
    # UNUSUALLY LONG PERSON VALUE
    # ---------------------------------------------------------

    if len(
        normalized.split()
    ) >= 7:
        add_issue(
            issues,
            entity,
            "PERSON_UNUSUALLY_LONG",
            (
                "PERSON value contains seven or more "
                "normalized tokens."
            ),
            "medium",
        )

    # ---------------------------------------------------------
    # STRUCTURAL / LEGAL TEXT
    # ---------------------------------------------------------

    suspicious_words = {
        "defendant",
        "plaintiff",
        "appellant",
        "appellee",
        "testimony",
        "page",
        "questions",
        "presentation",
    }

    words = set(
        normalized.split()
    )

    matched = sorted(
        words.intersection(
            suspicious_words
        )
    )

    if matched:
        add_issue(
            issues,
            entity,
            "PERSON_STRUCTURAL_TEXT",
            (
                "PERSON value contains structural/legal "
                "terms: "
                + ", ".join(
                    matched
                )
            ),
            "medium",
        )

def audit_url_entity(
    entity: dict[str, object],
    issues: list[dict[str, object]],
) -> None:
    """Audit URL entities for extraction truncation."""

    value = str(
        entity.get(
            "canonical_value",
            ""
        )
    ).strip()

    if not value:
        return

    if value.endswith(
        "-"
    ):
        add_issue(
            issues,
            entity,
            "TRUNCATED_URL",
            (
                "URL ends with a hyphen and may have "
                "been split across a line."
            ),
            "high",
        )

    if (
        value.startswith(
            (
                "http://",
                "https://",
            )
        )
        and " " in value
    ):
        add_issue(
            issues,
            entity,
            "URL_CONTAINS_SPACE",
            (
                "URL contains whitespace and may "
                "have been extracted incorrectly."
            ),
            "medium",
        )


def audit_generic_entity(
    entity: dict[str, object],
    issues: list[dict[str, object]],
) -> None:
    """Audit general entity quality."""

    value = str(
        entity.get(
            "canonical_value",
            ""
        )
    ).strip()

    entity_type = str(
        entity.get(
            "entity_type",
            ""
        )
    )

    if not value:
        add_issue(
            issues,
            entity,
            "EMPTY_CANONICAL_VALUE",
            "Canonical entity value is empty.",
            "high",
        )

        return

    if len(
        value
    ) == 1:
        add_issue(
            issues,
            entity,
            "SINGLE_CHARACTER_ENTITY",
            (
                "Entity contains only one character."
            ),
            "medium",
        )

    if re.search(
        r"\n|\r",
        value,
    ):
        add_issue(
            issues,
            entity,
            "MULTILINE_CANONICAL_VALUE",
            (
                "Canonical value contains line breaks."
            ),
            "low",
        )

    if entity_type == "PERSON":
        audit_person_entity(
            entity,
            issues,
        )

    if entity_type == "URL":
        audit_url_entity(
            entity,
            issues,
        )


def find_person_alias_candidates(
    entities: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Find conservative PERSON alias candidates."""

    people = []

    for entity in entities:
        if entity.get(
            "entity_type"
        ) != "PERSON":
            continue

        normalized = normalize_text(
            entity.get(
                "canonical_value",
                ""
            )
        )

        tokens = normalized.split()

        if not tokens:
            continue

        people.append(
            (
                entity,
                normalized,
                tokens,
            )
        )

    candidates = []

    seen = set()

    for index, (
        entity_a,
        normalized_a,
        tokens_a,
    ) in enumerate(
        people
    ):
        for (
            entity_b,
            normalized_b,
            tokens_b,
        ) in people[
            index + 1:
        ]:
            if normalized_a == normalized_b:
                continue

            shorter = None
            longer = None

            if (
                len(tokens_a) == 1
                and len(tokens_b) >= 2
                and tokens_a[0]
                == tokens_b[-1]
            ):
                shorter = entity_a
                longer = entity_b

            elif (
                len(tokens_b) == 1
                and len(tokens_a) >= 2
                and tokens_b[0]
                == tokens_a[-1]
            ):
                shorter = entity_b
                longer = entity_a

            if (
                shorter is None
                or longer is None
            ):
                continue

            pair = tuple(
                sorted(
                    [
                        str(
                            shorter.get(
                                "entity_id"
                            )
                        ),
                        str(
                            longer.get(
                                "entity_id"
                            )
                        ),
                    ]
                )
            )

            if pair in seen:
                continue

            seen.add(
                pair
            )

            shared_documents = sorted(
                set(
                    shorter.get(
                        "documents",
                        []
                    )
                ).intersection(
                    longer.get(
                        "documents",
                        []
                    )
                )
            )

            if not shared_documents:
                continue

            candidates.append(
                {
                    "short_entity": {
                        "entity_id": (
                            shorter.get(
                                "entity_id"
                            )
                        ),
                        "canonical_value": (
                            shorter.get(
                                "canonical_value"
                            )
                        ),
                        "occurrence_count": (
                            shorter.get(
                                "occurrence_count",
                                0,
                            )
                        ),
                    },
                    "long_entity": {
                        "entity_id": (
                            longer.get(
                                "entity_id"
                            )
                        ),
                        "canonical_value": (
                            longer.get(
                                "canonical_value"
                            )
                        ),
                        "occurrence_count": (
                            longer.get(
                                "occurrence_count",
                                0,
                            )
                        ),
                    },
                    "shared_document_count": (
                        len(
                            shared_documents
                        )
                    ),
                    "shared_documents": (
                        shared_documents
                    ),
                    "reason": (
                        "Single-token surname matches "
                        "the final token of a longer "
                        "PERSON entity in at least one "
                        "shared document."
                    ),
                }
            )

    candidates.sort(
        key=lambda candidate: (
            -candidate[
                "shared_document_count"
            ],
            -candidate[
                "short_entity"
            ][
                "occurrence_count"
            ],
            str(
                candidate[
                    "short_entity"
                ][
                    "canonical_value"
                ]
            ).casefold(),
        )
    )

    return candidates


def build_audit(
    store: dict[str, object],
) -> dict[str, object]:
    """Build entity-quality audit report."""

    entities = [
        entity
        for entity in store.get(
            "entities",
            []
        )
        if isinstance(
            entity,
            dict,
        )
    ]

    issues = []

    for entity in entities:
        audit_generic_entity(
            entity,
            issues,
        )

    conflicts = (
        find_cross_type_conflicts(
            entities
        )
    )

    alias_candidates = (
        find_person_alias_candidates(
            entities
        )
    )

    issue_type_counts = Counter(
        issue[
            "issue_type"
        ]
        for issue in issues
    )

    severity_counts = Counter(
        issue[
            "severity"
        ]
        for issue in issues
    )

    issues.sort(
        key=lambda issue: (
            {
                "high": 0,
                "medium": 1,
                "low": 2,
            }.get(
                issue[
                    "severity"
                ],
                3,
            ),
            -issue.get(
                "occurrence_count",
                0,
            ),
            str(
                issue.get(
                    "canonical_value",
                    ""
                )
            ).casefold(),
        )
    )

    return {
        "entity_count": (
            len(
                entities
            )
        ),
        "issue_count": (
            len(
                issues
            )
        ),
        "entities_with_issues": (
            len(
                {
                    issue[
                        "entity_id"
                    ]
                    for issue in issues
                }
            )
        ),
        "cross_type_conflict_count": (
            len(
                conflicts
            )
        ),
        "person_alias_candidate_count": (
            len(
                alias_candidates
            )
        ),
        "issue_type_counts": dict(
            sorted(
                issue_type_counts.items()
            )
        ),
        "severity_counts": dict(
            sorted(
                severity_counts.items()
            )
        ),
        "issues": issues,
        "cross_type_conflicts": (
            conflicts
        ),
        "person_alias_candidates": (
            alias_candidates
        ),
    }


def save_audit(
    audit: dict[str, object],
    path: Path,
) -> None:
    """Save audit report."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def print_summary(
    audit: dict[str, object],
) -> None:
    """Print audit summary."""

    print(
        "\nENTITY QUALITY AUDIT"
    )

    print(
        "=" * 80
    )

    print(
        "Entities audited:",
        audit[
            "entity_count"
        ],
    )

    print(
        "Entities with quality flags:",
        audit[
            "entities_with_issues"
        ],
    )

    print(
        "Total quality flags:",
        audit[
            "issue_count"
        ],
    )

    print(
        "Cross-type conflicts:",
        audit[
            "cross_type_conflict_count"
        ],
    )

    print(
        "PERSON alias candidates:",
        audit[
            "person_alias_candidate_count"
        ],
    )

    print(
        "\nSeverity counts:"
    )

    for severity, count in (
        audit[
            "severity_counts"
        ].items()
    ):
        print(
            f"  {severity}: "
            f"{count}"
        )

    print(
        "\nIssue types:"
    )

    for issue_type, count in (
        audit[
            "issue_type_counts"
        ].items()
    ):
        print(
            f"  {issue_type}: "
            f"{count}"
        )

    print(
        "\nTOP QUALITY FLAGS"
    )

    print(
        "-" * 80
    )

    for issue in audit[
        "issues"
    ][:25]:
        print(
            f"[{issue['severity'].upper()}] "
            f"{issue['canonical_value']} "
            f"[{issue['entity_type']}]"
        )

        print(
            "  Issue:",
            issue[
                "issue_type"
            ],
        )

        print(
            "  Reason:",
            issue[
                "reason"
            ],
        )

        print(
            "  Occurrences:",
            issue[
                "occurrence_count"
            ],
        )

    print(
        "\nTOP CROSS-TYPE CONFLICTS"
    )

    print(
        "-" * 80
    )

    for conflict in audit[
        "cross_type_conflicts"
    ][:20]:
        print(
            conflict[
                "normalized_value"
            ],
            "->",
            ", ".join(
                conflict[
                    "entity_types"
                ]
            ),
        )

        for entity in conflict[
            "entities"
        ]:
            print(
                "  ",
                entity[
                    "canonical_value"
                ],
                "[",
                entity[
                    "entity_type"
                ],
                "]",
                "occurrences=",
                entity[
                    "occurrence_count"
                ],
            )

    print(
        "\nTOP PERSON ALIAS CANDIDATES"
    )

    print(
        "-" * 80
    )

    for candidate in audit[
        "person_alias_candidates"
    ][:20]:
        print(
            candidate[
                "short_entity"
            ][
                "canonical_value"
            ],
            "<->",
            candidate[
                "long_entity"
            ][
                "canonical_value"
            ],
            "| shared documents:",
            candidate[
                "shared_document_count"
            ],
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Audit disambiguated forensic "
            "entities for quality issues."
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
            DEFAULT_AUDIT_OUTPUT
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Run entity quality audit."""

    args = parse_arguments()

    print(
        "Loading disambiguated entity store..."
    )

    store = load_store(
        args.entity_store
    )

    print(
        "Auditing entity quality..."
    )

    audit = build_audit(
        store
    )

    save_audit(
        audit,
        args.output,
    )

    print_summary(
        audit
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()