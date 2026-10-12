"""Audit legal entity candidates without changing forensic evidence."""

import argparse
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

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "legal_entity_audit.json"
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


def get_context(
    occurrence: dict[str, object],
) -> str:
    """Return occurrence context."""

    for key in (
        "sentence_text",
        "context",
        "text",
    ):
        value = occurrence.get(
            key
        )

        if (
            isinstance(
                value,
                str,
            )
            and value.strip()
        ):
            return value.strip()

    return ""


def classify_legal_candidate(
    value: str,
    context: str,
) -> list[str]:
    """Identify legal concepts represented by the entity itself."""

    categories = []

    value_text = " ".join(
        str(
            value or ""
        ).split()
    )

    context_text = " ".join(
        str(
            context or ""
        ).split()
    )

    if not value_text:
        return categories

    value_lower = (
        value_text.casefold()
    )

    context_lower = (
        context_text.casefold()
    )

    # ---------------------------------------------------------
    # DIRECT LEGAL CASE ENTITY
    #
    # The entity value itself must look like:
    #
    # Cochran v. State
    # Commonwealth v. Rintala
    # United States v. Reynolds
    #
    # A nearby case name elsewhere in the context does NOT
    # cause this entity to become a legal-case candidate.
    # ---------------------------------------------------------

    case_pattern = re.compile(
        r"^"
        r"[A-Za-z0-9][A-Za-z0-9'’.,&\-]*"
        r"(?:\s+[A-Za-z0-9][A-Za-z0-9'’.,&\-]*){0,8}"
        r"\s+"
        r"(?:v\.?|vs\.?)"
        r"\s+"
        r"[A-Za-z0-9][A-Za-z0-9'’.,&\-]*"
        r"(?:\s+[A-Za-z0-9][A-Za-z0-9'’.,&\-]*){0,8}"
        r"$",
        flags=re.IGNORECASE,
    )

    in_re_pattern = re.compile(
        r"^in\s+re\s+"
        r"[A-Za-z0-9][A-Za-z0-9'’.,&\-]*"
        r"(?:\s+[A-Za-z0-9][A-Za-z0-9'’.,&\-]*){0,8}"
        r"$",
        flags=re.IGNORECASE,
    )

    named_case_pattern = re.compile(
        r"^"
        r"[A-Za-z][A-Za-z'’.\-]*"
        r"(?:\s+[A-Za-z][A-Za-z'’.\-]*){0,5}"
        r"(?:'s|’s)"
        r"\s+case$",
        flags=re.IGNORECASE,
    )

    if (
        case_pattern.match(
            value_text
        )
        or in_re_pattern.match(
            value_text
        )
        or named_case_pattern.match(
            value_text
        )
    ):
        categories.append(
            "LEGAL_CASE_CANDIDATE"
        )

    # ---------------------------------------------------------
    # DIRECT LEGAL PROCEEDING ENTITY
    #
    # Again, the proceeding wording must occur in the entity
    # itself rather than merely elsewhere in its context.
    # ---------------------------------------------------------

    proceeding_patterns = (
        r"\bdaubert\s+hearing\b",
        r"\bfinal\s+pretrial\s+conference\b",
        r"\bpretrial\s+conference\b",
        r"\bpre-trial\s+conference\b",
        r"\bpreliminary\s+hearing\b",
        r"\bevidentiary\s+hearing\b",
        r"\bsuppression\s+hearing\b",
        r"\bmotion\s+hearing\b",
        r"\bsentencing\s+hearing\b",
    )

    if any(
        re.search(
            pattern,
            value_lower,
        )
        for pattern in proceeding_patterns
    ):
        categories.append(
            "LEGAL_PROCEEDING_CANDIDATE"
        )

    # ---------------------------------------------------------
    # LEGAL STANDARD / DOCTRINE
    #
    # A bare value such as "Daubert" or "Frye" is ambiguous.
    # Context may determine whether THAT occurrence refers
    # specifically to the legal standard.
    #
    # Unlike the old audit, unrelated entities in the same
    # sentence/page cannot inherit this classification.
    # ---------------------------------------------------------

    standard_name_present = (
        re.search(
            r"\b(?:daubert|frye)\b",
            value_lower,
        )
        is not None
    )

    standard_context_patterns = (
        r"\bdaubert\s+standard\b",
        r"\bdaubert\s+factors\b",
        r"\bdaubert\s+test\b",
        r"\bdaubert\s+analysis\b",
        r"\bfrye\s+standard\b",
        r"\bfrye\s+test\b",
        r"\bfrye\s+analysis\b",
    )

    if (
        standard_name_present
        and any(
            re.search(
                pattern,
                context_lower,
            )
            for pattern
            in standard_context_patterns
        )
    ):
        categories.append(
            "LEGAL_STANDARD_CANDIDATE"
        )

    # ---------------------------------------------------------
    # CASE / DOCKET METADATA CONTAMINATION
    #
    # Example:
    #
    # Christopher Clements CR20183978
    #
    # This is not a new legal entity. It is an existing entity
    # span contaminated by adjacent case metadata.
    # ---------------------------------------------------------

    if (
        re.search(
            r"\bCR[-\s]?\d{5,}\b",
            value_text,
            flags=re.IGNORECASE,
        )
        or re.search(
            r"\bdocket\s+(?:no\.?\s*)?[A-Z0-9\-]{5,}\b",
            value_text,
            flags=re.IGNORECASE,
        )
    ):
        categories.append(
            "CASE_METADATA_CONTAMINATION"
        )

    return categories


def build_audit(
    store: dict[str, object],
    examples_per_category: int,
) -> dict[str, object]:
    """Build legal-entity audit."""

    candidates = []

    category_counts = Counter()

    entity_type_counts = Counter()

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

        occurrences = entity.get(
            "occurrences",
            []
        )

        if not isinstance(
            occurrences,
            list,
        ):
            continue

        entity_categories = Counter()

        examples = {}

        for occurrence in occurrences:

            if not isinstance(
                occurrence,
                dict,
            ):
                continue

            context = get_context(
                occurrence
            )

            categories = (
                classify_legal_candidate(
                    value,
                    context,
                )
            )

            for category in categories:

                entity_categories[
                    category
                ] += 1

                category_counts[
                    category
                ] += 1

                examples.setdefault(
                    category,
                    [],
                )

                if (
                    len(
                        examples[
                            category
                        ]
                    )
                    < examples_per_category
                ):
                    examples[
                        category
                    ].append(
                        {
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

        if not entity_categories:
            continue

        affected_entities.add(
            entity.get(
                "entity_id"
            )
        )

        entity_type_counts[
            entity_type
        ] += 1

        candidates.append(
            {
                "entity_id": (
                    entity.get(
                        "entity_id"
                    )
                ),
                "canonical_value": (
                    value
                ),
                "current_entity_type": (
                    entity_type
                ),
                "occurrence_count": (
                    entity.get(
                        "occurrence_count",
                        len(
                            occurrences
                        ),
                    )
                ),
                "category_counts": dict(
                    entity_categories
                ),
                "examples": examples,
            }
        )

    candidates.sort(
        key=lambda candidate: (
            -sum(
                candidate[
                    "category_counts"
                ].values()
            ),
            -int(
                candidate[
                    "occurrence_count"
                ]
                or 0
            ),
            candidate[
                "canonical_value"
            ].casefold(),
        )
    )

    return {
        "entity_count": len(
            store.get(
                "entities",
                []
            )
        ),
        "candidate_entity_count": (
            len(
                affected_entities
            )
        ),
        "category_counts": dict(
            sorted(
                category_counts.items()
            )
        ),
        "current_entity_type_counts": dict(
            sorted(
                entity_type_counts.items()
            )
        ),
        "candidates": candidates,
    }


def save_audit(
    audit: dict[str, object],
    path: Path,
) -> None:
    """Save audit."""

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
    limit: int,
) -> None:
    """Print audit summary."""

    print(
        "\nLEGAL ENTITY AUDIT"
    )

    print(
        "=" * 80
    )

    print(
        "Entities scanned:",
        audit[
            "entity_count"
        ],
    )

    print(
        "Candidate entities:",
        audit[
            "candidate_entity_count"
        ],
    )

    print(
        "\nCandidate categories:"
    )

    for category, count in (
        audit[
            "category_counts"
        ].items()
    ):
        print(
            f"  {category}: {count}"
        )

    print(
        "\nCurrent entity types:"
    )

    for entity_type, count in (
        audit[
            "current_entity_type_counts"
        ].items()
    ):
        print(
            f"  {entity_type}: {count}"
        )

    print(
        "\nTOP LEGAL-ENTITY CANDIDATES"
    )

    print(
        "=" * 80
    )

    for number, candidate in enumerate(
        audit[
            "candidates"
        ][:limit],
        start=1,
    ):
        print()

        print(
            f"[{number}] "
            f"{candidate['canonical_value']}"
        )

        print(
            "-" * 80
        )

        print(
            "Current type:",
            candidate[
                "current_entity_type"
            ],
        )

        print(
            "Occurrences:",
            candidate[
                "occurrence_count"
            ],
        )

        print(
            "Candidate categories:"
        )

        for category, count in (
            candidate[
                "category_counts"
            ].items()
        ):
            print(
                f"  {category}: {count}"
            )

        for category, examples in (
            candidate[
                "examples"
            ].items()
        ):
            print(
                f"\n  {category} examples:"
            )

            for example in examples:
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
            "Audit forensic entities for "
            "legal-case, proceeding, standard, "
            "and case-metadata candidates."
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
        "--examples-per-category",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30,
    )

    return parser.parse_args()


def main() -> None:
    """Run legal entity audit."""

    args = parse_arguments()

    print(
        "Loading disambiguated entity store..."
    )

    store = load_store(
        args.entity_store
    )

    print(
        "Auditing legal entity candidates..."
    )

    audit = build_audit(
        store,
        max(
            1,
            args.examples_per_category,
        ),
    )

    save_audit(
        audit,
        args.output,
    )

    print_summary(
        audit,
        max(
            1,
            args.limit,
        ),
    )

    print(
        f"\nOutput: {args.output}"
    )


if __name__ == "__main__":
    main()