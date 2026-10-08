"""Validate and reclassify extracted forensic entities."""

import argparse
import json
from pathlib import Path

from gliner import GLiNER


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "entities"
)

DEFAULT_VALIDATED_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "validated_entities"
)

DEFAULT_GLINER_MODEL = (
    "urchade/gliner_medium-v2.1"
)


GLINER_LABELS = [
    "person",
    "organization",
    "location",
    "date",
    "telecommunications company",
    "law enforcement agency",
    "forensic software",
    "technology",
    "telecommunications data",
    "device",
    "legal institution",
    "vehicle",
]


GLINER_TYPE_MAP = {
    "person": "PERSON",
    "organization": "ORGANIZATION",
    "location": "LOCATION",
    "date": "DATE",
    "telecommunications company": (
        "TELECOMMUNICATIONS_COMPANY"
    ),
    "law enforcement agency": (
        "LAW_ENFORCEMENT_AGENCY"
    ),
    "forensic software": (
        "FORENSIC_SOFTWARE"
    ),
    "technology": "TECHNOLOGY",
    "telecommunications data": (
        "TELECOMMUNICATIONS_DATA"
    ),
    "device": "DEVICE",
    "legal institution": (
        "LEGAL_INSTITUTION"
    ),
    "vehicle": "VEHICLE",
}


# Deterministic identifiers produced by regex are
# already strongly typed.
TRUSTED_REGEX_TYPES = {
    "EMAIL",
    "URL",
    "IP_ADDRESS",
    "PHONE",
}


# Small forensic/domain vocabulary.
# This is intentionally conservative and can grow later.
DOMAIN_ENTITY_TYPES = {
    "zetx": "FORENSIC_SOFTWARE",
    "tdma": "TECHNOLOGY",
    "csli": "TELECOMMUNICATIONS_DATA",
    "swgde": "ORGANIZATION",
    "fbi": "LAW_ENFORCEMENT_AGENCY",
    "verizon": "TELECOMMUNICATIONS_COMPANY",
    "t-mobile": "TELECOMMUNICATIONS_COMPANY",
}


BOILERPLATE_ENTITY_TYPES = {
    "EMAIL",
    "URL",
    "PHONE",
}

MIN_BOILERPLATE_OCCURRENCES = 10
MIN_BOILERPLATE_LOCATIONS = 5
MIN_BOILERPLATE_LOCATION_RATIO = 0.50


def normalize_value(
    value: str,
) -> str:
    """Normalize an entity value for matching."""

    return (
        " ".join(
            value.split()
        )
        .strip()
        .strip(".,;:()[]{}")
        .casefold()
    )


def mark_repeated_boilerplate(
    entities: list[dict[str, object]],
) -> None:
    """Mark repeated structured identifiers as probable boilerplate."""

    all_locations = {
        str(
            entity.get(
                "location_label",
                "",
            )
        ).strip()
        for entity in entities
        if str(
            entity.get(
                "location_label",
                "",
            )
        ).strip()
    }

    total_locations = len(
        all_locations
    )

    statistics: dict[
        tuple[str, str],
        dict[str, object],
    ] = {}

    for entity in entities:
        entity[
            "is_boilerplate"
        ] = False

        entity[
            "boilerplate_reason"
        ] = None

        entity[
            "boilerplate_occurrences"
        ] = None

        entity[
            "boilerplate_location_count"
        ] = None

        entity[
            "boilerplate_location_ratio"
        ] = None

        final_type = entity.get(
            "final_type"
        )

        if (
            final_type
            not in BOILERPLATE_ENTITY_TYPES
        ):
            continue

        value = normalize_value(
            str(
                entity.get(
                    "value",
                    "",
                )
            )
        )

        location = str(
            entity.get(
                "location_label",
                "",
            )
        ).strip()

        if not value:
            continue

        key = (
            str(
                final_type
            ),
            value,
        )

        if key not in statistics:
            statistics[key] = {
                "occurrences": 0,
                "locations": set(),
            }

        statistics[
            key
        ][
            "occurrences"
        ] += 1

        if location:
            statistics[
                key
            ][
                "locations"
            ].add(
                location
            )

    boilerplate_keys: set[
        tuple[str, str]
    ] = set()

    for key, data in (
        statistics.items()
    ):
        occurrences = int(
            data[
                "occurrences"
            ]
        )

        locations = data[
            "locations"
        ]

        location_count = len(
            locations
        )

        if total_locations:
            location_ratio = (
                location_count
                / total_locations
            )
        else:
            location_ratio = 0.0

        if (
            occurrences
            >= MIN_BOILERPLATE_OCCURRENCES
            and location_count
            >= MIN_BOILERPLATE_LOCATIONS
            and location_ratio
            >= MIN_BOILERPLATE_LOCATION_RATIO
        ):
            boilerplate_keys.add(
                key
            )

    for entity in entities:
        final_type = entity.get(
            "final_type"
        )

        if (
            final_type
            not in BOILERPLATE_ENTITY_TYPES
        ):
            continue

        value = normalize_value(
            str(
                entity.get(
                    "value",
                    "",
                )
            )
        )

        key = (
            str(
                final_type
            ),
            value,
        )

        if key not in boilerplate_keys:
            continue

        data = statistics[
            key
        ]

        occurrences = int(
            data[
                "occurrences"
            ]
        )

        location_count = len(
            data[
                "locations"
            ]
        )

        if total_locations:
            location_ratio = (
                location_count
                / total_locations
            )
        else:
            location_ratio = 0.0

        entity[
            "is_boilerplate"
        ] = True

        entity[
            "boilerplate_reason"
        ] = (
            "Structured identifier repeats "
            "across a large portion of the "
            "document and is likely header, "
            "footer, or other boilerplate."
        )

        entity[
            "boilerplate_occurrences"
        ] = occurrences

        entity[
            "boilerplate_location_count"
        ] = location_count

        entity[
            "boilerplate_location_ratio"
        ] = round(
            location_ratio,
            4,
        )

        entity[
            "usable_for_relationships"
        ] = False


def canonical_raw_type(
    raw_type: object,
) -> str | None:
    """Return the canonical raw entity type."""

    if not isinstance(
        raw_type,
        str,
    ):
        return None

    raw_type = (
        raw_type
        .strip()
        .upper()
    )

    if not raw_type:
        return None

    return raw_type


def find_matching_prediction(
    entity_value: str,
    predictions: list[dict[str, object]],
) -> dict[str, object] | None:
    """Find the strongest GLiNER prediction matching one raw entity."""

    normalized_value = (
        normalize_value(
            entity_value
        )
    )

    if not normalized_value:
        return None

    matches: list[
        dict[str, object]
    ] = []

    for prediction in predictions:
        predicted_text = prediction.get(
            "text"
        )

        if not isinstance(
            predicted_text,
            str,
        ):
            continue

        normalized_prediction = (
            normalize_value(
                predicted_text
            )
        )

        if not normalized_prediction:
            continue

        if (
            normalized_value
            == normalized_prediction
            or normalized_value
            in normalized_prediction
            or normalized_prediction
            in normalized_value
        ):
            matches.append(
                prediction
            )

    if not matches:
        return None

    return max(
        matches,
        key=lambda prediction: float(
            prediction.get(
                "score",
                0.0,
            )
        ),
    )


def validate_entity(
    entity: dict[str, object],
    predictions: list[dict[str, object]],
) -> dict[str, object]:
    """Validate one raw entity occurrence."""

    value = str(
        entity.get(
            "value",
            "",
        )
    ).strip()

    normalized_value = (
        normalize_value(
            value
        )
    )

    raw_type = (
        canonical_raw_type(
            entity.get(
                "entity_type"
            )
        )
    )

    raw_extractor = str(
        entity.get(
            "extractor",
            "",
        )
    ).lower()

    result = {
        **entity,
        "raw_type": raw_type,
        "validator": None,
        "validator_type": None,
        "validator_score": None,
        "final_type": None,
        "validation_status": (
            "unverified"
        ),
        "validation_reason": None,
        "usable_for_relationships": False,
    }

    # ----------------------------------------
    # 1. Trusted structured regex entities
    # ----------------------------------------

    if (
        raw_extractor == "regex"
        and raw_type
        in TRUSTED_REGEX_TYPES
    ):
        result[
            "validator"
        ] = "deterministic_rule"

        result[
            "final_type"
        ] = raw_type

        result[
            "validation_status"
        ] = "accepted"

        result[
            "validation_reason"
        ] = (
            "Structured identifier "
            "matched a deterministic pattern."
        )

        result[
            "usable_for_relationships"
        ] = True

        return result

    # ----------------------------------------
    # 2. Known forensic/domain terminology
    # ----------------------------------------

    domain_type = (
        DOMAIN_ENTITY_TYPES.get(
            normalized_value
        )
    )

    if domain_type is not None:
        result[
            "validator"
        ] = "domain_vocabulary"

        result[
            "final_type"
        ] = domain_type

        if (
            raw_type
            == domain_type
        ):
            result[
                "validation_status"
            ] = "confirmed"

        else:
            result[
                "validation_status"
            ] = "corrected"

        result[
            "validation_reason"
        ] = (
            "Matched known forensic "
            "or technical terminology."
        )

        result[
            "usable_for_relationships"
        ] = True

        return result

    # ----------------------------------------
    # 3. GLiNER contextual validation
    # ----------------------------------------

    prediction = (
        find_matching_prediction(
            entity_value=value,
            predictions=predictions,
        )
    )

    if prediction is None:
        result[
            "validator"
        ] = "gliner"

        result[
            "validation_status"
        ] = "unverified"

        result[
            "validation_reason"
        ] = (
            "GLiNER did not identify "
            "a matching contextual entity."
        )

        return result

    predicted_label = (
        prediction.get(
            "label"
        )
    )

    predicted_score = float(
        prediction.get(
            "score",
            0.0,
        )
    )

    validator_type = (
        GLINER_TYPE_MAP.get(
            str(
                predicted_label
            ).lower()
        )
    )

    result[
        "validator"
    ] = "gliner"

    result[
        "validator_type"
    ] = validator_type

    result[
        "validator_score"
    ] = predicted_score

    if validator_type is None:
        result[
            "validation_status"
        ] = "unverified"

        result[
            "validation_reason"
        ] = (
            "GLiNER returned an "
            "unsupported entity type."
        )

        return result

    # Strong contextual correction.
    if (
        predicted_score >= 0.70
        and validator_type
        != raw_type
    ):
        result[
            "final_type"
        ] = validator_type

        result[
            "validation_status"
        ] = "corrected"

        result[
            "validation_reason"
        ] = (
            "High-confidence GLiNER "
            "classification corrected "
            "the raw entity type."
        )

        result[
            "usable_for_relationships"
        ] = True

        return result

    # Agreement between both models.
    if (
        predicted_score >= 0.50
        and validator_type
        == raw_type
    ):
        result[
            "final_type"
        ] = raw_type

        result[
            "validation_status"
        ] = "confirmed"

        result[
            "validation_reason"
        ] = (
            "spaCy and GLiNER agree "
            "on the entity type."
        )

        result[
            "usable_for_relationships"
        ] = True

        return result

    # GLiNER sees an entity but confidence
    # is too low for automatic correction.
    result[
        "validation_status"
    ] = "review"

    result[
        "validation_reason"
    ] = (
        "GLiNER detected a different "
        "type, but confidence was below "
        "the automatic correction threshold."
    )

    return result


def validate_entity_record(
    entity_record: dict[str, object],
    model,
) -> dict[str, object]:
    """Validate every entity occurrence in one evidence record."""

    entities = entity_record.get(
        "entities",
        [],
    )

    if not isinstance(
        entities,
        list,
    ):
        raise ValueError(
            "Entity record does not "
            "contain a valid entity list."
        )

    prediction_cache: dict[
        str,
        list[dict[str, object]],
    ] = {}

    validated_entities: list[
        dict[str, object]
    ] = []

    for entity in entities:
        if not isinstance(
            entity,
            dict,
        ):
            continue

        sentence_text = entity.get(
            "sentence_text"
        )

        predictions: list[
            dict[str, object]
        ] = []

        if (
            isinstance(
                sentence_text,
                str,
            )
            and sentence_text.strip()
        ):
            if (
                sentence_text
                not in prediction_cache
            ):
                prediction_cache[
                    sentence_text
                ] = model.predict_entities(
                    sentence_text,
                    GLINER_LABELS,
                )

            predictions = (
                prediction_cache[
                    sentence_text
                ]
            )

        validated = validate_entity(
            entity=entity,
            predictions=predictions,
        )

        validated_entities.append(
            validated
        )

    mark_repeated_boilerplate(
        validated_entities
    )

    status_counts: dict[
        str,
        int,
    ] = {}

    final_type_counts: dict[
        str,
        int,
    ] = {}

    usable_count = 0
    searchable_count = 0
    boilerplate_count = 0

    for entity in validated_entities:
        status = str(
            entity.get(
                "validation_status",
                "unknown",
            )
        )

        status_counts[
            status
        ] = (
            status_counts.get(
                status,
                0,
            )
            + 1
        )

        final_type = entity.get(
            "final_type"
        )

        if isinstance(
            final_type,
            str,
        ):
            searchable_count += 1

            final_type_counts[
                final_type
            ] = (
                final_type_counts.get(
                    final_type,
                    0,
                )
                + 1
            )

        if entity.get(
            "is_boilerplate"
        ):
            boilerplate_count += 1

        if entity.get(
            "usable_for_relationships"
        ):
            usable_count += 1

    return {
        "file_name": (
            entity_record.get(
                "file_name"
            )
        ),
        "file_type": (
            entity_record.get(
                "file_type"
            )
        ),
        "relative_path": (
            entity_record.get(
                "relative_path"
            )
        ),
        "sha256": (
            entity_record.get(
                "sha256"
            )
        ),
        "raw_entity_count": (
            len(
                entities
            )
        ),
        "validated_entity_count": (
            len(
                validated_entities
            )
        ),
        "searchable_entity_count": (
            searchable_count
        ),
        "usable_entity_count": (
            usable_count
        ),
        "boilerplate_entity_count": (
            boilerplate_count
        ),
        "validation_status_counts": (
            status_counts
        ),
        "final_type_counts": (
            final_type_counts
        ),
        "entities": (
            validated_entities
        ),
    }


def save_validated_record(
    record: dict[str, object],
    output_directory: Path,
) -> Path:
    """Save validated entity results."""

    relative_path = str(
        record.get(
            "relative_path",
            record.get(
                "file_name",
                "unknown",
            ),
        )
    )

    source_path = Path(
        relative_path
    )

    output_path = (
        output_directory
        / source_path.parent
        / (
            source_path.name
            + ".validated.json"
        )
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return output_path


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Validate extracted forensic "
            "entities using GLiNER and "
            "domain terminology."
        )
    )

    parser.add_argument(
        "--entity-file",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=(
            DEFAULT_VALIDATED_DIRECTORY
        ),
    )

    parser.add_argument(
        "--model",
        default=(
            DEFAULT_GLINER_MODEL
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Validate one extracted entity record."""

    args = parse_arguments()

    entity_record = json.loads(
        args.entity_file.read_text(
            encoding="utf-8"
        )
    )

    print(
        f"Loading GLiNER model: "
        f"{args.model}"
    )

    model = GLiNER.from_pretrained(
        args.model
    )

    validated_record = (
        validate_entity_record(
            entity_record=(
                entity_record
            ),
            model=model,
        )
    )

    output_path = (
        save_validated_record(
            record=(
                validated_record
            ),
            output_directory=(
                args.output_directory
            ),
        )
    )

    print(
        "\nENTITY VALIDATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        f"File: "
        f"{validated_record['file_name']}"
    )

    print(
        f"Raw entities: "
        f"{validated_record['raw_entity_count']}"
    )

    print(
        f"Usable entities: "
        f"{validated_record['usable_entity_count']}"
    )

    print(
        "\nValidation statuses:"
    )

    for status, count in sorted(
        validated_record[
            "validation_status_counts"
        ].items()
    ):
        print(
            f"  {status}: {count}"
        )

    print(
        "\nFinal entity types:"
    )

    for entity_type, count in sorted(
        validated_record[
            "final_type_counts"
        ].items()
    ):
        print(
            f"  {entity_type}: "
            f"{count}"
        )

    print(
        f"\nOutput: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()