"""Batch entity extraction and validation for the forensic corpus."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import spacy
from gliner import GLiNER

from src.analysis.entities.entity_extractor import (
    extract_entities_from_record,
)
from src.analysis.entities.entity_validator import (
    DEFAULT_GLINER_MODEL,
    validate_entity_record,
)
from src.analysis.entities.source_fingerprint import (
    can_reuse,
    source_text_sha256,
)
from src.search.semantic_search import (
    load_document_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CORPUS_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_documents"
)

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

DEFAULT_PROGRESS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "entity_analysis_progress.json"
)

DEFAULT_SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "entity_analysis_summary.json"
)

DEFAULT_SPACY_MODEL = "en_core_web_sm"


def get_relative_path(record):
    """Return the evidence relative path."""

    relative_path = record.get(
        "relative_path"
    )

    if isinstance(
        relative_path,
        str,
    ) and relative_path.strip():
        return relative_path

    file_name = record.get(
        "file_name"
    )

    if isinstance(
        file_name,
        str,
    ):
        return file_name

    return "unknown"


def get_file_type(record):
    """Return stored file type or infer it from the file extension."""

    file_type = record.get(
        "file_type"
    )

    if isinstance(
        file_type,
        str,
    ) and file_type.strip():
        return file_type.strip().upper()

    relative_path = get_relative_path(
        record
    )

    extension = Path(
        relative_path
    ).suffix

    if extension:
        return extension.lstrip(
            "."
        ).upper()

    return "UNKNOWN"


def get_raw_entity_path(
    record,
    output_directory,
):
    """Return the raw entity output path."""

    source_path = Path(
        get_relative_path(
            record
        )
    )

    return (
        output_directory
        / source_path.parent
        / (
            source_path.name
            + ".entities.json"
        )
    )


def get_validated_entity_path(
    record,
    output_directory,
):
    """Return the validated entity output path."""

    source_path = Path(
        get_relative_path(
            record
        )
    )

    return (
        output_directory
        / source_path.parent
        / (
            source_path.name
            + ".validated.json"
        )
    )


def save_json(
    path,
    data,
):
    """Save JSON data."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_json(
    path,
):
    """Load JSON data."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def validation_is_current(
    record,
):
    """Check whether a validation record uses the current format."""

    required_fields = {
        "searchable_entity_count",
        "boilerplate_entity_count",
        "usable_entity_count",
    }

    return required_fields.issubset(
        record.keys()
    )


def update_statistics(
    statistics,
    validated_record,
):
    """Add one validated record to corpus statistics."""

    file_type = get_file_type(
        validated_record
    )

    statistics[
        "file_types"
    ][file_type] += 1

    statistics[
        "totals"
    ][
        "raw_entities"
    ] += int(
        validated_record.get(
            "raw_entity_count",
            0,
        )
    )

    statistics[
        "totals"
    ][
        "searchable_entities"
    ] += int(
        validated_record.get(
            "searchable_entity_count",
            0,
        )
    )

    statistics[
        "totals"
    ][
        "boilerplate_entities"
    ] += int(
        validated_record.get(
            "boilerplate_entity_count",
            0,
        )
    )

    statistics[
        "totals"
    ][
        "relationship_entities"
    ] += int(
        validated_record.get(
            "usable_entity_count",
            0,
        )
    )

    for status, count in (
        validated_record.get(
            "validation_status_counts",
            {}
        ).items()
    ):
        statistics[
            "statuses"
        ][status] += int(
            count
        )

    for entity_type, count in (
        validated_record.get(
            "final_type_counts",
            {}
        ).items()
    ):
        statistics[
            "entity_types"
        ][entity_type] += int(
            count
        )


def build_progress_record(
    total_documents,
    completed_documents,
    newly_processed,
    reused_documents,
    revalidated_documents,
    failed_documents,
    current_file,
):
    """Build progress information."""

    return {
        "total_documents": (
            total_documents
        ),
        "completed_documents": (
            completed_documents
        ),
        "newly_processed": (
            newly_processed
        ),
        "reused_documents": (
            reused_documents
        ),
        "revalidated_documents": (
            revalidated_documents
        ),
        "failed_count": (
            len(
                failed_documents
            )
        ),
        "current_file": (
            current_file
        ),
        "failures": (
            failed_documents
        ),
    }


def process_corpus(
    corpus_directory,
    entity_directory,
    validated_directory,
    progress_path,
    summary_path,
    spacy_model_name,
    gliner_model_name,
    force=False,
    limit=None,
):
    """Extract and validate entities across the corpus."""

    print(
        "Loading document records..."
    )

    records = load_document_records(
        corpus_directory
    )

    records = sorted(
        records,
        key=lambda record: (
            get_relative_path(
                record
            ).casefold()
        ),
    )

    if limit is not None:
        records = records[
            :limit
        ]

    print(
        f"Documents selected: "
        f"{len(records)}"
    )

    print(
        "\nLoading spaCy model..."
    )

    nlp = spacy.load(
        spacy_model_name
    )

    print(
        f"spaCy ready: "
        f"{spacy_model_name}"
    )

    print(
        "\nLoading GLiNER model..."
    )

    gliner_model = (
        GLiNER.from_pretrained(
            gliner_model_name
        )
    )

    print(
        f"GLiNER ready: "
        f"{gliner_model_name}"
    )

    statistics = {
        "totals": Counter(),
        "statuses": Counter(),
        "entity_types": Counter(),
        "file_types": Counter(),
    }

    failed_documents = []

    completed_documents = 0
    newly_processed = 0
    reused_documents = 0
    revalidated_documents = 0

    start_time = time.perf_counter()

    total_documents = len(
        records
    )

    print(
        "\nBATCH ENTITY ANALYSIS"
    )

    print(
        "=" * 80
    )

    for index, original_record in enumerate(
        records,
        start=1,
    ):
        record = dict(
            original_record
        )

        record[
            "file_type"
        ] = get_file_type(
            record
        )

        relative_path = (
            get_relative_path(
                record
            )
        )

        print(
            f"\n[{index}/{total_documents}] "
            f"{relative_path}"
        )

        raw_path = (
            get_raw_entity_path(
                record,
                entity_directory,
            )
        )

        validated_path = (
            get_validated_entity_path(
                record,
                validated_directory,
            )
        )

        # Saved results are reused only if built from this exact text.
        current_text_sha256 = (
            source_text_sha256(
                record
            )
        )

        try:
            validated_record = None

            if (
                validated_path.exists()
                and not force
            ):
                existing_validated = (
                    load_json(
                        validated_path
                    )
                )

                if not validation_is_current(
                    existing_validated
                ):
                    print(
                        "  Old validation format "
                        "detected — revalidating."
                    )

                    revalidated_documents += 1

                elif not can_reuse(
                    existing_validated,
                    current_text_sha256,
                ):
                    print(
                        "  Source text changed or not "
                        "fingerprinted — re-extracting."
                    )

                else:
                    validated_record = (
                        existing_validated
                    )

                    if not validated_record.get(
                        "file_type"
                    ):
                        validated_record[
                            "file_type"
                        ] = record[
                            "file_type"
                        ]

                        save_json(
                            validated_path,
                            validated_record,
                        )

                    reused_documents += 1

                    print(
                        "  Current validated "
                        "result exists — reused."
                    )

            if validated_record is None:
                entity_record = None

                if (
                    raw_path.exists()
                    and not force
                ):
                    existing_raw = (
                        load_json(
                            raw_path
                        )
                    )

                    if can_reuse(
                        existing_raw,
                        current_text_sha256,
                    ):
                        entity_record = (
                            existing_raw
                        )

                if entity_record is not None:
                    if not entity_record.get(
                        "file_type"
                    ):
                        entity_record[
                            "file_type"
                        ] = record[
                            "file_type"
                        ]

                        save_json(
                            raw_path,
                            entity_record,
                        )

                    print(
                        "  Raw entity record "
                        "exists — reused."
                    )

                else:
                    print(
                        "  Extracting entities..."
                    )

                    entity_record = (
                        extract_entities_from_record(
                            record,
                            nlp,
                        )
                    )

                    entity_record[
                        "file_type"
                    ] = record[
                        "file_type"
                    ]

                    entity_record[
                        "source_text_sha256"
                    ] = current_text_sha256

                    save_json(
                        raw_path,
                        entity_record,
                    )

                    print(
                        f"  Raw entities: "
                        f"{len(entity_record.get('entities', []))}"
                    )

                print(
                    "  Validating entities..."
                )

                validated_record = (
                    validate_entity_record(
                        entity_record=(
                            entity_record
                        ),
                        model=(
                            gliner_model
                        ),
                    )
                )

                validated_record[
                    "file_type"
                ] = record[
                    "file_type"
                ]

                validated_record[
                    "source_text_sha256"
                ] = current_text_sha256

                save_json(
                    validated_path,
                    validated_record,
                )

                newly_processed += 1

                print(
                    f"  Searchable: "
                    f"{validated_record.get('searchable_entity_count', 0)}"
                )

                print(
                    f"  Boilerplate: "
                    f"{validated_record.get('boilerplate_entity_count', 0)}"
                )

                print(
                    f"  Relationship-safe: "
                    f"{validated_record.get('usable_entity_count', 0)}"
                )

            update_statistics(
                statistics,
                validated_record,
            )

            completed_documents += 1

        except Exception as error:
            failed_documents.append(
                {
                    "relative_path": (
                        relative_path
                    ),
                    "error": str(
                        error
                    ),
                }
            )

            print(
                f"  FAILED: {error}"
            )

        progress = (
            build_progress_record(
                total_documents,
                completed_documents,
                newly_processed,
                reused_documents,
                revalidated_documents,
                failed_documents,
                relative_path,
            )
        )

        save_json(
            progress_path,
            progress,
        )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    raw_entities = (
        statistics[
            "totals"
        ][
            "raw_entities"
        ]
    )

    searchable_entities = (
        statistics[
            "totals"
        ][
            "searchable_entities"
        ]
    )

    boilerplate_entities = (
        statistics[
            "totals"
        ][
            "boilerplate_entities"
        ]
    )

    relationship_entities = (
        statistics[
            "totals"
        ][
            "relationship_entities"
        ]
    )

    if raw_entities:
        searchable_percentage = (
            searchable_entities
            / raw_entities
            * 100
        )

        relationship_percentage = (
            relationship_entities
            / raw_entities
            * 100
        )

    else:
        searchable_percentage = 0.0
        relationship_percentage = 0.0

    summary = {
        "documents_selected": (
            total_documents
        ),
        "documents_completed": (
            completed_documents
        ),
        "documents_newly_processed": (
            newly_processed
        ),
        "documents_reused": (
            reused_documents
        ),
        "documents_revalidated": (
            revalidated_documents
        ),
        "documents_failed": (
            len(
                failed_documents
            )
        ),
        "raw_entities": (
            raw_entities
        ),
        "searchable_entities": (
            searchable_entities
        ),
        "boilerplate_entities": (
            boilerplate_entities
        ),
        "relationship_entities": (
            relationship_entities
        ),
        "searchable_percentage": round(
            searchable_percentage,
            2,
        ),
        "relationship_percentage": round(
            relationship_percentage,
            2,
        ),
        "validation_statuses": dict(
            sorted(
                statistics[
                    "statuses"
                ].items()
            )
        ),
        "entity_types": dict(
            sorted(
                statistics[
                    "entity_types"
                ].items()
            )
        ),
        "file_types": dict(
            sorted(
                statistics[
                    "file_types"
                ].items()
            )
        ),
        "elapsed_seconds": round(
            elapsed,
            2,
        ),
        "failures": (
            failed_documents
        ),
    }

    save_json(
        summary_path,
        summary,
    )

    save_json(
        progress_path,
        build_progress_record(
            total_documents,
            completed_documents,
            newly_processed,
            reused_documents,
            revalidated_documents,
            failed_documents,
            None,
        ),
    )

    return summary


def print_summary(
    summary,
):
    """Print corpus statistics."""

    print(
        "\nCORPUS ENTITY ANALYSIS SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        f"Documents selected: "
        f"{summary['documents_selected']}"
    )

    print(
        f"Documents completed: "
        f"{summary['documents_completed']}"
    )

    print(
        f"Newly processed: "
        f"{summary['documents_newly_processed']}"
    )

    print(
        f"Reused: "
        f"{summary['documents_reused']}"
    )

    print(
        f"Revalidated: "
        f"{summary['documents_revalidated']}"
    )

    print(
        f"Failures: "
        f"{summary['documents_failed']}"
    )

    print(
        f"\nRaw entities: "
        f"{summary['raw_entities']}"
    )

    print(
        f"Searchable entities: "
        f"{summary['searchable_entities']}"
    )

    print(
        f"Boilerplate occurrences: "
        f"{summary['boilerplate_entities']}"
    )

    print(
        f"Relationship-safe entities: "
        f"{summary['relationship_entities']}"
    )

    print(
        f"Searchable percentage: "
        f"{summary['searchable_percentage']}%"
    )

    print(
        f"Relationship-safe percentage: "
        f"{summary['relationship_percentage']}%"
    )

    print(
        "\nValidation statuses:"
    )

    for status, count in (
        summary[
            "validation_statuses"
        ].items()
    ):
        print(
            f"  {status}: {count}"
        )

    print(
        "\nFinal entity types:"
    )

    for entity_type, count in (
        summary[
            "entity_types"
        ].items()
    ):
        print(
            f"  {entity_type}: {count}"
        )

    print(
        "\nFile types:"
    )

    for file_type, count in (
        summary[
            "file_types"
        ].items()
    ):
        print(
            f"  {file_type}: {count}"
        )

    print(
        f"\nElapsed time: "
        f"{summary['elapsed_seconds']} seconds"
    )


def parse_arguments():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Batch forensic entity "
            "extraction and validation."
        )
    )

    parser.add_argument(
        "--corpus-directory",
        type=Path,
        default=(
            DEFAULT_CORPUS_DIRECTORY
        ),
    )

    parser.add_argument(
        "--entity-directory",
        type=Path,
        default=(
            DEFAULT_ENTITY_DIRECTORY
        ),
    )

    parser.add_argument(
        "--validated-directory",
        type=Path,
        default=(
            DEFAULT_VALIDATED_DIRECTORY
        ),
    )

    parser.add_argument(
        "--progress-path",
        type=Path,
        default=(
            DEFAULT_PROGRESS_PATH
        ),
    )

    parser.add_argument(
        "--summary-path",
        type=Path,
        default=(
            DEFAULT_SUMMARY_PATH
        ),
    )

    parser.add_argument(
        "--spacy-model",
        default=(
            DEFAULT_SPACY_MODEL
        ),
    )

    parser.add_argument(
        "--gliner-model",
        default=(
            DEFAULT_GLINER_MODEL
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def main():
    """Run batch entity analysis."""

    args = parse_arguments()

    summary = process_corpus(
        corpus_directory=(
            args.corpus_directory
        ),
        entity_directory=(
            args.entity_directory
        ),
        validated_directory=(
            args.validated_directory
        ),
        progress_path=(
            args.progress_path
        ),
        summary_path=(
            args.summary_path
        ),
        spacy_model_name=(
            args.spacy_model
        ),
        gliner_model_name=(
            args.gliner_model
        ),
        force=(
            args.force
        ),
        limit=(
            args.limit
        ),
    )

    print_summary(
        summary
    )


if __name__ == "__main__":
    main()