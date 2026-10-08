"""Extract traceable entities from normalized forensic evidence."""

import argparse
import json
import re
from pathlib import Path

import spacy

from src.search.semantic_search import (
    DEFAULT_CORPUS_DIRECTORY,
    load_document_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "entities"
)

DEFAULT_SPACY_MODEL = (
    "en_core_web_sm"
)


SPACY_ENTITY_TYPES = {
    "PERSON": "PERSON",
    "ORG": "ORGANIZATION",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "LOCATION",
    "DATE": "DATE",
    "EVENT": "EVENT",
    "PRODUCT": "PRODUCT",
    "LAW": "LAW",
}


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+"
    r"\.[A-Za-z]{2,}\b"
)

URL_PATTERN = re.compile(
    r"\b(?:https?://|www\.)"
    r"[^\s<>\"']+",
    re.IGNORECASE,
)

IPV4_PATTERN = re.compile(
    r"\b"
    r"(?:"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"\."
    r"){3}"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\+?1[\s.\-]?)?"
    r"(?:\(?\d{3}\)?[\s.\-]?)"
    r"\d{3}[\s.\-]?\d{4}"
    r"(?:\s*(?:x|ext\.?|extension)\s*\d{1,6})?"
    r"(?!\d)",
    re.IGNORECASE,
)


def normalize_entity_value(
    value: str,
) -> str:
    """Normalize an entity value without resolving aliases."""

    return " ".join(
        value.split()
    ).strip().lower()


def get_sentence_for_span(
    document,
    start_char: int,
    end_char: int,
) -> tuple[
    int | None,
    str | None,
]:
    """Find the sentence containing a character span."""

    for sentence_number, sentence in enumerate(
        document.sents,
        start=1,
    ):
        if (
            start_char >= sentence.start_char
            and end_char <= sentence.end_char
        ):
            return (
                sentence_number,
                sentence.text.strip(),
            )

    return (
        None,
        None,
    )


def extract_regex_entities(
    text: str,
    document,
) -> list[dict[str, object]]:
    """Extract structured forensic identifiers using regex."""

    entities: list[
        dict[str, object]
    ] = []

    patterns = (
        (
            "EMAIL",
            EMAIL_PATTERN,
        ),
        (
            "URL",
            URL_PATTERN,
        ),
        (
            "IP_ADDRESS",
            IPV4_PATTERN,
        ),
        (
            "PHONE",
            PHONE_PATTERN,
        ),
    )

    for entity_type, pattern in patterns:
        for match in pattern.finditer(
            text
        ):
            value = (
                match.group(0)
                .strip()
                .rstrip(
                    ".,;:)"
                )
            )

            if not value:
                continue

            start_char = (
                match.start()
            )

            end_char = (
                start_char
                + len(value)
            )

            (
                sentence_number,
                sentence_text,
            ) = get_sentence_for_span(
                document=document,
                start_char=start_char,
                end_char=end_char,
            )

            entities.append(
                {
                    "value": value,
                    "normalized_value": (
                        normalize_entity_value(
                            value
                        )
                    ),
                    "entity_type": (
                        entity_type
                    ),
                    "native_label": (
                        entity_type
                    ),
                    "extractor": (
                        "regex"
                    ),
                    "start_char": (
                        start_char
                    ),
                    "end_char": (
                        end_char
                    ),
                    "sentence_number": (
                        sentence_number
                    ),
                    "sentence_text": (
                        sentence_text
                    ),
                }
            )

    return entities


def extract_spacy_entities(
    text: str,
    document,
) -> list[dict[str, object]]:
    """Extract named entities using spaCy."""

    entities: list[
        dict[str, object]
    ] = []

    for entity in document.ents:
        entity_type = (
            SPACY_ENTITY_TYPES.get(
                entity.label_
            )
        )

        if entity_type is None:
            continue

        value = (
            entity.text.strip()
        )

        if not value:
            continue

        (
            sentence_number,
            sentence_text,
        ) = get_sentence_for_span(
            document=document,
            start_char=(
                entity.start_char
            ),
            end_char=(
                entity.end_char
            ),
        )

        entities.append(
            {
                "value": value,
                "normalized_value": (
                    normalize_entity_value(
                        value
                    )
                ),
                "entity_type": (
                    entity_type
                ),
                "native_label": (
                    entity.label_
                ),
                "extractor": (
                    "spacy"
                ),
                "start_char": (
                    entity.start_char
                ),
                "end_char": (
                    entity.end_char
                ),
                "sentence_number": (
                    sentence_number
                ),
                "sentence_text": (
                    sentence_text
                ),
            }
        )

    return entities


def iter_record_locations(
    record: dict[str, object],
):
    """Yield searchable locations from PDF pages or document blocks."""

    pages = record.get(
        "pages"
    )

    if isinstance(
        pages,
        list,
    ):
        for page in pages:
            if not isinstance(
                page,
                dict,
            ):
                continue

            text = page.get(
                "normalized_text",
                "",
            )

            if (
                not isinstance(
                    text,
                    str,
                )
                or not text.strip()
            ):
                continue

            page_number = (
                page.get(
                    "page_number"
                )
            )

            yield {
                "text": text,
                "location_type": (
                    "page"
                ),
                "location_label": (
                    f"Page {page_number}"
                    if page_number is not None
                    else "Page"
                ),
                "page_number": (
                    page_number
                ),
                "block_number": None,
                "paragraph_number": None,
                "table_number": None,
                "row_number": None,
                "extraction_method": (
                    page.get(
                        "extraction_method"
                    )
                ),
            }

    blocks = record.get(
        "blocks"
    )

    if isinstance(
        blocks,
        list,
    ):
        for block in blocks:
            if not isinstance(
                block,
                dict,
            ):
                continue

            text = block.get(
                "normalized_text",
                "",
            )

            if (
                not isinstance(
                    text,
                    str,
                )
                or not text.strip()
            ):
                continue

            block_type = (
                block.get(
                    "block_type",
                    "block",
                )
            )

            block_number = (
                block.get(
                    "block_number"
                )
            )

            paragraph_number = (
                block.get(
                    "paragraph_number"
                )
            )

            table_number = (
                block.get(
                    "table_number"
                )
            )

            row_number = (
                block.get(
                    "row_number"
                )
            )

            if (
                block_type
                == "paragraph"
                and paragraph_number
                is not None
            ):
                location_label = (
                    f"Paragraph "
                    f"{paragraph_number}"
                )

            elif (
                block_type
                == "table_row"
            ):
                location_label = (
                    f"Table "
                    f"{table_number}, "
                    f"Row "
                    f"{row_number}"
                )

            else:
                location_label = (
                    f"Block "
                    f"{block_number}"
                )

            yield {
                "text": text,
                "location_type": (
                    block_type
                ),
                "location_label": (
                    location_label
                ),
                "page_number": None,
                "block_number": (
                    block_number
                ),
                "paragraph_number": (
                    paragraph_number
                ),
                "table_number": (
                    table_number
                ),
                "row_number": (
                    row_number
                ),
                "extraction_method": (
                    block.get(
                        "extraction_method",
                        record.get(
                            "extraction_method"
                        ),
                    )
                ),
            }


def extract_entities_from_record(
    record: dict[str, object],
    nlp,
) -> dict[str, object]:
    """Extract traceable entity occurrences from one evidence record."""

    file_name = record.get(
        "file_name",
        "Unknown file",
    )

    relative_path = record.get(
        "relative_path",
        file_name,
    )

    file_type = record.get(
        "file_type"
    )

    if not file_type:
        suffix = Path(
            str(file_name)
        ).suffix.lower()

        if suffix == ".pdf":
            file_type = "pdf"

        elif suffix == ".docx":
            file_type = "docx"

    extracted_entities: list[
        dict[str, object]
    ] = []

    for location in iter_record_locations(
        record
    ):
        text = str(
            location[
                "text"
            ]
        )

        document = nlp(
            text
        )

        location_entities = (
            extract_spacy_entities(
                text=text,
                document=document,
            )
        )

        location_entities.extend(
            extract_regex_entities(
                text=text,
                document=document,
            )
        )

        seen_spans: set[
            tuple[
                object,
                object,
                object,
                object,
            ]
        ] = set()

        for entity in location_entities:
            key = (
                entity.get(
                    "entity_type"
                ),
                entity.get(
                    "normalized_value"
                ),
                entity.get(
                    "start_char"
                ),
                entity.get(
                    "end_char"
                ),
            )

            if key in seen_spans:
                continue

            seen_spans.add(
                key
            )

            extracted_entities.append(
                {
                    **entity,
                    "location_type": (
                        location.get(
                            "location_type"
                        )
                    ),
                    "location_label": (
                        location.get(
                            "location_label"
                        )
                    ),
                    "page_number": (
                        location.get(
                            "page_number"
                        )
                    ),
                    "block_number": (
                        location.get(
                            "block_number"
                        )
                    ),
                    "paragraph_number": (
                        location.get(
                            "paragraph_number"
                        )
                    ),
                    "table_number": (
                        location.get(
                            "table_number"
                        )
                    ),
                    "row_number": (
                        location.get(
                            "row_number"
                        )
                    ),
                    "extraction_method": (
                        location.get(
                            "extraction_method"
                        )
                    ),
                }
            )

    for entity_number, entity in enumerate(
        extracted_entities,
        start=1,
    ):
        entity[
            "entity_number"
        ] = entity_number

    entity_type_counts: dict[
        str,
        int,
    ] = {}

    for entity in extracted_entities:
        entity_type = str(
            entity.get(
                "entity_type",
                "UNKNOWN",
            )
        )

        entity_type_counts[
            entity_type
        ] = (
            entity_type_counts.get(
                entity_type,
                0,
            )
            + 1
        )

    return {
        "file_name": (
            file_name
        ),
        "file_type": (
            file_type
        ),
        "relative_path": (
            relative_path
        ),
        "sha256": (
            record.get(
                "sha256"
            )
        ),
        "entity_count": (
            len(
                extracted_entities
            )
        ),
        "entity_type_counts": (
            entity_type_counts
        ),
        "entities": (
            extracted_entities
        ),
    }


def save_entity_record(
    entity_record: dict[str, object],
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> Path:
    """Save extracted entities while preserving source folder structure."""

    relative_path = str(
        entity_record.get(
            "relative_path",
            entity_record.get(
                "file_name",
                "unknown",
            ),
        )
    )

    relative_source_path = Path(
        relative_path
    )

    output_path = (
        output_directory
        / relative_source_path.parent
        / (
            relative_source_path.name
            + ".entities.json"
        )
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            entity_record,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return output_path


def find_record(
    records: list[dict[str, object]],
    relative_path: str,
) -> dict[str, object]:
    """Find one evidence record by relative path."""

    normalized_target = (
        relative_path
        .replace(
            "/",
            "\\",
        )
        .casefold()
    )

    for record in records:
        record_path = str(
            record.get(
                "relative_path",
                "",
            )
        )

        normalized_record_path = (
            record_path
            .replace(
                "/",
                "\\",
            )
            .casefold()
        )

        if (
            normalized_record_path
            == normalized_target
        ):
            return record

    raise FileNotFoundError(
        f"Evidence record not found: "
        f"{relative_path}"
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Extract entities from one normalized "
            "forensic evidence record."
        )
    )

    parser.add_argument(
        "--relative-path",
        required=True,
        help=(
            "Relative path of the evidence "
            "record to process."
        ),
    )

    parser.add_argument(
        "--corpus-directory",
        type=Path,
        default=DEFAULT_CORPUS_DIRECTORY,
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_SPACY_MODEL,
    )

    return parser.parse_args()


def main() -> None:
    """Extract entities from one forensic evidence file."""

    args = parse_arguments()

    print(
        f"Loading spaCy model: "
        f"{args.model}"
    )

    nlp = spacy.load(
        args.model
    )

    records = load_document_records(
        args.corpus_directory
    )

    record = find_record(
        records=records,
        relative_path=(
            args.relative_path
        ),
    )

    entity_record = (
        extract_entities_from_record(
            record=record,
            nlp=nlp,
        )
    )

    output_path = save_entity_record(
        entity_record=entity_record,
        output_directory=(
            args.output_directory
        ),
    )

    print(
        "\nENTITY EXTRACTION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        f"File: "
        f"{entity_record['file_name']}"
    )

    print(
        f"Relative path: "
        f"{entity_record['relative_path']}"
    )

    print(
        f"SHA-256 present: "
        f"{bool(entity_record['sha256'])}"
    )

    print(
        f"Entity occurrences: "
        f"{entity_record['entity_count']}"
    )

    print(
        "\nEntity types:"
    )

    entity_type_counts = (
        entity_record[
            "entity_type_counts"
        ]
    )

    for entity_type in sorted(
        entity_type_counts
    ):
        print(
            f"  {entity_type}: "
            f"{entity_type_counts[entity_type]}"
        )

    print(
        f"\nOutput: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()