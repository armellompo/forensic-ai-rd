"""Fingerprint the evidence text that entity extraction reads.

Batch entity analysis reuses earlier results to save time. Reuse is only
safe while the document's text is unchanged, for example before OCR is
improved or reviewer notes are added. Results store this fingerprint and
are reused only when it still matches.
"""

import hashlib


# Never appears in extracted text, so joined texts cannot collide.
TEXT_SEPARATOR = "\n\x1e\n"


def collect_source_texts(
    record: dict[str, object],
) -> list[str]:
    """Return page texts, then block texts, as entity extraction reads them.

    Mirrors entity_extractor.iter_record_locations; a test keeps the two
    in step.
    """

    texts = []

    for key in ("pages", "blocks"):
        items = record.get(
            key
        )

        if not isinstance(items, list):
            continue

        for item in items:
            if not isinstance(item, dict):
                continue

            text = item.get(
                "normalized_text",
                "",
            )

            if isinstance(text, str) and text.strip():
                texts.append(
                    text
                )

    return texts


def source_text_sha256(
    record: dict[str, object],
) -> str:
    """Hash the record's extractable text."""

    return hashlib.sha256(
        TEXT_SEPARATOR.join(
            collect_source_texts(
                record
            )
        ).encode("utf-8")
    ).hexdigest()


def can_reuse(
    existing_result: dict[str, object] | None,
    current_sha256: str,
) -> bool:
    """Return whether a saved result was built from the current text."""

    return (
        isinstance(existing_result, dict)
        and existing_result.get("source_text_sha256") == current_sha256
    )
