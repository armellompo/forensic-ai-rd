"""Normalize temporal expressions extracted from forensic evidence."""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ENTITY_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "entity_store_disambiguated.json"
)

DEFAULT_TEMPORAL_STORE = (
    PROJECT_ROOT
    / "outputs"
    / "temporal_store.json"
)


MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


RELATIVE_TERMS = {
    "today",
    "yesterday",
    "tomorrow",
    "earlier",
    "later",
    "recently",
    "previously",
    "currently",
}


SEASON_TERMS = {
    "spring",
    "summer",
    "fall",
    "autumn",
    "winter",
}


WEEKDAYS = {
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
}


MONTH_PATTERN = (
    r"(?:"
    r"january|jan|"
    r"february|feb|"
    r"march|mar|"
    r"april|apr|"
    r"may|"
    r"june|jun|"
    r"july|jul|"
    r"august|aug|"
    r"september|sept|sep|"
    r"october|oct|"
    r"november|nov|"
    r"december|dec"
    r")"
)


def load_entity_store(
    path: Path,
) -> dict[str, object]:
    """Load normalized entity store."""

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def clean_temporal_value(
    value: str,
) -> str:
    """Normalize spacing and punctuation for temporal analysis."""

    return (
        " ".join(
            str(
                value or ""
            ).split()
        )
        .strip()
        .strip(".,;:()[]{}")
    )


def valid_year(
    year: int,
) -> bool:
    """Check whether a year is plausible for forensic evidence."""

    return (
        1900
        <= year
        <= 2100
    )


def parse_numeric_date(
    value: str,
) -> dict[str, object] | None:
    """Parse common numeric full-date formats."""

    formats = [
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%Y-%m-%d",
        "%m/%d/%y",
        "%m-%d-%y",
    ]

    for date_format in formats:
        try:
            parsed = datetime.strptime(
                value,
                date_format,
            )

            if not valid_year(
                parsed.year
            ):
                continue

            return {
                "temporal_type": (
                    "ABSOLUTE_DATE"
                ),
                "normalized_date": (
                    parsed.strftime(
                        "%Y-%m-%d"
                    )
                ),
                "year": parsed.year,
                "month": parsed.month,
                "day": parsed.day,
                "status": "normalized",
                "confidence": "high",
            }

        except ValueError:
            continue

    return None


def remove_ordinal_suffixes(
    value: str,
) -> str:
    """Convert values such as 4th and 21st to plain numbers."""

    return re.sub(
        r"\b(\d{1,2})(?:st|nd|rd|th)\b",
        r"\1",
        value,
        flags=re.IGNORECASE,
    )


def parse_datetime_expression(
    value: str,
) -> dict[str, object] | None:
    """Parse a full numeric date followed by a time."""

    match = re.fullmatch(
        r"\s*"
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{4})"
        r"\s+"
        r"(\d{1,2}:\d{2})"
        r"\s*"
        r"([APap][Mm])?"
        r"\s*",
        value,
    )

    if not match:
        return None

    date_part = match.group(
        1
    )

    time_part = match.group(
        2
    )

    meridiem = match.group(
        3
    )

    date_result = parse_numeric_date(
        date_part
    )

    if date_result is None:
        return None

    if meridiem:
        time_format = "%I:%M%p"

        time_value = (
            time_part
            + meridiem.upper()
        )

    else:
        time_format = "%H:%M"
        time_value = time_part

    try:
        parsed_time = datetime.strptime(
            time_value,
            time_format,
        )

    except ValueError:
        return None

    return {
        "temporal_type": (
            "ABSOLUTE_DATETIME"
        ),
        "normalized_date": (
            date_result[
                "normalized_date"
            ]
        ),
        "normalized_time": (
            parsed_time.strftime(
                "%H:%M"
            )
        ),
        "year": (
            date_result[
                "year"
            ]
        ),
        "month": (
            date_result[
                "month"
            ]
        ),
        "day": (
            date_result[
                "day"
            ]
        ),
        "status": "normalized",
        "confidence": "high",
        "chronology_usable": True,
    }


def parse_embedded_numeric_date(
    value: str,
) -> dict[str, object] | None:
    """Find a valid full date embedded inside a larger expression."""

    patterns = [
        r"\b\d{1,2}/\d{1,2}/\d{4}\b",
        r"\b\d{1,2}-\d{1,2}-\d{4}\b",
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            value,
        )

        if not match:
            continue

        result = parse_numeric_date(
            match.group(
                0
            )
        )

        if result is None:
            continue

        result[
            "temporal_type"
        ] = "ABSOLUTE_DATE"

        result[
            "chronology_usable"
        ] = True

        return result

    return None


def parse_year_month(
    value: str,
) -> dict[str, object] | None:
    """Parse YYYY-MM or YYYY/MM."""

    match = re.fullmatch(
        r"(\d{4})[-/](\d{1,2})",
        value.strip(),
    )

    if not match:
        return None

    year = int(
        match.group(
            1
        )
    )

    month = int(
        match.group(
            2
        )
    )

    if (
        not valid_year(
            year
        )
        or not 1 <= month <= 12
    ):
        return None

    return {
        "temporal_type": "MONTH_YEAR",
        "normalized_date": (
            f"{year:04d}-{month:02d}"
        ),
        "year": year,
        "month": month,
        "day": None,
        "status": "normalized",
        "confidence": "high",
        "chronology_usable": True,
    }


def parse_partial_numeric_date(
    value: str,
) -> dict[str, object] | None:
    """Parse MM/DD or MM-DD without a year."""

    match = re.fullmatch(
        r"(\d{1,2})[/-](\d{1,2})",
        value.strip(),
    )

    if not match:
        return None

    month = int(
        match.group(
            1
        )
    )

    day = int(
        match.group(
            2
        )
    )

    if not (
        1 <= month <= 12
        and 1 <= day <= 31
    ):
        return None

    return {
        "temporal_type": "PARTIAL_DATE",
        "normalized_date": None,
        "year": None,
        "month": month,
        "day": day,
        "status": "normalized",
        "confidence": "medium",
        "chronology_usable": False,
    }


def parse_flexible_month_expression(
    value: str,
) -> dict[str, object] | None:
    """Parse ordinal, reversed, and embedded month-name dates."""

    cleaned = (
        value.casefold()
        .replace(",", " ")
        .replace(".", "")
    )

    cleaned = remove_ordinal_suffixes(
        cleaned
    )

    cleaned = re.sub(
        r"\bof\b",
        " ",
        cleaned,
    )

    cleaned = " ".join(
        cleaned.split()
    )

    # Month Day Year
    match = re.search(
        rf"\b({MONTH_PATTERN})\s+"
        r"(\d{1,2})\s+"
        r"(\d{4})\b",
        cleaned,
    )

    if match:
        month = MONTHS[
            match.group(
                1
            )
        ]

        day = int(
            match.group(
                2
            )
        )

        year = int(
            match.group(
                3
            )
        )

        try:
            parsed = datetime(
                year,
                month,
                day,
            )

        except ValueError:
            return None

        if not valid_year(
            year
        ):
            return None

        return {
            "temporal_type": (
                "ABSOLUTE_DATE"
            ),
            "normalized_date": (
                parsed.strftime(
                    "%Y-%m-%d"
                )
            ),
            "year": year,
            "month": month,
            "day": day,
            "status": "normalized",
            "confidence": "high",
            "chronology_usable": True,
        }

    # Day Month Year
    match = re.search(
        rf"\b(\d{{1,2}})\s+"
        rf"({MONTH_PATTERN})\s+"
        r"(\d{4})\b",
        cleaned,
    )

    if match:
        day = int(
            match.group(
                1
            )
        )

        month = MONTHS[
            match.group(
                2
            )
        ]

        year = int(
            match.group(
                3
            )
        )

        try:
            parsed = datetime(
                year,
                month,
                day,
            )

        except ValueError:
            return None

        if not valid_year(
            year
        ):
            return None

        return {
            "temporal_type": (
                "ABSOLUTE_DATE"
            ),
            "normalized_date": (
                parsed.strftime(
                    "%Y-%m-%d"
                )
            ),
            "year": year,
            "month": month,
            "day": day,
            "status": "normalized",
            "confidence": "high",
            "chronology_usable": True,
        }

    # Year Month
    match = re.fullmatch(
        rf"(\d{{4}})\s+"
        rf"({MONTH_PATTERN})",
        cleaned,
    )

    if match:
        year = int(
            match.group(
                1
            )
        )

        month = MONTHS[
            match.group(
                2
            )
        ]

        if not valid_year(
            year
        ):
            return None

        return {
            "temporal_type": (
                "MONTH_YEAR"
            ),
            "normalized_date": (
                f"{year:04d}-{month:02d}"
            ),
            "year": year,
            "month": month,
            "day": None,
            "status": "normalized",
            "confidence": "high",
            "chronology_usable": True,
        }

    # Month Day
    match = re.search(
        rf"\b({MONTH_PATTERN})\s+"
        r"(\d{1,2})\b",
        cleaned,
    )

    if match:
        month = MONTHS[
            match.group(
                1
            )
        ]

        day = int(
            match.group(
                2
            )
        )

        if not 1 <= day <= 31:
            return None

        return {
            "temporal_type": (
                "PARTIAL_DATE"
            ),
            "normalized_date": None,
            "year": None,
            "month": month,
            "day": day,
            "status": "normalized",
            "confidence": "medium",
            "chronology_usable": False,
        }

    # Month Year
    match = re.fullmatch(
        rf"({MONTH_PATTERN})\s+"
        r"(\d{4})",
        cleaned,
    )

    if match:
        month = MONTHS[
            match.group(
                1
            )
        ]

        year = int(
            match.group(
                2
            )
        )

        if not valid_year(
            year
        ):
            return None

        return {
            "temporal_type": (
                "MONTH_YEAR"
            ),
            "normalized_date": (
                f"{year:04d}-{month:02d}"
            ),
            "year": year,
            "month": month,
            "day": None,
            "status": "normalized",
            "confidence": "high",
            "chronology_usable": True,
        }

    # Month only
    if re.fullmatch(
        MONTH_PATTERN,
        cleaned,
    ):
        return {
            "temporal_type": (
                "MONTH_REFERENCE"
            ),
            "normalized_date": None,
            "year": None,
            "month": MONTHS[
                cleaned
            ],
            "day": None,
            "status": "relative",
            "confidence": "medium",
            "chronology_usable": False,
        }

    return None


def parse_numeric_ordinal_date(
    value: str,
) -> dict[str, object] | None:
    """Parse forms such as '10 20th, 2014'."""

    cleaned = remove_ordinal_suffixes(
        value.casefold()
    )

    cleaned = cleaned.replace(
        ",",
        " ",
    )

    cleaned = " ".join(
        cleaned.split()
    )

    match = re.fullmatch(
        r"(\d{1,2})\s+"
        r"(\d{1,2})\s+"
        r"(\d{4})",
        cleaned,
    )

    if not match:
        return None

    month = int(
        match.group(
            1
        )
    )

    day = int(
        match.group(
            2
        )
    )

    year = int(
        match.group(
            3
        )
    )

    try:
        parsed = datetime(
            year,
            month,
            day,
        )

    except ValueError:
        return None

    if not valid_year(
        year
    ):
        return None

    return {
        "temporal_type": (
            "ABSOLUTE_DATE"
        ),
        "normalized_date": (
            parsed.strftime(
                "%Y-%m-%d"
            )
        ),
        "year": year,
        "month": month,
        "day": day,
        "status": "normalized",
        "confidence": "medium",
        "chronology_usable": True,
    }


def parse_dot_date(
    value: str,
) -> dict[str, object] | None:
    """Parse DD.MM.YYYY."""

    match = re.fullmatch(
        r"(\d{1,2})\."
        r"(\d{1,2})\."
        r"(\d{4})",
        value.strip(),
    )

    if not match:
        return None

    day = int(
        match.group(
            1
        )
    )

    month = int(
        match.group(
            2
        )
    )

    year = int(
        match.group(
            3
        )
    )

    try:
        parsed = datetime(
            year,
            month,
            day,
        )

    except ValueError:
        return None

    if not valid_year(
        year
    ):
        return None

    return {
        "temporal_type": (
            "ABSOLUTE_DATE"
        ),
        "normalized_date": (
            parsed.strftime(
                "%Y-%m-%d"
            )
        ),
        "year": year,
        "month": month,
        "day": day,
        "status": "normalized",
        "confidence": "high",
        "chronology_usable": True,
    }


def parse_weekday_reference(
    value: str,
) -> dict[str, object] | None:
    """Recognize weekday references that are not independently sortable."""

    cleaned = value.casefold().strip()

    cleaned = re.sub(
        r"^(?:on|this|last|next)\s+",
        "",
        cleaned,
    )

    if cleaned not in WEEKDAYS:
        return None

    return {
        "temporal_type": (
            "WEEKDAY_REFERENCE"
        ),
        "normalized_date": None,
        "year": None,
        "month": None,
        "day": None,
        "status": "relative",
        "confidence": "medium",
        "chronology_usable": False,
    }


def parse_time_only(
    value: str,
) -> dict[str, object] | None:
    """Recognize a clock time without a date."""

    match = re.fullmatch(
        r"(\d{1,2}):(\d{2})"
        r"\s*([APap][Mm])?",
        value.strip(),
    )

    if not match:
        return None

    hour = int(
        match.group(
            1
        )
    )

    minute = int(
        match.group(
            2
        )
    )

    meridiem = match.group(
        3
    )

    if minute > 59:
        return None

    if meridiem:
        if not 1 <= hour <= 12:
            return None
    else:
        if not 0 <= hour <= 23:
            return None

    return {
        "temporal_type": "TIME_ONLY",
        "normalized_date": None,
        "normalized_time": (
            value.strip()
        ),
        "year": None,
        "month": None,
        "day": None,
        "status": "relative",
        "confidence": "medium",
        "chronology_usable": False,
    }


def parse_reference_date(
    value: str,
) -> dict[str, object] | None:
    """Recognize contextual date references without a resolved date."""

    cleaned = value.casefold().strip()

    references = {
        "the effective date",
        "effective date",
        "this day",
        "that day",
        "these days",
    }

    if cleaned not in references:
        return None

    return {
        "temporal_type": (
            "REFERENCE_DATE"
        ),
        "normalized_date": None,
        "year": None,
        "month": None,
        "day": None,
        "status": "relative",
        "confidence": "medium",
        "chronology_usable": False,
    }


def parse_year(
    value: str,
) -> dict[str, object] | None:
    """Parse a standalone year."""

    if not re.fullmatch(
        r"\d{4}",
        value,
    ):
        return None

    year = int(
        value
    )

    if not valid_year(
        year
    ):
        return None

    return {
        "temporal_type": "YEAR",
        "normalized_date": None,
        "year": year,
        "month": None,
        "day": None,
        "status": "normalized",
        "confidence": "high",
    }


def parse_month_expression(
    value: str,
) -> dict[str, object] | None:
    """Parse month-name date expressions."""

    cleaned = (
        value.casefold()
        .replace(",", " ")
        .replace(".", "")
    )

    cleaned = " ".join(
        cleaned.split()
    )

    parts = cleaned.split()

    if not parts:
        return None

    month_number = MONTHS.get(
        parts[0]
    )

    if month_number is None:
        return None

    # Month Year
    if (
        len(parts) == 2
        and parts[1].isdigit()
        and len(parts[1]) == 4
    ):
        year = int(
            parts[1]
        )

        if not valid_year(
            year
        ):
            return None

        return {
            "temporal_type": (
                "MONTH_YEAR"
            ),
            "normalized_date": (
                f"{year:04d}-"
                f"{month_number:02d}"
            ),
            "year": year,
            "month": month_number,
            "day": None,
            "status": "normalized",
            "confidence": "high",
        }

    # Month Day
    if (
        len(parts) == 2
        and parts[1].isdigit()
    ):
        day = int(
            parts[1]
        )

        if not (
            1 <= day <= 31
        ):
            return None

        return {
            "temporal_type": (
                "PARTIAL_DATE"
            ),
            "normalized_date": None,
            "year": None,
            "month": month_number,
            "day": day,
            "status": "normalized",
            "confidence": "medium",
        }

    # Month Day Year
    if (
        len(parts) == 3
        and parts[1].isdigit()
        and parts[2].isdigit()
        and len(parts[2]) == 4
    ):
        day = int(
            parts[1]
        )

        year = int(
            parts[2]
        )

        try:
            parsed = datetime(
                year,
                month_number,
                day,
            )

        except ValueError:
            return None

        if not valid_year(
            year
        ):
            return None

        return {
            "temporal_type": (
                "ABSOLUTE_DATE"
            ),
            "normalized_date": (
                parsed.strftime(
                    "%Y-%m-%d"
                )
            ),
            "year": year,
            "month": month_number,
            "day": day,
            "status": "normalized",
            "confidence": "high",
        }

    return None


def parse_date_range(
    value: str,
) -> dict[str, object] | None:
    """Recognize simple year ranges."""

    match = re.fullmatch(
        r"(?:from\s+)?"
        r"(\d{4})"
        r"\s*(?:-|â€“|â€”|to|through)\s*"
        r"(\d{4})",
        value.casefold(),
    )

    if not match:
        return None

    start_year = int(
        match.group(1)
    )

    end_year = int(
        match.group(2)
    )

    if not (
        valid_year(
            start_year
        )
        and valid_year(
            end_year
        )
    ):
        return None

    if end_year < start_year:
        return None

    return {
        "temporal_type": (
            "DATE_RANGE"
        ),
        "normalized_date": None,
        "year": None,
        "month": None,
        "day": None,
        "start_year": start_year,
        "end_year": end_year,
        "status": "normalized",
        "confidence": "high",
    }


def parse_relative_date(
    value: str,
) -> dict[str, object] | None:
    """Recognize relative temporal expressions."""

    normalized = value.casefold()

    words = set(
        re.findall(
            r"[a-z]+",
            normalized,
        )
    )

    if words.intersection(
        RELATIVE_TERMS
    ):
        return {
            "temporal_type": (
                "RELATIVE_DATE"
            ),
            "normalized_date": None,
            "year": None,
            "month": None,
            "day": None,
            "status": "relative",
            "confidence": "medium",
        }

    relative_patterns = [
        r"\bago\b",
        r"\blast\s+\w+",
        r"\bnext\s+\w+",
        r"\bprevious\s+\w+",
        r"\bfollowing\s+\w+",
        r"\bcouple\s+of\s+\w+\s+ago\b",
    ]

    for pattern in relative_patterns:
        if re.search(
            pattern,
            normalized,
        ):
            return {
                "temporal_type": (
                    "RELATIVE_DATE"
                ),
                "normalized_date": None,
                "year": None,
                "month": None,
                "day": None,
                "status": "relative",
                "confidence": "medium",
            }

    return None


def parse_recurring_time(
    value: str,
) -> dict[str, object] | None:
    """Recognize recurring temporal expressions."""

    normalized = value.casefold()

    recurring_patterns = [
        r"\beach\s+(?:day|week|month|year)\b",
        r"\bevery\s+(?:day|week|month|year)\b",
        r"\bdaily\b",
        r"\bweekly\b",
        r"\bmonthly\b",
        r"\byearly\b",
        r"\bannually\b",
    ]

    for pattern in recurring_patterns:
        if re.search(
            pattern,
            normalized,
        ):
            return {
                "temporal_type": (
                    "RECURRING_TIME"
                ),
                "normalized_date": None,
                "year": None,
                "month": None,
                "day": None,
                "status": "normalized",
                "confidence": "medium",
            }

    return None


def parse_season_reference(
    value: str,
) -> dict[str, object] | None:
    """Recognize broad seasonal references."""

    normalized = value.casefold()

    words = set(
        re.findall(
            r"[a-z]+",
            normalized,
        )
    )

    if not words.intersection(
        SEASON_TERMS
    ):
        return None

    return {
        "temporal_type": (
            "SEASONAL_REFERENCE"
        ),
        "normalized_date": None,
        "year": None,
        "month": None,
        "day": None,
        "status": "relative",
        "confidence": "low",
    }


def normalize_temporal_value(
    value: str,
) -> dict[str, object]:
    """Classify and normalize one temporal expression."""

    cleaned = clean_temporal_value(
        value
    )

    if not cleaned:
        return {
            "temporal_type": "REVIEW",
            "normalized_date": None,
            "year": None,
            "month": None,
            "day": None,
            "status": "review",
            "confidence": "low",
            "chronology_usable": False,
            "reason": (
                "Empty temporal value."
            ),
        }

    parsers = [
        parse_datetime_expression,
        parse_numeric_date,
        parse_embedded_numeric_date,
        parse_dot_date,
        parse_year_month,
        parse_year,
        parse_date_range,
        parse_flexible_month_expression,
        parse_numeric_ordinal_date,
        parse_partial_numeric_date,
        parse_recurring_time,
        parse_reference_date,
        parse_weekday_reference,
        parse_relative_date,
        parse_season_reference,
        parse_time_only,
    ]

    for parser in parsers:
        result = parser(
            cleaned
        )

        if result is None:
            continue

        if (
            "chronology_usable"
            not in result
        ):
            result[
                "chronology_usable"
            ] = (
                result.get(
                    "status"
                )
                == "normalized"
                and result.get(
                    "temporal_type"
                )
                in {
                    "ABSOLUTE_DATE",
                    "ABSOLUTE_DATETIME",
                    "MONTH_YEAR",
                    "YEAR",
                    "DATE_RANGE",
                }
            )

        result[
            "reason"
        ] = (
            f"Recognized by "
            f"{parser.__name__}."
        )

        return result

    return {
        "temporal_type": "REVIEW",
        "normalized_date": None,
        "year": None,
        "month": None,
        "day": None,
        "status": "review",
        "confidence": "low",
        "chronology_usable": False,
        "reason": (
            "Temporal expression could "
            "not be normalized confidently."
        ),
    }


def build_temporal_store(
    entity_store: dict[str, object],
) -> dict[str, object]:
    """Build normalized temporal records from DATE entities."""

    temporal_entities = []

    type_counts = Counter()
    status_counts = Counter()

    occurrence_count = 0
    temporal_association_occurrences = 0
    chronology_usable_occurrences = 0

    for entity in entity_store.get(
        "entities",
        []
    ):
        if not isinstance(
            entity,
            dict,
        ):
            continue

        if entity.get(
            "entity_type"
        ) != "DATE":
            continue

        canonical_value = str(
            entity.get(
                "canonical_value",
                "",
            )
        )

        normalization = (
            normalize_temporal_value(
                canonical_value
            )
        )

        temporal_type = normalization[
            "temporal_type"
        ]

        type_counts[
            temporal_type
        ] += 1

        status_counts[
            normalization[
                "status"
            ]
        ] += 1

        occurrences = entity.get(
            "occurrences",
            []
        )

        if not isinstance(
            occurrences,
            list,
        ):
            occurrences = []

        normalized_occurrences = []

        for occurrence in occurrences:
            if not isinstance(
                occurrence,
                dict,
            ):
                continue

            occurrence_count += 1

            evidence_usable = (
                bool(
                    occurrence.get(
                        "usable_for_relationships"
                    )
                )
                and not bool(
                    occurrence.get(
                        "is_boilerplate"
                    )
                )
            )

            temporal_association_usable = (
                normalization[
                    "status"
                ]
                != "review"
                and evidence_usable
            )

            chronology_usable = (
                bool(
                    normalization.get(
                        "chronology_usable",
                        False,
                    )
                )
                and evidence_usable
            )

            if temporal_association_usable:
                temporal_association_occurrences += 1

            if chronology_usable:
                chronology_usable_occurrences += 1

            normalized_occurrence = dict(
                occurrence
            )

            normalized_occurrence[
                "temporal_association_usable"
            ] = (
                temporal_association_usable
            )

            normalized_occurrence[
                "timeline_usable"
            ] = (
                chronology_usable
            )

            normalized_occurrences.append(
                normalized_occurrence
            )

        temporal_entities.append(
            {
                "source_entity_id": (
                    entity.get(
                        "entity_id"
                    )
                ),
                "original_value": (
                    canonical_value
                ),
                "temporal_type": (
                    temporal_type
                ),
                "normalized_date": (
                    normalization.get(
                        "normalized_date"
                    )
                ),
                "normalized_time": (
                    normalization.get(
                        "normalized_time"
                    )
                ),
                "year": (
                    normalization.get(
                        "year"
                    )
                ),
                "month": (
                    normalization.get(
                        "month"
                    )
                ),
                "day": (
                    normalization.get(
                        "day"
                    )
                ),
                "start_year": (
                    normalization.get(
                        "start_year"
                    )
                ),
                "end_year": (
                    normalization.get(
                        "end_year"
                    )
                ),
                "status": (
                    normalization[
                        "status"
                    ]
                ),
                "confidence": (
                    normalization[
                        "confidence"
                    ]
                ),
                "chronology_usable": (
                    normalization.get(
                        "chronology_usable",
                        False,
                    )
                ),
                "reason": (
                    normalization[
                        "reason"
                    ]
                ),
                "occurrence_count": (
                    len(
                        normalized_occurrences
                    )
                ),
                "occurrences": (
                    normalized_occurrences
                ),
            }
        )

    temporal_entities.sort(
        key=lambda entity: (
            entity[
                "status"
            ] == "review",
            entity[
                "year"
            ]
            if isinstance(
                entity[
                    "year"
                ],
                int,
            )
            else 9999,
            str(
                entity[
                    "original_value"
                ]
            ).casefold(),
        )
    )

    return {
        "source_document_count": (
            entity_store.get(
                "document_count",
                0,
            )
        ),
        "unique_date_entity_count": (
            len(
                temporal_entities
            )
        ),
        "date_occurrence_count": (
            occurrence_count
        ),
        "temporal_association_occurrence_count": (
            temporal_association_occurrences
        ),
        "timeline_usable_occurrence_count": (
            chronology_usable_occurrences
        ),
        "temporal_type_counts": dict(
            sorted(
                type_counts.items()
            )
        ),
        "status_counts": dict(
            sorted(
                status_counts.items()
            )
        ),
        "temporal_entities": (
            temporal_entities
        ),
    }

def save_temporal_store(
    store: dict[str, object],
    path: Path,
) -> None:
    """Save temporal store."""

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
    """Print temporal normalization summary."""

    print(
        "\nTEMPORAL NORMALIZATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Documents:",
        store[
            "source_document_count"
        ],
    )

    print(
        "Unique DATE entities:",
        store[
            "unique_date_entity_count"
        ],
    )

    print(
        "DATE occurrences:",
        store[
            "date_occurrence_count"
        ],
    )

    print(
        "Recognized temporal occurrences:",
        store[
            "temporal_association_occurrence_count"
        ],
    )

    print(
        "Chronologically usable occurrences:",
        store[
            "timeline_usable_occurrence_count"
        ],
    )

    print(
        "\nTemporal types:"
    )

    for temporal_type, count in (
        store[
            "temporal_type_counts"
        ].items()
    ):
        print(
            f"  {temporal_type}: "
            f"{count}"
        )

    print(
        "\nStatuses:"
    )

    for status, count in (
        store[
            "status_counts"
        ].items()
    ):
        print(
            f"  {status}: "
            f"{count}"
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Normalize temporal expressions "
            "from forensic DATE entities."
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
            DEFAULT_TEMPORAL_STORE
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Normalize temporal entities."""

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
        "Normalizing DATE entities..."
    )

    temporal_store = (
        build_temporal_store(
            entity_store
        )
    )

    save_temporal_store(
        temporal_store,
        args.output,
    )

    print_summary(
        temporal_store
    )

    print(
        f"\nOutput: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()
