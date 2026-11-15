"""Timelines of documents: the passages that give dates, and the model's dated lines read as events.

A mailbox's timeline is built by code from the message headers
(src/rag/mailbox.timeline_messages). A document has no headers, so the
language model reads its dated passages and answers one event per line
("date, time — what happened [Source n]"). The code then reads those lines
as events, adds the time the cited passage gives right after the same
date, merges an event given twice, and puts the events in date and time
order (Experiment 54). What each event says stays the model's reading.
"""

import re
from collections import Counter


# "Create a timeline of the events", "in chronological order".
TIMELINE_ASKED = re.compile(
    r"\b(?:time ?line|chronolog\w*|sequence of events|in (?:chronological|time) order|what happened when)\b",
    re.IGNORECASE,
)
TIMELINE_HINT = (
    "The question asks for a timeline. Answer with the dated events the passages state, oldest first, one event per "
    "line, each in the form: date, time — what happened, in at most 15 words [Source n]. Give the time of day when the passage gives one, "
    "and write each date as the passage gives it. Give each event once. Leave out events without a date. Do not add "
    "events the passages do not state."
)

TIMELINE_LINE = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])?\s*\**(?P<when>[^—–]{3,60}?)\**\s+(?:[—–]|-)\s+(?P<what>.+?)\s*$")
TIMELINE_COLON_LINE = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])?\s*\**(?P<when>[^:]{3,40}?\d[^:]{0,20}?)\**:\s+(?P<what>.+?)\s*$")
CLOCK = r"\d{1,2}[:.]\d{2}(?:\s*(?:to|-|–)\s*\d{1,2}[:.]\d{2})?(?:\s*[ap]\.?m\.?\b)?"
# "12 October 2026 — 02:10 — the guard sees a van": the time belongs to the date.
LEADING_TIME = re.compile(rf"^(?P<time>{CLOCK})\s*(?:[—–:]|-)\s*(?P<what>.+)$", re.IGNORECASE)

MONTH_NAMES = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
MONTHS = {name: number for number, name in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
MONTH = rf"(?P<month>{MONTH_NAMES})\.?"
YEAR = r"(?P<year>(?:1[89]|20)\d{2})"
# Dates as written, most precise first. Numbers such as 3/4/2015 are left
# out: the day and the month cannot be told apart.
DATE_FORMS = (
    re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH},?\s+{YEAR}\b", re.IGNORECASE),
    re.compile(rf"\b{MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+{YEAR}\b", re.IGNORECASE),
    re.compile(rf"\b{YEAR}-(?P<month_number>\d{{2}})-(?P<day>\d{{2}})\b"),
    re.compile(rf"\b{MONTH},?\s+{YEAR}\b", re.IGNORECASE),
    re.compile(rf"\b{YEAR}\b"),
)
NUMERIC_DATE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")
TIME = re.compile(r"\b(?P<hour>\d{1,2})[:.](?P<minute>\d{2})\b(?:\s*(?P<half>[ap])\.?m\.?\b)?", re.IGNORECASE)

# Passages for a timeline: those with the most dates and times.
DATE_MENTION = re.compile(
    rf"\b(?:(?:1[89]|20)\d{{2}}|\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}|{MONTH_NAMES}\.? \d{{1,2}}\b|\d{{1,2}} {MONTH_NAMES}\b)",
    re.IGNORECASE,
)
TIME_MENTION = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?[ap]\.?m\.?(?!\w)", re.IGNORECASE)
TIMELINE_MOST = 14
# A date in at least this share of a document's passages (a running head such
# as "OCTOBER TERM, 1967" on every page of a court opinion) says nothing about
# which passage holds events (Experiment 54).
RUNNING_DATE_SHARE = 0.3
TIMELINE_WORDS = 1100
TIMELINE_MATCHES = 2

# Two lines of the same day saying much the same thing are one event.
SAME_EVENT = 0.6
# A line is cited again to a passage that gives its date and holds at least
# this share of its words.
SAME_SOURCE = 0.5
COMMON_WORDS = {"a", "an", "the", "of", "to", "in", "on", "at", "by", "and", "is", "was", "were", "for", "with"}


def timeline_passages(
    question: str,
    chunks: list[dict[str, object]],
    search,
) -> list[dict[str, object]]:
    """The passages with the most dates and times (about 1,100 words), in document order, and the best search matches.

    A document's own timeline is often one short paragraph per event with one
    date and a time each; counting times too, and taking passages up to a
    number of words rather than six, keeps such lists whole (Experiment 54).
    """

    found = [[mention.lower() for mention in DATE_MENTION.findall(str(chunk.get("text") or ""))] for chunk in chunks]
    spread = Counter(mention for mentions in found for mention in set(mentions))
    running = {mention for mention, count in spread.items() if len(chunks) >= 6 and count >= RUNNING_DATE_SHARE * len(chunks)}
    scored = []

    for order, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        score = sum(1 for mention in found[order] if mention not in running) + len(TIME_MENTION.findall(text))

        if score:
            scored.append((score, order, len(text.split())))

    chosen = []
    words = 0

    for _, order, size in sorted(scored, key=lambda item: (-item[0], item[1])):
        if len(chosen) >= TIMELINE_MOST:
            break

        if chosen and words + size > TIMELINE_WORDS:
            continue

        chosen.append(order)
        words += size

    passages = [{**chunks[order], "evidence": chunks[order].get("text", "")} for order in sorted(chosen)]
    seen = {str(passage["evidence"]) for passage in passages}
    wanted = len(passages) + TIMELINE_MATCHES

    for hit in search(question, TIMELINE_MATCHES + len(passages)):
        if str(hit.get("evidence", "")) not in seen and len(passages) < wanted:
            passages.append(hit)
            seen.add(str(hit.get("evidence", "")))

    return passages


def timeline_events(
    answer: str,
) -> list[dict[str, object]]:
    """The answer's "date — what happened [Source n]" lines as events, in the model's order."""

    events = []

    for line in answer.splitlines():
        found = TIMELINE_LINE.match(line) or TIMELINE_COLON_LINE.match(line)

        if not found or not re.search(r"\d", found.group("when")):
            continue

        when = found.group("when").strip(" *,;")
        what = found.group("what")
        leading = LEADING_TIME.match(what)

        if leading:
            when = f"{when}, {leading.group('time')}"
            what = leading.group("what")

        sources = [int(number) for number in re.findall(r"\[Source (\d+)\]", what)]
        events.append(
            {
                "time": when,
                "said": " ".join(re.sub(r"\s*\[Source \d+\]", "", what).split()),
                "source": sources[0] if sources else None,
            }
        )

    return events


def read_when(
    when: str,
) -> dict[str, object] | None:
    """The date (and time) a "when" gives: its sort key and the date as written, or None."""

    for number, form in enumerate(DATE_FORMS):
        found = form.search(when)

        # "3/4/2015" is not read as just 2015, which would sort it first.
        if number == 3 and NUMERIC_DATE.search(when):
            return None

        if not found:
            continue

        parts = found.groupdict()
        month = MONTHS[parts["month"][:3].lower()] if parts.get("month") else int(parts.get("month_number") or 0)
        day = int(parts.get("day") or 0)

        if month > 12 or day > 31:
            continue

        minutes = -1
        clock = TIME.search(when[: found.start()] + " " + when[found.end() :])

        if clock:
            hour, minute = int(clock.group("hour")), int(clock.group("minute"))

            if clock.group("half"):
                hour = hour % 12 + (12 if clock.group("half").lower() == "p" else 0)

            if hour < 24 and minute < 60:
                minutes = hour * 60 + minute

        return {"key": (int(parts["year"]), month, day, minutes), "date": found.group(0)}

    return None


def time_from_source(
    event: dict[str, object],
    reading: dict[str, object],
    passages: list[dict[str, object]],
) -> str | None:
    """The time the cited passage gives right after the event's date ("11 October 2026, 22:15"), if it gives one."""

    number = event.get("source")

    if not number or not 1 <= number <= len(passages):
        return None

    text = " ".join(str(passages[number - 1].get("evidence", "")).split())
    times = {
        found.group(1)
        for found in re.finditer(rf"{re.escape(str(reading['date']))}[,\s]+(?:at\s+)?({CLOCK})", text, re.IGNORECASE)
    }

    return times.pop() if len(times) == 1 else None


def content_words(
    text: str,
) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - COMMON_WORDS


def passage_dates(
    text: str,
) -> set[tuple[int, int, int]]:
    """Every date a passage gives, as (year, month, day); 0 for a part it leaves out."""

    dates = set()

    for number, form in enumerate(DATE_FORMS):
        for found in form.finditer(text):
            parts = found.groupdict()
            month = MONTHS[parts["month"][:3].lower()] if parts.get("month") else int(parts.get("month_number") or 0)
            day = int(parts.get("day") or 0)

            if month <= 12 and day <= 31:
                dates.add((int(parts["year"]), month, day))

    return dates


def gives_date(
    key: tuple[int, int, int, int],
    dates: set[tuple[int, int, int]],
) -> bool:
    """True when a passage's dates include the event's day (or month, or year, when that is all the event gives)."""

    year, month, day = key[:3]

    if day:
        return (year, month, day) in dates

    if month:
        return any(date[:2] == (year, month) for date in dates)

    return any(date[0] == year for date in dates)


def passage_text(
    passages: list[dict[str, object]],
    number: object,
) -> str | None:
    if not isinstance(number, int) or not 1 <= number <= len(passages):
        return None

    return " ".join(str(passages[number - 1].get("evidence", "")).split())


def check_source(
    event: dict[str, object],
    reading: dict[str, object],
    passages: list[dict[str, object]],
) -> tuple[dict[str, object], bool, bool]:
    """(the event, whether a passage it cites gives its date, whether it was cited again).

    The model once dated the guard's sighting 11 October while citing the
    passage that says 12 October, and cited a heading ("Timeline") for the
    right line (Experiment 55). A line whose cited passage does not give its
    date is cited instead to the passage that gives that date and shares at
    least half of the line's words, if there is one.
    """

    cited = passage_text(passages, event.get("source"))

    if cited is not None and gives_date(reading["key"], passage_dates(cited)):
        return event, True, False

    words = content_words(event["said"])
    best = None

    for number in range(1, len(passages) + 1):
        text = passage_text(passages, number)

        if not words or not gives_date(reading["key"], passage_dates(text)):
            continue

        share = len(words & content_words(text)) / len(words)

        if share >= SAME_SOURCE and (best is None or share > best[0]):
            best = (share, number)

    if best:
        return {**event, "source": best[1]}, True, True

    return event, False, False


def tidy_timeline(
    events: list[dict[str, object]],
    passages: list[dict[str, object]],
) -> tuple[list[dict[str, object]], str]:
    """Each date checked against its source, times from the sources, one line per event, and date order.

    Returns the events and what the code did. An event whose date no
    passage it could cite gives keeps "check": the model may have worked it
    out ("23:52 the night before" a dated morning), or may be wrong.
    """

    readings = []
    added = recited = 0

    for event in events:
        reading = read_when(event["time"])
        supported = None

        if reading:
            event, supported, moved = check_source(event, reading, passages)
            recited += moved

        if reading and reading["key"][3] < 0:
            clock = time_from_source(event, reading, passages)

            if clock:
                event = {**event, "time": f"{event['time']}, {clock}"}
                reading = read_when(event["time"])
                added += 1

        readings.append(({**event, "check": supported is False}, reading))

    kept = []
    merged = dropped = 0

    for event, reading in readings:
        twin = None
        words = content_words(event["said"])

        for index, (other, other_reading) in enumerate(kept):
            if not (reading and other_reading):
                continue

            other_words = content_words(other["said"])

            if not (words and other_words and len(words & other_words) / len(words | other_words) >= SAME_EVENT):
                continue

            # Two different times are two events, on one day or two: a
            # statement's "23:52 the night before" and "08:10" share words.
            if reading["key"][3] >= 0 and other_reading["key"][3] >= 0 and reading["key"][3] != other_reading["key"][3]:
                continue

            if reading["key"][:3] != other_reading["key"][:3]:
                # The same line under two dates: keep the one its source gives.
                if event["check"] != other["check"]:
                    twin = index
                    break

                continue

            twin = index
            break

        if twin is None:
            kept.append((event, reading))
            continue

        other, other_reading = kept[twin]

        if reading["key"][:3] != other_reading["key"][:3]:
            dropped += 1

            if other["check"]:
                kept[twin] = (event, reading)

            continue

        merged += 1

        # Keep the line with a time, else the longer one; keep a source either gave.
        if reading["key"][3] > other_reading["key"][3] or (reading["key"][3] == other_reading["key"][3] and len(event["said"]) > len(other["said"])):
            kept[twin] = ({**event, "source": event.get("source") or other.get("source")}, reading)

        elif not other.get("source") and event.get("source"):
            kept[twin] = ({**other, "source": event["source"]}, other_reading)

    ordered = all(reading for _, reading in kept)
    before = [id(event) for event, _ in kept]

    if ordered:
        kept.sort(key=lambda pair: pair[1]["key"])

    # Said only when the model's order was not already right.
    ordered = ordered and [id(event) for event, _ in kept] != before
    unchecked = sum(1 for event, _ in kept if event["check"])

    def times(count: int, word: str) -> str:
        return f"{count} {word}{'s' if count > 1 else ''}"

    done = []

    if recited:
        done.append(f"cited {times(recited, 'event')} to the passage that gives {'their' if recited > 1 else 'its'} date")

    if added:
        done.append(f"added {times(added, 'time')} from the cited passage{'s' if added > 1 else ''}")

    if merged:
        done.append(f"merged {times(merged, 'event')} given twice")

    if dropped:
        done.append(f"left out {times(dropped, 'line')} repeating an event under a date {'their' if dropped > 1 else 'its'} source does not give")

    if ordered and len(kept) > 1:
        done.append("put the events in date and time order")

    said = ("The code then " + ", ".join(done[:-1]) + (" and " if len(done) > 1 else "") + done[-1] + ".") if done else ""

    if unchecked:
        said += (" " if said else "") + (
            f"{times(unchecked, 'event')} {'have dates' if unchecked > 1 else 'has a date'} not found in {'their' if unchecked > 1 else 'its'} "
            f"source: the model may have worked {'them' if unchecked > 1 else 'it'} out, or be wrong."
        )

    return [event for event, _ in kept], said


def timeline_answer(
    events: list[dict[str, object]],
    answer: str,
) -> str:
    """The answer rewritten from the tidied events, with the model's other lines kept before and after."""

    before, after = [], []
    seen_event = False

    for line in answer.splitlines():
        if not line.strip():
            continue

        if TIMELINE_LINE.match(line) or TIMELINE_COLON_LINE.match(line):
            seen_event = True
            continue

        (after if seen_event else before).append(line.strip())

    lines = [
        f"{event['time']} — {event['said']}"
        + (f" [Source {event['source']}]" if event.get("source") else "")
        + (" (date not found in its source)" if event.get("check") else "")
        for event in events
    ]

    return "\n".join(before + lines + after)
