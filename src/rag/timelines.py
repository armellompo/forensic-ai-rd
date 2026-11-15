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
    "line, each in the form: date, time — what happened [Source n]. Give the time of day when the passage gives one, "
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


def tidy_timeline(
    events: list[dict[str, object]],
    passages: list[dict[str, object]],
) -> tuple[list[dict[str, object]], str]:
    """Times from the sources, one line per event, and date order; returns the events and what was done."""

    readings = []
    added = 0

    for event in events:
        reading = read_when(event["time"])

        if reading and reading["key"][3] < 0:
            clock = time_from_source(event, reading, passages)

            if clock:
                event = {**event, "time": f"{event['time']}, {clock}"}
                reading = read_when(event["time"])
                added += 1

        readings.append((event, reading))

    kept = []
    merged = 0

    for event, reading in readings:
        twin = None

        for index, (other, other_reading) in enumerate(kept):
            if not (reading and other_reading and reading["key"][:3] == other_reading["key"][:3]):
                continue

            # Two different times on the same day are two events.
            if reading["key"][3] >= 0 and other_reading["key"][3] >= 0 and reading["key"][3] != other_reading["key"][3]:
                continue

            words, other_words = content_words(event["said"]), content_words(other["said"])

            if words and other_words and len(words & other_words) / len(words | other_words) >= SAME_EVENT:
                twin = index
                break

        if twin is None:
            kept.append((event, reading))
            continue

        merged += 1
        other, other_reading = kept[twin]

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

    done = []

    if added:
        done.append(f"added {added} time{'s' if added > 1 else ''} from the cited passage{'s' if added > 1 else ''}")

    if merged:
        done.append(f"merged {merged} event{'s' if merged > 1 else ''} given twice")

    if ordered and len(kept) > 1:
        done.append("put the events in date and time order")

    said = ("The code then " + ", ".join(done[:-1]) + (" and " if len(done) > 1 else "") + done[-1] + ".") if done else ""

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

    lines = [f"{event['time']} — {event['said']}" + (f" [Source {event['source']}]" if event.get("source") else "") for event in events]

    return "\n".join(before + lines + after)
