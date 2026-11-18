"""Dates an attachment shows only because it was opened, and the dates it really stores.

LibreOffice recalculates a spreadsheet's TODAY() and NOW() formulas, and
updates a Word file's date fields, while converting it. A 2001 credit
worksheet then reads "DATE | 11/17/2026": the day it was read, not anything
the file holds (Issue 40). Two things are done about it:

- any date in a converted attachment's text that equals the day of reading
  is marked as such;
- for a spreadsheet, the value each TODAY() or NOW() cell had when the file
  was last calculated and saved is read from the file itself (.xls through
  7-Zip and the cell records of its Workbook stream, .xlsx from its sheet
  XML), without recalculating anything. When the marked dates and the
  stored cells match one for one, the stored date takes the reading date's
  place; the file's last calculation time is also given as a part of its
  own.
"""

import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path


MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

# How spreadsheets and documents commonly show a date, and how to write a date the same way.
FORMS = (
    lambda d: f"{DAYS[d.weekday()]}, {MONTHS[d.month - 1]} {d.day}, {d.year}",
    lambda d: f"{MONTHS[d.month - 1]} {d.day}, {d.year}",
    lambda d: f"{MONTHS[d.month - 1][:3]} {d.day}, {d.year}",
    lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}",
    lambda d: f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}",
    lambda d: f"{d.day:02d}-{MONTHS[d.month - 1][:3]}-{d.year}",
    lambda d: f"{d.day}-{MONTHS[d.month - 1][:3]}-{d.year}",
    lambda d: f"{d.day:02d}-{MONTHS[d.month - 1][:3]}-{d.year % 100:02d}",
    lambda d: f"{d.day}-{MONTHS[d.month - 1][:3]}-{d.year % 100:02d}",
    lambda d: d.isoformat(),
    lambda d: f"{d.month:02d}/{d.day:02d}/{d.year}",
    lambda d: f"{d.month}/{d.day}/{d.year}",
    lambda d: f"{d.day:02d}/{d.month:02d}/{d.year}",
    lambda d: f"{d.day}/{d.month}/{d.year}",
    lambda d: f"{d.day:02d}.{d.month:02d}.{d.year}",
    lambda d: f"{d.month:02d}/{d.day:02d}/{d.year % 100:02d}",
    lambda d: f"{d.month}/{d.day}/{d.year % 100:02d}",
)

READING_NOTE = "[the day this file was read: a date formula or date field shows the day the file is opened, not a date the file stores]"
SEVEN_ZIP_PLACES = (r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe")
# Excel's function numbers for TODAY and NOW in a formula's tokens.
VOLATILE = {221: "TODAY", 74: "NOW"}


def reading_pattern(
    days: set[date],
) -> tuple[re.Pattern, dict[str, int]]:
    """A pattern finding the reading days in any common form, and which form each text is."""

    forms = {}

    for day in days:
        for number, form in enumerate(FORMS):
            forms.setdefault(form(day), number)

    texts = sorted(forms, key=len, reverse=True)
    pattern = re.compile(r"(?<![\w/.-])(?:" + "|".join(re.escape(text) for text in texts) + r")(?![\w/-]|\.\d)")

    return pattern, forms


def seven_zip() -> str | None:
    found = shutil.which("7z")

    return found or next((place for place in SEVEN_ZIP_PLACES if Path(place).is_file()), None)


def excel_time(
    serial: float,
    date_1904: bool = False,
) -> datetime:
    base = datetime(1904, 1, 1) if date_1904 else datetime(1899, 12, 30)

    return base + timedelta(days=serial)


def xls_volatile_cells(
    path: Path,
) -> list[dict[str, object]]:
    """TODAY() and NOW() cells of an .xls, with the value stored when it was last calculated.

    The Workbook stream is extracted by 7-Zip from a copy; its FORMULA records
    hold each formula's tokens and its last result. Nothing is recalculated.
    """

    tool = seven_zip()

    if tool is None:
        return []

    with tempfile.TemporaryDirectory(prefix="fai") as folder:
        copy = Path(folder) / "book.xls"
        shutil.copyfile(path, copy)
        subprocess.run([tool, "e", str(copy), f"-o{folder}", "-y", "Workbook", "Book"], capture_output=True, timeout=60)
        stream = next((Path(folder) / name for name in ("Workbook", "Book") if (Path(folder) / name).is_file()), None)

        if stream is None:
            return []

        data = stream.read_bytes()

    return biff_volatile_cells(data)


def biff_volatile_cells(
    data: bytes,
) -> list[dict[str, object]]:
    """TODAY() and NOW() cells in a BIFF8 Workbook stream, with their stored results."""

    cells, position, sheet, date_1904 = [], 0, -1, False

    while position + 4 <= len(data):
        kind, size = struct.unpack_from("<HH", data, position)
        record = data[position + 4 : position + 4 + size]
        position += 4 + size

        if kind == 0x0809:  # BOF: the workbook globals, then each sheet
            sheet += 1
        elif kind == 0x0022 and size >= 2:  # DATEMODE
            date_1904 = struct.unpack_from("<H", record)[0] == 1
        elif kind == 0x0006 and size >= 22:  # FORMULA
            row, column = struct.unpack_from("<HH", record)
            result = record[6:14]
            length = struct.unpack_from("<H", record, 20)[0]
            tokens = record[22 : 22 + length]
            function = next(
                (
                    VOLATILE[struct.unpack_from("<H", tokens, index + 1)[0]]
                    for index in range(len(tokens) - 2)
                    if tokens[index] in (0x21, 0x41, 0x61) and struct.unpack_from("<H", tokens, index + 1)[0] in VOLATILE
                ),
                None,
            )

            # A result ending in FF FF is text, a truth value or an error, not a number.
            if function and result[6:8] != b"\xff\xff":
                serial = struct.unpack("<d", result)[0]
                cells.append({"sheet": sheet, "row": row, "column": column, "function": function, "stored": excel_time(serial, date_1904)})

    return sorted(cells, key=lambda cell: (cell["sheet"], cell["row"], cell["column"]))


CELL = re.compile(r"<c\b[^>]*\br=\"([A-Z]+)(\d+)\"[^>]*>(.*?)</c>", re.DOTALL)


def xlsx_volatile_cells(
    path: Path,
) -> list[dict[str, object]]:
    """TODAY() and NOW() cells of an .xlsx, with their saved values (the <v> next to each <f>)."""

    cells = []

    with zipfile.ZipFile(path) as archive:
        workbook = archive.read("xl/workbook.xml").decode("utf-8", "replace") if "xl/workbook.xml" in archive.namelist() else ""
        date_1904 = 'date1904="1"' in workbook or "date1904=\"true\"" in workbook
        sheets = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),
        )

        for number, name in enumerate(sheets, start=1):
            for column, row, inner in CELL.findall(archive.read(name).decode("utf-8", "replace")):
                formula = re.search(r"<f[^>]*>(.*?)</f>", inner, re.DOTALL)
                value = re.search(r"<v>([^<]*)</v>", inner)

                if not (formula and value) or not re.search(r"\b(TODAY|NOW)\s*\(", formula.group(1), re.IGNORECASE):
                    continue

                try:
                    stored = excel_time(float(value.group(1)), date_1904)
                except ValueError:
                    continue

                index = 0

                for letter in column:
                    index = index * 26 + ord(letter) - 64

                function = re.search(r"\b(TODAY|NOW)\s*\(", formula.group(1), re.IGNORECASE).group(1).upper()
                cells.append({"sheet": number, "row": int(row) - 1, "column": index - 1, "function": function, "stored": stored})

    return sorted(cells, key=lambda cell: (cell["sheet"], cell["row"], cell["column"]))


def volatile_cells(
    path: Path,
) -> list[dict[str, object]]:
    """A spreadsheet's TODAY() and NOW() cells with their stored values; [] for anything else or on failure."""

    try:
        if path.suffix.lower() == ".xls":
            return xls_volatile_cells(path)

        if path.suffix.lower() == ".xlsx":
            return xlsx_volatile_cells(path)

    except (OSError, ValueError, zipfile.BadZipFile, struct.error, subprocess.SubprocessError):
        return []

    return []


def when(
    moment: datetime,
) -> str:
    """'19 Nov 2001 13:00', or '19 Nov 2001' for a date with no time."""

    day = f"{moment.day} {MONTHS[moment.month - 1][:3]} {moment.year}"

    return day if (moment.hour, moment.minute) == (0, 0) else f"{day} {moment:%H:%M}"


def column_name(
    index: int,
) -> str:
    name = ""
    index += 1

    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name

    return name


def fix_reading_dates(
    parts: list[dict[str, str]],
    days: set[date],
    cells: list[dict[str, object]] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Mark the reading days in an attachment's text; put back stored dates where they match one for one.

    Returns the parts and the counts: dates marked as the reading day,
    dates replaced by the value the file stores.
    """

    cells = cells or []
    pattern, forms = reading_pattern(days)
    found = sum(len(pattern.findall(part.get("text") or "")) for part in parts)
    restore = bool(cells) and found == len(cells)
    counts = {"marked": 0, "restored": 0}
    queue = list(cells)

    def replace(match: re.Match) -> str:
        shown = match.group(0)

        if restore:
            cell = queue.pop(0)
            counts["restored"] += 1
            stored = FORMS[forms[shown]](cell["stored"].date())

            return f"{stored} [the value the file stores for its {cell['function']}() formula, last calculated {when(cell['stored'])}; opening the file showed {shown}]"

        counts["marked"] += 1

        return f"{shown} {READING_NOTE}"

    fixed = [{**part, "text": pattern.sub(replace, part.get("text") or "")} for part in parts]

    # The last calculation time is a fact about the file in its own right.
    if cells:
        places = "; ".join(f"sheet {cell['sheet']}, cell {column_name(cell['column'])}{cell['row'] + 1}" for cell in cells[:6])
        times = sorted({when(cell["stored"]) for cell in cells})
        fixed.append(
            {
                "label": "Date formulas",
                "text": (
                    f"This spreadsheet has {len(cells)} cell{'s' if len(cells) > 1 else ''} with TODAY() or NOW() ({places}"
                    f"{'; ...' if len(cells) > 6 else ''}). Opened, such a cell shows the day it is opened; the values saved in the file "
                    f"show it was last calculated on {', '.join(times)}."
                ),
            }
        )

    return fixed, counts
