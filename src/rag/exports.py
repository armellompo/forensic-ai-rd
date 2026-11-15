"""Files an investigator asks for on the question page.

"Put the e-mails between A and B in a spreadsheet", "Create a PDF with a
timeline of the messages from X", "Export that to Word": the question is
answered as usual, without the words about the file, and the answer is
written to the file. A list or a timeline goes in as a table, one row per
message; any other answer goes in as its text, with its list items as rows
when it has some. Each file names the file asked about, the question, the
time it was made and the sources cited, and says that it is a lead to
verify, as the page does.

Everything is written here or with libraries already used by the project:
the spreadsheet as plain Office Open XML (no extra package), the PDF with
PyMuPDF and the Word file with python-docx. Nothing leaves the computer.
"""

import csv
import html
import io
import re
import zipfile
from datetime import datetime
from pathlib import Path


FORMAT_NAMES = {
    "xlsx": "Excel spreadsheet",
    "csv": "CSV file",
    "pdf": "PDF",
    "docx": "Word document",
}

# The words for each kind of file, longest first.
FORMAT_WORDS = (
    ("xlsx", r"excel\s+(?:spreadsheet|sheet|file|workbook)|spreadsheet|excel|xlsx|workbook"),
    ("csv", r"csv(?:\s+file)?"),
    ("pdf", r"pdf(?:\s+(?:file|document|report))?"),
    ("docx", r"(?:ms\s+|microsoft\s+)?word\s+(?:document|doc|file)|docx(?:\s+file)?|document|report"),
)
# "in Word", "to Word", but not "a word": a bare "word" only after in, as, into or to.
BARE_WORD = r"(?:ms\s+|microsoft\s+)?word"
FORMAT = "|".join(f"(?P<{name}>{words})" for name, words in FORMAT_WORDS)

# A request, not a question about the file: "create ...", "can you put ...",
# "I need ...". "Did he create a spreadsheet?" is a question.
REQUEST_START = (
    r"^\s*(?:(?:please|kindly)\s+|(?:can|could|would|will)\s+you\s+(?:please\s+)?|"
    r"i(?:'d|\s+would)?\s+(?:like|need|want)(?:\s+you)?(?:\s+to)?\s+(?:have\s+)?|we\s+need(?:\s+to)?\s+)?"
)
REQUEST_VERB = (
    r"(?:create|make|generate|export|save|put|give(?:\s+me)?|produce|build|prepare|write|download|turn|convert|"
    r"compile|provide|list|show(?:\s+me)?|draw|get(?:\s+me)?|send(?:\s+me)?|a|an)\b"
)
ASKED = re.compile(REQUEST_START + REQUEST_VERB, re.IGNORECASE)
IN_FORMAT = re.compile(
    rf"\s*,?\s*\b(?:in|as|into|to)\s+(?:an?\s+|new\s+)?(?:{FORMAT}|(?P<bare>{BARE_WORD}))(?:\s+(?:file|format))?\b",
    re.IGNORECASE,
)
A_FORMAT_OF = re.compile(
    rf"\b(?:an?|new)\s+(?:{FORMAT})\s+(?:of|with|for|on|about|listing|containing|showing|that\s+(?:lists|shows|contains|has|gives))\s+",
    re.IGNORECASE,
)
A_FORMAT = re.compile(rf"\b(?:an?|new)\s+(?:{FORMAT})\b", re.IGNORECASE)
LEADING_REQUEST = re.compile(REQUEST_START + r"(?:create|make|generate|export|save|put|give(?:\s+me)?|produce|build|prepare|write|download|turn|convert|compile|provide|get(?:\s+me)?|send(?:\s+me)?)\s+", re.IGNORECASE)

# "Put that in a spreadsheet": the file is made from the previous answer.
BACK_REFERENCE = re.compile(
    r"^\s*(?:show\s+)?(?:(?:it|this|that|these|those|them)|the\s+(?:same\s+)?(?:above|previous|last|list|answer|"
    r"result|results|timeline|table|messages|e-?mails)(?:\s+(?:above|again))?|this\s+(?:list|answer|timeline|table)|"
    r"that\s+(?:list|answer|timeline|table))\s*(?:please)?\s*[.?!]*\s*$",
    re.IGNORECASE,
)

VERIFY_NOTE = (
    "Made by the offline forensic assistant. Every entry is a lead to verify against the source shown, not a finding."
)
CELL_CHARACTERS = 32000
# Characters XML 1.0 does not allow (Office would refuse the file).
NOT_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])\s+(?P<item>.+?)\s*$")


def export_request(
    question: str,
) -> tuple[str | None, str]:
    """(the kind of file asked for, or None; the question without the words about the file)."""

    if not ASKED.search(question):
        return None, question

    found = IN_FORMAT.search(question) or A_FORMAT_OF.search(question) or A_FORMAT.search(question)

    if not found:
        return None, question

    kind = next((name for name, _ in FORMAT_WORDS if found.groupdict().get(name)), None) or "docx"
    cleaned = IN_FORMAT.sub("", question)
    cleaned = A_FORMAT_OF.sub("", cleaned)
    cleaned = A_FORMAT.sub("", cleaned)
    cleaned = LEADING_REQUEST.sub("Show ", cleaned)
    cleaned = " ".join(cleaned.split())
    cleaned = re.sub(r"\s+([?.!,])", r"\1", cleaned)

    # "Create a spreadsheet." and "Export to Word" leave nothing to answer.
    if not cleaned or re.fullmatch(r"(?:show|please|me|\s|[.?!])*", cleaned, re.IGNORECASE) or re.fullmatch(
        REQUEST_START + REQUEST_VERB + r"\s*[.?!]*", cleaned, re.IGNORECASE
    ):
        cleaned = "Show that."

    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    return kind, cleaned


def refers_back(
    question: str,
) -> bool:
    """True for "Show that", "the list above": a file of the previous answer."""

    return bool(BACK_REFERENCE.match(question))


def clean(
    value: object,
) -> str:
    text = "" if value is None else str(value)

    return NOT_XML.sub("", text)


def cited_sources(
    result: dict[str, object],
) -> list[dict[str, object]]:
    """The sources the answer cites, or all of them when it cites none."""

    sources = list(result.get("sources") or [])
    cited = [source for source in sources if source.get("cited")]

    return cited or sources


def answer_table(
    result: dict[str, object],
) -> dict[str, object] | None:
    """The table to write: a list's or timeline's rows, or the answer's list items."""

    table = result.get("table")

    if table and table.get("rows"):
        return table

    items = []

    for line in str(result.get("answer") or "").splitlines():
        found = LIST_ITEM.match(line)

        if found:
            item = found.group("item")
            sources = ", ".join(re.findall(r"\[Source (\d+)\]", item))
            items.append({"item": " ".join(re.sub(r"\s*\[Source \d+\]", "", item).split()), "sources": sources})

    if len(items) < 2:
        return None

    return {"title": "Items in the answer", "columns": ["Item", "Sources"], "keys": ["item", "sources"], "rows": items}


def report_parts(
    result: dict[str, object],
    question: str,
    made: datetime,
) -> dict[str, object]:
    """What every kind of file holds, in one shape."""

    table = answer_table(result)
    file_name = str(result.get("file_name") or "the file")

    return {
        "title": str((table or {}).get("title") or f"Answer about {file_name}"),
        "file_name": file_name,
        "question": question,
        "answered_as": str(result.get("question") or question),
        "answer": str(result.get("answer") or ""),
        "notes": [str(note) for note in result.get("notes") or []],
        "table": table,
        "sources": cited_sources(result),
        "made": made.strftime("%Y-%m-%d %H:%M"),
    }


def cell_value(
    row: dict[str, object],
    key: str,
) -> object:
    value = row.get(key)

    return "" if value is None else value


# The spreadsheet: Office Open XML written directly, with inline strings,
# a bold frozen heading row and a filter on the table.
def column_letter(
    number: int,
) -> str:
    letters = ""

    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(65 + remainder) + letters

    return letters


def sheet_xml(
    rows: list[list[object]],
    widths: list[int],
    heading_row: int | None = None,
) -> str:
    """One worksheet; heading_row (1-based) is bold, frozen and filtered."""

    lines = []

    for number, row in enumerate(rows, start=1):
        cells = []

        for column, value in enumerate(row, start=1):
            reference = f"{column_letter(column)}{number}"
            style = ' s="1"' if number == heading_row or (heading_row is None and column == 1) else ' s="2"'

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cells.append(f'<c r="{reference}"{style}><v>{value}</v></c>')

            else:
                text = html.escape(clean(value)[:CELL_CHARACTERS], quote=False)
                cells.append(f'<c r="{reference}"{style} t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>')

        lines.append(f'<row r="{number}">{"".join(cells)}</row>')

    columns = "".join(
        f'<col min="{number}" max="{number}" width="{width}" customWidth="1"/>' for number, width in enumerate(widths, start=1)
    )
    views = (
        f'<sheetViews><sheetView workbookViewId="0"><pane ySplit="{heading_row}" topLeftCell="A{heading_row + 1}" '
        f'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        if heading_row
        else '<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
    )
    last = f"{column_letter(max(len(widths), 1))}{len(rows)}"
    filtered = f'<autoFilter ref="A{heading_row}:{last}"/>' if heading_row and len(rows) > heading_row else ""

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{views}<cols>{columns}</cols><sheetData>{''.join(lines)}</sheetData>{filtered}</worksheet>"
    )


def column_widths(
    rows: list[list[object]],
    smallest: int = 8,
    largest: int = 60,
) -> list[int]:
    count = max((len(row) for row in rows), default=1)

    return [
        max(smallest, min(largest, max((len(clean(row[column])) for row in rows if column < len(row)), default=0) + 2))
        for column in range(count)
    ]


def write_xlsx(
    parts: dict[str, object],
    path: Path,
) -> None:
    sheets = []
    table = parts["table"]

    if table:
        rows = [list(table["columns"])] + [[cell_value(row, key) for key in table["keys"]] for row in table["rows"]]
        sheets.append(("Table", sheet_xml(rows, column_widths(rows), heading_row=1)))

    about = [
        ["Title", parts["title"]],
        ["File asked about", parts["file_name"]],
        ["Question", parts["question"]],
        ["Answered as", parts["answered_as"]],
        ["Made", parts["made"]],
        ["Answer", parts["answer"]],
    ]
    about += [["Note", note] for note in parts["notes"]]
    about.append(["Note", VERIFY_NOTE])
    sheets.append(("Answer", sheet_xml(about, [18, 100])))

    sources = [["Source", "Location", "Excerpt"]] + [
        [source.get("source"), source.get("location"), source.get("excerpt")] for source in parts["sources"]
    ]
    sheets.append(("Sources", sheet_xml(sources, [8, 40, 100], heading_row=1)))

    workbook_sheets = "".join(
        f'<sheet name="{name}" sheetId="{number}" r:id="rId{number}"/>' for number, (name, _) in enumerate(sheets, start=1)
    )
    relations = "".join(
        f'<Relationship Id="rId{number}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{number}.xml"/>'
        for number in range(1, len(sheets) + 1)
    )
    styles_id = len(sheets) + 1
    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{number}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for number in range(1, len(sheets) + 1)
    )
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            f"{overrides}</Types>"
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>'
        ),
        "xl/workbook.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{workbook_sheets}</sheets></workbook>"
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{relations}<Relationship Id="rId{styles_id}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            "</Relationships>"
        ),
        # Style 1: bold heading on a light fill; style 2: wrapped text at the top of the cell.
        "xl/styles.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
            '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FFE8EEF7"/><bgColor indexed="64"/></patternFill></fill></fills>'
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1">'
            '<alignment vertical="top" wrapText="1"/></xf>'
            '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
            "</cellXfs></styleSheet>"
        ),
    }

    for number, (_, xml) in enumerate(sheets, start=1):
        files[f"xl/worksheets/sheet{number}.xml"] = xml

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def write_csv(
    parts: dict[str, object],
    path: Path,
) -> None:
    """The table's rows; without a table, the answer as one row. Opens in Excel (UTF-8 with a mark)."""

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    table = parts["table"]

    if table:
        writer.writerow(table["columns"])

        for row in table["rows"]:
            writer.writerow([clean(cell_value(row, key)) for key in table["keys"]])

    else:
        writer.writerow(["Question", "Answer", "Sources"])
        writer.writerow(
            [parts["question"], clean(parts["answer"]), "; ".join(f"{source.get('source')}: {source.get('location')}" for source in parts["sources"])]
        )

    path.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")


def table_heading(
    table: dict[str, object],
) -> str:
    count = len(table["rows"])

    return f"{'Timeline' if 'said' in table['keys'] else 'Table'}: {count} {'row' if count == 1 else 'rows'}"


def width_shares(
    table: dict[str, object],
) -> list[float]:
    """Each column's share of the page width, from the length of its text (between 10 and 60 characters).

    A column is never narrower than its longest heading word, so "From"
    and "Message" are not broken across lines.
    """

    lengths = []

    for column, key in zip(table["columns"], table["keys"]):
        longest = max([len(clean(cell_value(row, key))) for row in table["rows"]] + [max(len(word) for word in column.split()) + 5])
        lengths.append(min(60, max(10, longest)))

    total = sum(lengths)

    return [length / total for length in lengths]


def paragraphs(
    text: str,
) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


# The PDF: HTML laid out by PyMuPDF's Story, then a footer on each page.
PDF_CSS = """
* { font-family: sans-serif; }
body { font-size: 9.5pt; color: #1b1f24; }
h1 { font-size: 15pt; margin: 0 0 4pt 0; }
h2 { font-size: 11.5pt; margin: 12pt 0 4pt 0; }
p { margin: 0 0 4pt 0; }
.meta { color: #555; font-size: 8.5pt; }
.note { color: #6b4e00; font-size: 8.5pt; }
table { border-collapse: collapse; width: 100%; }
th { background-color: #e8eef7; font-weight: bold; text-align: left; }
th, td { border: 0.5pt solid #9aa5b1; padding: 2pt 3pt; font-size: 8pt; vertical-align: top; }
"""


def report_html(
    parts: dict[str, object],
) -> str:
    def escaped(value: object) -> str:
        return html.escape(clean(value))

    pieces = [
        f"<h1>{escaped(parts['title'])}</h1>",
        f"<p class='meta'>File: {escaped(parts['file_name'])} &#183; Made {escaped(parts['made'])}</p>",
        f"<p class='meta'>Question: {escaped(parts['question'])}</p>",
        f"<p class='note'>{escaped(VERIFY_NOTE)}</p>",
    ]
    table = parts["table"]

    if table:
        heading = "".join(f"<th>{escaped(column)}</th>" for column in table["columns"])
        body = "".join(
            "<tr>" + "".join(f"<td>{escaped(cell_value(row, key))}</td>" for key in table["keys"]) + "</tr>" for row in table["rows"]
        )
        pieces.append(f"<h2>{table_heading(table)}</h2><table><tr>{heading}</tr>{body}</table>")

    if not table or table.get("keys") == ["item", "sources"]:
        pieces.append("<h2>Answer</h2>" + "".join(f"<p>{escaped(line)}</p>" for line in paragraphs(parts["answer"])))

    else:
        pieces.append("<h2>Answer</h2>" + "".join(f"<p>{escaped(line)}</p>" for line in paragraphs(parts["answer"])[:1]))

    if parts["notes"]:
        pieces.append("<h2>Notes</h2>" + "".join(f"<p class='note'>{escaped(note)}</p>" for note in parts["notes"]))

    if parts["sources"]:
        pieces.append(
            "<h2>Sources</h2>"
            + "".join(
                f"<p><b>[{escaped(source.get('source'))}] {escaped(source.get('location'))}</b><br/>{escaped(source.get('excerpt'))}</p>"
                for source in parts["sources"]
            )
        )

    return "<body>" + "".join(pieces) + "</body>"


def write_pdf(
    parts: dict[str, object],
    path: Path,
) -> None:
    import pymupdf

    # Wide tables (lists, timelines) on landscape pages.
    wide = bool(parts["table"]) and len(parts["table"]["columns"]) > 3
    page = pymupdf.paper_rect("letter-l" if wide else "letter")
    where = page + (40, 40, -40, -50)
    story = pymupdf.Story(html=report_html(parts), user_css=PDF_CSS)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    more = True

    while more:
        device = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()

    writer.close()

    document = pymupdf.open("pdf", buffer.getvalue())
    total = document.page_count

    for number, sheet in enumerate(document, start=1):
        sheet.insert_text(
            (40, sheet.rect.height - 28),
            f"{parts['file_name']}  -  lead to verify, not a finding  -  page {number} of {total}",
            fontsize=7.5,
            color=(0.4, 0.4, 0.4),
        )

    document.set_metadata({"title": parts["title"], "creator": "forensic-ai-rd question page"})
    document.save(path)
    document.close()


def write_docx(
    parts: dict[str, object],
    path: Path,
) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    document = Document()
    table = parts["table"]

    # Wide tables (lists, timelines) on landscape pages with narrow margins.
    section = document.sections[0]

    if table and len(table["columns"]) > 3:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width, section.page_height = section.page_height, section.page_width

    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Pt(48))

    document.styles["Normal"].font.size = Pt(10)
    document.add_heading(clean(parts["title"]), level=1)

    def small(text: str, color=(0x55, 0x55, 0x55)) -> None:
        run = document.add_paragraph().add_run(clean(text))
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(*color)

    small(f"File: {parts['file_name']} · Made {parts['made']}")
    small(f"Question: {parts['question']}")
    small(VERIFY_NOTE, (0x6B, 0x4E, 0x00))

    if table:
        document.add_heading(table_heading(table), level=2)
        grid = document.add_table(rows=1, cols=len(table["columns"]))
        grid.style = "Table Grid"
        grid.autofit = False
        usable = section.page_width - section.left_margin - section.right_margin
        shares = width_shares(table)

        for cell, column in zip(grid.rows[0].cells, table["columns"]):
            cell.text = ""
            run = cell.paragraphs[0].add_run(clean(column))
            run.bold = True
            run.font.size = Pt(8.5)

        # The heading row repeats on every page.
        properties = grid.rows[0]._tr.get_or_add_trPr()
        repeat = OxmlElement("w:tblHeader")
        repeat.set(qn("w:val"), "true")
        properties.append(repeat)

        for row in table["rows"]:
            cells = grid.add_row().cells

            for cell, key in zip(cells, table["keys"]):
                run = cell.paragraphs[0].add_run(clean(cell_value(row, key)))
                run.font.size = Pt(8.5)

        # Word reads each cell's width and LibreOffice the table's column
        # grid, so both are set; long text gets the wide columns.
        for column, share in zip(grid.columns, shares):
            column.width = int(usable * share)

        for row in grid.rows:
            for cell, share in zip(row.cells, shares):
                cell.width = int(usable * share)

    document.add_heading("Answer", level=2)
    lines = paragraphs(parts["answer"])

    for line in lines if not table or table.get("keys") == ["item", "sources"] else lines[:1]:
        document.add_paragraph(clean(line))

    if parts["notes"]:
        document.add_heading("Notes", level=2)

        for note in parts["notes"]:
            small(note, (0x6B, 0x4E, 0x00))

    if parts["sources"]:
        document.add_heading("Sources", level=2)

        for source in parts["sources"]:
            paragraph = document.add_paragraph()
            paragraph.add_run(f"[{source.get('source')}] {clean(source.get('location'))}").bold = True
            paragraph.add_run("\n" + clean(source.get("excerpt")))

    document.core_properties.title = clean(parts["title"])
    document.save(path)


WRITERS = {"xlsx": write_xlsx, "csv": write_csv, "pdf": write_pdf, "docx": write_docx}


def export_answer(
    result: dict[str, object],
    kind: str,
    question: str,
    directory: Path,
    made: datetime | None = None,
) -> Path:
    """Write an answer (with its table, notes and sources) to a new file; returns its path."""

    made = made or datetime.now()
    parts = report_parts(result, question, made)
    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(parts["file_name"]).stem).strip("_")[:40] or "answer"
    topic = "timeline" if result.get("timeline") else "list" if result.get("table") else "answer"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}_{topic}_{made.strftime('%Y%m%d_%H%M%S')}.{kind}"
    WRITERS[kind](parts, path)

    return path
