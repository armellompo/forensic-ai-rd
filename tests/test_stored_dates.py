import hashlib
import json
import struct
import tempfile
import unittest
import zipfile
from datetime import date, datetime
from pathlib import Path

from src.ingestion.emails.attachment_text import read_attachments
from src.ingestion.emails.stored_dates import biff_volatile_cells, fix_reading_dates, xlsx_volatile_cells

READ_ON = {date(2026, 11, 17)}


def cell(sheet, row, column, function, stored):
    return {"sheet": sheet, "row": row, "column": column, "function": function, "stored": stored}


def record(kind, data):
    return struct.pack("<HH", kind, len(data)) + data


def formula(row, column, serial, function_number):
    # FORMULA: row, column, format, 8-byte result, flags, chain, token length, tokens (ptgFunc + function number).
    tokens = bytes([0x41]) + struct.pack("<H", function_number)

    return record(0x0006, struct.pack("<HHH", row, column, 0) + struct.pack("<d", serial) + struct.pack("<HI", 0, 0) + struct.pack("<H", len(tokens)) + tokens)


class TestMarkingTheDayOfReading(
    unittest.TestCase
):

    def test_the_reading_day_is_marked_in_any_form_and_other_dates_are_not(
        self,
    ):
        parts = [{"label": "", "text": "DATE | 11/17/2026 | 17-Nov-26 | November 17, 2026 | signed 11/17/2001 | 2026-11-17"}]

        fixed, counts = fix_reading_dates(parts, READ_ON)

        self.assertEqual(counts, {"marked": 4, "restored": 0})
        self.assertIn("signed 11/17/2001 |", fixed[0]["text"])
        self.assertEqual(fixed[0]["text"].count("[the day this file was read"), 4)

    def test_stored_values_take_the_reading_day_s_place_when_they_match_one_for_one(
        self,
    ):
        parts = [{"label": "", "text": "PREPARED BY: | DATE | 11/17/2026"}, {"label": "", "text": "APPROVED BY: | DATE | 11/17/2026"}]
        stored = [cell(2, 44, 7, "NOW", datetime(2001, 11, 19, 13, 0, 31)), cell(2, 47, 7, "NOW", datetime(2001, 11, 19, 13, 0, 31))]

        fixed, counts = fix_reading_dates(parts, READ_ON, stored)

        self.assertEqual(counts, {"marked": 0, "restored": 2})
        self.assertTrue(fixed[0]["text"].startswith("PREPARED BY: | DATE | 11/19/2001 [the value the file stores for its NOW() formula, last calculated 19 Nov 2001 13:00"))
        self.assertEqual(fixed[-1]["label"], "Date formulas")
        self.assertIn("last calculated on 19 Nov 2001 13:00", fixed[-1]["text"])

    def test_when_they_do_not_match_one_for_one_the_dates_are_only_marked(
        self,
    ):
        parts = [{"label": "", "text": "DATE | 11/17/2026 and again 11/17/2026"}]

        fixed, counts = fix_reading_dates(parts, READ_ON, [cell(1, 2, 1, "TODAY", datetime(2001, 10, 18))])

        self.assertEqual(counts, {"marked": 2, "restored": 0})
        self.assertIn("last calculated on 18 Oct 2001", fixed[-1]["text"])


class TestStoredValues(
    unittest.TestCase
):

    def test_formula_records_give_the_stored_result_of_today_and_now(
        self,
    ):
        stream = (
            record(0x0809, b"\x00" * 16)  # workbook globals
            + record(0x0022, struct.pack("<H", 0))
            + record(0x0809, b"\x00" * 16)  # sheet 1
            + formula(2, 6, 37182.618293865744, 74)  # NOW() in G3
            + formula(3, 1, 12.5, 4)  # a SUM, left out
        )

        cells = biff_volatile_cells(stream)

        self.assertEqual([(c["sheet"], c["row"], c["column"], c["function"]) for c in cells], [(1, 2, 6, "NOW")])
        self.assertEqual(cells[0]["stored"].date(), date(2001, 10, 18))

    def test_an_xlsx_keeps_its_saved_value_next_to_the_formula(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "book.xlsx"

            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("xl/workbook.xml", "<workbook/>")
                archive.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet><sheetData><row r="3"><c r="B3" s="1"><f>TODAY()</f><v>37214</v></c><c r="C3"><v>5</v></c></row></sheetData></worksheet>',
                )

            cells = xlsx_volatile_cells(path)

        self.assertEqual([(c["sheet"], c["row"], c["column"], c["function"]) for c in cells], [(1, 2, 1, "TODAY")])
        self.assertEqual(cells[0]["stored"].date(), date(2001, 11, 19))


class TestReadingAttachments(
    unittest.TestCase
):

    def test_a_converted_attachment_s_reading_day_is_marked(
        self,
    ):
        today = date.today()

        def converter(paths, target, output_directory, profile_directory):
            output_directory.mkdir(parents=True, exist_ok=True)

            for path in paths:
                (output_directory / f"{path.stem}.{target}").write_text(
                    f"<table><tr><td>PREPARED BY:</td><td>DATE</td><td>{today.month}/{today.day}/{today.year}</td></tr></table>", encoding="utf-8"
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "attachments" / "box").mkdir(parents=True)
            (root / "messages").mkdir()
            data = b"not a real spreadsheet"
            (root / "attachments" / "box" / "cw.xls").write_bytes(data)
            message = {
                "file_name": "m1",
                "attachments": [{"number": "1", "name": "cw.xls", "sha256": hashlib.sha256(data).hexdigest(), "saved_as": "box/cw.xls"}],
                "blocks": [],
            }
            (root / "messages" / "m1.email.json").write_text(json.dumps(message), encoding="utf-8")

            counts = read_attachments(root / "messages", root / "attachments", root / "work", converter=converter)
            entry = json.loads((root / "messages" / "m1.email.json").read_text(encoding="utf-8"))["attachment_texts"][0]

        self.assertEqual((counts["reading_dates_marked"], counts["stored_dates_restored"]), (1, 0))
        self.assertIn("[the day this file was read", entry["parts"][0]["text"])


if __name__ == "__main__":
    unittest.main()
