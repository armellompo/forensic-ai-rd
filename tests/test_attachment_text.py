import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf
from docx import Document

from src.ingestion.emails.attachment_text import read_attachments
from src.rag.file_answers import load_units
from src.rag.mailbox import load_messages, message_window, prepare_mailbox


BACKSLASH = chr(92)


def fake_converter(paths, target, output_directory, profile_directory):
    """Stands in for LibreOffice: writes the converted file LibreOffice would."""

    output_directory.mkdir(parents=True, exist_ok=True)

    for path in paths:
        converted = output_directory / f"{path.stem}.{target}"

        if target == "docx":
            document = Document()
            document.add_paragraph("The old Word file says the bid is due December 10th.")
            document.save(converted)

        elif target == "html":
            converted.write_text("<table><tr><td>Contracted</td><td>106,500</td></tr></table>", encoding="utf-8")


class TestAttachmentText(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.records = root / "messages"
        self.attachments = root / "attachments"
        (self.attachments / "box" / "1").mkdir(parents=True)
        self.records.mkdir()

        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), "First page")
        pdf.new_page().insert_text((72, 72), "The data room is in Salt Lake City")
        pdf_bytes = pdf.tobytes()

        docx_path = self.attachments / "box" / "1" / "notes.docx"
        document = Document()
        document.add_paragraph("Meeting moved to Tuesday.")
        document.save(docx_path)

        rtf = "{" + BACKSLASH + "rtf1" + BACKSLASH + "ansi Questar memo" + BACKSLASH + "par}"
        files = {
            "report.pdf": pdf_bytes,
            "notes.docx": docx_path.read_bytes(),
            "memo.rtf": rtf.encode(),
            "list.txt": b"ISDA counterparties\n\nBank of America",
            "site.url": b"[InternetShortcut]\r\nURL=http://www.example.com/rates\r\n",
            "old.doc": b"fake old word file",
            "sheet.xls": b"fake old excel file",
            "photo.gif": b"GIF89a",
            "changed.txt": b"this file was changed after it was saved",
        }
        attachments = []

        for number, (name, data) in enumerate(files.items(), start=1):
            saved = self.attachments / "box" / "1" / name
            saved.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest() if name != "changed.txt" else "0" * 64
            attachments.append({"number": str(number), "name": name, "size": str(len(data)), "sha256": digest, "saved_as": f"box/1/{name}"})

        header = "From: Miller, Mary Kay\nTo: Rapp, Bill\nSubject: Files"
        self.record = {
            "file_name": "m1",
            "file_type": "email",
            "relative_path": "box.pst/Inbox/m1",
            "attachments": attachments,
            "blocks": [
                {"block_number": 1, "block_type": "email_header", "normalized_text": header},
                {"block_number": 2, "block_type": "email_body", "normalized_text": "Files attached."},
            ],
            "email": {
                "sender": {"name": "Miller, Mary Kay", "email": "mary.kay.miller@example.com"},
                "to": [{"name": "Rapp, Bill", "email": "bill.rapp@example.com"}],
                "cc": [],
                "subject": "Files",
                "conversation_topic": "Files",
                "folder": "Top of Personal Folders/Inbox",
                "sent_time": "2001-11-19T15:00:00+00:00",
                "received_time_utc": "2001-11-19T15:00:00+00:00",
                "submitted_time_utc": None,
            },
        }
        (self.records / "m1.email.json").write_text(json.dumps(self.record), encoding="utf-8")
        self.counts = read_attachments(self.records, self.attachments, root / "work", converter=fake_converter)
        self.texts = {entry["name"]: entry for entry in json.loads((self.records / "m1.email.json").read_text(encoding="utf-8"))["attachment_texts"]}

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def text(
        self,
        name,
    ):
        return " ".join(part["text"] for part in self.texts[name]["parts"])

    def test_each_supported_type_gives_its_text(
        self,
    ):
        self.assertIn("Salt Lake City", self.text("report.pdf"))
        self.assertEqual([part["label"] for part in self.texts["report.pdf"]["parts"]], ["page 1", "page 2"])
        self.assertIn("Meeting moved to Tuesday", self.text("notes.docx"))
        self.assertIn("Questar memo", self.text("memo.rtf"))
        self.assertIn("Bank of America", self.text("list.txt"))
        self.assertEqual(self.text("site.url"), "Link to http://www.example.com/rates")

    def test_old_office_files_are_converted_and_read(
        self,
    ):
        self.assertIn("due December 10th", self.text("old.doc"))
        self.assertIn("106,500", self.text("sheet.xls"))
        self.assertIn("Contracted", self.text("sheet.xls"))

    def test_images_and_changed_copies_are_not_read_with_the_reason(
        self,
    ):
        self.assertEqual((self.texts["photo.gif"]["status"], self.texts["photo.gif"]["reason"]), ("not read", "image"))
        self.assertEqual(self.texts["changed.txt"]["reason"], "copy does not match the recorded hash")
        self.assertEqual(self.counts, {"attachments": 9, "read": 7, "not_read": 2, "cut": 0})

    def test_the_saved_attachments_are_not_changed(
        self,
    ):
        for attachment in self.record["attachments"]:
            if attachment["name"] != "changed.txt":
                data = (self.attachments / attachment["saved_as"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), attachment["sha256"])

    def test_attachment_text_follows_the_message_with_its_name(
        self,
    ):
        corpus = Path(self.temporary_directory.name) / "corpus"
        card = prepare_mailbox(self.records, corpus, "box.pst")
        message = load_messages(corpus)[0]
        header = message["blocks"][0]["normalized_text"]
        pages = [block for block in message["blocks"] if block.get("attachment_name") == "report.pdf"]

        self.assertIn("report.pdf (text read)", header)
        self.assertIn("photo.gif (not read: image)", header)
        self.assertEqual(card["attachments_read"], 7)
        self.assertTrue(pages[1]["location_label"].endswith("· attachment “report.pdf”, page 2"))

        window = message_window(message, [pages[1]["block_number"]], set())

        self.assertIn("[Attachment “report.pdf”]", window)
        self.assertIn("Salt Lake City", window)

        # Counting covers the attachments' text too.
        self.assertIn("Salt Lake City", load_units(corpus)[0]["text"])


if __name__ == "__main__":
    unittest.main()
