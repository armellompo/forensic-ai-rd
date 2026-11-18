import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import io

import pymupdf
from docx import Document
from PIL import Image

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


def image_bytes(kind, width, height, exif=None):
    buffer = io.BytesIO()
    image = Image.new("RGB", (width, height), "white")

    if exif:
        image.save(buffer, kind, exif=exif)
    else:
        image.save(buffer, kind)

    return buffer.getvalue()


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
            "photo.gif": image_bytes("GIF", 16, 16),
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
        self.assertEqual(
            (self.texts["photo.gif"]["status"], self.texts["photo.gif"]["reason"]),
            ("not read", "small image (likely a logo or icon)"),
        )
        self.assertEqual(self.texts["changed.txt"]["reason"], "copy does not match the recorded hash")
        self.assertEqual(
            self.counts,
            {"attachments": 9, "read": 7, "not_read": 2, "cut": 0, "described": 0, "reading_dates_marked": 0, "stored_dates_restored": 0},
        )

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
        self.assertIn("photo.gif (not read: small image (likely a logo or icon))", header)
        self.assertEqual(card["attachments_read"], 7)
        self.assertTrue(pages[1]["location_label"].endswith("· attachment “report.pdf”, page 2"))

        window = message_window(message, [pages[1]["block_number"]], set())

        self.assertIn("[Attachment “report.pdf”]", window)
        self.assertIn("Salt Lake City", window)

        # Counting covers the attachments' text too.
        self.assertIn("Salt Lake City", load_units(corpus)[0]["text"])


class TestImageAttachments(
    unittest.TestCase
):

    def test_a_photo_gives_its_metadata_and_the_text_in_it(
        self,
    ):
        exif = Image.Exif()
        exif[271] = "Canon"
        exif[272] = "EOS 5D"
        exif[305] = "Adobe Photoshop 7.0"
        files = {
            "scan.jpg": image_bytes("JPEG", 400, 300, exif),
            "chart.png": image_bytes("PNG", 640, 480),
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "attachments" / "box").mkdir(parents=True)
            (root / "messages").mkdir()
            attachments = []

            for number, (name, data) in enumerate(files.items(), start=1):
                (root / "attachments" / "box" / name).write_bytes(data)
                attachments.append({"number": str(number), "name": name, "sha256": hashlib.sha256(data).hexdigest(), "saved_as": f"box/{name}"})

            record = {"file_name": "m1", "attachments": attachments, "blocks": [], "email": {}}
            (root / "messages" / "m1.email.json").write_text(json.dumps(record), encoding="utf-8")

            seen = []

            def ocr(path):
                seen.append(path.suffix)
                return "INVOICE 4521 total due Friday" if path.suffix == ".jpg" else "x"

            counts = read_attachments(root / "messages", root / "attachments", root / "work", ocr=ocr)
            texts = {entry["name"]: entry for entry in json.loads((root / "messages" / "m1.email.json").read_text(encoding="utf-8"))["attachment_texts"]}

        self.assertEqual(counts["read"], 2)
        scan = texts["scan.jpg"]["parts"]
        self.assertEqual(scan[0]["label"], "metadata")
        self.assertIn("Image, 400 × 300 pixels", scan[0]["text"])
        self.assertIn("with Canon EOS 5D", scan[0]["text"])
        self.assertIn("software: Adobe Photoshop 7.0", scan[0]["text"])
        self.assertEqual((scan[1]["label"], scan[1]["text"]), ("text in the image", "INVOICE 4521 total due Friday"))

        # OCR noise of fewer than three words is left out; the metadata stays.
        self.assertEqual([part["label"] for part in texts["chart.png"]["parts"]], ["metadata"])
        self.assertEqual(texts["chart.png"]["image"], {"width": 640, "height": 480, "has_exif": False, "has_gps": False, "ocr_words": 1, "ocr_kept": False})

    def test_images_are_described_by_the_model_and_marked_as_its_words(
        self,
    ):
        import src.ingestion.emails.attachment_text as attachment_text
        from src.ingestion.emails.attachment_text import image_parts, server_is_up

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "photo.jpg"
            path.write_bytes(image_bytes("JPEG", 400, 300))
            reply = {"description": "Two people stand beside a white truck.", "visible_text": "ACME", "objects": ["truck", "person"], "people_count": 2}

            entry = {}
            parts = image_parts(path, entry, ocr=lambda path: "", describer=lambda path: reply)
            failed = {}
            image_parts(path, failed, ocr=lambda path: "", describer=lambda path: (_ for _ in ()).throw(TimeoutError()))

            calls = []
            limit = attachment_text.MAXIMUM_DESCRIBED
            attachment_text.MAXIMUM_DESCRIBED = 1

            try:
                root = Path(directory)
                (root / "attachments").mkdir()
                (root / "messages").mkdir()
                attachments = []

                for number in (1, 2):
                    data = image_bytes("PNG", 300 + number, 300)
                    (root / "attachments" / f"p{number}.png").write_bytes(data)
                    attachments.append({"number": str(number), "name": f"p{number}.png", "sha256": hashlib.sha256(data).hexdigest(), "saved_as": f"p{number}.png"})

                (root / "messages" / "m.email.json").write_text(json.dumps({"attachments": attachments, "blocks": [], "email": {}}), encoding="utf-8")
                counts = read_attachments(root / "messages", root / "attachments", root / "work", ocr=lambda path: "", describer=lambda path: calls.append(path) or reply)

            finally:
                attachment_text.MAXIMUM_DESCRIBED = limit

        self.assertEqual(parts[-1]["label"], "description by the vision model")
        self.assertTrue(parts[-1]["text"].startswith("Described by the vision model (not text from the evidence): Two people"))
        self.assertIn("Objects: truck, person.", parts[-1]["text"])
        self.assertIn("Text the model saw: “ACME”.", parts[-1]["text"])
        self.assertEqual((failed["image"]["described"], failed["image"]["description_error"]), (False, "TimeoutError"))
        self.assertEqual((len(calls), counts["described"]), (1, 1))
        self.assertFalse(server_is_up("http://127.0.0.1:9/v1/chat/completions", timeout=0.5))

    def test_ocr_noise_from_a_photograph_is_left_out(
        self,
    ):
        from src.ingestion.emails.attachment_text import readable_share

        noise = "Rae ie: phn : tee. ne if pees ae eo ea RE er Gosoe si ; ' PrN,a % i ape. me Z Qe ee ile faa ae aia"
        screenshot = "Wire transfer confirmation Amount: $48,250.00 Reference: TX-7781 Beneficiary: Northwind Supplies LLC"

        self.assertLess(readable_share(noise), 0.5)
        self.assertGreater(readable_share(screenshot), 0.8)


if __name__ == "__main__":
    unittest.main()
