import csv
import json
import tempfile
import unittest
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import pymupdf
from docx import Document

from src.rag.ask_file import ask_document
from src.rag.ask_page import AskState
from src.rag.exports import export_answer, export_request, refers_back
from src.rag.file_answers import answer_file_question, timeline_events, timeline_passages
from src.rag.mailbox import own_words, prepare_mailbox, timeline_messages, timeline_request
from tests.test_mailbox_owner_lists import RECORDS, record


def message_with_body(*paragraphs):
    return {
        "blocks": [{"block_type": "email_header", "normalized_text": "From: spy"}]
        + [{"block_type": "email_body", "normalized_text": text} for text in paragraphs]
    }


class TestTimelineQuestions(
    unittest.TestCase
):

    def test_timeline_questions_are_told_apart_from_questions_about_a_schedule(
        self,
    ):
        self.assertEqual(
            timeline_request("Create a timeline of the discussion between the suspect and Spy Conspirator"),
            {"between": ["the suspect", "Spy Conspirator"]},
        )
        self.assertEqual(timeline_request("Show the chronology of his conversation with Spy Conspirator"), {"between": ["the owner", "Spy Conspirator"]})
        self.assertEqual(timeline_request("Give me a timeline"), {})
        self.assertEqual(timeline_request("Put the messages from Kim in chronological order"), {"sender": "Kim"})
        self.assertIsNone(timeline_request("What is the timeline for the pipeline repairs?"))
        self.assertIsNone(timeline_request("List the e-mails from Kim"))

    def test_a_replys_own_words_stop_where_the_quoted_message_starts(
        self,
    ):
        outlook = message_with_body("Successfully secured. From: spy Sent: Monday, March 23, 2015 1:29 PM To: iaman Subject: Hello How are you doing?")
        dashes = message_with_body("Fine by me.", "-----Original Message----- From: Kim Sent: 3/1/2001 To: Lee")
        wrote = message_with_body("Agreed. On Mon, 2 Mar 2015, Kim Lee wrote: shall we meet?")

        self.assertEqual(own_words(outlook), ("Successfully secured.", "spy, sent Monday, March 23, 2015 1:29 PM"))
        self.assertEqual(own_words(dashes), ("Fine by me.", ""))
        self.assertEqual(own_words(wrote), ("Agreed.", "Kim Lee, on Mon, 2 Mar 2015"))
        self.assertEqual(own_words(message_with_body(" ".join(["word"] * 40)), words=5), ("word word word word word …", ""))


class TestMailboxTimeline(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        (root / "messages").mkdir()

        for item in RECORDS:
            (root / "messages" / f"{item['file_name']}.email.json").write_text(json.dumps(item), encoding="utf-8")

        self.corpus = root / "corpus"
        self.card = prepare_mailbox(root / "messages", self.corpus, "iaman.informant@nist.gov.ost")
        self.root = root

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_a_timeline_between_two_people_is_in_time_order_with_partial_names_marked(
        self,
    ):
        answer, passages, notes, extras = timeline_messages(
            "Create a timeline of the discussion between the suspect and Spy Conspirator", self.corpus, "box.ost", self.card
        )
        events = extras["timeline"]

        self.assertEqual([event["subject"] for event in events], ["Hello, Iaman", "RE: Hello, Iaman", "Last request", "Done"])
        self.assertEqual([event["match"] for event in events], ["full names", "only part of a name", "full names", "only part of a name"])
        self.assertEqual(events[0]["sortable"], "2015-03-23 17:29")
        self.assertEqual(events[0]["said"], "Text.")
        self.assertTrue(answer.startswith("Timeline of 4 messages in box.ost between “the suspect” and “Spy Conspirator”, from 23 Mar 2015 17:29 UTC to 24 Mar 2015 21:05 UTC:"))
        self.assertIn("23 Mar 2015 17:29 UTC: from spy to iaman, “Hello, Iaman” — Text.", answer)
        self.assertIn("Built by code", notes[0])
        self.assertEqual(len(extras["table"]["rows"]), 4)
        self.assertEqual(len(passages), 4)

    def test_a_timeline_needs_no_model_and_fills_the_extras(
        self,
    ):
        index = self.root / "index"
        index.mkdir()
        (index / "index.json").write_text(json.dumps({"chunks": []}), encoding="utf-8")
        extras = {}

        def refuse(*arguments, **options):
            raise AssertionError("the model was called")

        answer, _, _ = answer_file_question(
            "Give me a timeline of the messages",
            self.corpus,
            index,
            "http://unused",
            caller=refuse,
            searcher=lambda **arguments: [],
            file_name="box.ost",
            mailbox_card=self.card,
            extras=extras,
        )

        self.assertTrue(answer.startswith("Timeline of 5 messages"))
        self.assertEqual(len(extras["timeline"]), 5)
        self.assertEqual(extras["timeline"][0]["subject"], "Lunch")

    def test_a_listing_also_returns_its_rows(
        self,
    ):
        extras = {}
        answer_file_question(
            "List the e-mails in the Deleted Items folder",
            self.corpus,
            self.root,
            "http://unused",
            caller=None,
            searcher=lambda **arguments: [],
            file_name="box.ost",
            mailbox_card=self.card,
            extras=extras,
        )

        self.assertNotIn("timeline", extras)
        self.assertEqual([row["subject"] for row in extras["table"]["rows"]], ["Done"])


class TestDocumentTimeline(
    unittest.TestCase
):

    def test_dated_answer_lines_become_events(
        self,
    ):
        answer = (
            "1. March 3, 2015 — The contract was signed. [Source 2]\n"
            "- 2015-04-01 - Payment was due [Source 1]\n"
            "**12 May 2016**: The claim was filed.\n"
            "No date is given for the audit."
        )

        self.assertEqual(
            timeline_events(answer),
            [
                {"time": "March 3, 2015", "said": "The contract was signed.", "source": 2},
                {"time": "2015-04-01", "said": "Payment was due", "source": 1},
                {"time": "12 May 2016", "said": "The claim was filed.", "source": None},
            ],
        )

    def test_timeline_passages_are_the_ones_with_dates_in_document_order(
        self,
    ):
        chunks = [{"text": text, "chunk_id": number} for number, text in enumerate(["No date here.", "Signed on March 3, 2015 and 4/1/2015.", "Plain words.", "Filed in 2016."])]

        passages = timeline_passages("timeline", chunks, lambda query, count: [{"evidence": "Plain words."}])

        self.assertEqual([passage["evidence"] for passage in passages], ["Signed on March 3, 2015 and 4/1/2015.", "Filed in 2016.", "Plain words."])


class TestExportRequests(
    unittest.TestCase
):

    def test_requests_for_a_file_are_read_and_the_question_kept(
        self,
    ):
        cases = {
            "Can you put the e-mails between the suspect and Spy Conspirator in a spreadsheet?": ("xlsx", "Show the e-mails between the suspect and Spy Conspirator?"),
            "Create a PDF with a timeline of the messages from Spy Conspirator": ("pdf", "Show a timeline of the messages from Spy Conspirator"),
            "List the e-mails in the Deleted Items folder as a CSV": ("csv", "List the e-mails in the Deleted Items folder"),
            "Give me a Word document listing the e-mails from Kim": ("docx", "Show the e-mails from Kim"),
            "Export to Word": ("docx", "Show that."),
            "Put this timeline in a PDF": ("pdf", "Show this timeline"),
        }

        for question, expected in cases.items():
            self.assertEqual(export_request(question), expected, question)

    def test_questions_about_a_file_are_not_requests_for_one(
        self,
    ):
        for question in [
            "Summarize the PDF",
            "What does the PDF say about the budget?",
            "Did he create a spreadsheet?",
            "Is there a spreadsheet attached?",
            "Give me a summary of the document",
            "List the e-mails in the Deleted Items folder",
        ]:
            self.assertEqual(export_request(question), (None, question), question)

    def test_back_references(
        self,
    ):
        for question in ["Show that", "Show it.", "Show this timeline", "Show the list above", "Show the timeline"]:
            self.assertTrue(refers_back(question), question)

        self.assertFalse(refers_back("Show the e-mails from Kim"))


RESULT = {
    "file_name": "box.ost",
    "kind": "pst",
    "question": "Show the e-mails from Spy",
    "answer": "2 of the 5 messages in box.ost sent by “Spy”, in time order:\n1. ... [Source 1]\n2. ... [Source 2]",
    "notes": ["Listed by code from the message headers, not by the language model."],
    "sources": [
        {"source": 1, "location": "Message 1: from spy to iaman", "excerpt": "Hello", "cited": True},
        {"source": 2, "location": "Message 5: from spy to iaman", "excerpt": "Last request", "cited": True},
    ],
    "table": {
        "title": "Messages in box.ost sent by “Spy”",
        "columns": ["Message", "Date and time", "From", "Subject"],
        "keys": ["message", "sortable", "from", "subject"],
        "rows": [
            {"message": 1, "sortable": "2015-03-23 17:29", "from": "spy", "subject": "Hello, Iaman"},
            {"message": 5, "sortable": "2015-03-24 13:25", "from": "spy", "subject": "Last request \x07 “quoted”"},
        ],
    },
}


class TestExportedFiles(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.made = datetime(2026, 11, 15, 14, 30, 5)

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_the_spreadsheet_is_valid_office_xml_with_the_rows(
        self,
    ):
        path = export_answer(RESULT, "xlsx", "List the e-mails from Spy in a spreadsheet", self.directory, self.made)

        self.assertEqual(path.name, "box_list_20261115_143005.xlsx")

        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".xml") or name.endswith(".rels"):
                    ElementTree.fromstring(archive.read(name))

            table = archive.read("xl/worksheets/sheet1.xml").decode("utf-8")

        self.assertIn("Last request  “quoted”", table)
        self.assertIn("<v>5</v>", table)
        self.assertIn('autoFilter ref="A1:D3"', table)

    def test_the_csv_holds_the_table(
        self,
    ):
        path = export_answer(RESULT, "csv", "as a CSV", self.directory, self.made)
        rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))

        self.assertEqual(rows[0], ["Message", "Date and time", "From", "Subject"])
        self.assertEqual(rows[2][3], "Last request  “quoted”")

    def test_the_pdf_and_word_file_hold_the_question_rows_and_warning(
        self,
    ):
        pdf = export_answer(RESULT, "pdf", "List the e-mails from Spy in a PDF", self.directory, self.made)

        with pymupdf.open(pdf) as document:
            text = " ".join(page.get_text() for page in document)

        for expected in ["List the e-mails from Spy in a PDF", "Last request", "lead to verify", "Message 5: from spy to iaman"]:
            self.assertIn(expected, " ".join(text.split()))

        docx = export_answer(RESULT, "docx", "Export to Word", self.directory, self.made)
        document = Document(docx)

        self.assertEqual(len(document.tables[0].rows), 3)
        self.assertEqual(document.tables[0].rows[2].cells[3].text, "Last request  “quoted”")
        self.assertTrue(any("lead to verify" in paragraph.text for paragraph in document.paragraphs))

    def test_an_answer_without_a_table_gives_its_list_items_as_rows(
        self,
    ):
        free = {**RESULT, "table": None, "answer": "The people named are:\n- Alice Moreau, the judge [Source 1]\n- Bob Lee, a witness [Source 2]"}
        path = export_answer(free, "csv", "in a CSV", self.directory, self.made)
        rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))

        self.assertEqual(rows, [["Item", "Sources"], ["Alice Moreau, the judge", "1"], ["Bob Lee, a witness", "2"]])


class FakeAsker:

    def __init__(
        self,
    ):
        self.questions = []

    def __call__(
        self,
        path,
        question,
        server_url,
        findings=None,
        history=None,
    ):
        self.questions.append(question)

        return {**RESULT, "question": question}


class TestPageFiles(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.asker = FakeAsker()
        self.state = AskState(Path(self.temporary_directory.name), asker=self.asker)
        self.file_id = self.state.add_upload("box.ost", b"mailbox")["file_id"]

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_a_request_for_a_file_is_answered_without_the_file_words_and_downloadable(
        self,
    ):
        result = self.state.answer(self.file_id, "Put the e-mails from Spy in a spreadsheet")

        self.assertEqual(self.asker.questions, ["Show the e-mails from Spy"])
        self.assertEqual(result["download"]["format"], "Excel spreadsheet")
        self.assertTrue(result["notes"][0].startswith("Answered as “Show the e-mails from Spy”"))
        token = result["download"]["url"].rsplit("/", 1)[-1]
        self.assertTrue(self.state.downloads[token].is_file())

    def test_put_that_in_a_file_uses_the_previous_answer_without_asking_again(
        self,
    ):
        self.state.answer(self.file_id, "Show the e-mails from Spy")
        result = self.state.answer(self.file_id, "Put that in a PDF")

        self.assertEqual(self.asker.questions, ["Show the e-mails from Spy"])
        self.assertEqual(result["download"]["format"], "PDF")
        self.assertEqual(result["answer"], "The answer to “Show the e-mails from Spy” is in this PDF, one row per message (2 rows).")
        self.assertNotIn("timeline", result)

    def test_put_that_in_a_file_with_nothing_before_explains_what_to_do(
        self,
    ):
        result = self.state.answer(self.file_id, "Export that to Excel")

        self.assertEqual(result["kind"], "chat")
        self.assertNotIn("download", result)
        self.assertEqual(self.asker.questions, [])


class TestAskDocumentExtras(
    unittest.TestCase
):

    def test_the_timeline_and_table_reach_the_result(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "note.docx"
            note = Document()
            note.add_paragraph("On March 3, 2015 the contract was signed.")
            note.save(path)

            def answerer(question, corpus_directory, index_directory, server_url, history, file_name, extras):
                extras["timeline"] = [{"time": "March 3, 2015", "said": "Signed.", "source": 1}]
                extras["table"] = {"title": "t", "columns": ["Date"], "keys": ["time"], "rows": extras["timeline"]}

                return "March 3, 2015 — Signed. [Source 1]", [{"evidence": "On March 3, 2015 ...", "page_number": 1}], []

            result = ask_document(path, "Create a timeline", work_directory=root / "work", index_builder=lambda *arguments: None, answerer=answerer)

        self.assertEqual(result["timeline"][0]["time"], "March 3, 2015")
        self.assertEqual(result["table"]["keys"], ["time"])


if __name__ == "__main__":
    unittest.main()
