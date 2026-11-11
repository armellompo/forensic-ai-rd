import json
import tempfile
import unittest
from pathlib import Path

from src.rag.ask_file import ask_document
from src.rag.file_answers import answer_file_question, card_passage, count_answer, load_units
from src.rag.mailbox import (
    CARD_VERSION,
    count_messages,
    count_question,
    is_placeholder,
    matches_person,
    mention_term,
    prepare_mailbox,
    thread_key,
)
from src.search.semantic_search import build_chunks


def email_record(
    name,
    sender,
    to,
    subject,
    sent,
    received,
    body,
    topic=None,
    folder="Top of Personal Folders/test/Inbox",
    attachments=(),
):
    """A record shaped like the PST reader's output."""

    header = f"From: {sender[0]} <{sender[1]}>\nTo: {', '.join(name for name, _ in to)}\nSubject: {subject}\nDate: {sent}"

    return {
        "file_name": name,
        "file_type": "email",
        "sha256": "0" * 64,
        "relative_path": f"test.pst/{name}",
        "attachments": [{"file_name": item} for item in attachments],
        "blocks": [
            {"block_number": 1, "block_type": "email_header", "normalized_text": header, "raw_text": header},
            {"block_number": 2, "block_type": "email_body", "normalized_text": body, "raw_text": body},
        ],
        "email": {
            "sender": {"name": sender[0], "email": sender[1]},
            "to": [{"name": name, "email": address} for name, address in to],
            "cc": [],
            "subject": subject,
            "conversation_topic": topic,
            "folder": folder,
            "sent_time": sent,
            "received_time_utc": received,
            "submitted_time_utc": None,
        },
    }


ALICE = ("Smith, Alice", "alice.smith@example.com")
BOB = ("Jones, Bob", "bob.jones@example.com")


class TestMailbox(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.records = root / "messages" / "test" / "Inbox"
        self.records.mkdir(parents=True)
        self.corpus = root / "corpus"

        for record in (
            email_record("m3", BOB, [ALICE], "RE: Budget for Q3", "2001-05-02T10:00:00-07:00", "2001-05-02T17:00:00+00:00",
                         "Agreed, the budget looks fine.", topic="Budget for Q3"),
            email_record("m1", ALICE, [BOB], "Budget for Q3", "2001-05-01T09:00:00-07:00", "2001-05-01T16:00:00+00:00",
                         "Here is the budget for the third quarter.", topic="Budget for Q3", attachments=["budget.xls"]),
            email_record("m2", ALICE, [BOB, ("Lee, Carol", "carol.lee@example.com")], "Lunch", "2001-05-01T12:00:00-07:00",
                         "2001-05-01T19:00:00+00:00", "Lunch on Friday?"),
            email_record("m4", ("System", "admin@example.com"), [], "Calendar item", "1979-12-31T16:00:00-08:00",
                         "1980-01-01T00:00:00+00:00", "Weekly meeting"),
        ):
            (self.records / f"{record['file_name']}.email.json").write_text(json.dumps(record), encoding="utf-8")

        self.card = prepare_mailbox(self.records.parent.parent, self.corpus, "test.pst")

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def messages(
        self,
    ):
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.corpus.glob("message_*.json"))]

    def test_messages_are_numbered_in_time_order_with_their_labels(
        self,
    ):
        messages = self.messages()

        self.assertEqual([message["file_name"] for message in messages], ["m1", "m2", "m3", "m4"])
        self.assertEqual(
            messages[0]["message_label"],
            "Message 1: from Smith, Alice to Jones, Bob, 1 May 2001, “Budget for Q3”",
        )
        self.assertIn("to Jones, Bob and 1 more", messages[1]["message_label"])
        self.assertTrue(all(block["location_label"] == messages[0]["message_label"] for block in messages[0]["blocks"]))

    def test_threads_attachments_and_placeholder_dates_are_written_into_the_header(
        self,
    ):
        messages = self.messages()
        header = messages[2]["blocks"][0]["normalized_text"]

        self.assertIn("Thread: budget for q3 (message 2 of 2 in this mailbox)", header)
        self.assertIn("Attachments: budget.xls", messages[0]["blocks"][0]["normalized_text"])
        self.assertIn("date not recorded", messages[3]["message_label"])
        self.assertIn("Date: not recorded", messages[3]["blocks"][0]["normalized_text"])
        self.assertEqual(thread_key({"subject": "RE: FW: re: Budget"}), "budget")
        self.assertTrue(is_placeholder("1979-12-31T16:00:00-08:00"))
        self.assertFalse(is_placeholder("2001-05-01T09:00:00-07:00"))

    def test_the_mailbox_card_says_what_the_mailbox_holds(
        self,
    ):
        card = self.card

        self.assertEqual((card["messages"], card["placeholder_dates"], card["attachments"]), (4, 1, 1))
        self.assertEqual(card["senders"]["Smith, Alice"], 2)
        self.assertEqual(card["threads"], {"budget for q3": 2})
        self.assertIn("4 messages from 1 May 2001 to 2 May 2001 (1 more have no recorded date)", card["passage"])
        self.assertEqual(card_passage(card)["location_label"], "Mailbox card")

    def test_passages_carry_the_message_label_into_search(
        self,
    ):
        chunks = build_chunks(self.messages())

        self.assertTrue(chunks)
        self.assertTrue(all(chunk["location_label"].startswith("Message ") for chunk in chunks))

    def test_terms_are_counted_per_message(
        self,
    ):
        units = load_units(self.corpus)
        answer, passages, _ = count_answer("budget", units, "test.pst")

        self.assertEqual(len(units), 4)
        self.assertIn("in 2 messages", answer)
        self.assertTrue(passages[0]["location_label"].startswith("Message 1:"))

        answer, _, _ = count_answer("holiday", units, "test.pst")
        self.assertIn("in all 4 messages", answer)

    def test_messages_from_or_to_someone_are_counted_from_the_headers(
        self,
    ):
        self.assertEqual(count_question("How many emails did Alice Smith send?"), ("sender", "Alice Smith"))
        self.assertEqual(count_question("How many messages were sent to Bob?"), ("recipient", "Bob"))
        self.assertIsNone(count_question("What did Alice say about the budget?"))

        answer, passages, notes = count_messages("How many emails did Alice send?", self.corpus, "test.pst")
        self.assertIn("sent 2 of the 4 messages", answer)
        self.assertEqual(len(passages), 2)
        self.assertIn("by code", notes[0])

        answer, _, _ = count_messages("How many e-mails are from Dave?", self.corpus, "test.pst")
        self.assertIn("No message", answer)

    def test_an_owner_stored_by_surname_only_still_counts(
        self,
    ):
        self.assertTrue(matches_person({"name": None, "email": "harris"}, "Steven Harris"))
        self.assertTrue(matches_person({"name": "Smith, Alice", "email": "alice.smith@example.com"}, "Alice Smith"))
        self.assertFalse(matches_person({"name": "Jones, Bob", "email": "bob.jones@example.com"}, "Alice Smith"))

        _, _, notes = count_messages("How many emails did Alice send?", self.corpus, "test.pst")
        self.assertIn("With the full name: Smith, Alice (2).", notes)

    def test_a_count_keeps_part_of_a_name_apart_from_the_full_name(
        self,
    ):
        root = Path(self.temporary_directory.name) / "names"
        (root / "messages").mkdir(parents=True)

        for number, sender in enumerate(
            [("Panus, Stephanie", "stephanie.panus@example.com"), (None, "stephanie"), (None, "panus"), BOB, (None, "harris")],
            start=1,
        ):
            record = email_record(f"p{number}", sender, [ALICE], "Note", f"2002-01-0{number}T09:00:00+00:00",
                                  f"2002-01-0{number}T09:00:00+00:00", "Text.")
            (root / "messages" / f"p{number}.email.json").write_text(json.dumps(record), encoding="utf-8")

        prepare_mailbox(root / "messages", root / "corpus", "names.pst")

        answer, passages, notes = count_messages("How many emails did Stephanie Panus send?", root / "corpus", "names.pst")

        self.assertIn("sent 1 of the 5 messages in names.pst, with the name in full: [Source 1].", answer)
        self.assertIn("2 more were sent by only part of the name", answer)
        self.assertIn("[Source 2], [Source 3]", answer)
        self.assertEqual(len(passages), 3)
        self.assertTrue(any(note.startswith("With only part of the name") and "stephanie (1)" in note and "panus (1)" in note for note in notes))

        answer, _, _ = count_messages("How many emails did Steven Harris send?", root / "corpus", "names.pst")

        self.assertIn("No header in names.pst gives “Steven Harris” in full. 1 of the 5 messages was sent by only part of the name, “harris” (1)", answer)

    def test_messages_mentioning_a_term_are_counted_without_the_model(
        self,
    ):
        self.assertEqual(mention_term("How many messages mention the budget?"), "budget")

        def refuse(
            *args,
            **kwargs,
        ):
            raise AssertionError("the model was called")

        answer, _, _ = answer_file_question(
            "How many emails mention budget?",
            self.corpus,
            self.corpus,
            "http://unused",
            caller=refuse,
            searcher=refuse,
            mailbox_card=self.card,
            file_name="test.pst",
        )

        self.assertIn("in 2 messages", answer)

    def test_counting_questions_need_no_model(
        self,
    ):
        def refuse(
            *args,
            **kwargs,
        ):
            raise AssertionError("the model was called")

        answer, _, _ = answer_file_question(
            "How many emails did Bob send?",
            self.corpus,
            self.corpus,
            "http://unused",
            caller=refuse,
            searcher=refuse,
            mailbox_card=self.card,
            file_name="test.pst",
        )

        self.assertIn("sent 1 of the 4 messages", answer)


class TestMailboxOnTheQuestionPath(
    unittest.TestCase
):

    def test_a_pst_is_read_once_and_answered_with_its_card(
        self,
    ):
        seen = {}

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            pst = directory / "box.pst"
            pst.write_bytes(b"!BDN fake mailbox")
            reads = []

            def reader(
                path,
                folder,
                corpus_directory,
                **options,
            ):
                reads.append(path.name)
                corpus_directory.mkdir(parents=True, exist_ok=True)
                return {"version": CARD_VERSION, "kind": "mailbox", "messages": 3, "passage": "box.pst, an Outlook mailbox of 3 messages."}

            def answerer(
                **arguments,
            ):
                seen.update(arguments)
                return "Three messages [Source 1].", [{"evidence": "e", "location_label": "Message 1: from A"}], []

            for _ in range(2):
                result = ask_document(
                    pst,
                    "What is this mailbox about?",
                    work_directory=directory / "work",
                    index_builder=lambda corpus, index: None,
                    answerer=answerer,
                    mailbox_reader=reader,
                )

        self.assertEqual(reads, ["box.pst"])
        self.assertEqual(result["kind"], "pst")
        self.assertEqual(seen["mailbox_card"]["messages"], 3)
        self.assertEqual(result["sources"][0]["location"], "Message 1: from A")


if __name__ == "__main__":
    unittest.main()
