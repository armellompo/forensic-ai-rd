import json
import tempfile
import unittest
from pathlib import Path

from src.rag.file_answers import answer_file_question
from src.rag.mailbox import build_mailbox_card, list_messages, list_request, mailbox_owner, prepare_mailbox


def record(name, sender, to, subject, sent, folder="Top of Personal Folders/Inbox"):
    return {
        "file_name": name,
        "file_type": "email",
        "relative_path": f"box.ost/{name}",
        "attachments": [],
        "blocks": [
            {"block_number": 1, "block_type": "email_header", "normalized_text": f"From: {sender}\nSubject: {subject}"},
            {"block_number": 2, "block_type": "email_body", "normalized_text": "Text."},
        ],
        "email": {
            "sender": sender,
            "to": to,
            "cc": [],
            "subject": subject,
            "conversation_topic": subject,
            "folder": folder,
            "sent_time": sent,
            "received_time_utc": sent,
            "submitted_time_utc": None,
        },
    }


SPY = {"name": "spy", "email": "spy.conspirator@nist.gov"}
OWNER_RECEIVING = {"name": "iaman", "email": "iaman.informant@nist.gov"}
OWNER_SENDING = {"name": "iaman", "email": "/o=ExchangeLabs/ou=Exchange Administrative Group/cn=Recipients/cn=25fb-iaman"}
OTHER = {"name": "Kim", "email": "kim@example.com"}

RECORDS = [
    record("m1", SPY, [OWNER_RECEIVING], "Hello, Iaman", "2015-03-23T17:29:27+00:00"),
    record("m2", OWNER_SENDING, [{"name": "spy", "email": None}], "RE: Hello, Iaman", "2015-03-23T18:44:31+00:00", "Root - Mailbox/IPM_SUBTREE/Sent Items"),
    record("m3", OWNER_SENDING, [{"name": "spy", "email": None}], "Done", "2015-03-24T21:05:09+00:00", "Root - Mailbox/IPM_SUBTREE/Deleted Items"),
    record("m4", OTHER, [OWNER_RECEIVING], "Lunch", "2015-03-22T12:00:00+00:00"),
    record("m5", SPY, [OWNER_RECEIVING], "Last request", "2015-03-24T13:25:57+00:00"),
]


class TestMailboxOwner(
    unittest.TestCase
):

    def test_the_owner_comes_from_an_address_in_the_file_name(
        self,
    ):
        owner = mailbox_owner(RECORDS, "iaman.informant@nist.gov.ost")

        self.assertEqual(owner, {"owner": "iaman.informant@nist.gov", "evidence": "the file's name", "sent_as": ["iaman"]})
        self.assertIn("The mailbox most likely belongs to iaman.informant@nist.gov (from the file's name); in its sent folders the sender appears as “iaman”.", build_mailbox_card(RECORDS, "iaman.informant@nist.gov.ost")["passage"])

    def test_else_from_the_person_who_receives_most_of_the_mail(
        self,
    ):
        owner = mailbox_owner(RECORDS, "box.pst")

        self.assertEqual(owner["owner"], "iaman")
        self.assertEqual(owner["evidence"], "it receives 3 of the 4 messages with recipients outside the sent folders")

    def test_else_from_the_sent_folders_and_otherwise_no_claim(
        self,
    ):
        scattered = [record(f"r{n}", OTHER, [{"name": f"person{n}", "email": None}], "Note", "2015-03-22T12:00:00+00:00") for n in range(5)]
        sent = [record("s1", OWNER_SENDING, [OTHER], "Hi", "2015-03-22T12:00:00+00:00", "x/Sent Items")]

        self.assertEqual(mailbox_owner(scattered + sent, "box.pst")["evidence"], "the sender of the sent folders")
        self.assertIsNone(mailbox_owner(scattered, "box.pst")["owner"])


class TestListingQuestions(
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

    def test_listing_questions_are_told_apart_from_others(
        self,
    ):
        self.assertEqual(list_request("List the e-mails between the suspect and Spy Conspirator, with their dates."), {"between": ["the suspect", "Spy Conspirator"]})
        self.assertEqual(list_request("Which of the suspect's e-mails ended up in the Deleted Items folder?"), {"folder": "Deleted Items"})
        self.assertEqual(list_request("Show me the messages from Kim"), {"sender": "Kim"})
        self.assertIsNone(list_request("Which e-mails mention storage devices?"))
        self.assertIsNone(list_request("What e-mail account did the suspect use?"))
        self.assertIsNone(list_request("Which e-mail program does this mailbox come from?"))
        self.assertIsNone(list_request("Show the e-mail address of the owner"))
        self.assertIsNone(list_request("How many emails did Spy send?"))

    def test_messages_between_the_owner_and_someone_are_listed_with_partial_names_apart(
        self,
    ):
        answer, passages, notes, _ = list_messages("List the e-mails between the suspect and Spy Conspirator.", self.corpus, "box.ost", self.card)

        # Full matches: Spy's own address. Apart: the suspect's mail to a bare "spy".
        self.assertTrue(answer.startswith("2 of the 5 messages in box.ost between “the suspect” and “Spy Conspirator”, in time order:"))
        self.assertIn("1. 23 Mar 2015 17:29 UTC, from spy to iaman, “Hello, Iaman” (Inbox) [Source 1]", answer)
        self.assertIn("2 more were found where a name matches only in part, “spy” (2), which may or may not be the same person:", answer)
        self.assertIn("2. 24 Mar 2015 21:05 UTC, from iaman to spy, “Done” (Deleted Items) [Source 4]", answer)
        self.assertNotIn("Lunch", answer)
        self.assertEqual(len(passages), 4)
        self.assertIn("most likely owner: iaman.informant@nist.gov", notes[1])
        self.assertEqual(notes[2], "With only part of a name, which may or may not be the same person: spy (2).")

    def test_the_owner_stored_by_a_short_form_is_listed_apart(
        self,
    ):
        short = record("m6", {"name": None, "email": "informant"}, [SPY], "From the laptop", "2015-03-25T08:00:00+00:00", "Root/Drafts")
        (self.root / "messages" / "m6.email.json").write_text(json.dumps(short), encoding="utf-8")
        card = prepare_mailbox(self.root / "messages", self.root / "corpus2", "iaman.informant@nist.gov.ost")

        answer, _, _, _ = list_messages("Show me the messages from the owner.", self.root / "corpus2", "box.ost", card)

        self.assertTrue(answer.startswith("2 of the 6 messages in box.ost sent by “the owner”"))
        self.assertIn("1 more was found where a name matches only in part, “informant” (1)", answer)

    def test_a_named_person_with_every_name_in_full_has_no_partial_section(
        self,
    ):
        answer, _, notes, _ = list_messages("Show me the messages from Spy Conspirator.", self.corpus, "box.ost", self.card)

        self.assertTrue(answer.startswith("2 of the 5 messages in box.ost sent by “Spy Conspirator”"))
        self.assertNotIn("only in part", answer)
        self.assertEqual(len(notes), 1)

    def test_messages_in_a_folder_are_listed(
        self,
    ):
        answer, _, _, _ = list_messages("Which of the suspect's e-mails ended up in the Deleted Items folder?", self.corpus, "box.ost", self.card)

        self.assertTrue(answer.startswith("1 of the 5 messages in box.ost in the folder “Deleted Items”"))

    def test_listing_needs_no_model(
        self,
    ):
        index = self.root / "index"
        index.mkdir()
        (index / "index.json").write_text(json.dumps({"chunks": []}), encoding="utf-8")

        def refuse(*arguments, **options):
            raise AssertionError("the model was called")

        answer, _, notes = answer_file_question(
            "List the e-mails between the suspect and Spy Conspirator.",
            self.corpus,
            index,
            "http://unused",
            caller=refuse,
            searcher=lambda **arguments: [],
            file_name="box.ost",
            mailbox_card=self.card,
        )

        self.assertIn("Listed by code", notes[0])
        self.assertIn("2 of the 5 messages", answer)


if __name__ == "__main__":
    unittest.main()
