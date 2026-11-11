import json
import tempfile
import unittest
from pathlib import Path

from src.analysis.relationships.email_network import build_network, load_records, person_key, save
from src.ingestion.emails.pst_collection import add_attachment_blocks, collect_mailboxes


def email(sender, to, when, subject="Note", cc=()):
    return {
        "sender": sender,
        "to": list(to),
        "cc": list(cc),
        "subject": subject,
        "folder": "Inbox",
        "received_time_utc": when,
        "sent_time": when,
        "submitted_time_utc": None,
    }


RAPP = {"name": "Rapp, Bill", "email": "bill.rapp@enron.com"}
MILLER = {"name": "Miller, Mary Kay", "email": "mary.kay.miller@enron.com"}
OWNER = {"name": None, "email": "harris"}


class TestEmailNetwork(
    unittest.TestCase
):

    def test_pairs_count_messages_with_first_and_last_dates(
        self,
    ):
        records = [
            ("a.email.json", {"email": email(RAPP, [MILLER, OWNER], "2001-11-19T15:00:00+00:00")}),
            ("b.email.json", {"email": email(RAPP, [MILLER], "2001-11-20T09:00:00+00:00", cc=[MILLER])}),
            ("c.email.json", {"email": email(MILLER, [RAPP], "1980-01-01T00:00:00+00:00")}),
            ("d.email.json", {"email": email(None, [], "2001-11-01T00:00:00+00:00", subject="Calendar")}),
        ]

        communications, timeline, counts = build_network(records)
        first = communications[0]

        self.assertEqual((first["sender"], first["recipient"], first["messages"]), ("Rapp, Bill", "Miller, Mary Kay", 2))
        self.assertEqual((first["first"], first["last"]), ("2001-11-19T15:00:00+00:00", "2001-11-20T09:00:00+00:00"))
        self.assertEqual(first["records"], ["a.email.json", "b.email.json"])
        self.assertEqual(counts, {"messages": 4, "without_sender": 1, "without_recipients": 1, "placeholder_dates": 1, "people": 3, "pairs": 3})

        # Time order, with the placeholder date last and marked.
        self.assertEqual([event["record"] for event in timeline], ["d.email.json", "a.email.json", "b.email.json", "c.email.json"])
        self.assertFalse(timeline[-1]["date_recorded"])

    def test_people_are_keyed_by_address_and_never_merged_on_a_name(
        self,
    ):
        self.assertEqual(person_key(RAPP), ("bill.rapp@enron.com", "Rapp, Bill"))
        self.assertEqual(person_key({"name": "Rapp, Bill", "email": None}), ("rapp, bill", "Rapp, Bill"))
        self.assertEqual(person_key(OWNER), ("harris", "harris"))
        self.assertIsNone(person_key({"name": None, "email": None}))

    def test_results_are_saved_as_json_and_csv(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "box" / "Inbox").mkdir(parents=True)
            (root / "box" / "Inbox" / "m1.email.json").write_text(
                json.dumps({"email": email(RAPP, [MILLER], "2001-11-19T15:00:00+00:00")}), encoding="utf-8"
            )
            records = load_records(root)
            save(*build_network(records), root / "network")

            self.assertEqual(records[0][0], "box/Inbox/m1.email.json")
            self.assertEqual(json.loads((root / "network" / "communications.json").read_text(encoding="utf-8"))[0]["messages"], 1)
            self.assertIn("Rapp, Bill", (root / "network" / "communications.csv").read_text(encoding="utf-8-sig"))
            self.assertTrue((root / "network" / "message_timeline.csv").is_file())


class TestMailboxCollection(
    unittest.TestCase
):

    def test_every_pst_is_read_and_attachment_text_becomes_blocks(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "evidence" / "pst_files").mkdir(parents=True)
            (root / "evidence" / "pst_files" / "Case Box.pst").write_bytes(b"!BDN")
            (root / "evidence" / "notes.txt").write_text("not a mailbox", encoding="utf-8")
            read = []

            def reader(path, source_root, output_directory, attachment_directory):
                read.append(path.name)
                folder = Path(output_directory) / "Case Box" / "Inbox"
                folder.mkdir(parents=True)
                record = {
                    "blocks": [{"block_number": 1, "block_type": "email_header", "normalized_text": "From: A"}],
                    "attachment_texts": [{"name": "memo.doc", "status": "read", "parts": [{"label": "", "text": "Memo text"}, {"label": "page 2", "text": "More"}]}],
                }
                (folder / "m1.email.json").write_text(json.dumps(record), encoding="utf-8")
                return {"messages": 1, "failed_messages": 0, "attachments": 1}

            def attachment_reader(records, attachment_directory, work_directory):
                return {"read": 1}

            totals = collect_mailboxes(root / "evidence", root / "out", root / "att", root / "work", reader=reader, attachment_reader=attachment_reader)
            record = json.loads((root / "out" / "Case Box" / "Inbox" / "m1.email.json").read_text(encoding="utf-8"))

            # Running it again does not add the attachment blocks twice.
            add_attachment_blocks(root / "out")
            again = json.loads((root / "out" / "Case Box" / "Inbox" / "m1.email.json").read_text(encoding="utf-8"))

        self.assertEqual(read, ["Case Box.pst"])
        self.assertEqual(totals, {"mailboxes": 1, "not_opened": 0, "messages": 1, "unreadable": 0, "attachments": 1, "attachments_read": 1, "attachment_blocks": 2})
        self.assertEqual([block["block_type"] for block in record["blocks"]], ["email_header", "attachment", "attachment"])
        self.assertEqual((record["blocks"][2]["attachment_name"], record["blocks"][2]["attachment_part"]), ("memo.doc", "page 2"))
        self.assertEqual(len(again["blocks"]), 3)


class TestMailboxCollectionWithABadFile(
    unittest.TestCase
):

    def test_a_file_that_is_not_a_mailbox_is_counted_and_passed_over(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "evidence").mkdir()
            (root / "evidence" / "a_fake.pst").write_bytes(b"not a mailbox")
            (root / "evidence" / "b_real.pst").write_bytes(b"!BDN")
            (root / "evidence" / "c_offline.OST").write_bytes(b"!BDN")
            read = []

            def reader(path, source_root, output_directory, attachment_directory):
                if path.name == "a_fake.pst":
                    raise ValueError(f"Not a valid PST/OST file: {path}")

                read.append(path.name)
                return {"messages": 2, "failed_messages": 0, "attachments": 0}

            totals = collect_mailboxes(root / "evidence", root / "out", root / "att", root / "work", reader=reader, attachment_reader=lambda *args: {"read": 0})

        # An offline Outlook mailbox (.ost) is read like a .pst.
        self.assertEqual(read, ["b_real.pst", "c_offline.OST"])
        self.assertEqual((totals["mailboxes"], totals["not_opened"], totals["messages"]), (3, 1, 4))


if __name__ == "__main__":
    unittest.main()
