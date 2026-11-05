import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.mailbox_counts import count_mailbox, report_lines


def record(
    name,
    sender,
    to,
    subject,
    sent,
    body,
    topic=None,
    attachments=(),
):
    """A record shaped like the PST reader's output."""

    header = f"From: {sender}\nTo: {', '.join(to)}\nSubject: {subject}"

    return {
        "file_name": name,
        "file_type": "email",
        "attachments": [{"file_name": item} for item in attachments],
        "blocks": [
            {"block_number": 1, "block_type": "email_header", "normalized_text": header},
            {"block_number": 2, "block_type": "email_body", "normalized_text": body},
        ],
        "email": {
            "sender": {"name": sender, "email": None},
            "to": [{"name": person, "email": None} for person in to],
            "cc": [],
            "subject": subject,
            "conversation_topic": topic,
            "folder": "Secret Case Folder/Inbox",
            "sent_time": sent,
            "received_time_utc": sent,
            "submitted_time_utc": None,
            "in_reply_to": None,
            "body_source": "plain" if body else "none",
        },
    }


RECORDS = [
    record("m1", "Alice Secret", ["Bob Hidden"], "Payment to Zed", "2021-03-01T10:00:00+00:00",
           "Send the money on Monday.", topic="Payment to Zed", attachments=["ledger.xlsx"]),
    record("m2", "Bob Hidden", ["Alice Secret"], "RE: Payment to Zed", "2021-03-02T10:00:00+00:00",
           "Done.", topic="Payment to Zed"),
    record("m3", "Alice Secret", ["Bob Hidden", "Carol Quiet"], "Lunch", "1980-01-01T00:00:00+00:00", ""),
]


def fake_reader(
    path,
    source_root,
    output_directory,
    attachment_directory,
):
    folder = Path(output_directory) / "box" / "Inbox"
    folder.mkdir(parents=True)

    for item in RECORDS:
        (folder / f"{item['file_name']}.email.json").write_text(json.dumps(item), encoding="utf-8")

    return {
        "messages": 3,
        "failed_messages": 0,
        "attachments": 1,
        "message_classes": {"IPM.Note": 3},
        "messages_without_internet_headers": 3,
    }


class TestMailboxCounts(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.counts = count_mailbox(root / "Case 2021-17 Smith.pst", root / "work", reader=fake_reader)

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_the_mailbox_is_described_by_counts(
        self,
    ):
        self.assertEqual(self.counts["messages"], 3)
        self.assertEqual(self.counts["folders"], 1)
        self.assertEqual(self.counts["with_a_date"], 2)
        self.assertEqual(self.counts["placeholder_dates"], 1)
        self.assertEqual(self.counts["threads_of_two_or_more"], 1)
        self.assertEqual(self.counts["largest_thread"], 2)
        self.assertEqual(self.counts["senders"], 2)
        self.assertEqual(self.counts["recipients"], 3)
        self.assertEqual(self.counts["empty_bodies"], 1)
        self.assertEqual(self.counts["body_words"], 6)
        self.assertGreaterEqual(self.counts["passages"], 3)
        self.assertEqual(self.counts["body_sources"], {"plain": 2, "none": 1})

    def test_the_printed_report_holds_no_content(
        self,
    ):
        text = "\n".join(report_lines(1, 1, self.counts))

        for secret in ("Alice", "Bob", "Carol", "Secret", "Payment", "Zed", "Lunch", "ledger", "2021", "Case", "Smith", "Inbox"):
            self.assertNotIn(secret, text)

        self.assertIn("IPM.Note: 3", text)
        self.assertIn("none: 1", text)


if __name__ == "__main__":
    unittest.main()
