import datetime
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.ingestion.emails.pst_ingest import (
    PR_ATTACH_FILENAME,
    PR_ATTACH_LONG_FILENAME,
    PR_DISPLAY_CC,
    PR_DISPLAY_TO,
    PR_SENDER_EMAIL_ADDRESS,
    build_message_record,
    html_to_text,
    ingest_pst,
    parse_addresses,
    read_property,
)


# Stand-ins shaped like pypff's objects (names from dir(pypff.*)).

class FakeEntry:

    def __init__(
        self,
        entry_type,
        value,
    ):
        self.entry_type = entry_type
        self.value = value

    @property
    def data_as_string(
        self,
    ):
        if not isinstance(self.value, str):
            raise OSError("not a string")

        return self.value

    @property
    def data_as_integer(
        self,
    ):
        if not isinstance(self.value, int):
            raise OSError("not an integer")

        return self.value


class FakeRecordSet:

    def __init__(
        self,
        properties,
    ):
        self.entries = [
            FakeEntry(entry_type, value)
            for entry_type, value in properties.items()
        ]


class FakeAttachment:

    def __init__(
        self,
        name,
        data,
        long_name=True,
    ):
        self.data = data
        self.size = len(data)
        self.record_sets = [
            FakeRecordSet(
                {PR_ATTACH_LONG_FILENAME if long_name else PR_ATTACH_FILENAME: name}
            )
        ]
        self.position = 0

    def read_buffer(
        self,
        size,
    ):
        return self.data[:size]


class FakeMessage:

    def __init__(
        self,
        identifier,
        subject="Quarterly report",
        sender_name="Karl Epps",
        headers="",
        plain=None,
        html=None,
        delivery=datetime.datetime(2023, 5, 14, 20, 22, 5),
        attachments=(),
        properties=None,
    ):
        self.identifier = identifier
        self.subject = subject
        self.sender_name = sender_name
        self.transport_headers = headers
        self.plain_text_body = plain
        self.html_body = html
        self.delivery_time = delivery
        self.client_submit_time = delivery
        self.creation_time = delivery
        self.conversation_topic = subject
        self.attachments = list(attachments)
        self.number_of_attachments = len(self.attachments)
        self.record_sets = [
            FakeRecordSet(properties or {})
        ]


class FakeFolder:

    def __init__(
        self,
        name,
        messages=(),
        folders=(),
    ):
        self.name = name
        self.messages = list(messages)
        self.folders = list(folders)
        self.number_of_sub_messages = len(self.messages)
        self.number_of_sub_folders = len(self.folders)

    def get_sub_message(
        self,
        index,
    ):
        return self.messages[index]

    def get_sub_folder(
        self,
        index,
    ):
        return self.folders[index]


class FakePst:

    def __init__(
        self,
        root,
    ):
        self.root = root
        self.closed = False

    def get_root_folder(
        self,
    ):
        return self.root

    def close(
        self,
    ):
        self.closed = True


HEADERS = (
    "From: Karl Epps <karl@epps4n6.com>\r\n"
    "To: Ana Ruiz <ana@example.com>, bob@example.com\r\n"
    "Cc: \"Lee, Sam\" <sam@example.com>\r\n"
    "Subject: Quarterly report\r\n"
    "Date: Sun, 14 May 2023 13:22:05 -0700\r\n"
    "Message-ID: <abc123@epps4n6.com>\r\n"
    "In-Reply-To: <xyz789@example.com>\r\n"
    "References: <first@example.com> <xyz789@example.com>\r\n"
)


class TestHelpers(
    unittest.TestCase
):

    def test_addresses_are_split_into_names_and_emails(
        self,
    ):
        self.assertEqual(
            parse_addresses(
                ["Ana Ruiz <ana@example.com>, bob@example.com", "\"Lee, Sam\" <SAM@example.com>"]
            ),
            [
                {"name": "Ana Ruiz", "email": "ana@example.com"},
                {"name": None, "email": "bob@example.com"},
                {"name": "Lee, Sam", "email": "sam@example.com"},
            ],
        )

    def test_html_body_becomes_readable_text(
        self,
    ):
        text = html_to_text(
            "<html><head><style>p {color: red}</style></head>"
            "<body><p>Hello&nbsp;Ana,</p><p>See the <b>report</b>.<br>Karl</p>"
            "<script>track()</script></body></html>"
        )

        self.assertEqual(
            text,
            "Hello Ana,\n\nSee the report.\nKarl",
        )

    def test_property_is_read_by_its_id(
        self,
    ):
        item = FakeMessage(
            1,
            properties={PR_DISPLAY_TO: "Ana Ruiz; Bob"},
        )

        self.assertEqual(
            read_property(item, PR_DISPLAY_TO),
            "Ana Ruiz; Bob",
        )
        self.assertIsNone(
            read_property(item, PR_DISPLAY_CC)
        )


class TestMessageRecord(
    unittest.TestCase
):

    def build(
        self,
        message,
        folder="Inbox",
    ):
        with tempfile.TemporaryDirectory() as directory:
            return build_message_record(
                message,
                folder_path=folder,
                pst_relative_path="mailbox.pst",
                pst_sha256="f" * 64,
                attachment_directory=Path(directory),
            )

    def test_received_mail_uses_internet_headers(
        self,
    ):
        record = self.build(
            FakeMessage(
                7,
                headers=HEADERS,
                plain="Hi Ana,\r\n\r\nThe report is attached.\r\n\r\nKarl",
            )
        )

        email = record["email"]

        self.assertEqual(
            email["sender"],
            {"name": "Karl Epps", "email": "karl@epps4n6.com"},
        )
        self.assertEqual(
            [person["email"] for person in email["to"]],
            ["ana@example.com", "bob@example.com"],
        )
        self.assertEqual(
            email["cc"][0]["name"],
            "Lee, Sam",
        )
        self.assertEqual(
            email["sent_time"],
            "2023-05-14T13:22:05-07:00",
        )
        self.assertEqual(
            email["received_time_utc"],
            "2023-05-14T20:22:05+00:00",
        )
        self.assertEqual(
            email["message_id"],
            "<abc123@epps4n6.com>",
        )
        self.assertEqual(
            email["references"],
            ["<first@example.com>", "<xyz789@example.com>"],
        )
        self.assertEqual(
            email["folder"],
            "Inbox",
        )

    def test_sent_mail_without_headers_uses_outlook_properties(
        self,
    ):
        record = self.build(
            FakeMessage(
                8,
                headers=None,
                plain="Done.",
                properties={
                    PR_DISPLAY_TO: "Ana Ruiz; Bob Stone",
                    PR_SENDER_EMAIL_ADDRESS: "karl@epps4n6.com",
                },
            ),
            folder="Sent Items",
        )

        email = record["email"]

        self.assertEqual(
            email["sender"],
            {"name": "Karl Epps", "email": "karl@epps4n6.com"},
        )
        self.assertEqual(
            email["to"],
            [
                {"name": "Ana Ruiz", "email": None},
                {"name": "Bob Stone", "email": None},
            ],
        )
        self.assertIsNone(
            email["sent_time"]
        )
        self.assertEqual(
            email["recipient_source"],
            "outlook display names",
        )

    def test_record_has_header_and_body_blocks_for_analysis(
        self,
    ):
        record = self.build(
            FakeMessage(
                7,
                headers=HEADERS,
                plain=b"Hi Ana,\r\n\r\nThe report is attached.",
            )
        )

        self.assertEqual(
            [block["block_type"] for block in record["blocks"]],
            ["email_header", "email_body", "email_body"],
        )
        self.assertIn(
            "From: Karl Epps <karl@epps4n6.com>",
            record["blocks"][0]["normalized_text"],
        )
        self.assertEqual(
            record["blocks"][2]["normalized_text"],
            "The report is attached.",
        )
        self.assertEqual(
            record["file_type"],
            "email",
        )
        self.assertEqual(
            record["source_sha256"],
            "f" * 64,
        )

    def test_html_is_used_when_there_is_no_plain_text(
        self,
    ):
        record = self.build(
            FakeMessage(
                9,
                plain=None,
                html=b"<p>Meet at <b>9</b>.</p>",
            )
        )

        self.assertEqual(
            record["email"]["body_source"],
            "html",
        )
        self.assertEqual(
            record["blocks"][-1]["normalized_text"],
            "Meet at 9.",
        )

    def test_rtf_is_used_when_there_is_no_plain_text_or_html(
        self,
    ):
        message = FakeMessage(10, plain=None, html=None)
        message.rtf_body = ("{" + chr(92) + "rtf1" + chr(92) + "ansi Meet at 9." + chr(92) + "par}").encode()
        record = self.build(message)

        self.assertEqual(record["email"]["body_source"], "rtf")
        self.assertEqual(record["blocks"][-1]["normalized_text"], "Meet at 9.")

    def test_same_message_gives_same_hash_and_another_differs(
        self,
    ):
        first = self.build(FakeMessage(7, headers=HEADERS, plain="Body"))
        again = self.build(FakeMessage(7, headers=HEADERS, plain="Body"))
        other = self.build(FakeMessage(7, headers=HEADERS, plain="Other body"))

        self.assertEqual(
            first["sha256"],
            again["sha256"],
        )
        self.assertNotEqual(
            first["sha256"],
            other["sha256"],
        )


class TestAttachments(
    unittest.TestCase
):

    def test_attachments_are_saved_with_hashes_and_safe_names(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            attachment_directory = Path(directory)

            record = build_message_record(
                FakeMessage(
                    7,
                    plain="See attached.",
                    attachments=[
                        FakeAttachment("report.pdf", b"%PDF-1.4 report"),
                        FakeAttachment("../../evil:name?.txt", b"text", long_name=False),
                    ],
                ),
                folder_path="Inbox",
                pst_relative_path="mailbox.pst",
                pst_sha256="f" * 64,
                attachment_directory=attachment_directory,
            )

            attachments = record["attachments"]

            self.assertEqual(
                attachments[0]["name"],
                "report.pdf",
            )
            self.assertEqual(
                attachments[0]["sha256"],
                hashlib.sha256(b"%PDF-1.4 report").hexdigest(),
            )

            saved = attachment_directory / attachments[0]["saved_as"]

            self.assertEqual(
                saved.read_bytes(),
                b"%PDF-1.4 report",
            )

            # A hostile name cannot leave the attachment folder.
            unsafe = (attachment_directory / attachments[1]["saved_as"]).resolve()

            self.assertTrue(
                unsafe.is_relative_to(attachment_directory.resolve())
            )
            self.assertNotIn(
                "..",
                attachments[1]["saved_as"],
            )

    def test_attachment_that_cannot_be_read_is_reported(
        self,
    ):
        class Broken(FakeAttachment):
            def read_buffer(self, size):
                raise OSError("embedded message")

        with tempfile.TemporaryDirectory() as directory:
            record = build_message_record(
                FakeMessage(
                    7,
                    plain="Forwarded.",
                    attachments=[Broken("forwarded.msg", b"x")],
                ),
                folder_path="Inbox",
                pst_relative_path="mailbox.pst",
                pst_sha256="f" * 64,
                attachment_directory=Path(directory),
            )

        self.assertIn(
            "embedded message",
            record["attachments"][0]["error"],
        )
        self.assertIsNone(
            record["attachments"][0]["sha256"]
        )


class TestIngest(
    unittest.TestCase
):

    def test_whole_pst_is_walked_and_summarised(
        self,
    ):
        root = FakeFolder(
            "",
            folders=[
                FakeFolder(
                    "Top of Personal Folders",
                    folders=[
                        FakeFolder(
                            "Inbox",
                            messages=[
                                FakeMessage(1, headers=HEADERS, plain="One"),
                                FakeMessage(2, headers=HEADERS, plain="Two", attachments=[FakeAttachment("a.txt", b"abc")]),
                            ],
                        ),
                        FakeFolder(
                            "Sent Items",
                            messages=[FakeMessage(3, headers=None, plain="Three")],
                        ),
                    ],
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as directory:
            root_directory = Path(directory)
            pst_path = root_directory / "evidence" / "mailbox.pst"
            pst_path.parent.mkdir()
            pst_path.write_bytes(b"!BDN fake pst bytes")

            pst = FakePst(root)

            summary = ingest_pst(
                pst_path,
                source_root=root_directory / "evidence",
                output_directory=root_directory / "records",
                attachment_directory=root_directory / "attachments",
                opener=lambda path: pst,
            )

            records = sorted(
                (root_directory / "records").rglob("*.email.json")
            )

            first = json.loads(
                records[0].read_text(
                    encoding="utf-8"
                )
            )

        self.assertTrue(
            pst.closed
        )
        self.assertEqual(
            (summary["messages"], summary["attachments"], summary["failed_messages"]),
            (3, 1, 0),
        )
        self.assertEqual(
            summary["messages_per_folder"],
            {
                "Top of Personal Folders/Inbox": 2,
                "Top of Personal Folders/Sent Items": 1,
            },
        )
        self.assertEqual(
            summary["messages_without_internet_headers"],
            1,
        )
        self.assertEqual(
            summary["pst_sha256"],
            hashlib.sha256(b"!BDN fake pst bytes").hexdigest(),
        )
        self.assertEqual(
            len(records),
            3,
        )
        self.assertEqual(
            first["source_file"],
            "mailbox.pst",
        )


if __name__ == "__main__":
    unittest.main()
