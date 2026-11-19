import json
import tempfile
import unittest
from pathlib import Path

from src.rag.file_answers import answer_file_question
from src.rag.mailbox import (
    CARD_VERSION,
    boilerplate_blocks,
    build_mailbox_card,
    current_card,
    keyword_ranking,
    load_messages,
    message_passages,
    message_window,
    prepare_mailbox,
    shown_text,
    topic_terms,
)


FOOTER = "This message is confidential. If you received it in error, delete it."


def record(
    name,
    sender,
    subject,
    sent,
    paragraphs,
    to=(("Harris, Steven", "steven.harris@example.com"),),
    topic=None,
):
    """A record shaped like the PST reader's output, one block per paragraph."""

    header = f"From: {sender[0]} <{sender[1]}>\nTo: {', '.join(person for person, _ in to)}\nSubject: {subject}"
    blocks = [{"block_number": 1, "block_type": "email_header", "normalized_text": header}]
    blocks += [
        {"block_number": number, "block_type": "email_body", "normalized_text": text}
        for number, text in enumerate(paragraphs, start=2)
    ]

    return {
        "file_name": name,
        "file_type": "email",
        "relative_path": f"box.pst/Inbox/{name}",
        "attachments": [],
        "blocks": blocks,
        "email": {
            "sender": {"name": sender[0], "email": sender[1]},
            "to": [{"name": person, "email": address} for person, address in to],
            "cc": [],
            "subject": subject,
            "conversation_topic": topic or subject,
            "folder": "Top of Personal Folders/Inbox",
            "sent_time": sent,
            "received_time_utc": sent,
            "submitted_time_utc": None,
        },
    }


MILLER = ("Miller, Mary Kay", "mary.kay.miller@example.com")
RAPP = ("Rapp, Bill", "bill.rapp@example.com")
PORTER = ("Porter, Greg", "greg.porter@example.com")
QUOTED_RAPP = (
    "-----Original Message----- From: Rapp, Bill Sent: Monday, November 19, 2001 5:12 PM "
    "To: Miller, Mary Kay; Porter, Greg Subject: RE: answer to protest"
)

RECORDS = [
    record("m1", RAPP, "answer to protest", "2001-11-19T17:12:00+00:00",
           ["What's a good time for everyone for the call about the protest? I'm open in the morning.", FOOTER]),
    record("m2", PORTER, "RE: answer to protest", "2001-11-19T17:40:00+00:00",
           ["Lets plan on 10:00. Greg", QUOTED_RAPP,
            "What's a good time for everyone for the call about the protest? I'm open in the morning.", FOOTER],
           topic="answer to protest"),
    record("m3", MILLER, "RE: extension letter", "2001-11-19T15:00:00+00:00",
           ["One clarification, we have not executed contracts for 120,000, only 106,500 I think. MK", FOOTER],
           to=(("Rapp, Bill", "bill.rapp@example.com"),)),
    record("m4", RAPP, "extension letter", "2001-11-18T15:00:00+00:00",
           ["Attached is the extension letter for the compressors.", FOOTER],
           to=(("Miller, Mary Kay", "mary.kay.miller@example.com"),)),
] + [
    record(f"n{number}", PORTER, f"Weekly note {number}", f"2001-10-{number + 1:02d}T09:00:00+00:00",
           [f"Weekly pipeline note number {number}.", FOOTER])
    for number in range(1, 9)
]


class TestMailboxPassages(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.records = root / "messages"
        self.records.mkdir()

        for item in RECORDS:
            (self.records / f"{item['file_name']}.email.json").write_text(json.dumps(item), encoding="utf-8")

        self.corpus = root / "corpus"
        self.card = prepare_mailbox(self.records, self.corpus, "box.pst")
        self.messages = load_messages(self.corpus)
        self.number = {message["file_name"]: message["message_number"] for message in self.messages}

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def message(
        self,
        name,
    ):
        return next(message for message in self.messages if message["file_name"] == name)

    def test_only_the_latest_issue_of_a_report_is_shown(
        self,
    ):
        # Experiment 58: older issues of a weekly report outnumbered the latest
        # and the answer gave their value.
        passages = message_passages("search", "What does the weekly pipeline note say?", self.corpus, lambda query, count: [], self.card)
        weekly = [passage for passage in passages if "Weekly pipeline note" in passage["evidence"]]

        self.assertEqual(len(weekly), 1)
        self.assertIn("number 8", weekly[0]["evidence"])
        self.assertTrue(weekly[0]["evidence"].startswith("[The latest issue found of this report or notice; earlier issues found, not shown: 2 Oct 2001, "))

    def test_replies_in_a_conversation_are_not_issues_of_a_report(
        self,
    ):
        from src.rag.mailbox import same_series

        # The Window Rock meeting thread was taken for a report's issues at first.
        question = record("q1", RAPP, "BR/TW Window Rock Meeting Scheduled for Dec 3rd", "2001-11-21T09:00:00+00:00", ["Meeting on Dec 3rd."])
        reply = record("q2", MILLER, "RE: BR/TW Window Rock Meeting Scheduled for Dec 3rd", "2001-11-26T09:00:00+00:00", ["Where will it be?"])
        weekly = [record(f"w{day}", PORTER, f"Red Rock Weekly Report W/E 10/{day}/01", f"2001-10-{day}T09:00:00+00:00", ["Status."]) for day in (17, 24)]

        self.assertFalse(same_series(reply, question))
        self.assertTrue(same_series(weekly[1], weekly[0]))

    def test_a_question_naming_a_date_keeps_every_issue(
        self,
    ):
        passages = message_passages("search", "What did the weekly pipeline note of October 3, 2001 say?", self.corpus, lambda query, count: [], self.card)

        # These notes are near copies, which the copy check still merges; but no issue is left out as older.
        self.assertFalse(any("[The latest issue found" in passage["evidence"] for passage in passages))

    def test_a_footer_repeated_across_the_mailbox_is_left_out(
        self,
    ):
        self.assertEqual(boilerplate_blocks(self.messages), {FOOTER})
        self.assertNotIn("confidential", message_window(self.message("m3"), [], {FOOTER}))

    def test_a_quoted_reply_header_says_who_wrote_and_when(
        self,
    ):
        self.assertEqual(
            shown_text({"normalized_text": QUOTED_RAPP}),
            "[Earlier message from Rapp, Bill, sent Monday, November 19, 2001 5:12 PM]",
        )

        window = message_window(self.message("m2"), [4], {FOOTER})

        self.assertIn("Lets plan on 10:00", window)
        self.assertIn("[Earlier message from Rapp, Bill", window)
        self.assertLess(window.index("Earlier message from Rapp"), window.index("What's a good time"))

    def test_a_long_message_is_cut_to_its_top_and_the_paragraph_found(
        self,
    ):
        long = record("x", RAPP, "long", "2001-11-01T00:00:00+00:00",
                      [" ".join(["opening"] * 70)] + [" ".join([f"filler{n}"] * 60) for n in range(5)] + ["The vault code is in Salt Lake."])
        window = message_window(long, [8], set(), words=200)

        self.assertIn("opening", window)
        self.assertIn("Salt Lake", window)
        self.assertIn("[…]", window)
        self.assertLessEqual(len(window.split()), 210)

    def test_the_sender_named_in_the_question_comes_first(
        self,
    ):
        ranking = keyword_ranking("According to Mary Kay Miller, how much capacity was contracted?", self.messages, {FOOTER})

        self.assertEqual(self.messages[ranking[0]]["file_name"], "m3")

    def test_a_reply_quoting_an_earlier_message_replaces_it(
        self,
    ):
        def search(query, count):
            first = self.message("m1")
            return [{"location_label": first["message_label"], "block_number": 2}]

        passages = message_passages("search", "What time did they agree on for the call about the protest?", self.corpus, search, self.card)
        numbers = [passage["message_number"] for passage in passages]

        self.assertIn(self.number["m2"], numbers)
        self.assertNotIn(self.number["m1"], numbers)
        self.assertTrue(all(passage["location_label"].startswith("Message ") for passage in passages))

    def test_keyword_hits_labelled_by_block_are_traced_to_their_message(
        self,
    ):
        def search(query, count):
            return [{"location_label": "Block 2", "relative_path": "box.pst/Inbox/m3", "block_number": 2}]

        passages = message_passages("search", "executed", self.corpus, search, self.card)

        self.assertEqual(passages[0]["message_number"], self.number["m3"])

    def test_an_overview_reads_the_first_message_of_the_biggest_threads(
        self,
    ):
        passages = message_passages("overview", "What is this mailbox about?", self.corpus, lambda query, count: [], self.card)

        # Two threads of two messages: "extension letter" (m4, m3) and "answer to protest" (m1, m2).
        self.assertEqual([passage["message_number"] for passage in passages], [self.number["m4"], self.number["m1"]])

    def test_an_overview_still_brings_the_messages_the_search_found(
        self,
    ):
        def search(query, count):
            third = self.message("m3")
            return [{"location_label": third["message_label"], "block_number": 2}]

        passages = message_passages("overview", "How much capacity was executed?", self.corpus, search, self.card)

        self.assertIn(self.number["m3"], [passage["message_number"] for passage in passages])

    def test_the_card_lists_frequent_subject_words(
        self,
    ):
        self.assertEqual(self.card["version"], CARD_VERSION)
        self.assertEqual(self.card["subject_words"].get("weekly"), 8)
        self.assertIn("Frequent words in subjects", self.card["passage"])

    def test_an_older_card_is_rebuilt(
        self,
    ):
        path = Path(self.temporary_directory.name) / "mailbox.json"
        path.write_text(json.dumps({"version": 1, "messages": 0}), encoding="utf-8")

        card = current_card(path, self.records, "box.pst")

        self.assertEqual(card["messages"], len(RECORDS))
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["version"], CARD_VERSION)

    def test_items_without_a_sender_are_not_listed_as_a_sender(
        self,
    ):
        calendar = record("c1", ("", ""), "Staff meeting", "2001-11-20T09:00:00+00:00", ["Room 38C1"])
        calendar["email"]["sender"] = None
        card = build_mailbox_card(RECORDS + [calendar, json.loads(json.dumps(calendar))], "box.pst")

        self.assertEqual(card["no_sender"], 2)
        self.assertNotIn("unknown", card["senders"])
        self.assertIn("2 items have no sender recorded", card["passage"])

    def test_topic_terms_are_names_and_acronyms_used_in_many_messages(
        self,
    ):
        bodies = [
            "We signed the ISDA with Questar today, said the desk.",
            "Please send the ISDA draft to Questar by Friday.",
            "The ISDA schedule for Questar is attached.",
            "Lunch with Stephanie on Monday?",
        ]
        records = [
            record(f"t{number}", MILLER, f"Note {number}", f"2001-11-0{number}T09:00:00+00:00", [body])
            for number, body in enumerate(bodies, start=1)
        ]

        terms = dict(topic_terms(records))

        self.assertEqual(terms.get("ISDA"), 3)
        self.assertEqual(terms.get("Questar"), 3)
        self.assertNotIn("Friday", terms)
        self.assertNotIn("Miller", terms)
        self.assertIn("Names and terms used in the most messages: ", build_mailbox_card(records, "t.pst")["passage"])

    def test_a_mailbox_overview_asks_for_what_the_messages_are_about(
        self,
    ):
        prompts = self.ask("What is this mailbox about?")

        self.assertIn("This file is a mailbox", prompts[-1])
        self.assertIn("its sender's own words", prompts[-1])

    def test_a_follow_up_with_he_is_searched_with_the_previous_turn(
        self,
    ):
        queries = []
        history = [{"question": "Who wrote the extension letter?", "answer": "Bill Rapp wrote it [Source 1]."}]
        prompts = self.ask("What did he attach?", history=history, queries=queries)

        self.assertTrue(any("extension letter" in query and "Bill Rapp" in query for query in queries))
        self.assertIn("This follows the earlier question “Who wrote the extension letter?”", prompts[-1])
        self.assertNotIn("[Source 1]", prompts[-1].split("Question:")[-1])

    def test_a_precise_question_the_reading_step_calls_an_overview_is_searched(
        self,
    ):
        # Experiment 60: called overviews, precise questions lost two of their
        # four places to the openers of the biggest threads.
        prompts = self.ask("Which contracts were executed, according to the extension letter?", reading='{"intent": "overview", "question": "Which contracts were executed?", "search": "executed contracts extension letter"}')

        self.assertNotIn("What's a good time for everyone for the call about the protest?", prompts[-1])
        self.assertIn("106,500", prompts[-1])

    def test_summary_in_a_report_name_is_not_an_overview_when_the_reading_says_specific(
        self,
    ):
        prompts = self.ask("Which contracts were executed, according to the summary in the extension letter?", reading='{"intent": "specific", "question": "Which contracts were executed?", "search": "executed contracts extension letter"}')

        self.assertNotIn("What's a good time for everyone for the call about the protest?", prompts[-1])
        self.assertIn("106,500", prompts[-1])

    def test_an_overview_by_its_words_and_the_reading_is_still_one(
        self,
    ):
        prompts = self.ask("Give me a summary of this mailbox.", reading='{"intent": "overview", "question": "Give me a summary of this mailbox.", "search": "mailbox summary"}')

        self.assertIn("What's a good time for everyone for the call about the protest?", prompts[-1])

    def test_messages_are_ranked_by_the_question_as_well_as_the_search_words(
        self,
    ):
        # Experiment 61: the reading step's search words dropped the name that
        # pointed to the message ("McMichael"), and the message was not shown.
        queries = []
        prompts = self.ask("What did Mary Kay Miller say about the executed contracts?", queries=queries, reading='{"intent": "specific", "question": "What was said about the contracts?", "search": "weekly pipeline note"}')

        self.assertIn("106,500", prompts[-1])
        self.assertTrue(any("weekly pipeline note" in query and "Mary Kay Miller" in query for query in queries))

    def test_calendar_series_with_no_sender_are_not_the_biggest_threads(
        self,
    ):
        from src.rag.mailbox import build_mailbox_card

        meetings = [record(f"c{n}", ("", ""), "Legal/Credit Meeting (EB38C2)", f"2001-10-{n + 1:02d}T09:00:00+00:00", ["Weekly meeting."]) for n in range(5)]

        for meeting in meetings:
            meeting["email"]["sender"] = None

        card = build_mailbox_card(RECORDS + meetings, "box.pst")

        self.assertNotIn("legal/credit meeting", " ".join(card.get("threads") or {}))
        self.assertIn("answer to protest", card.get("threads") or {})

    def ask(
        self,
        question,
        history=None,
        queries=None,
        reading=None,
    ):
        prompts = []
        index = Path(self.temporary_directory.name) / "index"
        index.mkdir(exist_ok=True)
        (index / "index.json").write_text(json.dumps({"chunks": []}), encoding="utf-8")

        def caller(messages, server_url, maximum_tokens, **extra):
            prompts.append(messages[-1]["content"])

            if maximum_tokens < 300:
                return reading or "not json"

            return "An answer [Source 1]."

        def searcher(**arguments):
            if queries is not None:
                queries.append(arguments["query"])

            return []

        answer_file_question(
            question,
            self.corpus,
            index,
            "http://unused",
            caller=caller,
            searcher=searcher,
            embedder=lambda texts: __import__("numpy").ones((len(texts), 2)),
            history=history,
            file_name="box.pst",
            mailbox_card=self.card,
        )

        return prompts

    def test_questions_about_a_mailbox_are_answered_from_whole_messages(
        self,
    ):
        prompts = []
        index = Path(self.temporary_directory.name) / "index"
        index.mkdir()
        (index / "index.json").write_text(json.dumps({"chunks": []}), encoding="utf-8")

        def caller(messages, server_url, maximum_tokens):
            prompts.append(messages[-1]["content"])

            if maximum_tokens < 300:
                return '{"intent": "specific", "question": "What time was agreed for the call?", "search": "time call protest"}'

            return "They agreed on 10:00 [Source 1]."

        answer, passages, notes = answer_file_question(
            "What time did they agree on for the call about the protest?",
            self.corpus,
            index,
            "http://unused",
            caller=caller,
            searcher=lambda **arguments: [],
            embedder=lambda texts: __import__("numpy").ones((len(texts), 2)),
            file_name="box.pst",
            mailbox_card=build_mailbox_card([json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.records.glob("*.json"))], "box.pst"),
        )

        self.assertIn("Lets plan on 10:00", prompts[-1])
        self.assertEqual(passages[-1]["location_label"], "Mailbox card")
        self.assertTrue(passages[0]["location_label"].startswith("Message "))


if __name__ == "__main__":
    unittest.main()
