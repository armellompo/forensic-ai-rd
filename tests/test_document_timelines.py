import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.rag.file_answers import answer_file_question, fix_unknown_citations
from src.rag.mailbox import prepare_mailbox
from src.rag.timelines import read_when, tidy_timeline, timeline_answer, timeline_events, timeline_passages
from tests.test_mailbox_owner_lists import RECORDS


# The fictional report's own timeline, as the model answered it on the
# question page (Experiment 54): a citation to a passage that was not given,
# the same event twice, a time missing, and 07:40 before 02:10.
MODEL_ANSWER = (
    "11 October 2026 — last entry through the site gate [Source 5]\n"
    "12 October 2026 — security guard sees grey Ford Transit van [Source 6]\n"
    "12 October 2026 — 07:40 — case reported [Source 1]\n"
    "12 October 2026 — 02:10 — security guard sees grey Ford Transit van [Source 10]\n"
    "14 October 2026 — Daniel Reyes arrested [Source 3]"
)
PASSAGES = [
    {"evidence": "Reported on Monday 12 October 2026 at 07:40 by Maria Lindqvist."},
    {"evidence": "Between 22:15 on Sunday 11 October 2026 and 06:30 on Monday 12 October 2026, unit 14 was broken into."},
    {"evidence": "On 14 October 2026 Daniel Reyes was arrested at his home."},
    {"evidence": "Daniel Reyes | Suspect | Arrested 14 October 2026"},
    {"evidence": "11 October 2026, 22:15: the last entry through the site gate, by the tenant of unit 7."},
    {"evidence": "12 October 2026, 02:10: security guard Aisha Bello sees a grey Ford Transit van."},
]


def by_shared_words(texts):
    """A stand-in embedder: one dimension per word, so texts sharing words are close."""

    vocabulary = sorted({word for text in texts for word in text.lower().split()})

    return [[text.lower().split().count(word) for word in vocabulary] for text in texts]


class TestReadingDates(
    unittest.TestCase
):

    def test_dates_and_times_as_documents_write_them(
        self,
    ):
        self.assertEqual(read_when("12 October 2026, 02:10")["key"], (2026, 10, 12, 130))
        self.assertEqual(read_when("Monday 12 October 2026 at 7:40 pm")["key"], (2026, 10, 12, 1180))
        self.assertEqual(read_when("March 3, 2015")["key"], (2015, 3, 3, -1))
        self.assertEqual(read_when("2015-03-23")["key"], (2015, 3, 23, -1))
        self.assertEqual(read_when("December 1967")["key"], (1967, 12, 0, -1))
        self.assertEqual(read_when("Decided in 1967")["key"], (1967, 0, 0, -1))
        self.assertIsNone(read_when("3/4/2015"))

    def test_a_time_after_the_date_moves_into_the_date(
        self,
    ):
        self.assertEqual(
            timeline_events("12 October 2026 — 07:40 — case reported [Source 1]"),
            [{"time": "12 October 2026, 07:40", "said": "case reported", "source": 1}],
        )


class TestTidyingTimelines(
    unittest.TestCase
):

    def test_the_model_answer_is_cited_merged_timed_and_ordered(
        self,
    ):
        fixed, unknown = fix_unknown_citations(MODEL_ANSWER, PASSAGES, by_shared_words)
        events, said = tidy_timeline(timeline_events(fixed), PASSAGES)

        self.assertEqual(unknown, [10])
        self.assertEqual(
            timeline_answer(events, fixed).splitlines(),
            [
                "11 October 2026, 22:15 — last entry through the site gate [Source 5]",
                "12 October 2026, 02:10 — security guard sees grey Ford Transit van [Source 6]",
                "12 October 2026, 07:40 — case reported [Source 1]",
                "14 October 2026 — Daniel Reyes arrested [Source 3]",
            ],
        )
        # Once the second van line is merged, the model's order is right.
        self.assertEqual(said, "The code then added 2 times from the cited passages and merged 1 event given twice.")
        _, reordered = tidy_timeline(timeline_events("1999 — later\n1998 — earlier"), [])
        self.assertEqual(reordered, "The code then put the events in date and time order.")

    def test_two_times_on_one_day_are_two_events(
        self,
    ):
        events, _ = tidy_timeline(
            timeline_events("12 October 2026, 02:25 — CCTV records a man at unit 14\n12 October 2026, 06:30 — a cleaner sees unit 14 open"),
            [],
        )

        self.assertEqual(len(events), 2)

    def test_events_without_a_readable_date_keep_the_model_order(
        self,
    ):
        events, said = tidy_timeline(timeline_events("1999 — the second event\n3/4/2015 — a date that cannot be read"), [])

        self.assertEqual([event["said"] for event in events], ["the second event", "a date that cannot be read"])
        self.assertEqual(said, "")

    def test_lines_around_the_events_are_kept(
        self,
    ):
        answer = "The report gives these events:\n1999 — later\n1998 — earlier\nNo other dates are given."
        events, _ = tidy_timeline(timeline_events(answer), [])

        self.assertEqual(
            timeline_answer(events, answer).splitlines(),
            ["The report gives these events:", "1998 — earlier", "1999 — later", "No other dates are given."],
        )


class TestUnknownCitations(
    unittest.TestCase
):

    def test_a_citation_beyond_the_passages_is_removed_or_cited_again(
        self,
    ):
        answer = "The van was grey [Source 10]. Nothing matches this sentence at all [Source 12].\nThe report was made [Source 1]."
        fixed, unknown = fix_unknown_citations(answer, [{"evidence": "the report was made"}, {"evidence": "the van was grey"}], by_shared_words)

        self.assertEqual(unknown, [10, 12])
        self.assertEqual(fixed, "The van was grey [Source 2]. Nothing matches this sentence at all.\nThe report was made [Source 1].")

    def test_known_citations_are_left_alone(
        self,
    ):
        self.assertEqual(fix_unknown_citations("Fine [Source 1].", [{"evidence": "x"}], by_shared_words), ("Fine [Source 1].", []))


class TestTimelinePassages(
    unittest.TestCase
):

    def test_a_list_of_short_dated_events_is_kept_whole(
        self,
    ):
        chunks = [{"text": "Summary: between 11 October 2026 and 12 October 2026 a unit was broken into, 2026."}]
        chunks += [{"text": f"12 October 2026, 0{hour}:10: event {hour}."} for hour in range(1, 9)]
        chunks += [{"text": "No dates in this paragraph."}]

        passages = timeline_passages("timeline", chunks, lambda query, count: [])

        self.assertEqual(len(passages), 9)
        self.assertEqual(passages[1]["evidence"], "12 October 2026, 01:10: event 1.")


class TestAfterTheFreshCheck(
    unittest.TestCase
):

    def test_an_answer_that_repeats_itself_is_set_aside(
        self,
    ):
        from src.rag.file_answers import REPEATED_ANSWER, repeats_itself

        self.assertTrue(repeats_itself("1928, 1942, " + ", ".join(["1967"] * 65)))
        self.assertFalse(repeats_itself(MODEL_ANSWER * 2))

        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory)
            (index / "index.json").write_text(json.dumps({"chunks": [{"text": "Argued October 17, 1967.", "chunk_id": 0}]}), encoding="utf-8")
            (index / "document_card.json").write_text(json.dumps({"passage": "card", "file_name": "x.pdf"}), encoding="utf-8")

            answer, _, notes = answer_file_question(
                "Create a timeline of the events",
                index,
                index,
                "http://unused",
                caller=lambda messages, **options: ", ".join(["1967"] * 60),
                searcher=lambda **arguments: [],
                embedder=by_shared_words,
                entity_finder=lambda text: [],
                file_name="x.pdf",
            )

        self.assertEqual(answer, REPEATED_ANSWER)
        self.assertIn("repeated the same words", notes[-1])

    def test_a_date_on_most_passages_does_not_choose_them(
        self,
    ):
        chunks = [{"text": f"OCTOBER TERM, 1967. Page {page} of the opinion, citing a case."} for page in range(8)]
        chunks.insert(3, {"text": "Argued October 17, 1967. Decided December 18, 1967."})

        passages = timeline_passages("timeline", chunks, lambda query, count: [])

        self.assertEqual([passage["evidence"] for passage in passages], ["Argued October 17, 1967. Decided December 18, 1967."])

    def test_an_empty_time_leaves_no_comma_and_order_is_claimed_only_when_changed(
        self,
    ):
        events, said = tidy_timeline(timeline_events("2019, — I joined the firm\n25 February 2026, — I asked for the code to be deleted"), [])

        self.assertEqual([event["time"] for event in events], ["2019", "25 February 2026"])
        self.assertEqual(said, "")


class TestCodeAnswersNeedNoSearchLibraries(
    unittest.TestCase
):

    def test_a_mailbox_timeline_does_not_load_the_search_libraries(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "messages").mkdir()

            for item in RECORDS:
                (root / "messages" / f"{item['file_name']}.email.json").write_text(json.dumps(item), encoding="utf-8")

            card = prepare_mailbox(root / "messages", root / "corpus", "iaman.informant@nist.gov.ost")

            # Importing them would fail here, so the answer must not need them.
            with mock.patch.dict(sys.modules, {"src.rag.forensic_rag": None}):
                answer, _, _ = answer_file_question(
                    "Give me a timeline", root / "corpus", root, "http://unused", file_name="box.ost", mailbox_card=card
                )

        self.assertTrue(answer.startswith("Timeline of 5 messages"))


if __name__ == "__main__":
    unittest.main()
