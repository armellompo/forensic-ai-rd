import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.rag.file_answers import (
    attribute_citations,
    names_passage,
    question_mode,
    select_passages,
    answer_file_question,
)


def chunk(
    page,
    text,
):
    return {"text": text, "location_label": f"Page {page}", "page_number": str(page)}


CHUNKS = [chunk(number, f"Passage {number} text.") for number in range(1, 21)]


def fake_search(
    hits,
):
    def search(
        query,
        corpus_directory,
        index_directory,
        maximum_results,
    ):
        return hits[:maximum_results]

    return search


class FakeEmbedder:
    """Maps each text to a fixed vector by the first word it contains."""

    def __init__(
        self,
        vectors,
    ):
        self.vectors = vectors

    def __call__(
        self,
        texts,
    ):
        rows = []

        for text in texts:
            vector = np.zeros(3)

            for word, value in self.vectors.items():
                if word in text:
                    vector = np.array(value, dtype=float)
                    break

            rows.append(vector)

        return np.array(rows)


class TestQuestionMode(
    unittest.TestCase
):

    def test_modes(
        self,
    ):
        self.assertEqual(question_mode("Summarise this document"), "overview")
        self.assertEqual(question_mode("What is this report about?"), "overview")
        self.assertEqual(question_mode("Who is mentioned, and in what role?"), "people")
        self.assertEqual(question_mode("Which people are named?"), "people")
        self.assertEqual(question_mode("and who is the main perpetrator"), "people")
        self.assertEqual(question_mode("Who is the suspect?"), "people")
        self.assertEqual(question_mode("Who was convicted?"), "people")
        self.assertEqual(question_mode("When was the car examined?"), "search")

    def test_everyday_wording_and_typos(
        self,
    ):
        self.assertEqual(question_mode("what is document about"), "overview")
        self.assertEqual(question_mode("Describe this document"), "overview")
        self.assertEqual(question_mode("What kind of document is this?"), "overview")
        self.assertEqual(question_mode("Can you sumarize it?"), "overview")
        self.assertEqual(question_mode("Is there a perpetror?"), "people")
        self.assertEqual(question_mode("Any suspekt named?"), "people")
        self.assertEqual(
            question_mode("What did the Court say about the phone booth?"),
            "search",
        )
        self.assertEqual(question_mode("Was it written in the summer?"), "search")

    def test_people_search_also_looks_for_role_words(
        self,
    ):
        queries = []

        def search(
            question,
            count,
        ):
            queries.append(question)
            return []

        select_passages(
            "people",
            "Who is the main perpetrator?",
            CHUNKS,
            search,
        )

        self.assertIn("Who is the main perpetrator?", queries[0])
        self.assertIn("convicted", queries[0])
        self.assertIn("defendant", queries[0])


class TestPassages(
    unittest.TestCase
):

    def test_overview_takes_the_opening_a_spread_and_search_hits(
        self,
    ):
        hits = [
            {"evidence": "Passage 1 text.", "location_label": "Page 1"},
            {"evidence": "A found passage.", "location_label": "Page 15"},
        ]

        passages = select_passages(
            "overview",
            "Summarise this document",
            CHUNKS,
            search=lambda question, count: hits[:count],
        )

        labels = [item["location_label"] for item in passages]

        self.assertEqual(labels[:3], ["Page 1", "Page 2", "Page 3"])
        self.assertIn("Page 15", labels)
        self.assertEqual(len(labels), len(set(item["evidence"] for item in passages)))
        self.assertLessEqual(len(passages), 7)

    def test_search_mode_uses_the_best_matches(
        self,
    ):
        hits = [{"evidence": f"Hit {number}", "location_label": f"Page {number}"} for number in range(9)]

        passages = select_passages(
            "search",
            "When was it signed?",
            CHUNKS,
            search=lambda question, count: hits[:count],
        )

        self.assertEqual(
            len(passages),
            5,
        )

    def test_names_are_listed_with_their_pages(
        self,
    ):
        def finder(
            text,
        ):
            return {
                "Passage 1 text.": [("Dana Okafor", "PERSON")],
                "Passage 2 text.": [("Dana Okafor", "PERSON"), ("Gilbert Police", "ORG")],
            }.get(text, [])

        passage = names_passage(
            CHUNKS,
            finder,
        )

        self.assertIn("Dana Okafor (person, pages 1, 2)", passage["evidence"])
        self.assertIn("Gilbert Police (organisation, page 2)", passage["evidence"])
        self.assertEqual(passage["location_label"], "Names found across the document")


class TestCitations(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.passages = [
            {"evidence": "alpha facts here", "location_label": "Page 1"},
            {"evidence": "beta facts here", "location_label": "Page 2"},
        ]
        self.embedder = FakeEmbedder({"alpha": [1, 0, 0], "beta": [0, 1, 0], "gamma": [0, 0, 1]})

    def test_sentences_get_their_closest_passage(
        self,
    ):
        answer, matched = attribute_citations(
            "The alpha case was heard. Then beta followed! Gamma is unrelated.",
            self.passages,
            self.embedder,
        )

        self.assertTrue(matched)
        self.assertEqual(
            answer,
            "The alpha case was heard [Source 1]. Then beta followed [Source 2]! Gamma is unrelated.",
        )

    def test_abbreviations_do_not_end_sentences(
        self,
    ):
        answer, _ = attribute_citations(
            "The alpha case Katz v. United States was heard. Then beta was argued by Mr. J. Smith.",
            self.passages,
            self.embedder,
        )

        self.assertEqual(
            answer,
            "The alpha case Katz v. United States was heard [Source 1]. "
            "Then beta was argued by Mr. J. Smith [Source 2].",
        )

    def test_plain_source_mentions_become_citations(
        self,
    ):
        answer, matched = attribute_citations(
            "The guide was written by the alpha team, as indicated in Source 2.",
            self.passages,
            self.embedder,
        )

        self.assertFalse(matched)
        self.assertEqual(
            answer,
            "The guide was written by the alpha team, as indicated in [Source 2].",
        )

    def test_answers_that_already_cite_are_left_alone(
        self,
    ):
        answer, matched = attribute_citations(
            "The alpha case was heard [Source 1].",
            self.passages,
            self.embedder,
        )

        self.assertFalse(matched)
        self.assertEqual(answer, "The alpha case was heard [Source 1].")


class TestAnswerFileQuestion(
    unittest.TestCase
):

    def test_question_is_answered_from_selected_passages(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "index"
            index.mkdir()
            (index / "index.json").write_text(
                json.dumps({"chunks": CHUNKS}),
                encoding="utf-8",
            )

            sent = []

            def caller(
                messages,
                server_url,
                maximum_tokens,
            ):
                sent.append(messages)
                return "Passage 3 says it [Source 1]."

            answer, passages, notes = answer_file_question(
                "When was it signed?",
                Path(directory) / "corpus",
                index,
                "http://127.0.0.1:8081/v1/chat/completions",
                caller=caller,
                searcher=fake_search(
                    [{"evidence": "Passage 3 text.", "location_label": "Page 3"}]
                ),
                embedder=FakeEmbedder({}),
            )

        self.assertEqual(answer, "Passage 3 says it [Source 1].")
        self.assertEqual(passages[0]["location_label"], "Page 3")
        self.assertEqual(notes, [])
        self.assertIn("[Source 1] (Page 3)", sent[0][-1]["content"])
        self.assertNotIn("SHA-256", sent[0][-1]["content"])
        self.assertNotIn("rarely use words", sent[0][-1]["content"])

    def test_people_questions_explain_roles_to_the_model(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "index"
            index.mkdir()
            (index / "index.json").write_text(
                json.dumps({"chunks": CHUNKS}),
                encoding="utf-8",
            )

            sent = []

            answer_file_question(
                "Is there a perpetrator?",
                Path(directory) / "corpus",
                index,
                "http://127.0.0.1:8081/v1/chat/completions",
                caller=lambda messages, server_url, maximum_tokens: sent.append(messages) or "Katz [Source 1].",
                searcher=fake_search([]),
                embedder=FakeEmbedder({}),
                name_finder=lambda text: [],
            )

            answer_file_question(
                "Who is mentioned, and in what role?",
                Path(directory) / "corpus",
                index,
                "http://127.0.0.1:8081/v1/chat/completions",
                caller=lambda messages, server_url, maximum_tokens: sent.append(messages) or "Katz [Source 1].",
                searcher=fake_search([]),
                embedder=FakeEmbedder({}),
                name_finder=lambda text: [],
            )

        self.assertIn(
            "rarely use words",
            sent[0][-1]["content"],
        )
        # Listing everyone named is not a question about one role.
        self.assertNotIn(
            "rarely use words",
            sent[1][-1]["content"],
        )


if __name__ == "__main__":
    unittest.main()
