import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.rag.file_answers import (
    answer_file_question,
    attribute_citations,
    build_document_card,
    card_passage,
    count_term,
    interpret_question,
    load_or_build_card,
    question_mode,
    select_passages,
)


def chunk(
    page,
    text,
):
    return {"text": text, "location_label": f"Page {page}", "page_number": str(page)}


CHUNKS = [chunk(number, f"Passage {number} text.") for number in range(1, 21)]

URL = "http://127.0.0.1:8081/v1/chat/completions"


def fake_search(
    hits,
    queries=None,
):
    def search(
        query,
        corpus_directory,
        index_directory,
        maximum_results,
    ):
        if queries is not None:
            queries.append(query)

        return hits[:maximum_results]

    return search


def scripted_caller(
    interpretation,
    answer,
    sent,
):
    """The interpretation reply for JSON requests, the answer otherwise."""

    def caller(
        messages,
        server_url,
        maximum_tokens,
        response_format=None,
    ):
        sent.append((messages, response_format))

        return interpretation if response_format else answer

    return caller


def answer_prompts(
    sent,
):
    return [
        messages[-1]["content"]
        for messages, response_format in sent
        if not response_format
    ]


def no_entities(
    text,
):
    return []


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


def index_directory(
    directory,
):
    index = Path(directory) / "index"
    index.mkdir()
    (index / "index.json").write_text(
        json.dumps({"chunks": CHUNKS}),
        encoding="utf-8",
    )

    return index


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


class TestDocumentCard(
    unittest.TestCase
):

    def finder(
        self,
        text,
    ):
        return {
            "Passage 1 text.": [("Dana Okafor", "PERSON"), ("4 May 2021", "DATE")],
            "Passage 2 text.": [("Dana Okafor", "PERSON"), ("Gilbert Police", "ORG")],
            "Passage 3 text.": [("6 May 2021", "DATE")],
        }.get(text, [])

    def test_card_lists_names_dates_and_opening(
        self,
    ):
        passage = card_passage(
            build_document_card(CHUNKS, "report.pdf", self.finder)
        )

        evidence = passage["evidence"]

        self.assertIn("report.pdf, 20 pages", evidence)
        self.assertIn("Passage 1 text.", evidence)
        self.assertIn("Dana Okafor (person, pages 1, 2)", evidence)
        self.assertIn("Gilbert Police (organisation, page 2)", evidence)
        self.assertIn("6 May 2021 (page 3)", evidence)
        self.assertEqual(passage["location_label"], "Document card")

    def test_dates_need_a_year_or_a_month(
        self,
    ):
        def finder(
            text,
        ):
            if text != "Passage 1 text.":
                return []

            return [
                ("57", "DATE"), ("4", "DATE"), ("277 U. S.", "DATE"), ("today", "DATE"),
                ("1967", "DATE"), ("October 17", "DATE"),
            ]

        card = build_document_card(CHUNKS, "case.pdf", finder)

        self.assertEqual([item["date"] for item in card["dates"]], ["1967", "October 17"])

    def test_case_names_are_listed_apart_from_people(
        self,
    ):
        chunks = [
            {"text": "As held in Olmstead v. United States, and again in Olmstead v. Smith. Dana Okafor testified.", "location_label": "Page 1"},
            {"text": "The Court relied on Olmstead v. United States.", "location_label": "Page 2"},
        ]

        def finder(
            text,
        ):
            found = [("Olmstead", "PERSON")]

            if "Dana Okafor" in text:
                found.append(("Dana Okafor", "PERSON"))

            return found

        card = build_document_card(chunks, "case.pdf", finder)
        evidence = card_passage(card)["evidence"]

        self.assertEqual([item["name"] for item in card["names"]], ["Dana Okafor"])
        self.assertIn("Case names cited: Olmstead (pages 1, 2)", evidence)

    def test_cards_from_older_rules_are_rebuilt(
        self,
    ):
        calls = []

        def counting(
            text,
        ):
            calls.append(text)
            return []

        with tempfile.TemporaryDirectory() as directory:
            index = index_directory(directory)
            (index / "card.json").write_text(
                json.dumps({"file_name": "old.pdf", "size": "1 page", "opening": "", "names": [], "dates": []}),
                encoding="utf-8",
            )

            card = load_or_build_card(index, CHUNKS, "report.pdf", counting)

        self.assertEqual(card["file_name"], "report.pdf")
        self.assertEqual(len(calls), len(CHUNKS))

    def test_card_is_built_once_and_saved(
        self,
    ):
        calls = []

        def counting(
            text,
        ):
            calls.append(text)
            return self.finder(text)

        with tempfile.TemporaryDirectory() as directory:
            index = index_directory(directory)

            first = load_or_build_card(index, CHUNKS, "report.pdf", counting)
            second = load_or_build_card(index, CHUNKS, "report.pdf", counting)

            self.assertTrue((index / "card.json").is_file())

        self.assertEqual(first, second)
        self.assertEqual(len(calls), len(CHUNKS))


class TestInterpretation(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.card = build_document_card(CHUNKS, "katz.pdf", no_entities)

    def test_reply_is_read(
        self,
    ):
        sent = []

        reading = interpret_question(
            "is there a perpetror",
            [],
            self.card,
            scripted_caller(
                '{"intent": "role", "question": "Who was convicted in this case?", '
                '"search": "petitioner convicted charged"}',
                "",
                sent,
            ),
            URL,
        )

        self.assertEqual(
            reading,
            {
                "intent": "role",
                "question": "Who was convicted in this case?",
                "search": "petitioner convicted charged",
                "term": "",
                "interpreted": True,
            },
        )
        self.assertEqual(sent[0][1], {"type": "json_object"})

    def test_unusable_reply_falls_back_to_the_rules(
        self,
    ):
        reading = interpret_question(
            "Is there a perpetror?",
            [],
            self.card,
            scripted_caller("Sorry, I cannot help.", "", []),
            URL,
        )

        self.assertEqual(
            reading,
            {
                "intent": "role",
                "question": "Is there a perpetror?",
                "search": "Is there a perpetror?",
                "term": "",
                "interpreted": False,
            },
        )

    def test_unknown_intent_uses_the_rules_but_keeps_the_rewrite(
        self,
    ):
        reading = interpret_question(
            "Summarise this document",
            [],
            self.card,
            scripted_caller(
                '{"intent": "banana", "question": "Summarise the document.", "search": "summary"}',
                "",
                [],
            ),
            URL,
        )

        self.assertEqual(reading["intent"], "overview")
        self.assertEqual(reading["question"], "Summarise the document.")

    def test_the_conversation_is_shown(
        self,
    ):
        sent = []

        interpret_question(
            "and what was he convicted of?",
            [{"question": "Who is the petitioner?", "answer": "Katz [Source 1]."}],
            self.card,
            scripted_caller("{}", "", sent),
            URL,
        )

        content = sent[0][0][-1]["content"]

        self.assertIn("Who is the petitioner?", content)
        self.assertIn("Katz", content)
        self.assertIn("and what was he convicted of?", content)


class TestAnswerFileQuestion(
    unittest.TestCase
):

    def ask(
        self,
        question,
        interpretation,
        answer="Passage 3 says it [Source 1].",
        history=None,
        hits=None,
    ):
        self.sent = []
        self.queries = []

        with tempfile.TemporaryDirectory() as directory:
            return answer_file_question(
                question,
                Path(directory) / "corpus",
                index_directory(directory),
                URL,
                caller=scripted_caller(interpretation, answer, self.sent),
                searcher=fake_search(
                    hits if hits is not None
                    else [{"evidence": "Passage 3 text.", "location_label": "Page 3"}],
                    self.queries,
                ),
                embedder=FakeEmbedder({}),
                entity_finder=no_entities,
                history=history,
            )

    def test_question_is_answered_from_selected_passages(
        self,
    ):
        answer, passages, notes = self.ask(
            "When was it signed?",
            '{"intent": "specific", "question": "When was it signed?", "search": "signed date"}',
        )

        prompt = answer_prompts(self.sent)[0]

        self.assertEqual(answer, "Passage 3 says it [Source 1].")
        self.assertEqual(self.queries[0], "signed date")
        self.assertEqual(passages[0]["location_label"], "Page 3")
        self.assertEqual(passages[-1]["location_label"], "Document card")
        self.assertEqual(notes, [])
        self.assertIn("[Source 1] (Page 3)", prompt)
        self.assertNotIn("SHA-256", prompt)
        self.assertNotIn("rarely use words", prompt)

    def test_follow_up_is_rewritten_and_noted(
        self,
    ):
        _, _, notes = self.ask(
            "and what was he convicted of?",
            '{"intent": "role", "question": "What was the petitioner Katz convicted of?", '
            '"search": "petitioner convicted"}',
            history=[{"question": "Who is the petitioner?", "answer": "Katz [Source 1]."}],
        )

        self.assertIn(
            "What was the petitioner Katz convicted of?",
            answer_prompts(self.sent)[0],
        )
        self.assertIn(
            "Understood as: What was the petitioner Katz convicted of?",
            notes,
        )

    def test_role_questions_explain_roles_but_lists_of_names_do_not(
        self,
    ):
        self.ask(
            "Is there a perpetror?",
            '{"intent": "role", "question": "Is there a perpetrator?", "search": "convicted"}',
        )
        role_prompt = answer_prompts(self.sent)[0]

        self.ask(
            "Who is mentioned, and in what role?",
            '{"intent": "people", "question": "Who is mentioned, and in what role?", "search": "names"}',
        )
        names_prompt = answer_prompts(self.sent)[0]

        self.assertIn("rarely use words", role_prompt)
        self.assertIn("by name", role_prompt)
        self.assertNotIn("rarely use words", names_prompt)
        self.assertIn("case titles", names_prompt)
        self.assertNotIn("case titles", role_prompt)

    def test_summary_requests_are_answered_as_typed(
        self,
    ):
        _, _, notes = self.ask(
            "Summarise this document",
            '{"intent": "overview", "question": "What is the main purpose of this document?", '
            '"search": "purpose report"}',
        )

        prompt = answer_prompts(self.sent)[0]

        # A rewrite such as "main purpose" asked for less than a summary.
        self.assertIn("Question: Summarise this document", prompt)
        self.assertEqual(self.queries[0], "purpose report")
        self.assertFalse(any(note.startswith("Understood as") for note in notes))

    def test_small_talk_reading_never_drops_a_request(
        self,
    ):
        reading = '{"intent": "small_talk", "question": "x", "search": "x"}'

        answer, _, _ = self.ask("Summarise this document", reading)
        self.assertEqual(answer, "Passage 3 says it [Source 1].")

        answer, passages, _ = self.ask("great work, cheers", reading)
        self.assertEqual(passages, [])
        self.assertNotIn("Source", answer)

    def test_a_failed_interpretation_still_answers(
        self,
    ):
        answer, passages, _ = self.ask(
            "When was it signed?",
            "not json at all",
        )

        self.assertEqual(answer, "Passage 3 says it [Source 1].")
        self.assertEqual(self.queries[0], "When was it signed?")


def refusing_caller(
    messages,
    server_url,
    maximum_tokens,
    response_format=None,
):
    raise AssertionError("The model must not be asked to count.")


class TestCounting(
    unittest.TestCase
):

    PAGES = [
        "Katz called from the booth. KATZ v. UNITED STATES. Katz's calls were recorded.",
        "Nothing about him here.",
        "The petitioner Katz was convicted.",
        "Katzenbach is a different word.",
    ]

    def ask(
        self,
        question,
        caller=refusing_caller,
        history=None,
    ):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus"
            corpus.mkdir()
            (corpus / "case.json").write_text(
                json.dumps(
                    {
                        "file_name": "case.pdf",
                        "pages": [
                            {"page_number": number, "normalized_text": text}
                            for number, text in enumerate(self.PAGES, start=1)
                        ],
                    }
                ),
                encoding="utf-8",
            )

            return answer_file_question(
                question,
                corpus,
                index_directory(directory),
                URL,
                caller=caller,
                searcher=fake_search([]),
                embedder=FakeEmbedder({}),
                entity_finder=no_entities,
                history=history,
                file_name="case.pdf",
            )

    def test_terms_are_read_from_everyday_wordings(
        self,
    ):
        self.assertEqual(count_term("How many times is Katz mentioned?"), "Katz")
        self.assertEqual(count_term("How often does the word 'warrant' appear?"), "warrant")
        self.assertEqual(count_term("How many mentions of the Fourth Amendment are there?"), "Fourth Amendment")
        self.assertEqual(count_term("how many times was the FBI mentioned in the document"), "FBI")
        self.assertEqual(count_term("How many times does Reyes appear"), "Reyes")
        self.assertIsNone(count_term("How many people are in it?"))
        self.assertIsNone(count_term("Who is the petitioner?"))

    def test_mentions_are_counted_in_the_whole_file_without_the_model(
        self,
    ):
        answer, passages, notes = self.ask("How many times is Katz mentioned?")

        # Whole words, any capitals, possessives included; "Katzenbach" is not Katz.
        self.assertIn("appears 4 times in case.pdf", answer)
        self.assertIn("page 1 (3 times) [Source 1]", answer)
        self.assertIn("page 3 [Source 2]", answer)
        self.assertEqual([item["location_label"] for item in passages], ["Page 1", "Page 3"])
        self.assertIn("Katz", passages[1]["evidence"])
        self.assertTrue(any("Counted exactly" in note for note in notes))

    def test_a_term_that_is_absent_is_reported_as_absent(
        self,
    ):
        answer, passages, _ = self.ask("How many times is Olmstead mentioned?")

        self.assertIn("does not appear in case.pdf", answer)
        self.assertEqual(passages, [])

    def test_he_or_she_is_resolved_by_the_reading_step(
        self,
    ):
        sent = []

        answer, _, _ = self.ask(
            "How many times was he mentioned?",
            caller=scripted_caller(
                '{"intent": "count", "question": "How many times was Katz mentioned?", '
                '"search": "Katz", "term": "Katz"}',
                "The model must not answer a count.",
                sent,
            ),
            history=[{"question": "Who is the petitioner?", "answer": "Katz [Source 1]."}],
        )

        self.assertIn("appears 4 times", answer)
        self.assertEqual([response_format for _, response_format in sent], [{"type": "json_object"}])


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


if __name__ == "__main__":
    unittest.main()
