import unittest
from pathlib import Path

from src.evaluation.file_qa_benchmark import (
    QUESTIONS_PATH,
    grade,
    load_questions,
    run_benchmark,
    summarise,
)


class FakeAsker:
    """Stands in for ask_file.ask; answers from a fixed table."""

    def __init__(
        self,
        answers,
    ):
        self.answers = answers
        self.calls = []

    def __call__(
        self,
        path,
        question,
        server_url,
        findings=None,
        history=None,
    ):
        self.calls.append(
            {
                "file": path.name,
                "question": question,
                "findings": findings,
                "history": list(history or []),
            }
        )

        if question == "Thank you":
            return {"kind": "chat", "answer": "You're welcome.", "notes": []}

        kind = "photo" if path.suffix == ".jpg" else "pdf"

        return {
            "kind": kind,
            "answer": self.answers.get(question, "I do not know."),
            "notes": [],
            "findings": {"checked": True} if kind == "photo" else None,
        }


class TestGrading(
    unittest.TestCase
):

    def test_every_group_must_match(
        self,
    ):
        item = {"expect": [["katz"], ["wagering", "gambling"]]}

        self.assertTrue(
            grade(item, {"kind": "pdf", "answer": "Katz was convicted of gambling [Source 1]."})[0]
        )
        self.assertFalse(
            grade(item, {"kind": "pdf", "answer": "Katz was convicted [Source 1]."})[0]
        )

    def test_words_match_at_word_starts(
        self,
    ):
        item = {"expect": [["yes"], ["violat"]]}

        self.assertTrue(
            grade(item, {"kind": "pdf", "answer": "Yes, it was a violation."})[0]
        )
        self.assertFalse(
            grade(item, {"kind": "pdf", "answer": "In the eyes of the Court, a violation."})[0]
        )

    def test_at_least_some_of_the_words(
        self,
    ):
        item = {"expect_at_least": {"words": ["kent", "grance", "dang"], "count": 2}}

        self.assertTrue(grade(item, {"kind": "pdf", "answer": "Kent and Grance wrote it."})[0])
        self.assertFalse(grade(item, {"kind": "pdf", "answer": "Kent wrote it."})[0])

    def test_declines_and_small_talk(
        self,
    ):
        decline = {"must_decline": True}

        self.assertTrue(
            grade(decline, {"kind": "pdf", "answer": "The passages do not mention a recipe."})[0]
        )
        self.assertFalse(
            grade(decline, {"kind": "pdf", "answer": "Mix flour and cocoa [Source 1]."})[0]
        )
        self.assertTrue(grade({"kind": "chat"}, {"kind": "chat", "answer": "You're welcome."})[0])
        self.assertFalse(grade({"kind": "chat"}, {"kind": "pdf", "answer": "Katz ..."})[0])


class TestRun(
    unittest.TestCase
):

    def test_follow_ups_are_asked_after_their_earlier_questions(
        self,
    ):
        items = [
            {
                "id": "a",
                "file": "case.pdf",
                "category": "follow_up",
                "history": ["Who is the petitioner?"],
                "question": "What was he convicted of?",
                "expect": [["gambling"]],
            },
            {
                "id": "b",
                "file": "crew.jpg",
                "category": "photo",
                "question": "How many people?",
                "expect": [["three"]],
            },
            {
                "id": "c",
                "file": "crew.jpg",
                "category": "photo",
                "question": "What are they wearing?",
                "expect": [["suit"]],
            },
        ]

        asker = FakeAsker(
            {
                "Who is the petitioner?": "Katz [Source 1].",
                "What was he convicted of?": "Gambling by telephone [Source 2].",
                "How many people?": "Three.",
                "What are they wearing?": "Hats.",
            }
        )

        results = run_benchmark(items, Path("files"), "http://server", asker)

        self.assertEqual(
            asker.calls[1]["history"],
            [{"question": "Who is the petitioner?", "answer": "Katz [Source 1]."}],
        )
        # The photo's checks run once and are reused.
        self.assertIsNone(asker.calls[2]["findings"])
        self.assertEqual(asker.calls[3]["findings"], {"checked": True})
        self.assertEqual([result["passed"] for result in results], [True, True, False])

        report = summarise(results)

        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["by_category"]["photo"]["passed"], 1)
        self.assertEqual(report["cited"]["count"], 1)
        self.assertEqual(report["cited"]["total"], 1)
        self.assertEqual([failure["id"] for failure in report["failures"]], ["c"])


class TestQuestionSet(
    unittest.TestCase
):

    def test_thirty_questions_each_with_a_check(
        self,
    ):
        items = load_questions(QUESTIONS_PATH)

        self.assertEqual(len(items), 30)
        self.assertEqual(len({item["id"] for item in items}), 30)

        for item in items:
            with self.subTest(item=item["id"]):
                self.assertTrue(
                    item.get("expect")
                    or item.get("expect_at_least")
                    or item.get("must_decline")
                    or item.get("kind")
                )


if __name__ == "__main__":
    unittest.main()
