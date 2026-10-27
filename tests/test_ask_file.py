import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from docx import Document
from PIL import Image

from src.rag.ask_file import (
    ask,
    ask_document,
    ask_photo,
    file_kind,
    findings_text,
    match_face,
    run_photo_checks,
    small_talk_reply,
)
from tests.test_copy_move import copy_patch, texture


SENTENCE = "The report was signed by Dr. Alice Moreau on 3 May 2021 in Geneva."


class FakeIndex:
    """Stands in for the embedding index; records how often it was built."""

    def __init__(
        self,
    ):
        self.builds = 0

    def __call__(
        self,
        corpus_directory,
        index_directory,
    ):
        self.builds += 1
        index_directory.mkdir(parents=True, exist_ok=True)


def fake_answerer(
    question,
    corpus_directory,
    index_directory,
    server_url,
    history=None,
    file_name=None,
):
    fake_answerer.received = {"history": history, "file_name": file_name}

    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in corpus_directory.glob("*.json")
    ]

    assert len(records) == 1
    record = records[0]

    if record.get("pages"):
        text = record["pages"][0]["normalized_text"]
        location = {"page_number": 1}
    else:
        text = record["blocks"][0]["normalized_text"]
        location = {"paragraph_number": 1}

    return (
        "Dr. Alice Moreau signed it [Source 1].",
        [{"file_name": record["file_name"], "evidence": text, **location}],
        [],
    )


class TestFileKind(
    unittest.TestCase
):

    def test_supported_kinds(
        self,
    ):
        self.assertEqual(
            [file_kind(Path(name)) for name in ("a.PDF", "b.docx", "c.jpg", "d.heic", "e.png")],
            ["pdf", "docx", "photo", "photo", "photo"],
        )

    def test_unsupported_file_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "Supported"):
            file_kind(Path("notes.xyz"))


class TestSmallTalk(
    unittest.TestCase
):

    def test_thanks_and_greetings_get_a_reply_without_the_model(
        self,
    ):
        for message in ("Thank you", "thanks!", "Hello", "ok", "Great, thanks.", "bye"):
            with self.subTest(message=message):
                # The file does not exist: a reply must not read it.
                result = ask(
                    Path("never_opened.pdf"),
                    message,
                )

                self.assertEqual(result["kind"], "chat")
                self.assertTrue(result["answer"])

    def test_questions_are_not_small_talk(
        self,
    ):
        for message in ("Thank you for the summary, who signed it?", "Is it OK to rely on page 3?", "Who said hello?"):
            with self.subTest(message=message):
                self.assertIsNone(small_talk_reply(message, "a.pdf"))


class TestAskDocument(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.work = self.root / "work"

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_pdf_answer_cites_its_page_and_reuses_the_index(
        self,
    ):
        path = self.root / "report.pdf"
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), SENTENCE)
        page.insert_text((72, 100), "Copies were sent to the court registry.")
        document.save(path)
        document.close()

        index = FakeIndex()

        first = ask_document(
            path,
            "Who signed the report?",
            work_directory=self.work,
            index_builder=index,
            answerer=fake_answerer,
        )

        second = ask_document(
            path,
            "Where was it signed?",
            work_directory=self.work,
            index_builder=index,
            answerer=fake_answerer,
        )

        self.assertIn(
            "Alice Moreau",
            first["answer"],
        )
        self.assertEqual(
            first["sources"][0]["location"],
            "Page 1",
        )
        self.assertIn(
            "Geneva",
            first["sources"][0]["excerpt"],
        )
        self.assertEqual(
            index.builds,
            1,
        )
        self.assertTrue(
            second["reused_index"]
        )

    def test_sources_say_which_passages_the_answer_cites(
        self,
    ):
        path = self.root / "statement.docx"
        document = Document()
        document.add_paragraph(SENTENCE)
        document.save(path)

        def answerer(
            question,
            corpus_directory,
            index_directory,
            server_url,
            history=None,
            file_name=None,
        ):
            return (
                "It was signed in Geneva [Source 2].",
                [
                    {"evidence": "Copies were sent to the registry.", "paragraph_number": 4},
                    {"evidence": SENTENCE, "paragraph_number": 1},
                ],
                [],
            )

        result = ask_document(
            path,
            "Where was it signed?",
            work_directory=self.work,
            index_builder=FakeIndex(),
            answerer=answerer,
        )

        self.assertEqual(
            [(source["source"], source["cited"]) for source in result["sources"]],
            [(1, False), (2, True)],
        )

    def test_conversation_and_file_name_reach_the_answerer(
        self,
    ):
        path = self.root / "statement.docx"
        document = Document()
        document.add_paragraph(SENTENCE)
        document.save(path)

        history = [{"question": "Who signed?", "answer": "Dr. Alice Moreau."}]

        ask_document(
            path,
            "Where did she sign it?",
            work_directory=self.work,
            index_builder=FakeIndex(),
            answerer=fake_answerer,
            history=history,
        )

        self.assertEqual(
            fake_answerer.received,
            {"history": history, "file_name": "statement.docx"},
        )

    def test_docx_is_read_too(
        self,
    ):
        path = self.root / "statement.docx"
        document = Document()
        document.add_paragraph(SENTENCE)
        document.save(path)

        result = ask_document(
            path,
            "Who signed?",
            work_directory=self.work,
            index_builder=FakeIndex(),
            answerer=fake_answerer,
        )

        self.assertEqual(
            result["sources"][0]["location"],
            "Paragraph 1",
        )
        self.assertEqual(
            result["kind"],
            "docx",
        )


class TestFaceMatching(
    unittest.TestCase
):

    def test_best_match_above_the_threshold_wins(
        self,
    ):
        rng = np.random.default_rng(0)

        def unit(
            vector,
        ):
            return vector / np.linalg.norm(vector)

        alice = unit(rng.normal(size=128))
        bob = unit(rng.normal(size=128))
        stranger = unit(rng.normal(size=128))

        people = {
            "Alice": np.stack([alice]),
            "Bob": np.stack([bob]),
        }

        name, similarity = match_face(
            unit(alice + 0.3 * unit(rng.normal(size=128))),
            people,
        )

        self.assertEqual(
            name,
            "Alice",
        )
        self.assertGreater(
            similarity,
            0.363,
        )
        self.assertIsNone(
            match_face(stranger, people)[0]
        )


class TestAskPhoto(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "photo.jpg"

        Image.fromarray(
            copy_patch(texture(), (40, 50), (300, 200))
        ).save(self.path, quality=95)

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def tools(
        self,
    ):
        def faces(
            path,
        ):
            return [{"box": [0.1, 0.1, 0.2, 0.2], "match": "Alice", "similarity": 0.61}]

        def objects(
            path,
        ):
            raise RuntimeError("object model missing")

        def splice(
            image,
        ):
            return {"score": 0.12, "suspected": False, "flag_level": 0.5, "box": None, "peak": [10, 10], "mask_share": 0.0}

        return {"faces": faces, "objects": objects, "splice": splice}

    def test_checks_run_and_one_failure_does_not_stop_the_others(
        self,
    ):
        findings = run_photo_checks(
            self.path,
            self.tools(),
        )

        self.assertEqual(
            findings["copy_move"]["status"],
            "suspected",
        )
        self.assertEqual(
            findings["faces"][0]["match"],
            "Alice",
        )
        self.assertIn(
            "object model missing",
            findings["objects"]["error"],
        )
        self.assertFalse(
            findings["splice"]["suspected"]
        )
        self.assertTrue(
            findings["file_structure"]["is_jpeg"]
        )

        text = findings_text(findings)

        self.assertIn("Copy-move", text)
        self.assertIn("Alice", text)
        self.assertIn("not available", text)

    def test_question_goes_to_the_model_with_photo_and_findings(
        self,
    ):
        sent = []

        def sender(
            request,
            server_url,
        ):
            sent.append(request)

            return {"choices": [{"message": {"content": "One person, matched to Alice."}}]}

        result = ask_photo(
            self.path,
            "Who is in this photo?",
            tools=self.tools(),
            sender=sender,
        )

        content = sent[0]["messages"][-1]["content"]
        text = " ".join(part.get("text", "") for part in content)

        self.assertEqual(
            result["answer"],
            "One person, matched to Alice.",
        )
        self.assertIn(
            "Who is in this photo?",
            text,
        )
        self.assertIn(
            "Copy-move",
            text,
        )
        self.assertTrue(
            any(part["type"] == "image_url" for part in content)
        )

    def test_the_splice_check_is_reported_as_a_lead(
        self,
    ):
        flagged = findings_text(
            {
                "copy_move": {"status": "none"},
                "splice": {
                    "score": 0.9731,
                    "suspected": True,
                    "flag_level": 0.5,
                    "box": [10, 20, 110, 220],
                    "peak": [60, 120],
                    "mask_share": 0.034,
                    "tiles": 12,
                    "tiles_flagged": 2,
                    "jpeg": False,
                },
            }
        )

        self.assertIn("probability edited 0.973", flagged)
        self.assertIn("suspected in 2 of 12 full-resolution tiles", flagged)
        self.assertIn("marked region [10, 20, 110, 220]", flagged)
        self.assertIn("This file is not a JPEG", flagged)

        quiet = findings_text(
            {
                "copy_move": {"status": "none"},
                "splice": {"score": 0.012, "suspected": False, "flag_level": 0.5, "box": None, "mask_share": 0.0, "jpeg": True},
            }
        )

        self.assertIn("not flagged", quiet)
        self.assertIn("no flag does not clear the photo", quiet)
        self.assertNotIn("suspected", quiet)
        self.assertNotIn("This file is not a JPEG", quiet)

    def test_unmatched_faces_and_named_software_are_explained(
        self,
    ):
        sent = []

        def sender(
            request,
            server_url,
        ):
            sent.append(request)

            return {"choices": [{"message": {"content": "No sign of editing."}}]}

        ask_photo(
            self.path,
            "Has this photo been altered?",
            tools=self.tools(),
            sender=sender,
        )

        instructions = sent[0]["messages"][0]["content"]

        self.assertIn("not among the persons a reviewer has named", instructions)
        self.assertIn("saved the file at some point", instructions)

    def test_earlier_turns_are_sent_before_the_question(
        self,
    ):
        sent = []

        def sender(
            request,
            server_url,
        ):
            sent.append(request)

            return {"choices": [{"message": {"content": "Yes."}}]}

        ask_photo(
            self.path,
            "Is she smiling?",
            tools=self.tools(),
            sender=sender,
            history=[{"question": "Who is in this photo?", "answer": "Alice."}],
        )

        messages = sent[0]["messages"]

        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(messages[1]["content"], "Who is in this photo?")
        self.assertEqual(messages[2]["content"], "Alice.")


if __name__ == "__main__":
    unittest.main()
