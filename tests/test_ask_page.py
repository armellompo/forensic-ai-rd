import io
import json
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from src.rag.ask_page import (
    AskState,
    make_server,
    overlay_boxes,
    parse_multipart,
)


def multipart(
    file_name,
    data,
):
    boundary = uuid.uuid4().hex

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()

    return body, f"multipart/form-data; boundary={boundary}"


def jpeg_bytes(
    size=(200, 100),
):
    buffer = io.BytesIO()
    Image.new("RGB", size, (90, 120, 150)).save(buffer, "JPEG")

    return buffer.getvalue()


class FakeAsker:
    """Stands in for ask_file.ask; records the findings and turns it was given."""

    def __init__(
        self,
    ):
        self.calls = []
        self.histories = []

    def __call__(
        self,
        path,
        question,
        server_url,
        findings=None,
        history=None,
    ):
        self.calls.append(findings)
        self.histories.append(history)

        if question == "Thank you":
            return {"kind": "chat", "question": question, "answer": "You're welcome.", "seconds": {}}

        return {
            "file_name": path.name,
            "kind": "photo",
            "question": question,
            "answer": "One dog.",
            "findings": {"faces": [], "copy_move": {"status": "none"}},
            "findings_text": "Faces: none found",
            "seconds": {"checks": 0.1, "answering": 0.2},
        }


class TestPieces(
    unittest.TestCase
):

    def test_multipart_upload_is_read(
        self,
    ):
        body, content_type = multipart("photo one.jpg", b"\xff\xd8 data")

        self.assertEqual(
            parse_multipart(body, content_type),
            ("photo one.jpg", b"\xff\xd8 data"),
        )

    def test_boxes_become_shares_of_the_photo(
        self,
    ):
        findings = {
            "faces": [{"box": [0.1, 0.2, 0.3, 0.4], "match": "Alice", "similarity": 0.6}],
            "objects": [{"label": "dog", "score": 0.91, "box": [0.5, 0.5, 0.25, 0.25]}],
            "copy_move": {
                "status": "suspected",
                "boxes": {"a": [0, 0, 50, 25], "b": [100, 50, 150, 75]},
            },
            "splice": {"suspected": False, "box": None, "peak": [10, 10]},
        }

        boxes = overlay_boxes(
            findings,
            (200, 100),
        )

        by_kind = {}

        for box in boxes:
            by_kind.setdefault(box["kind"], []).append(box)

        self.assertEqual(
            by_kind["face"][0]["box"],
            [0.1, 0.2, 0.4, 0.6],
        )
        self.assertEqual(
            by_kind["face"][0]["label"],
            "Alice (0.6)",
        )
        self.assertEqual(
            by_kind["object"][0]["box"],
            [0.5, 0.5, 0.75, 0.75],
        )
        self.assertEqual(
            [box["box"] for box in by_kind["copy_move"]],
            [[0.0, 0.0, 0.25, 0.25], [0.5, 0.5, 0.75, 0.75]],
        )
        self.assertNotIn(
            "splice",
            by_kind,
        )

    def test_a_suspected_splice_draws_its_marked_region(
        self,
    ):
        boxes = overlay_boxes(
            {"splice": {"suspected": True, "box": [0, 0, 100, 50], "peak": [50, 25]}},
            (200, 100),
        )

        self.assertEqual(
            [(box["kind"], box["box"]) for box in boxes],
            [("splice", [0.0, 0.0, 0.5, 0.5])],
        )

    def test_failed_checks_draw_nothing(
        self,
    ):
        self.assertEqual(
            overlay_boxes(
                {"faces": {"error": "missing"}, "objects": {"error": "missing"}},
                (10, 10),
            ),
            [],
        )


class TestPage(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.asker = FakeAsker()

        self.state = AskState(
            Path(self.temporary_directory.name),
            asker=self.asker,
        )

        self.server = make_server(
            self.state,
            port=0,
        )

        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

        threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        ).start()

    def tearDown(
        self,
    ):
        self.server.shutdown()
        self.server.server_close()
        self.temporary_directory.cleanup()

    def post(
        self,
        path,
        body,
        content_type,
    ):
        request = Request(
            self.base + path,
            data=body,
            headers={"Content-Type": content_type},
            method="POST",
        )

        with urlopen(request, timeout=10) as response:
            return json.loads(response.read())

    def test_page_upload_image_and_two_questions(
        self,
    ):
        with urlopen(self.base + "/", timeout=10) as response:
            page = response.read().decode("utf-8")

        self.assertIn(
            "<form",
            page,
        )
        self.assertNotIn(
            "https://",
            page,
        )

        body, content_type = multipart("photo.jpg", jpeg_bytes())
        uploaded = self.post("/upload", body, content_type)

        self.assertEqual(
            (uploaded["kind"], uploaded["size"]),
            ("photo", [200, 100]),
        )

        with urlopen(self.base + uploaded["image_url"], timeout=10) as response:
            self.assertEqual(
                response.headers["Content-Type"],
                "image/jpeg",
            )

        for question in ("What is in it?", "Any faces?"):
            answer = self.post(
                "/ask",
                json.dumps({"file_id": uploaded["file_id"], "question": question}).encode(),
                "application/json",
            )

        self.assertEqual(
            answer["answer"],
            "One dog.",
        )
        self.assertIn(
            "boxes",
            answer,
        )
        # The second question reuses the first one's photo checks.
        self.assertIsNone(self.asker.calls[0])
        self.assertIsNotNone(self.asker.calls[1])

    def test_a_chat_reply_keeps_the_photo_checks(
        self,
    ):
        body, content_type = multipart("photo.jpg", jpeg_bytes())
        uploaded = self.post("/upload", body, content_type)

        for question in ("What is in it?", "Thank you", "Any faces?"):
            self.post(
                "/ask",
                json.dumps({"file_id": uploaded["file_id"], "question": question}).encode(),
                "application/json",
            )

        # The third question still gets the first one's checks.
        self.assertIsNotNone(self.asker.calls[-1])

    def test_earlier_questions_go_with_the_next_one(
        self,
    ):
        body, content_type = multipart("photo.jpg", jpeg_bytes())
        uploaded = self.post("/upload", body, content_type)

        for question in ("What is in it?", "Thank you", "Any faces?"):
            self.post(
                "/ask",
                json.dumps({"file_id": uploaded["file_id"], "question": question}).encode(),
                "application/json",
            )

        # "Thank you" is not part of the conversation the model sees.
        self.assertEqual(self.asker.histories[0], [])
        self.assertEqual(
            self.asker.histories[-1],
            [{"question": "What is in it?", "answer": "One dog."}],
        )

    def test_a_new_chat_forgets_the_conversation_but_keeps_the_checks(
        self,
    ):
        body, content_type = multipart("photo.jpg", jpeg_bytes())
        uploaded = self.post("/upload", body, content_type)

        def ask(
            question,
        ):
            self.post(
                "/ask",
                json.dumps({"file_id": uploaded["file_id"], "question": question}).encode(),
                "application/json",
            )

        ask("What is in it?")

        reply = self.post(
            "/reset",
            json.dumps({"file_id": uploaded["file_id"]}).encode(),
            "application/json",
        )

        ask("Any faces?")

        self.assertEqual(reply, {"ok": True})
        self.assertEqual(self.asker.histories[-1], [])
        self.assertIsNotNone(self.asker.calls[-1])

    def test_unsupported_file_is_refused_politely(
        self,
    ):
        body, content_type = multipart("notes.xyz", b"text")
        reply = self.post("/upload", body, content_type)

        self.assertIn(
            "Supported",
            reply["error"],
        )


class TestModelStatus(
    unittest.TestCase
):

    def test_a_server_that_does_not_answer_is_reported_as_not_running(
        self,
    ):
        from src.rag.ask_page import model_status

        status = model_status("http://127.0.0.1:9/v1/chat/completions")

        self.assertFalse(status["ready"])
        self.assertIsNone(status["model"])

    def test_the_model_name_drops_its_quantisation(
        self,
    ):
        from src.rag.ask_page import QUANTISATION

        self.assertEqual(QUANTISATION.sub("", "Qwen2.5-VL-7B-Instruct-Q4_K_M"), "Qwen2.5-VL-7B-Instruct")
        self.assertEqual(QUANTISATION.sub("", "Qwen3-4B-Q8_0"), "Qwen3-4B")


if __name__ == "__main__":
    unittest.main()
