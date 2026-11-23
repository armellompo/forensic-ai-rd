import io
import unittest
from unittest import mock
from urllib.error import HTTPError

from src.rag import file_answers, forensic_rag


def build(passages):
    return [
        {"role": "system", "content": "Answer from the passages."},
        {"role": "user", "content": "\n\n".join(str(passage["evidence"]) for passage in passages) + "\n\nQuestion: what?"},
    ]


def words(messages, server_url):
    return sum(len(message["content"].split()) for message in messages)


class TestPromptWindow(
    unittest.TestCase
):

    def test_a_short_prompt_is_left_alone_without_asking_the_server(
        self,
    ):
        passages = [{"location_label": "Message 1: from a", "evidence": "Short message."}]

        with mock.patch.object(file_answers, "prompt_tokens", side_effect=AssertionError("asked")):
            fitted, note = file_answers.fit_to_window(passages, build, "http://unused", 400)

        self.assertEqual(fitted, passages)
        self.assertIsNone(note)

    def test_the_longest_messages_are_shortened_from_their_end_and_the_card_is_kept(
        self,
    ):
        # Experiment 63: a prompt of 5,394 tokens, longer than the server's
        # whole window, was refused.
        own = "Sort Code: 4550 for both new locations."
        passages = [
            {"location_label": "Message 1: from steven", "evidence": own + "\n" + "\n".join(f"line {n} " + "word " * 30 for n in range(40))},
            {"location_label": "Message 2: from linda", "evidence": "\n".join(f"notice {n} " + "word " * 30 for n in range(60))},
            {"location_label": "Mailbox card", "evidence": "card " * 300},
        ]

        with mock.patch.object(file_answers, "prompt_tokens", words), mock.patch.object(file_answers, "window_size", lambda url: 2500):
            fitted, note = file_answers.fit_to_window(passages, build, "http://unused", 400)

        self.assertLessEqual(words(build(fitted), ""), 2500 - 400 - file_answers.WINDOW_MARGIN)
        self.assertTrue(fitted[0]["evidence"].startswith(own))
        self.assertTrue(fitted[1]["evidence"].endswith("[…]"))
        self.assertEqual(fitted[2], passages[2])
        self.assertIn("shortened", note)

    def test_the_server_root_is_found_from_the_chat_address(
        self,
    ):
        self.assertEqual(file_answers.server_root("http://127.0.0.1:8081/v1/chat/completions"), "http://127.0.0.1:8081")


class TestServerRefusal(
    unittest.TestCase
):

    def test_a_refused_request_is_not_reported_as_a_lost_connection(
        self,
    ):
        body = b'{"error":{"code":400,"message":"request (5125 tokens) exceeds the available context size (4096 tokens)"}}'

        def refuse(request, timeout):
            raise HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(body))

        with mock.patch.object(forensic_rag, "urlopen", refuse):
            with self.assertRaises(RuntimeError) as raised:
                forensic_rag.call_local_llm([{"role": "user", "content": "hi"}])

        self.assertIn("refused the request (HTTP 400)", str(raised.exception))
        self.assertIn("exceeds the available context size", str(raised.exception))
        self.assertNotIn("Unable to connect", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
