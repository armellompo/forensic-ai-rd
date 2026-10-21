import io
import json
import unittest
from unittest import mock

from src.rag import forensic_rag


class FakeResponse(io.BytesIO):

    def __enter__(
        self,
    ):
        return self

    def __exit__(
        self,
        *_,
    ):
        return False


class TestCallLocalLlm(
    unittest.TestCase
):

    def call(
        self,
        **options,
    ):
        sent = []

        def fake_urlopen(
            request,
            timeout,
        ):
            sent.append(json.loads(request.data))

            return FakeResponse(
                json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
            )

        with mock.patch.object(forensic_rag, "urlopen", fake_urlopen):
            reply = forensic_rag.call_local_llm(
                [{"role": "user", "content": "hi"}],
                **options,
            )

        return reply, sent[0]

    def test_json_replies_can_be_asked_for(
        self,
    ):
        reply, payload = self.call(response_format={"type": "json_object"})

        self.assertEqual(reply, "ok")
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    def test_plain_calls_send_no_format(
        self,
    ):
        _, payload = self.call()

        self.assertNotIn("response_format", payload)


if __name__ == "__main__":
    unittest.main()
