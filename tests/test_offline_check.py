import tempfile
import unittest
from pathlib import Path

from src.rag.offline_check import (
    check_files,
    check_internet,
    check_packages,
    check_server,
    find_vision_model_files,
    summarise,
)


class TestOfflineCheck(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def test_vision_model_files_are_found_in_the_cache(
        self,
    ):
        snapshot = (
            self.root
            / "models--ggml-org--Qwen2.5-VL-7B-Instruct-GGUF"
            / "snapshots"
            / "abc123"
        )
        snapshot.mkdir(parents=True)
        (snapshot / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf").write_bytes(b"x")
        (snapshot / "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf").write_bytes(b"x")

        model, projector = find_vision_model_files(self.root)

        self.assertEqual(
            model.name,
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        )
        self.assertTrue(
            projector.name.startswith("mmproj")
        )
        self.assertEqual(
            find_vision_model_files(self.root / "empty"),
            (None, None),
        )

    def test_missing_files_fail_only_when_required(
        self,
    ):
        present = self.root / "model.onnx"
        present.write_bytes(b"x")

        results = check_files(
            [
                ("Present", present, True),
                ("Missing, needed", self.root / "a.onnx", True),
                ("Missing, optional", self.root / "b.pt", False),
            ]
        )

        self.assertEqual(
            [result["ok"] for result in results],
            [True, False, False],
        )
        self.assertEqual(
            summarise(results)["problems"],
            ["Missing, needed"],
        )

    def test_packages_that_cannot_be_imported_are_reported(
        self,
    ):
        results = check_packages(
            [
                ("JSON", "json", True),
                ("Not installed", "no_such_module_here", True),
            ]
        )

        self.assertEqual(
            [result["ok"] for result in results],
            [True, False],
        )

    def test_server_answer_and_failure(
        self,
    ):
        def answering(
            request,
            server_url,
        ):
            return {"choices": [{"message": {"content": "OK"}}]}

        def down(
            request,
            server_url,
        ):
            raise RuntimeError("connection refused")

        good = check_server("http://127.0.0.1:8081", sender=answering)
        bad = check_server("http://127.0.0.1:8081", sender=down)

        self.assertTrue(
            good["ok"]
        )
        self.assertIn(
            "answered",
            good["detail"],
        )
        self.assertFalse(
            bad["ok"]
        )
        self.assertIn(
            "connection refused",
            bad["detail"],
        )

    def test_internet_is_reported_but_does_not_block(
        self,
    ):
        online = check_internet(probe=lambda: True)
        offline = check_internet(probe=lambda: False)

        self.assertFalse(
            online["ok"]
        )
        self.assertTrue(
            offline["ok"]
        )
        self.assertTrue(
            summarise([online])["ready"]
        )


if __name__ == "__main__":
    unittest.main()
