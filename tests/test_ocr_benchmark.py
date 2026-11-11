import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.ocr_benchmark import field_found, load_funsd, load_sroie, score_item, summarise, tokens, word_scores


class TestOcrBenchmark(
    unittest.TestCase
):

    def test_words_are_compared_as_bags_whatever_their_order(
        self,
    ):
        self.assertEqual(tokens("TOTAL: 193.00 (RM)"), ["total", "193.00", "rm"])
        recall, precision = word_scores(tokens("Date 15/01/2019 Total 193.00"), tokens("total 193.00 date 15/01/2019 thank you"))

        self.assertEqual((recall, precision), (1.0, 4 / 6))
        self.assertEqual(word_scores(["a", "a"], ["a"]), (0.5, 1.0))

    def test_a_field_counts_only_if_its_exact_value_is_there(
        self,
    ):
        self.assertTrue(field_found("193.00", "TOTAL RM 193 .00"))
        self.assertFalse(field_found("193.00", "TOTAL RM 193.0O"))
        self.assertFalse(field_found("", "anything"))

    def test_both_answer_formats_are_read(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            funsd = root / "funsd" / "dataset" / "testing_data"
            (funsd / "annotations").mkdir(parents=True)
            (funsd / "images").mkdir()
            form = {"form": [{"words": [{"text": "Date:"}, {"text": ""}]}, {"words": [{"text": "1998"}]}]}
            (funsd / "annotations" / "f1.json").write_text(json.dumps(form), encoding="utf-8")

            sroie = root / "sroie" / "SROIE2019" / "test"
            for folder in ("box", "entities", "img"):
                (sroie / folder).mkdir(parents=True)
            (sroie / "box" / "r1.txt").write_text("1,2,3,4,5,6,7,8,OJC MARKETING\n1,2,3,4,5,6,7,8,TOTAL: 1,193.00\n", encoding="utf-8")
            (sroie / "entities" / "r1.txt").write_text(json.dumps({"company": "OJC", "date": "15/01/2019", "total": "1,193.00"}), encoding="utf-8")

            forms = load_funsd(root / "funsd")
            receipts = load_sroie(root / "sroie")

        self.assertEqual((forms[0]["truth"], forms[0]["image"].name), ("Date: 1998", "f1.png"))
        # A comma inside the text (1,193.00) stays part of it.
        self.assertEqual(receipts[0]["truth"], "OJC MARKETING TOTAL: 1,193.00")
        self.assertEqual(receipts[0]["fields"], {"total": "1,193.00", "date": "15/01/2019"})

    def test_scores_and_summary(
        self,
    ):
        item = {"set": "SROIE", "image": Path("r1.jpg"), "truth": "TOTAL 193.00 15/01/2019", "fields": {"total": "193.00", "date": "15/01/2019"}}
        photo = {"set": "photos", "image": Path("p.jpg"), "truth": "", "fields": {}}
        results = [
            score_item(item, lambda path: "TOTAL 193.00 thank you", lambda text: True),
            score_item(photo, lambda path: "ie ee a", lambda text: False),
        ]
        report = summarise(results)

        self.assertEqual((results[0]["recall"], results[0]["total_found"], results[0]["date_found"]), (0.667, True, False))
        self.assertEqual(report["SROIE"]["total_found"], [1, 1])
        self.assertEqual(report["SROIE"]["date_found"], [0, 1])
        self.assertEqual((report["photos"]["kept"], report["photos"]["images"]), (0, 1))
        self.assertNotIn("recall_median", report["photos"])


if __name__ == "__main__":
    unittest.main()
