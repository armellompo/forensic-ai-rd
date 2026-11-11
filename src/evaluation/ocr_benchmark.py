"""How well OCR reads scanned documents, and whether the OCR filter keeps them.

Image attachments are read with Tesseract OCR, and the text is kept only if
it looks like real words (src/ingestion/emails/attachment_text, Experiment
45). Both were set on a handful of images; this measures them on public
data with known text:

- FUNSD: 199 scanned forms, every word given (Jaume et al., 2019; for
  non-commercial research and education);
- SROIE: 973 scanned receipts, every text line given, plus the company,
  date, address and total (ICDAR 2019);
- photographs without text (a seeded sample of Labeled Faces in the Wild),
  for how often the filter wrongly keeps OCR noise.

For each document: the share of its true words that OCR found (recall) and
of OCR's words that are true (precision), counted as bags of words since
OCR reads in its own order; for a receipt, whether its total and date are
in the OCR text exactly; and whether the filter keeps the text.

    python -m src.evaluation.ocr_benchmark --funsd C:\\Users\\lompo\\Documents\\demo_files\\funsd --sroie C:\\Users\\lompo\\Documents\\demo_files\\sroie --photos C:\\Users\\lompo\\scikit_learn_data\\lfw_home\\lfw_funneled
"""

import argparse
import json
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

PHOTO_SAMPLE = 200
PHOTO_SEED = 2032


def tokens(
    text: str,
) -> list[str]:
    """Lowercase words with the punctuation around them removed."""

    words = (word.strip(".,;:!?()[]{}\"'“”‘’*#") for word in str(text).lower().split())

    return [word for word in words if word]


def word_scores(
    truth: list[str],
    found: list[str],
) -> tuple[float, float]:
    """(recall, precision) of two bags of words."""

    shared = sum((Counter(truth) & Counter(found)).values())

    return (shared / len(truth) if truth else 0.0, shared / len(found) if found else 0.0)


def squashed(
    text: str,
) -> str:
    return re.sub(r"\s+", "", str(text)).lower()


def field_found(
    value: str,
    text: str,
) -> bool:
    """Whether a field's exact value is in the text, ignoring spaces and capitals."""

    return bool(value) and squashed(value) in squashed(text)


def load_funsd(
    root: Path,
) -> list[dict[str, object]]:
    items = []

    for annotation in sorted(Path(root).rglob("annotations/*.json")):
        form = json.loads(annotation.read_text(encoding="utf-8"))["form"]
        words = [word["text"] for entry in form for word in entry.get("words") or [] if str(word.get("text") or "").strip()]
        image = annotation.parent.parent / "images" / f"{annotation.stem}.png"
        items.append({"set": "FUNSD", "image": image, "truth": " ".join(words), "fields": {}})

    return items


def load_sroie(
    root: Path,
    split: str = "test",
) -> list[dict[str, object]]:
    items = []
    folder = next(Path(root).rglob(f"{split}/box"), None)

    if folder is None:
        return items

    for box in sorted(folder.glob("*.txt")):
        lines = [line.split(",", 8)[8] for line in box.read_text(encoding="utf-8", errors="replace").splitlines() if line.count(",") >= 8]
        entities_path = box.parent.parent / "entities" / box.name
        fields = json.loads(entities_path.read_text(encoding="utf-8", errors="replace")) if entities_path.is_file() else {}
        image = box.parent.parent / "img" / f"{box.stem}.jpg"
        items.append({"set": "SROIE", "image": image, "truth": " ".join(lines), "fields": {key: fields.get(key, "") for key in ("total", "date")}})

    return items


def load_photos(
    root: Path,
    count: int = PHOTO_SAMPLE,
    seed: int = PHOTO_SEED,
) -> list[dict[str, object]]:
    photos = sorted(path for path in Path(root).rglob("*") if path.suffix.lower() in (".jpg", ".jpeg", ".png"))

    return [{"set": "photos", "image": path, "truth": "", "fields": {}} for path in random.Random(seed).sample(photos, min(count, len(photos)))]


def score_item(
    item: dict[str, object],
    ocr,
    keeps,
) -> dict[str, object]:
    """One image's OCR scores."""

    started = time.perf_counter()
    text = " ".join(str(ocr(Path(item["image"])) or "").split())
    recall, precision = word_scores(tokens(item["truth"]), tokens(text))

    return {
        "set": item["set"],
        "image": Path(item["image"]).name,
        "truth_words": len(tokens(item["truth"])),
        "ocr_words": len(text.split()),
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "kept": keeps(text),
        **{f"{key}_found": field_found(value, text) for key, value in item["fields"].items() if value},
        "seconds": round(time.perf_counter() - started, 2),
    }


def summarise(
    results: list[dict[str, object]],
) -> dict[str, object]:
    from src.evaluation.photo_description_eval import wilson_interval

    report = {}

    for name in sorted({result["set"] for result in results}):
        rows = [result for result in results if result["set"] == name]
        kept = sum(result["kept"] for result in rows)
        entry = {"images": len(rows), "kept": kept, "kept_interval": [round(value, 3) for value in wilson_interval(kept, len(rows))]}

        if name != "photos":
            entry["recall_median"] = round(statistics.median(result["recall"] for result in rows), 3)
            entry["precision_median"] = round(statistics.median(result["precision"] for result in rows), 3)
            truth = sum(result["truth_words"] for result in rows)
            entry["recall_overall"] = round(sum(result["recall"] * result["truth_words"] for result in rows) / truth, 3) if truth else None

        for field in ("total", "date"):
            checked = [result for result in rows if f"{field}_found" in result]

            if checked:
                entry[f"{field}_found"] = [sum(result[f"{field}_found"] for result in checked), len(checked)]

        entry["seconds_median"] = round(statistics.median(result["seconds"] for result in rows), 2)
        report[name] = entry

    return report


def main() -> None:
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from src.ingestion.emails.attachment_text import MINIMUM_OCR_WORDS, MINIMUM_READABLE_SHARE, default_ocr, readable_share

    parser = argparse.ArgumentParser(description="OCR accuracy on scanned documents, and the OCR filter on photographs.")
    parser.add_argument("--funsd", type=Path)
    parser.add_argument("--sroie", type=Path)
    parser.add_argument("--sroie-split", default="test")
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs") / "benchmarks" / "ocr" / "ocr_results.json")
    arguments = parser.parse_args()

    items = []
    items += load_funsd(arguments.funsd) if arguments.funsd else []
    items += load_sroie(arguments.sroie, arguments.sroie_split) if arguments.sroie else []
    items += load_photos(arguments.photos) if arguments.photos else []

    def keeps(text: str) -> bool:
        return len(text.split()) >= MINIMUM_OCR_WORDS and readable_share(text) >= MINIMUM_READABLE_SHARE

    results = []

    for number, item in enumerate(items, start=1):
        results.append(score_item(item, default_ocr, keeps))

        if number % 50 == 0:
            print(f"{number}/{len(items)}", flush=True)

    report = summarise(results)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({"report": report, "results": results}, indent=2), encoding="utf-8")

    for name, entry in report.items():
        print(f"\n{name}: {entry['images']} images")

        if "recall_median" in entry:
            print(f"  true words found by OCR: median {entry['recall_median']:.0%}, overall {entry['recall_overall']:.0%}")
            print(f"  OCR words that are true:  median {entry['precision_median']:.0%}")

        for field in ("total", "date"):
            if f"{field}_found" in entry:
                found, checked = entry[f"{field}_found"]
                print(f"  exact {field} in the OCR text: {found} of {checked}")

        low, high = entry["kept_interval"]
        print(f"  text kept by the filter: {entry['kept']} of {entry['images']} (95% interval {low:.0%} to {high:.0%})")
        print(f"  seconds per image: median {entry['seconds_median']}")

    print(f"\nSaved to {arguments.output}")


if __name__ == "__main__":
    main()
