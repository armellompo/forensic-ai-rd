"""Measure the face pipeline on LFW (Labeled Faces in the Wild).

Two measurements, both with the exact models and settings used on the
evidence:

1. Face matching, on the official LFW protocol of 6,000 pairs in 10
   folds: accuracy, false match rate and false non-match rate at the
   pipeline's grouping threshold, plus standard 10-fold accuracy and
   ROC AUC. Pairs where a face is not detected count as failures.
2. Grouping, on every LFW person with at least N photos: the pipeline's
   own grouping is compared with the true identities.

scikit-learn is used only to download LFW once (about 230 MB). Photos
are then read one at a time from disk, so memory use stays small.

Example:
    python -m src.evaluation.face_benchmark
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.ingestion.images.face_analyzer import (
    SAME_PERSON_THRESHOLD,
    cluster_embeddings,
    load_face_models,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_HOME = (
    Path.home()
    / "scikit_learn_data"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation"
    / "face_benchmark.json"
)

DEFAULT_MINIMUM_IMAGES = 20


def parse_lfw_pairs(
    text: str,
) -> list[dict[str, object]]:
    """Parse LFW's pairs.txt: per fold, N same pairs then N different."""

    lines = [
        line.split()
        for line in text.strip().splitlines()
    ]

    pairs_per_class = int(
        lines[0][1]
    )

    def image(
        name: str,
        number: str,
    ) -> str:
        return f"{name}/{name}_{int(number):04d}.jpg"

    pairs = []

    for index, parts in enumerate(lines[1:]):
        if len(parts) == 3:
            first = image(parts[0], parts[1])
            second = image(parts[0], parts[2])
            same = True

        else:
            first = image(parts[0], parts[1])
            second = image(parts[2], parts[3])
            same = False

        pairs.append(
            {
                "fold": index // (2 * pairs_per_class),
                "same": same,
                "first": first,
                "second": second,
            }
        )

    return pairs


def list_people_with_min_images(
    lfw_root: Path,
    minimum_images: int = DEFAULT_MINIMUM_IMAGES,
) -> dict[str, list[str]]:
    """Map each person with enough photos to their image paths."""

    people = {}

    for person_directory in sorted(lfw_root.iterdir()):
        if not person_directory.is_dir():
            continue

        images = sorted(
            f"{person_directory.name}/{image.name}"
            for image in person_directory.glob("*.jpg")
        )

        if len(images) >= minimum_images:
            people[person_directory.name] = images

    return people


def choose_central_face(
    rows: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """LFW photos are centred on their subject; pick the central face."""

    centre = np.array(
        [width / 2, height / 2]
    )

    distances = [
        np.linalg.norm(
            np.array([row[0] + row[2] / 2, row[1] + row[3] / 2])
            - centre
        )
        for row in rows
    ]

    return rows[int(np.argmin(distances))]


def embed_lfw_image(
    image_path: Path,
    detect,
    embed,
) -> np.ndarray | None:
    """Embed the central face of an LFW photo, or None if none is found."""

    with Image.open(image_path) as image:
        rgb = np.asarray(
            image.convert("RGB")
        )

    image_bgr = np.ascontiguousarray(
        rgb[:, :, ::-1]
    )

    rows = detect(
        image_bgr
    )

    if len(rows) == 0:
        return None

    height, width = image_bgr.shape[:2]

    return embed(
        image_bgr,
        choose_central_face(rows, width, height),
    )


def pair_similarities(
    pairs: list[dict[str, object]],
    embeddings: dict[str, np.ndarray | None],
) -> tuple[np.ndarray, int]:
    """Cosine similarity per pair; -1 where a face was not detected."""

    similarities = []
    failed = 0

    for pair in pairs:
        first = embeddings[pair["first"]]
        second = embeddings[pair["second"]]

        if first is None or second is None:
            similarities.append(-1.0)
            failed += 1

        else:
            similarities.append(
                float(first @ second)
            )

    return np.array(similarities), failed


def accuracy_at(
    similarities: np.ndarray,
    same: np.ndarray,
    threshold: float,
) -> float:
    """Share of pairs judged correctly at a threshold."""

    return float(
        np.mean(
            (similarities >= threshold) == same
        )
    )


def best_threshold(
    similarities: np.ndarray,
    same: np.ndarray,
) -> tuple[float, float]:
    """Threshold with the highest accuracy, and that accuracy."""

    values = np.unique(
        similarities
    )

    candidates = np.concatenate(
        [
            [values[0] - 1e-6],
            (values[:-1] + values[1:]) / 2,
            [values[-1] + 1e-6],
        ]
    )

    accuracies = [
        accuracy_at(similarities, same, candidate)
        for candidate in candidates
    ]

    best = int(
        np.argmax(accuracies)
    )

    return float(candidates[best]), float(accuracies[best])


def roc_auc(
    similarities: np.ndarray,
    same: np.ndarray,
) -> float:
    """Area under the ROC curve: chance a same pair outscores a different one."""

    _, inverse, counts = np.unique(
        similarities,
        return_inverse=True,
        return_counts=True,
    )

    # Average rank for tied values, ranks starting at 1.
    ends = np.cumsum(counts)
    average_ranks = ends - (counts - 1) / 2
    ranks = average_ranks[inverse]

    positives = int(same.sum())
    negatives = int(same.size - positives)

    return float(
        (ranks[same].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def verification_metrics(
    similarities: np.ndarray,
    same: np.ndarray,
    folds: np.ndarray,
    fixed_threshold: float = SAME_PERSON_THRESHOLD,
) -> dict[str, object]:
    """Error rates at the pipeline threshold, plus 10-fold accuracy."""

    predicted_same = similarities >= fixed_threshold

    fold_accuracies = []
    fold_thresholds = []

    for fold in np.unique(folds):
        training = folds != fold

        threshold, _ = best_threshold(
            similarities[training],
            same[training],
        )

        fold_thresholds.append(
            threshold
        )
        fold_accuracies.append(
            accuracy_at(
                similarities[~training],
                same[~training],
                threshold,
            )
        )

    return {
        "pairs": int(same.size),
        "same_person_pairs": int(same.sum()),
        "different_person_pairs": int((~same).sum()),
        "fixed_threshold": {
            "threshold": fixed_threshold,
            "accuracy": accuracy_at(
                similarities,
                same,
                fixed_threshold,
            ),
            "false_match_rate": float(
                np.mean(predicted_same[~same])
            ),
            "false_non_match_rate": float(
                np.mean(~predicted_same[same])
            ),
        },
        "ten_fold_accuracy_mean": float(np.mean(fold_accuracies)),
        "ten_fold_accuracy_std": float(np.std(fold_accuracies)),
        "fold_accuracies": fold_accuracies,
        "fold_thresholds": fold_thresholds,
        "roc_auc": roc_auc(
            similarities,
            same,
        ),
    }


def pairs_within(
    sizes,
) -> int:
    """Number of unordered pairs inside groups of the given sizes."""

    return sum(
        size * (size - 1) // 2
        for size in sizes
    )


def clustering_metrics(
    predicted: list[str],
    truth: list[str],
) -> dict[str, object]:
    """Compare predicted groups with true identities, pair by pair."""

    predicted_sizes = Counter(predicted)
    true_sizes = Counter(truth)
    cells = Counter(zip(predicted, truth))

    predicted_pairs = pairs_within(predicted_sizes.values())
    true_pairs = pairs_within(true_sizes.values())
    correct_pairs = pairs_within(cells.values())

    precision = (
        correct_pairs / predicted_pairs
        if predicted_pairs
        else None
    )
    recall = (
        correct_pairs / true_pairs
        if true_pairs
        else None
    )

    identities_per_group = Counter(
        group
        for group, _ in cells
    )

    return {
        "faces": len(predicted),
        "people": len(true_sizes),
        "groups": len(predicted_sizes),
        "single_face_groups": sum(
            1
            for size in predicted_sizes.values()
            if size == 1
        ),
        "pure_groups": sum(
            1
            for count in identities_per_group.values()
            if count == 1
        ),
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": (
            2 * precision * recall / (precision + recall)
            if precision and recall
            else None
        ),
    }


def ensure_lfw_downloaded(
    data_home: Path,
) -> tuple[Path, Path]:
    """Download LFW once through scikit-learn; return photos and pairs file."""

    lfw_home = data_home / "lfw_home"
    lfw_root = lfw_home / "lfw_funneled"
    pairs_path = lfw_home / "pairs.txt"

    if not (lfw_root.is_dir() and pairs_path.is_file()):
        from sklearn.datasets import fetch_lfw_pairs

        print("Downloading LFW (about 230 MB, once)...")

        # Tiny resize: only the download matters, not the loaded arrays.
        fetch_lfw_pairs(
            subset="10_folds",
            data_home=str(data_home),
            resize=0.1,
            download_if_missing=True,
        )

    if not (lfw_root.is_dir() and pairs_path.is_file()):
        raise FileNotFoundError(
            f"LFW files not found in {lfw_home} after download."
        )

    return lfw_root, pairs_path


def embed_images(
    image_paths: list[str],
    lfw_root: Path,
    detect,
    embed,
    cache: dict[str, np.ndarray | None],
) -> None:
    """Embed every image not yet in the cache, reporting progress."""

    todo = [
        path
        for path in image_paths
        if path not in cache
    ]

    started = time.perf_counter()

    for index, path in enumerate(todo, start=1):
        cache[path] = embed_lfw_image(
            lfw_root / path,
            detect,
            embed,
        )

        if index % 500 == 0 or index == len(todo):
            print(
                f"  {index}/{len(todo)} photos "
                f"({time.perf_counter() - started:.0f} s)"
            )


def main() -> None:
    """Run the LFW benchmark from the command line."""

    parser = argparse.ArgumentParser(
        description="Benchmark the face pipeline on LFW.",
    )

    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME)
    parser.add_argument(
        "--minimum-images",
        type=int,
        default=DEFAULT_MINIMUM_IMAGES,
        help="Only people with at least this many photos are grouped.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)

    arguments = parser.parse_args()

    lfw_root, pairs_path = ensure_lfw_downloaded(
        arguments.data_home
    )

    detect, embed = load_face_models()
    cache: dict[str, np.ndarray | None] = {}

    # 1. Face matching on the official pairs.
    pairs = parse_lfw_pairs(
        pairs_path.read_text(
            encoding="utf-8"
        )
    )

    print(f"Face matching: {len(pairs)} pairs")

    embed_images(
        sorted(
            {pair["first"] for pair in pairs}
            | {pair["second"] for pair in pairs}
        ),
        lfw_root,
        detect,
        embed,
        cache,
    )

    similarities, failed_pairs = pair_similarities(
        pairs,
        cache,
    )

    verification = verification_metrics(
        similarities,
        np.array([pair["same"] for pair in pairs]),
        np.array([pair["fold"] for pair in pairs]),
    )
    verification["pairs_without_detected_face"] = failed_pairs

    # 2. Grouping people with enough photos.
    people = list_people_with_min_images(
        lfw_root,
        arguments.minimum_images,
    )

    image_paths = [
        path
        for paths in people.values()
        for path in paths
    ]

    print(
        f"Grouping: {len(image_paths)} photos of {len(people)} people"
    )

    embed_images(
        image_paths,
        lfw_root,
        detect,
        embed,
        cache,
    )

    detected = [
        path
        for path in image_paths
        if cache[path] is not None
    ]

    grouping = clustering_metrics(
        cluster_embeddings(
            np.stack([cache[path] for path in detected])
        ),
        [path.split("/")[0] for path in detected],
    )
    grouping["photos_without_detected_face"] = (
        len(image_paths) - len(detected)
    )
    grouping["minimum_images_per_person"] = arguments.minimum_images

    report = {
        "dataset": "LFW (funneled), official 10-fold pairs",
        "same_person_threshold": SAME_PERSON_THRESHOLD,
        "face_matching": verification,
        "grouping": grouping,
    }

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.output.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    fixed = verification["fixed_threshold"]

    print()
    print("=" * 80)
    print("LFW FACE BENCHMARK")
    print("=" * 80)
    print("Face matching (6,000 official pairs)")
    print(
        f"  At pipeline threshold {SAME_PERSON_THRESHOLD}: "
        f"accuracy {fixed['accuracy']:.1%}"
    )
    print(
        f"    false match rate      {fixed['false_match_rate']:.1%}"
        "   (different people judged the same)"
    )
    print(
        f"    false non-match rate  {fixed['false_non_match_rate']:.1%}"
        "   (same person judged different)"
    )
    print(
        "  10-fold accuracy        "
        f"{verification['ten_fold_accuracy_mean']:.2%} "
        f"± {verification['ten_fold_accuracy_std']:.2%}"
    )
    print(f"  ROC AUC                 {verification['roc_auc']:.4f}")
    print(f"  Pairs without a face    {failed_pairs}")
    print()
    print(
        f"Grouping ({grouping['faces']} faces of {grouping['people']} "
        "people)"
    )
    print(
        f"  Groups made             {grouping['groups']} "
        f"({grouping['single_face_groups']} with one face)"
    )
    print(
        f"  Pure groups             {grouping['pure_groups']}"
        f" of {grouping['groups']}"
    )
    print(
        f"  Pairwise precision      {grouping['pairwise_precision']:.1%}"
        "   (same group -> same person)"
    )
    print(
        f"  Pairwise recall         {grouping['pairwise_recall']:.1%}"
        "   (same person -> same group)"
    )
    print(
        f"  Photos without a face   {grouping['photos_without_detected_face']}"
    )
    print()
    print(f"Report: {arguments.output}")


if __name__ == "__main__":
    main()
