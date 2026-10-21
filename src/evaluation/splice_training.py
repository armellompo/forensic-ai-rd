"""Train the splice model on splices made from COCO photos.

Training photos are COCO validation photos that are NOT in the 300-photo
benchmark sample, so the splice benchmark stays a fair test. A separate
set of photos is held back to check the model during training (the
validation set); the best epoch on it is kept.

Each training splice gets a random history, so the model cannot rely
on one setting: the donor is used as it is or first saved at JPEG
quality 50-95, and the result is saved at quality 70-100. From each
splice the model sees 64 x 64 pieces that straddle the pasted edge
(label 1), and pieces from the untouched photo saved the same way or
from away from the paste (label 0).

Steps:
    python -m src.evaluation.splice_training download   # extra COCO photos
    python -m src.evaluation.splice_training patches    # training pieces
    python -m src.evaluation.splice_training train      # the model
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from src.evaluation.coco_benchmark import (
    ANNOTATIONS_FILE,
    DEFAULT_DIRECTORY as COCO_DIRECTORY,
    DEFAULT_SEED,
    SAMPLE_FILE,
    download_file,
)
from src.evaluation.copy_move_benchmark import (
    choose_object,
    polygon_mask,
)
from src.evaluation.face_benchmark import (
    roc_auc,
)
from src.evaluation.splice_benchmark import (
    jpeg_round_trip,
    make_splice,
)
from src.ingestion.images.splice_model import (
    PATCH_SIZE,
    build_model,
    predict_patches,
    as_input,
    save_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "splice_training"
)

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "splice_cnn.pt"
)

PHOTOS_FILE = "photos.json"
LOG_FILE = "training_log.json"
IMAGES_DIRECTORY = "images"

TRAIN_PHOTOS = 1800
VALIDATION_PHOTOS = 200

POSITIVES_PER_PHOTO = 8
NEGATIVES_PER_PHOTO = 8

# A positive piece holds between a quarter and three quarters pasted pixels.
POSITIVE_SHARE = (0.25, 0.75)

DONOR_QUALITIES = (50, 95)
FINAL_QUALITIES = (70, 100)

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3


def choose_photos(
    annotations: dict[str, object],
    excluded_ids: set[int],
    rng: random.Random,
    train_count: int = TRAIN_PHOTOS,
    validation_count: int = VALIDATION_PHOTOS,
) -> dict[str, list[dict[str, object]]]:
    """Photos with one usable object each, split into train and validation."""

    by_image = {}

    for item in annotations["annotations"]:
        by_image.setdefault(
            item["image_id"],
            [],
        ).append(item)

    usable = []

    for image in sorted(annotations["images"], key=lambda image: image["id"]):
        if image["id"] in excluded_ids:
            continue

        chosen = choose_object(
            by_image.get(image["id"], []),
            image["width"],
            image["height"],
            rng,
        )

        if chosen is not None:
            usable.append(
                {
                    "image_id": image["id"],
                    "file_name": image["file_name"],
                    "coco_url": image["coco_url"],
                    "object": chosen,
                }
            )

    rng.shuffle(usable)

    return {
        "train": usable[:train_count],
        "validation": usable[train_count : train_count + validation_count],
    }


def download(
    coco_directory: Path = COCO_DIRECTORY,
    directory: Path = DEFAULT_DIRECTORY,
    seed: int = DEFAULT_SEED,
    train_count: int = TRAIN_PHOTOS,
    validation_count: int = VALIDATION_PHOTOS,
    fetch=download_file,
) -> dict[str, list[dict[str, object]]]:
    """Choose and download the training photos (skips ones already here)."""

    sample = json.loads(
        (coco_directory / SAMPLE_FILE).read_text(
            encoding="utf-8"
        )
    )

    annotations = json.loads(
        (coco_directory / ANNOTATIONS_FILE).read_text(
            encoding="utf-8"
        )
    )

    plan = choose_photos(
        annotations,
        {item["image_id"] for item in sample["images"]},
        random.Random(seed),
        train_count,
        validation_count,
    )

    photos = plan["train"] + plan["validation"]

    for index, photo in enumerate(photos, start=1):
        path = directory / IMAGES_DIRECTORY / photo["file_name"]

        if not path.is_file():
            fetch(
                photo["coco_url"],
                path,
            )

        if index % 100 == 0 or index == len(photos):
            print(f"  {index}/{len(photos)} photos")

    directory.mkdir(parents=True, exist_ok=True)

    (directory / PHOTOS_FILE).write_text(
        json.dumps(
            plan,
            indent=2,
        ),
        encoding="utf-8",
    )

    return plan


def window_shares(
    mask: np.ndarray,
) -> np.ndarray:
    """Share of pasted pixels in the 64 x 64 window at every top-left corner."""

    total = cv2.integral(
        mask.astype(np.uint8)
    ).astype(np.int64)

    size = PATCH_SIZE

    sums = (
        total[size:, size:]
        - total[:-size, size:]
        - total[size:, :-size]
        + total[:-size, :-size]
    )

    return sums / (size * size)


def cut(
    pixels: np.ndarray,
    corners: list[tuple[int, int]],
) -> np.ndarray:
    """64 x 64 pieces at the given (row, column) top-left corners."""

    if not corners:
        return np.zeros((0, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)

    return np.stack(
        [
            pixels[row : row + PATCH_SIZE, column : column + PATCH_SIZE]
            for row, column in corners
        ]
    )


def make_patches(
    host: Image.Image,
    donor: Image.Image,
    donor_object: dict[str, object],
    rng: random.Random,
    positives: int = POSITIVES_PER_PHOTO,
    negatives: int = NEGATIVES_PER_PHOTO,
) -> dict[str, object] | None:
    """Splice one donor object into the host and cut labelled pieces.

    Returns None when the object does not fit or gives no piece that
    straddles its edge.
    """

    donor_mask = polygon_mask(
        donor_object["segmentation"],
        donor.size,
    )

    box = donor_mask.getbbox()

    if box is None:
        return None

    if rng.random() < 0.5:
        donor = jpeg_round_trip(
            donor,
            rng.randint(*DONOR_QUALITIES),
        )

    splice = make_splice(
        host,
        donor.crop(box),
        donor_mask.crop(box),
        rng,
    )

    if splice is None:
        return None

    spliced, mask, _ = splice

    quality = rng.randint(*FINAL_QUALITIES)

    spliced_pixels = np.asarray(
        jpeg_round_trip(spliced, quality).convert("L")
    )
    authentic_pixels = np.asarray(
        jpeg_round_trip(host, quality).convert("L")
    )

    shares = window_shares(
        np.asarray(mask) > 0
    )

    low, high = POSITIVE_SHARE

    straddling = np.argwhere(
        (shares >= low) & (shares <= high)
    )
    clear = np.argwhere(
        shares == 0
    )

    if len(straddling) == 0:
        return None

    positive_corners = [
        tuple(straddling[index])
        for index in rng.sample(range(len(straddling)), min(positives, len(straddling)))
    ]

    rows, columns = shares.shape

    # Half the negatives from the untouched photo, half from away from
    # the paste in the spliced one.
    authentic_corners = [
        (rng.randrange(rows), rng.randrange(columns))
        for _ in range(negatives - negatives // 2)
    ]

    clear_corners = [
        tuple(clear[index])
        for index in rng.sample(range(len(clear)), min(negatives // 2, len(clear)))
    ]

    return {
        "positive": cut(spliced_pixels, positive_corners),
        "negative": np.concatenate(
            [
                cut(authentic_pixels, authentic_corners),
                cut(spliced_pixels, clear_corners),
            ]
        ),
        "positive_shares": [
            float(shares[row, column])
            for row, column in positive_corners
        ],
        "quality": quality,
    }


def build_patches(
    directory: Path = DEFAULT_DIRECTORY,
    seed: int = DEFAULT_SEED,
    positives: int = POSITIVES_PER_PHOTO,
    negatives: int = NEGATIVES_PER_PHOTO,
) -> dict[str, dict[str, int]]:
    """Cut labelled pieces for both splits and save them as .npz files."""

    plan = json.loads(
        (directory / PHOTOS_FILE).read_text(
            encoding="utf-8"
        )
    )

    counts = {}

    for offset, split in enumerate(("train", "validation")):
        rng = random.Random(seed + offset)
        photos = plan[split]

        pieces = []
        labels = []
        skipped = 0

        def open_photo(
            photo: dict[str, object],
        ) -> Image.Image:
            with Image.open(
                directory / IMAGES_DIRECTORY / photo["file_name"]
            ) as opened:
                return opened.convert("RGB")

        for index, photo in enumerate(photos, start=1):
            others = [
                other
                for other in photos
                if other["image_id"] != photo["image_id"]
            ]

            if not others:
                skipped += 1
                continue

            donor = rng.choice(others)

            made = make_patches(
                open_photo(photo),
                open_photo(donor),
                donor["object"],
                rng,
                positives,
                negatives,
            )

            if made is None:
                skipped += 1
                continue

            pieces.extend([made["positive"], made["negative"]])
            labels.extend(
                [
                    np.ones(len(made["positive"]), dtype=np.uint8),
                    np.zeros(len(made["negative"]), dtype=np.uint8),
                ]
            )

            if index % 200 == 0:
                print(f"  {split}: {index}/{len(photos)} photos")

        x = (
            np.concatenate(pieces)
            if pieces
            else np.zeros((0, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        )
        y = (
            np.concatenate(labels)
            if labels
            else np.zeros(0, dtype=np.uint8)
        )

        np.savez(
            directory / f"patches_{split}.npz",
            x=x,
            y=y,
        )

        counts[split] = {
            "photos": len(photos) - skipped,
            "skipped": skipped,
            "patches": int(len(y)),
            "positive": int(y.sum()),
        }

    return counts


def evaluate(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Loss, AUC and accuracy (at probability 0.5) on held-back pieces."""

    probabilities = predict_patches(
        model,
        x,
    ).astype(np.float64)

    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    truth = y.astype(bool)

    return {
        "loss": float(
            -np.mean(truth * np.log(clipped) + (~truth) * np.log(1 - clipped))
        ),
        "auc": roc_auc(probabilities, truth),
        "accuracy": float(np.mean((probabilities >= 0.5) == truth)),
    }


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    seed: int = 0,
    log=print,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Train with Adam on cross-entropy; keep the best epoch by validation AUC."""

    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)

    model = build_model()

    optimiser = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    loss_function = nn.BCEWithLogitsLoss()

    history = []
    best_auc = -1.0
    best_state = None

    batches = max(1, int(np.ceil(len(train_y) / batch_size)))

    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        order = order_rng.permutation(len(train_y))
        total_loss = 0.0

        for batch in range(batches):
            chosen = order[batch * batch_size : (batch + 1) * batch_size]

            optimiser.zero_grad()

            loss = loss_function(
                model(as_input(train_x[chosen])).squeeze(1),
                torch.from_numpy(train_y[chosen].astype(np.float32)),
            )

            loss.backward()
            optimiser.step()

            total_loss += loss.item() * len(chosen)

            if (batch + 1) % 50 == 0:
                elapsed = time.perf_counter() - started
                left = elapsed / (batch + 1) * (batches - batch - 1)

                log(
                    f"  epoch {epoch} batch {batch + 1}/{batches}  "
                    f"loss {total_loss / ((batch + 1) * batch_size):.4f}  "
                    f"about {left / 60:.1f} min left in this epoch"
                )

        measures = evaluate(
            model,
            validation_x,
            validation_y,
        )

        record = {
            "epoch": epoch,
            "train_loss": round(total_loss / len(train_y), 5),
            "validation_loss": round(measures["loss"], 5),
            "validation_auc": round(measures["auc"], 5),
            "validation_accuracy": round(measures["accuracy"], 5),
            "seconds": round(time.perf_counter() - started, 1),
        }

        history.append(record)

        log(
            f"Epoch {epoch}/{epochs}: train loss {record['train_loss']:.4f}, "
            f"validation loss {record['validation_loss']:.4f}, "
            f"AUC {record['validation_auc']:.3f}, "
            f"accuracy {record['validation_accuracy']:.1%} "
            f"({record['seconds']:.0f} s)"
        )

        if measures["auc"] > best_auc:
            best_auc = measures["auc"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    return model, history


def train(
    directory: Path = DEFAULT_DIRECTORY,
    model_path: Path = DEFAULT_MODEL_PATH,
    epochs: int = EPOCHS,
    limit: int | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Train on the saved pieces, then save the best model and its log."""

    train_data = np.load(directory / "patches_train.npz")
    validation_data = np.load(directory / "patches_validation.npz")

    train_x, train_y = train_data["x"], train_data["y"]
    validation_x, validation_y = validation_data["x"], validation_data["y"]

    if limit is not None and limit < len(train_y):
        chosen = np.random.default_rng(seed).choice(
            len(train_y),
            limit,
            replace=False,
        )

        train_x, train_y = train_x[chosen], train_y[chosen]

    print(
        f"Training on {len(train_y)} pieces ({int(train_y.sum())} pasted), "
        f"checking on {len(validation_y)}; {torch.get_num_threads()} CPU threads"
    )

    model, history = train_model(
        train_x,
        train_y,
        validation_x,
        validation_y,
        epochs=epochs,
        seed=seed,
    )

    best = max(history, key=lambda record: record["validation_auc"])

    info = {
        "trained_pieces": int(len(train_y)),
        "validation_pieces": int(len(validation_y)),
        "epochs": epochs,
        "best_epoch": best["epoch"],
        "validation_auc": best["validation_auc"],
        "seed": seed,
        "limit": limit,
    }

    save_model(
        model,
        model_path,
        info,
    )

    log = {
        **info,
        "history": history,
        "model_path": str(model_path),
    }

    (directory / LOG_FILE).write_text(
        json.dumps(
            log,
            indent=2,
        ),
        encoding="utf-8",
    )

    return log


def main() -> None:
    """Download photos, cut pieces or train the model from the command line."""

    parser = argparse.ArgumentParser(
        description="Train the splice model on COCO splices.",
    )

    parser.add_argument("step", choices=["download", "patches", "train"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--coco-directory", type=Path, default=COCO_DIRECTORY)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="train on only this many pieces (for a timing trial)",
    )

    arguments = parser.parse_args()

    if arguments.step == "download":
        plan = download(
            arguments.coco_directory,
            arguments.directory,
            arguments.seed,
        )

        print()
        print(f"Training photos:   {len(plan['train'])}")
        print(f"Validation photos: {len(plan['validation'])}")

        return

    if arguments.step == "patches":
        counts = build_patches(
            arguments.directory,
            arguments.seed,
        )

        print()

        for split, count in counts.items():
            print(
                f"{split}: {count['patches']} pieces ({count['positive']} pasted) "
                f"from {count['photos']} photos, {count['skipped']} skipped"
            )

        return

    log = train(
        arguments.directory,
        arguments.model_path,
        arguments.epochs,
        arguments.limit,
    )

    print()
    print(
        f"Best epoch {log['best_epoch']}: validation AUC {log['validation_auc']:.3f}"
    )
    print(f"Model: {log['model_path']}")


if __name__ == "__main__":
    main()
