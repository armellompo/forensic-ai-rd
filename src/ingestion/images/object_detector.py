"""Detect objects in photo evidence with YOLOX.

YOLOX-S from OpenCV's model collection (Apache 2.0) finds and labels
the 80 COCO object types, background objects included, in a fraction of
a second per photo on the CPU. It complements the vision model, whose
descriptions focus on the main subject and often skip background
objects such as backpacks or knives.

Every detection is stored with its confidence score, so search can pick
the trade-off between finding more and being right more often.

Example:
    python -m src.ingestion.images.object_detector
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.ingestion.images.face_analyzer import (
    MODEL_DIRECTORY,
)
from src.ingestion.images.photo_describer import (
    find_record_paths,
    load_source_root,
)
from src.ingestion.images.photo_reader import (
    DEFAULT_OUTPUT_DIRECTORY as DEFAULT_RECORD_DIRECTORY,
    calculate_sha256,
)


MODEL_FILE = "object_detection_yolox_2022nov.onnx"

MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "object_detection_yolox/object_detection_yolox_2022nov.onnx"
)

INPUT_SIZE = 640
STRIDES = (8, 16, 32)
PADDING_VALUE = 114

# Detections at or above this are stored; search picks its own cut-off.
MINIMUM_STORED_SCORE = 0.1

# OpenCV's demo default; used for summaries and as the search default.
DEFAULT_SEARCH_SCORE = 0.35

NMS_THRESHOLD = 0.5

# The COCO benchmark's colour check found this model expects BGR input
# (BGR agreed with COCO's labels more often than RGB).
DEFAULT_CHANNEL_ORDER = "bgr"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def build_anchor_grid() -> tuple[np.ndarray, np.ndarray]:
    """Grid cell coordinates and stride for every YOLOX output row."""

    grids = []
    strides = []

    for stride in STRIDES:
        size = INPUT_SIZE // stride

        x_values, y_values = np.meshgrid(
            np.arange(size),
            np.arange(size),
        )

        grids.append(
            np.stack(
                (x_values, y_values),
                axis=2,
            ).reshape(-1, 2)
        )

        strides.append(
            np.full(
                (size * size, 1),
                stride,
            )
        )

    return (
        np.concatenate(grids).astype(np.float32),
        np.concatenate(strides).astype(np.float32),
    )


ANCHOR_GRID, ANCHOR_STRIDES = build_anchor_grid()


def letterbox(
    image: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit a photo into the 640x640 input, padding the rest with grey."""

    height, width = image.shape[:2]

    ratio = min(
        INPUT_SIZE / height,
        INPUT_SIZE / width,
    )

    resized = np.asarray(
        Image.fromarray(image).resize(
            (int(width * ratio), int(height * ratio)),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.float32,
    )

    padded = np.full(
        (INPUT_SIZE, INPUT_SIZE, 3),
        PADDING_VALUE,
        dtype=np.float32,
    )

    padded[: resized.shape[0], : resized.shape[1]] = resized

    return padded, ratio


def box_overlap(
    box: np.ndarray,
    others: np.ndarray,
) -> np.ndarray:
    """Intersection over union of one x0,y0,x1,y1 box with several."""

    left = np.maximum(box[0], others[:, 0])
    top = np.maximum(box[1], others[:, 1])
    right = np.minimum(box[2], others[:, 2])
    bottom = np.minimum(box[3], others[:, 3])

    intersection = (
        np.clip(right - left, 0, None)
        * np.clip(bottom - top, 0, None)
    )

    area = (box[2] - box[0]) * (box[3] - box[1])
    other_areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])

    return intersection / np.maximum(
        area + other_areas - intersection,
        1e-9,
    )


def suppress_duplicates(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float = NMS_THRESHOLD,
) -> list[int]:
    """Keep the best box among overlapping boxes of the same label."""

    keep = []

    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        indices = indices[np.argsort(-scores[indices])]

        while indices.size:
            best = indices[0]
            keep.append(int(best))

            if indices.size == 1:
                break

            overlaps = box_overlap(
                boxes[best],
                boxes[indices[1:]],
            )

            indices = indices[1:][overlaps < threshold]

    return sorted(
        keep,
        key=lambda index: -scores[index],
    )


def decode_yolox_output(
    output: np.ndarray,
    ratio: float,
    image_width: int,
    image_height: int,
    minimum_score: float = MINIMUM_STORED_SCORE,
) -> list[dict[str, object]]:
    """Turn YOLOX's raw output rows into labelled boxes on the photo."""

    output = np.asarray(
        output,
        dtype=np.float32,
    ).reshape(-1, 5 + len(COCO_CLASSES))

    centres = (output[:, 0:2] + ANCHOR_GRID) * ANCHOR_STRIDES
    sizes = np.exp(output[:, 2:4]) * ANCHOR_STRIDES

    class_scores = output[:, 4:5] * output[:, 5:]
    labels = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(labels)), labels]

    candidates = np.where(scores >= minimum_score)[0]

    if candidates.size == 0:
        return []

    boxes = np.concatenate(
        [
            centres[candidates] - sizes[candidates] / 2,
            centres[candidates] + sizes[candidates] / 2,
        ],
        axis=1,
    ) / ratio

    kept = suppress_duplicates(
        boxes,
        scores[candidates],
        labels[candidates],
    )

    detections = []

    for index in kept:
        left, top, right, bottom = boxes[index]

        left = float(np.clip(left, 0, image_width))
        right = float(np.clip(right, 0, image_width))
        top = float(np.clip(top, 0, image_height))
        bottom = float(np.clip(bottom, 0, image_height))

        detections.append(
            {
                "label": COCO_CLASSES[int(labels[candidates][index])],
                "score": round(float(scores[candidates][index]), 4),
                "box": [
                    round(left / image_width, 5),
                    round(top / image_height, 5),
                    round((right - left) / image_width, 5),
                    round((bottom - top) / image_height, 5),
                ],
            }
        )

    return detections


def load_object_detector(
    model_directory: Path = MODEL_DIRECTORY,
):
    """Load YOLOX with OpenCV; return forward(blob) -> raw output."""

    model_path = model_directory / MODEL_FILE

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Object detection model missing from {model_directory}:\n"
            f"  {MODEL_FILE}\n    from {MODEL_URL}"
        )

    import cv2

    network = cv2.dnn.readNet(
        str(model_path)
    )

    def forward(
        blob: np.ndarray,
    ) -> np.ndarray:
        network.setInput(
            blob
        )

        return network.forward(
            network.getUnconnectedOutLayersNames()
        )[0]

    return forward


def analyze_photo_objects(
    file_path: Path,
    forward,
    channel_order: str = DEFAULT_CHANNEL_ORDER,
    minimum_score: float = MINIMUM_STORED_SCORE,
) -> list[dict[str, object]]:
    """Detect objects in one photo, upright as it is displayed."""

    with Image.open(file_path) as image:
        rgb = np.asarray(
            ImageOps.exif_transpose(image).convert("RGB")
        )

    height, width = rgb.shape[:2]

    pixels = (
        rgb[:, :, ::-1]
        if channel_order == "bgr"
        else rgb
    )

    padded, ratio = letterbox(
        np.ascontiguousarray(pixels)
    )

    blob = padded.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

    return decode_yolox_output(
        forward(blob),
        ratio,
        width,
        height,
        minimum_score,
    )


def process_object_detections(
    record_directory: Path = DEFAULT_RECORD_DIRECTORY,
    source_root: Path | None = None,
    forward=None,
    channel_order: str = DEFAULT_CHANNEL_ORDER,
    minimum_score: float = MINIMUM_STORED_SCORE,
) -> dict[str, object]:
    """Add object detections to every photo record."""

    if forward is None:
        forward = load_object_detector()

    if source_root is None:
        source_root = load_source_root(
            record_directory
        )

    photos_checked = 0
    photos_with_detections = 0
    label_counts = Counter()
    failures = []

    for record_path in find_record_paths(
        record_directory
    ):
        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        if not (
            isinstance(record.get("sha256"), str)
            and isinstance(record.get("relative_path"), str)
        ):
            continue

        photos_checked += 1
        relative_path = record["relative_path"]

        try:
            file_path = source_root / relative_path

            if calculate_sha256(file_path) != record["sha256"]:
                raise ValueError(
                    "Photo has changed since metadata extraction: "
                    f"{relative_path}"
                )

            detections = analyze_photo_objects(
                file_path,
                forward,
                channel_order,
                minimum_score,
            )

        except (ValueError, OSError) as error:
            failures.append(
                {
                    "relative_path": relative_path,
                    "error": str(error),
                }
            )

            print(
                f"FAILED: {relative_path}: {error}"
            )

            continue

        # Re-read so fields another stage saved meanwhile are kept.
        current = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        current["object_detections"] = {
            "model": MODEL_FILE,
            "channel_order": channel_order,
            "minimum_stored_score": minimum_score,
            "detections": detections,
        }

        record_path.write_text(
            json.dumps(
                current,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        confident = {
            detection["label"]
            for detection in detections
            if detection["score"] >= DEFAULT_SEARCH_SCORE
        }

        if confident:
            photos_with_detections += 1
            label_counts.update(
                confident
            )

        if photos_checked % 50 == 0:
            print(f"  {photos_checked} photos")

    return {
        "photos_checked": photos_checked,
        "photos_with_detections": photos_with_detections,
        "search_score": DEFAULT_SEARCH_SCORE,
        "label_counts": dict(
            label_counts.most_common()
        ),
        "failed_files": len(failures),
        "failures": failures,
    }


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print the detection summary."""

    print()
    print("=" * 80)
    print("OBJECT DETECTION SUMMARY")
    print("=" * 80)
    print(f"Photos checked:            {summary['photos_checked']}")
    print(
        "Photos with objects:       "
        f"{summary['photos_with_detections']} "
        f"(score >= {summary['search_score']})"
    )
    print(f"Failed files:              {summary['failed_files']}")
    print()
    print("Photos per object type:")

    for label, count in list(summary["label_counts"].items())[:20]:
        print(f"  {label}: {count}")


def main() -> None:
    """Detect objects in photo records from the command line."""

    parser = argparse.ArgumentParser(
        description="Detect objects in photos with YOLOX.",
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--model-directory", type=Path, default=MODEL_DIRECTORY)
    parser.add_argument(
        "--channel-order",
        choices=["rgb", "bgr"],
        default=DEFAULT_CHANNEL_ORDER,
    )

    arguments = parser.parse_args()

    print_summary(
        process_object_detections(
            record_directory=arguments.record_directory,
            source_root=arguments.source_root,
            forward=load_object_detector(
                arguments.model_directory
            ),
            channel_order=arguments.channel_order,
        )
    )


if __name__ == "__main__":
    main()
