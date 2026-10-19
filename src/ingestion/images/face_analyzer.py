"""Find faces in photo evidence and group faces of the same person.

Uses OpenCV's YuNet face detector and SFace face recogniser, which run
offline on the CPU. Faces are grouped by similarity into person groups
(person_001, ...). A reviewer looks at each group's contact sheet and
names it in person_labels.csv; names attach to individual faces, so they
survive regrouping.

Groups are investigative leads, not identifications. Face data is
biometric: it stays in outputs/, which is kept out of git, and faces are
only compared with other faces in the same evidence.

Example:
    python -m src.ingestion.images.face_analyzer
"""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Importing photo_reader also registers the HEIC opener when available.
from src.ingestion.images.photo_describer import (
    find_record_paths,
    load_source_root,
)
from src.ingestion.images.photo_reader import (
    DEFAULT_OUTPUT_DIRECTORY as DEFAULT_RECORD_DIRECTORY,
    calculate_sha256,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "faces"
)

# Outside the repository, next to other downloaded models.
MODEL_DIRECTORY = (
    Path.home()
    / ".cache"
    / "forensic-ai-rd"
    / "models"
)

DETECTOR_MODEL = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = "face_recognition_sface_2021dec.onnx"

MODEL_URLS = {
    DETECTOR_MODEL: (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    RECOGNIZER_MODEL: (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}

DETECTION_SCORE_THRESHOLD = 0.9

# OpenCV's published cosine threshold for SFace: at or above it, two
# faces are judged to be the same person.
SAME_PERSON_THRESHOLD = 0.363

# Phone photos are shrunk before detection to keep it fast.
MAXIMUM_DETECTION_SIDE = 1600

FACE_TILE_SIZE = 112
TILES_PER_ROW = 6
MAXIMUM_TILES_PER_SHEET = 36

FACES_FILE_NAME = "faces.json"
EMBEDDINGS_FILE_NAME = "face_embeddings.npy"
LABELS_FILE_NAME = "person_labels.csv"
LATEST_LABELS_FILE_NAME = "person_labels_latest.csv"
GROUP_SHEET_DIRECTORY = "groups"


def load_face_models(
    model_directory: Path = MODEL_DIRECTORY,
    score_threshold: float = DETECTION_SCORE_THRESHOLD,
):
    """Load YuNet and SFace; return detect() and embed() functions."""

    missing = [
        name
        for name in (DETECTOR_MODEL, RECOGNIZER_MODEL)
        if not (model_directory / name).is_file()
    ]

    if missing:
        instructions = "\n".join(
            f"  {name}\n    from {MODEL_URLS[name]}"
            for name in missing
        )

        raise FileNotFoundError(
            f"Face model files missing from {model_directory}:\n"
            f"{instructions}"
        )

    import cv2

    detector = cv2.FaceDetectorYN.create(
        str(model_directory / DETECTOR_MODEL),
        "",
        (320, 320),
        score_threshold,
    )

    recognizer = cv2.FaceRecognizerSF.create(
        str(model_directory / RECOGNIZER_MODEL),
        "",
    )

    def detect(
        image_bgr: np.ndarray,
    ) -> np.ndarray:
        height, width = image_bgr.shape[:2]

        detector.setInputSize(
            (width, height)
        )

        _, faces = detector.detect(
            image_bgr
        )

        if faces is None:
            return np.zeros((0, 15), dtype=np.float32)

        return faces

    def embed(
        image_bgr: np.ndarray,
        face_row: np.ndarray,
    ) -> np.ndarray:
        aligned = recognizer.alignCrop(
            image_bgr,
            face_row,
        )

        feature = recognizer.feature(
            aligned
        ).flatten().astype(np.float32)

        return feature / np.linalg.norm(feature)

    return detect, embed


def load_oriented_image(
    file_path: Path,
    maximum_side: int = MAXIMUM_DETECTION_SIDE,
) -> Image.Image:
    """Open a photo upright, in RGB, shrunk to at most maximum_side."""

    with Image.open(file_path) as image:
        oriented = ImageOps.exif_transpose(
            image
        ).convert(
            "RGB"
        )

    oriented.thumbnail(
        (maximum_side, maximum_side),
        Image.Resampling.LANCZOS,
    )

    return oriented


def analyze_photo(
    file_path: Path,
    detect,
    embed,
    maximum_side: int = MAXIMUM_DETECTION_SIDE,
) -> list[dict[str, object]]:
    """Detect and embed every face in one photo."""

    image = load_oriented_image(
        file_path,
        maximum_side,
    )

    width, height = image.size

    # OpenCV expects blue-green-red channel order.
    image_bgr = np.ascontiguousarray(
        np.asarray(image)[:, :, ::-1]
    )

    faces = []

    for face_number, row in enumerate(
        detect(image_bgr),
        start=1,
    ):
        x, y, face_width, face_height = (
            float(value)
            for value in row[:4]
        )

        left = max(0.0, x)
        top = max(0.0, y)
        right = min(float(width), x + face_width)
        bottom = min(float(height), y + face_height)

        crop = image.crop(
            (int(left), int(top), int(right), int(bottom))
        ).resize(
            (FACE_TILE_SIZE, FACE_TILE_SIZE)
        )

        faces.append(
            {
                "face_number": face_number,
                "box": [
                    round(left / width, 5),
                    round(top / height, 5),
                    round((right - left) / width, 5),
                    round((bottom - top) / height, 5),
                ],
                "detection_score": round(float(row[14]), 4),
                "embedding": embed(image_bgr, row),
                "crop": crop,
            }
        )

    return faces


def cluster_embeddings(
    embeddings: np.ndarray,
    threshold: float = SAME_PERSON_THRESHOLD,
) -> list[str]:
    """Group faces whose embeddings are close; return a group id per face.

    Each face joins the most similar existing group if its similarity to
    the group's average face reaches the threshold, otherwise it starts
    a new group. Groups are numbered from the largest down.
    """

    centroids = []
    members = []
    assignments = []

    for embedding in embeddings:
        best_group = None
        best_similarity = threshold

        for group, centroid in enumerate(centroids):
            similarity = float(
                embedding @ centroid
            )

            if similarity >= best_similarity:
                best_group = group
                best_similarity = similarity

        if best_group is None:
            centroids.append(
                embedding.copy()
            )
            members.append([])
            best_group = len(centroids) - 1

        members[best_group].append(
            embedding
        )

        mean = np.mean(
            members[best_group],
            axis=0,
        )
        centroids[best_group] = mean / np.linalg.norm(mean)

        assignments.append(
            best_group
        )

    order = sorted(
        range(len(members)),
        key=lambda group: (
            -len(members[group]),
            assignments.index(group),
        ),
    )

    names = {
        group: f"person_{rank:03d}"
        for rank, group in enumerate(order, start=1)
    }

    return [
        names[group]
        for group in assignments
    ]


def write_group_sheet(
    crops: list[tuple[str, Image.Image]],
    output_path: Path,
) -> None:
    """Tile a group's face crops into one image for review."""

    crops = crops[:MAXIMUM_TILES_PER_SHEET]
    label_height = 16
    rows = (len(crops) + TILES_PER_ROW - 1) // TILES_PER_ROW

    sheet = Image.new(
        "RGB",
        (
            TILES_PER_ROW * FACE_TILE_SIZE,
            rows * (FACE_TILE_SIZE + label_height),
        ),
        "white",
    )

    draw = ImageDraw.Draw(
        sheet
    )

    font = ImageFont.load_default()

    for index, (caption, crop) in enumerate(crops):
        x = (index % TILES_PER_ROW) * FACE_TILE_SIZE
        y = (index // TILES_PER_ROW) * (FACE_TILE_SIZE + label_height)

        sheet.paste(
            crop,
            (x, y),
        )

        draw.text(
            (x + 2, y + FACE_TILE_SIZE + 2),
            caption[:18],
            fill="black",
            font=font,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sheet.save(
        output_path,
        "JPEG",
        quality=90,
    )


def write_label_sheet(
    groups: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Write the sheet a reviewer fills with a name per group."""

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "cluster_id",
                "label",
                "face_count",
                "photos",
                "face_ids",
            ],
        )

        writer.writeheader()

        for group in groups:
            writer.writerow(
                {
                    "cluster_id": group["cluster_id"],
                    "label": "",
                    "face_count": group["face_count"],
                    "photos": "; ".join(group["relative_paths"]),
                    "face_ids": ";".join(group["face_ids"]),
                }
            )


def load_person_labels(
    labels_path: Path,
) -> dict[str, str]:
    """Map face ids to the names a reviewer gave their groups."""

    if not labels_path.is_file():
        return {}

    raw = labels_path.read_bytes()

    try:
        text = raw.decode("utf-8-sig")

    except UnicodeDecodeError:
        text = raw.decode("cp1252")

    labels = {}

    for row in csv.DictReader(io.StringIO(text)):
        label = (row.get("label") or "").strip()

        if not label:
            continue

        for face_id in (row.get("face_ids") or "").split(";"):
            if face_id.strip():
                labels[face_id.strip()] = label

    return labels


def process_faces(
    record_directory: Path = DEFAULT_RECORD_DIRECTORY,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    source_root: Path | None = None,
    detect=None,
    embed=None,
    threshold: float = SAME_PERSON_THRESHOLD,
    maximum_side: int = MAXIMUM_DETECTION_SIDE,
) -> dict[str, object]:
    """Find, embed and group the faces in every photo record."""

    if detect is None or embed is None:
        detect, embed = load_face_models()

    if source_root is None:
        source_root = load_source_root(
            record_directory
        )

    faces = []
    embeddings = []
    crops = []
    failures = []
    photos_checked = 0
    photos_with_faces = 0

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

            photo_faces = analyze_photo(
                file_path,
                detect,
                embed,
                maximum_side,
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

        if photo_faces:
            photos_with_faces += 1

        for face in photo_faces:
            faces.append(
                {
                    "face_id": (
                        f"{record['sha256'][:12]}-"
                        f"{face['face_number']:02d}"
                    ),
                    "relative_path": relative_path,
                    "face_number": face["face_number"],
                    "box": face["box"],
                    "detection_score": face["detection_score"],
                }
            )
            embeddings.append(
                face["embedding"]
            )
            crops.append(
                face["crop"]
            )

    embedding_matrix = (
        np.stack(embeddings).astype(np.float32)
        if embeddings
        else np.zeros((0, 0), dtype=np.float32)
    )

    cluster_ids = cluster_embeddings(
        embedding_matrix,
        threshold,
    )

    for face, cluster_id in zip(faces, cluster_ids):
        face["cluster_id"] = cluster_id

    groups = []

    for cluster_id in sorted(set(cluster_ids)):
        members = [
            index
            for index, face in enumerate(faces)
            if face["cluster_id"] == cluster_id
        ]

        groups.append(
            {
                "cluster_id": cluster_id,
                "face_count": len(members),
                "photo_count": len(
                    {faces[index]["relative_path"] for index in members}
                ),
                "relative_paths": sorted(
                    {faces[index]["relative_path"] for index in members}
                ),
                "face_ids": [
                    faces[index]["face_id"]
                    for index in members
                ],
            }
        )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    group_directory = output_directory / GROUP_SHEET_DIRECTORY

    # Sheets from an earlier run may use different group numbers.
    if group_directory.is_dir():
        for old_sheet in group_directory.glob("person_*.jpg"):
            old_sheet.unlink()

    for group in groups:
        write_group_sheet(
            [
                (
                    Path(faces[index]["relative_path"]).stem,
                    crops[index],
                )
                for index, face in enumerate(faces)
                if face["cluster_id"] == group["cluster_id"]
            ],
            group_directory / f"{group['cluster_id']}.jpg",
        )

    labels_path = output_directory / LABELS_FILE_NAME

    # Never replace names a reviewer has entered.
    write_label_sheet(
        groups,
        labels_path
        if not labels_path.exists()
        else output_directory / LATEST_LABELS_FILE_NAME,
    )

    np.save(
        output_directory / EMBEDDINGS_FILE_NAME,
        embedding_matrix,
    )

    summary = {
        "photos_checked": photos_checked,
        "photos_with_faces": photos_with_faces,
        "face_count": len(faces),
        "person_groups": len(groups),
        "single_face_groups": sum(
            1
            for group in groups
            if group["face_count"] == 1
        ),
        "failed_files": len(failures),
        "failures": failures,
    }

    (output_directory / FACES_FILE_NAME).write_text(
        json.dumps(
            {
                "detector_model": DETECTOR_MODEL,
                "recognizer_model": RECOGNIZER_MODEL,
                "same_person_threshold": threshold,
                "maximum_detection_side": maximum_side,
                **summary,
                "groups": groups,
                "faces": faces,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    """Find and group faces from the command line."""

    parser = argparse.ArgumentParser(
        description="Find faces in photos and group them by person.",
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--model-directory",
        type=Path,
        default=MODEL_DIRECTORY,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SAME_PERSON_THRESHOLD,
        help="Similarity needed to put two faces in one group.",
    )

    arguments = parser.parse_args()

    detect, embed = load_face_models(
        arguments.model_directory
    )

    summary = process_faces(
        record_directory=arguments.record_directory,
        output_directory=arguments.output_directory,
        source_root=arguments.source_root,
        detect=detect,
        embed=embed,
        threshold=arguments.threshold,
    )

    print()
    print("=" * 80)
    print("FACE SUMMARY")
    print("=" * 80)
    print(f"Photos checked:       {summary['photos_checked']}")
    print(f"Photos with faces:    {summary['photos_with_faces']}")
    print(f"Faces found:          {summary['face_count']}")
    print(f"Person groups:        {summary['person_groups']}")
    print(f"  of which one face:  {summary['single_face_groups']}")
    print(f"Failed files:         {summary['failed_files']}")
    print()
    print(
        "Review: open the sheets in "
        f"{arguments.output_directory / GROUP_SHEET_DIRECTORY}, then "
        f"name each group in {arguments.output_directory / LABELS_FILE_NAME}."
    )


if __name__ == "__main__":
    main()
