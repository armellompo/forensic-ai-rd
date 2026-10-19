"""Search described photos by meaning, time, place and objects.

Builds a semantic index over the Stage 2 photo descriptions, using the
same local model as document search, and answers questions such as
"dog with a cat" or "person holding a phone", optionally filtered by
capture date, GPS, required objects and number of people.

Descriptions are model output. Every result says so, and anything that
matters must be checked against the photo itself.

Examples:
    python -m src.search.photo_search --build
    python -m src.search.photo_search --query "dog with a cat"
    python -m src.search.photo_search --object dog --object cat
    python -m src.search.photo_search --query "car" --from-date 2023-01-01 --with-gps
"""

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RECORD_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "source_images"
)

DEFAULT_INDEX_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "search"
    / "photo_semantic"
)

DEFAULT_FACES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "faces"
    / "faces.json"
)

DEFAULT_LABELS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "faces"
    / "person_labels.csv"
)

# Same model as document search, so both behave alike.
DEFAULT_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_RESULT_LIMIT = 10


def build_photo_text(
    record: dict[str, object],
) -> str | None:
    """Return the text to index for a described photo, or None."""

    description = record.get(
        "visual_description"
    )

    if not isinstance(description, dict):
        return None

    parts = [
        str(description.get("description") or "").strip(),
    ]

    objects = description.get(
        "objects"
    ) or []

    if objects:
        parts.append(
            "Objects: " + ", ".join(objects)
        )

    if description.get("visible_text"):
        parts.append(
            f"Visible text: {description['visible_text']}"
        )

    if description.get("setting"):
        parts.append(
            f"Setting: {description['setting']}"
        )

    return "\n".join(
        part
        for part in parts
        if part
    ) or None


def usable_gps(
    gps: object,
) -> dict[str, object] | None:
    """Return GPS only if latitude and longitude are real numbers.

    Older Stage 1 records can hold NaN for cameras that had no fix.
    """

    if not isinstance(gps, dict):
        return None

    for key in ("latitude", "longitude"):
        value = gps.get(key)

        if not (
            isinstance(value, (int, float))
            and math.isfinite(value)
        ):
            return None

    return gps


def load_described_photos(
    record_directory: Path = DEFAULT_RECORD_DIRECTORY,
) -> list[dict[str, object]]:
    """Load every photo record that has a model description."""

    photos = []

    for record_path in sorted(
        record_directory.rglob("*.json")
    ):
        try:
            record = json.loads(
                record_path.read_text(
                    encoding="utf-8"
                )
            )

        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(record, dict):
            continue

        text = build_photo_text(
            record
        )

        if text is None:
            continue

        exif = record.get("exif") or {}
        description = record["visual_description"]

        photos.append(
            {
                "relative_path": record.get("relative_path"),
                "file_name": record.get("file_name"),
                "sha256": record.get("sha256"),
                "capture_time": exif.get("capture_time"),
                "gps": usable_gps(
                    exif.get("gps")
                ),
                "camera_model": exif.get("camera_model"),
                "description": description.get("description"),
                "objects": description.get("objects") or [],
                "visible_text": description.get("visible_text") or "",
                "setting": description.get("setting"),
                "people_count": description.get("people_count"),
                "description_model": description.get("model"),
                "text": text,
            }
        )

    return photos


def build_photo_index(
    photos: list[dict[str, object]],
    encode,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Embed every photo's text; encode returns normalised vectors."""

    if not photos:
        return np.zeros((0, 0), dtype=np.float32), []

    embeddings = np.asarray(
        encode(
            [
                photo["text"]
                for photo in photos
            ]
        ),
        dtype=np.float32,
    )

    return embeddings, photos


def save_photo_index(
    index_directory: Path,
    embeddings: np.ndarray,
    metadata: list[dict[str, object]],
    model_name: str = DEFAULT_MODEL_NAME,
) -> None:
    """Save the photo index next to the document index."""

    index_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        index_directory / "embeddings.npy",
        embeddings,
    )

    (index_directory / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "photo_count": len(metadata),
                "photos": metadata,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def load_photo_index(
    index_directory: Path = DEFAULT_INDEX_DIRECTORY,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Load a saved photo index."""

    if not (index_directory / "metadata.json").is_file():
        raise FileNotFoundError(
            f"No photo index in {index_directory}. "
            "Build it with: python -m src.search.photo_search --build"
        )

    embeddings = np.load(
        index_directory / "embeddings.npy"
    )

    metadata = json.loads(
        (index_directory / "metadata.json").read_text(
            encoding="utf-8"
        )
    )["photos"]

    return embeddings, metadata


def attach_faces(
    metadata: list[dict[str, object]],
    faces_document: dict[str, object] | None,
    labels: dict[str, str],
) -> list[dict[str, object]]:
    """Add face counts and person names (or group ids) to each photo.

    Done at search time, so renaming a group needs no index rebuild.
    Without face data, face_count is None (unknown), not 0.
    """

    faces_by_photo: dict[str, list[dict]] = {}

    for face in (faces_document or {}).get("faces", []):
        faces_by_photo.setdefault(
            face["relative_path"],
            [],
        ).append(
            face
        )

    enriched = []

    for photo in metadata:
        photo_faces = faces_by_photo.get(
            photo["relative_path"],
            [],
        )

        enriched.append(
            {
                **photo,
                "face_count": (
                    len(photo_faces)
                    if faces_document is not None
                    else None
                ),
                "persons": sorted(
                    {
                        labels.get(
                            face["face_id"],
                            face["cluster_id"],
                        )
                        for face in photo_faces
                    }
                ),
            }
        )

    return enriched


def build_term_pattern(
    term: str,
) -> re.Pattern:
    """Match a term as a whole word, allowing simple plurals."""

    term = term.strip().lower()
    candidates = {term}

    if term.endswith("s") and len(term) > 3:
        candidates.add(term[:-1])

    if term.endswith("es") and len(term) > 4:
        candidates.add(term[:-2])

    alternatives = "|".join(
        re.escape(candidate)
        for candidate in sorted(
            candidates,
            key=len,
            reverse=True,
        )
    )

    return re.compile(
        rf"\b(?:{alternatives})(?:s|es)?\b"
    )


def matches_filters(
    photo: dict[str, object],
    start_date: str | None = None,
    end_date: str | None = None,
    require_gps: bool = False,
    required_objects: list[str] | tuple[str, ...] = (),
    minimum_people: int | None = None,
    required_persons: list[str] | tuple[str, ...] = (),
    minimum_faces: int | None = None,
) -> bool:
    """Return whether a photo passes every requested filter."""

    if minimum_faces is not None:
        face_count = photo.get("face_count")

        if face_count is None or face_count < minimum_faces:
            return False

    if required_persons:
        persons = {
            person.lower()
            for person in photo.get("persons") or []
        }

        if not all(
            person.strip().lower() in persons
            for person in required_persons
        ):
            return False

    capture_date = (
        str(photo["capture_time"])[:10]
        if photo.get("capture_time")
        else None
    )

    if start_date or end_date:
        if capture_date is None:
            return False

        if start_date and capture_date < start_date:
            return False

        if end_date and capture_date > end_date:
            return False

    if require_gps and not photo.get("gps"):
        return False

    if minimum_people is not None:
        people_count = photo.get("people_count")

        if people_count is None or people_count < minimum_people:
            return False

    if required_objects:
        searchable = " ".join(
            [
                *photo.get("objects", []),
                str(photo.get("description") or ""),
            ]
        ).lower()

        for term in required_objects:
            if not build_term_pattern(term).search(searchable):
                return False

    return True


def search_photos(
    query: str,
    embeddings: np.ndarray,
    metadata: list[dict[str, object]],
    encode,
    limit: int = DEFAULT_RESULT_LIMIT,
    **filters,
) -> list[dict[str, object]]:
    """Rank photos by meaning (if a query is given) after filtering.

    Without a query, matching photos are listed by capture time.
    """

    candidates = [
        index
        for index, photo in enumerate(metadata)
        if matches_filters(
            photo,
            **filters,
        )
    ]

    scores = {}

    if query.strip() and candidates:
        query_vector = np.asarray(
            encode([query]),
            dtype=np.float32,
        )[0]

        similarities = embeddings[candidates] @ query_vector

        scores = {
            index: float(score)
            for index, score in zip(
                candidates,
                similarities,
            )
        }

        candidates.sort(
            key=lambda index: scores[index],
            reverse=True,
        )

    else:
        candidates.sort(
            key=lambda index: (
                metadata[index].get("capture_time") is None,
                str(metadata[index].get("capture_time") or ""),
            )
        )

    results = []

    for rank, index in enumerate(
        candidates[:limit],
        start=1,
    ):
        photo = metadata[index]

        results.append(
            {
                "rank": rank,
                "score": scores.get(index),
                "relative_path": photo["relative_path"],
                "file_name": photo["file_name"],
                "capture_time": photo["capture_time"],
                "gps": photo["gps"],
                "camera_model": photo["camera_model"],
                "description": photo["description"],
                "objects": photo["objects"],
                "visible_text": photo["visible_text"],
                "people_count": photo["people_count"],
                "face_count": photo.get("face_count"),
                "persons": photo.get("persons") or [],
                "model_generated_description": True,
                "description_model": photo["description_model"],
            }
        )

    return results


def load_encoder(
    model_name: str = DEFAULT_MODEL_NAME,
):
    """Load the local sentence-embedding model and return encode()."""

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_name
    )

    def encode(
        texts,
    ):
        return model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    return encode


def print_results(
    results: list[dict[str, object]],
) -> None:
    """Print search results for review."""

    if not results:
        print("No matching photos.")
        return

    for result in results:
        score = (
            f"  score {result['score']:.3f}"
            if result["score"] is not None
            else ""
        )

        gps = result["gps"]
        place = (
            f"{gps['latitude']}, {gps['longitude']}"
            if gps
            else "no GPS"
        )

        print(
            f"{result['rank']}. {result['relative_path']}{score}"
        )
        print(
            f"   Taken: {result['capture_time'] or 'unknown'}"
            f"   Place: {place}"
            f"   Camera: {result['camera_model'] or 'unknown'}"
        )
        print(
            f"   Description: {result['description']}"
        )

        if result["objects"]:
            print(
                f"   Objects: {', '.join(result['objects'])}"
            )

        if result["face_count"]:
            print(
                f"   Faces: {result['face_count']} "
                f"({', '.join(result['persons'])})"
            )

        print()

    print(
        "Descriptions are written by a vision model, and person groups "
        "by face matching. Check anything important against the photo."
    )


def main() -> None:
    """Build the photo index or search it from the command line."""

    # Only use models already on this computer.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="Search described photos.",
    )

    parser.add_argument("--build", action="store_true")
    parser.add_argument("--query", default="")
    parser.add_argument(
        "--object",
        dest="objects",
        action="append",
        default=[],
        help="Object that must appear; repeat for several.",
    )
    parser.add_argument("--from-date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--to-date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--with-gps", action="store_true")
    parser.add_argument("--min-people", type=int, default=None)
    parser.add_argument(
        "--person",
        dest="persons",
        action="append",
        default=[],
        help="Named person or group id, e.g. person_003; repeat for several.",
    )
    parser.add_argument("--min-faces", type=int, default=None)
    parser.add_argument("--limit", type=int, default=DEFAULT_RESULT_LIMIT)
    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_RECORD_DIRECTORY,
    )
    parser.add_argument(
        "--index-directory",
        type=Path,
        default=DEFAULT_INDEX_DIRECTORY,
    )

    arguments = parser.parse_args()

    if arguments.build:
        photos = load_described_photos(
            arguments.record_directory
        )

        embeddings, metadata = build_photo_index(
            photos,
            load_encoder(),
        )

        save_photo_index(
            arguments.index_directory,
            embeddings,
            metadata,
        )

        print(
            f"Photo index built: {len(metadata)} described photos "
            f"in {arguments.index_directory}"
        )

        return

    filters = {
        "start_date": arguments.from_date,
        "end_date": arguments.to_date,
        "require_gps": arguments.with_gps,
        "required_objects": arguments.objects,
        "minimum_people": arguments.min_people,
        "required_persons": arguments.persons,
        "minimum_faces": arguments.min_faces,
    }

    if not arguments.query and not any(
        value not in (None, False, [])
        for value in filters.values()
    ):
        parser.error(
            "Give --query, a filter such as --object, or --build."
        )

    embeddings, metadata = load_photo_index(
        arguments.index_directory
    )

    if DEFAULT_FACES_PATH.is_file():
        from src.ingestion.images.face_analyzer import (
            load_person_labels,
        )

        metadata = attach_faces(
            metadata,
            json.loads(
                DEFAULT_FACES_PATH.read_text(
                    encoding="utf-8"
                )
            ),
            load_person_labels(
                DEFAULT_LABELS_PATH
            ),
        )

    elif arguments.persons or arguments.min_faces is not None:
        parser.error(
            "No face data yet. Run: "
            "python -m src.ingestion.images.face_analyzer"
        )

    print_results(
        search_photos(
            arguments.query,
            embeddings,
            metadata,
            load_encoder() if arguments.query else None,
            limit=arguments.limit,
            **filters,
        )
    )


if __name__ == "__main__":
    main()
