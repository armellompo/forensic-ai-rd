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

# Local clock time as the camera recorded it; (start, end) hours,
# end exclusive, wrapping past midnight when start > end.
TIME_OF_DAY_PRESETS = {
    "night": (20, 6),
    "morning": (6, 12),
    "afternoon": (12, 17),
    "evening": (17, 20),
}

EARTH_RADIUS_KM = 6371.0088

# Photos within this distance count as the same place.
DEFAULT_PLACE_RADIUS_KM = 0.15

# Object detector confidence a detection needs to count in search; same
# default as object_detector.DEFAULT_SEARCH_SCORE.
DEFAULT_DETECTION_SCORE = 0.35


def read_detections(
    record: dict[str, object],
) -> list[dict[str, object]]:
    """Object detector labels and scores stored on a photo record."""

    detections = (
        record.get("object_detections") or {}
    ).get("detections") or []

    return [
        {
            "label": str(detection["label"]),
            "score": float(detection["score"]),
        }
        for detection in detections
    ]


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

    detected = sorted(
        {
            detection["label"]
            for detection in read_detections(record)
            if detection["score"] >= DEFAULT_DETECTION_SCORE
        }
    )

    if detected:
        parts.append(
            "Detected: " + ", ".join(detected)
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
                "detected_objects": read_detections(record),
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


def parse_time_of_day(
    value: str,
) -> tuple[int, int]:
    """Turn 'night' or '20-06' into an (start, end) hour range."""

    preset = TIME_OF_DAY_PRESETS.get(
        value.strip().lower()
    )

    if preset is not None:
        return preset

    match = re.fullmatch(
        r"(\d{1,2})-(\d{1,2})",
        value.strip(),
    )

    if match:
        start, end = (
            int(part)
            for part in match.groups()
        )

        if 0 <= start <= 24 and 0 <= end <= 24:
            return start, end

    raise ValueError(
        f"Time of day must be one of {', '.join(TIME_OF_DAY_PRESETS)} "
        f"or a range like 20-06, not '{value}'."
    )


def capture_hour(
    photo: dict[str, object],
) -> int | None:
    """Hour of the camera's local capture time, if known."""

    capture_time = str(
        photo.get("capture_time") or ""
    )

    if len(capture_time) >= 13 and capture_time[10] == "T":
        return int(capture_time[11:13])

    return None


def hour_in_range(
    hour: int,
    hours: tuple[int, int],
) -> bool:
    """Whether an hour falls in a range that may wrap past midnight."""

    start, end = hours

    if start == end:
        return True

    if start < end:
        return start <= hour < end

    return hour >= start or hour < end


def distance_km(
    first_latitude: float,
    first_longitude: float,
    second_latitude: float,
    second_longitude: float,
) -> float:
    """Great-circle distance between two GPS points (haversine)."""

    first_latitude, first_longitude, second_latitude, second_longitude = (
        math.radians(value)
        for value in (
            first_latitude,
            first_longitude,
            second_latitude,
            second_longitude,
        )
    )

    a = (
        math.sin((second_latitude - first_latitude) / 2) ** 2
        + math.cos(first_latitude)
        * math.cos(second_latitude)
        * math.sin((second_longitude - first_longitude) / 2) ** 2
    )

    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def find_recurring_places(
    photos: list[dict[str, object]],
    radius_km: float = DEFAULT_PLACE_RADIUS_KM,
    minimum_dates: int = 2,
) -> list[dict[str, object]]:
    """Group photos by place and keep places seen on several dates."""

    located = sorted(
        (
            photo
            for photo in photos
            if usable_gps(photo.get("gps"))
        ),
        key=lambda photo: (
            photo.get("capture_time") is None,
            str(photo.get("capture_time") or ""),
            str(photo["relative_path"]),
        ),
    )

    places: list[dict[str, object]] = []

    for photo in located:
        latitude = photo["gps"]["latitude"]
        longitude = photo["gps"]["longitude"]

        for place in places:
            if distance_km(
                place["latitude"],
                place["longitude"],
                latitude,
                longitude,
            ) <= radius_km:
                place["members"].append(photo)
                count = len(place["members"])
                place["latitude"] += (latitude - place["latitude"]) / count
                place["longitude"] += (longitude - place["longitude"]) / count
                break

        else:
            places.append(
                {
                    "latitude": latitude,
                    "longitude": longitude,
                    "members": [photo],
                }
            )

    recurring = []

    for place in places:
        dates = sorted(
            {
                str(member["capture_time"])[:10]
                for member in place["members"]
                if member.get("capture_time")
            }
        )

        if len(dates) < minimum_dates:
            continue

        recurring.append(
            {
                "latitude": round(place["latitude"], 6),
                "longitude": round(place["longitude"], 6),
                "photo_count": len(place["members"]),
                "photos": sorted(
                    str(member["relative_path"])
                    for member in place["members"]
                ),
                "dates": dates,
            }
        )

    return sorted(
        recurring,
        key=lambda place: (
            -len(place["dates"]),
            -place["photo_count"],
        ),
    )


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


def object_match_source(
    photo: dict[str, object],
    term: str,
    detection_score: float | None = DEFAULT_DETECTION_SCORE,
    use_descriptions: bool = True,
) -> str | None:
    """Say which source found an object: both, one of them, or None."""

    pattern = build_term_pattern(
        term
    )

    described = use_descriptions and bool(
        pattern.search(
            " ".join(
                [
                    *photo.get("objects", []),
                    str(photo.get("description") or ""),
                ]
            ).lower()
        )
    )

    detected = detection_score is not None and any(
        pattern.search(detection["label"].lower())
        and detection["score"] >= detection_score
        for detection in photo.get("detected_objects") or []
    )

    if described and detected:
        return "both"

    if described:
        return "description only"

    if detected:
        return "detector only"

    return None


def matches_filters(
    photo: dict[str, object],
    start_date: str | None = None,
    end_date: str | None = None,
    require_gps: bool = False,
    required_objects: list[str] | tuple[str, ...] = (),
    minimum_people: int | None = None,
    required_persons: list[str] | tuple[str, ...] = (),
    minimum_faces: int | None = None,
    hours: tuple[int, int] | None = None,
    near: tuple[float, float] | None = None,
    radius_km: float = 1.0,
    detection_score: float | None = DEFAULT_DETECTION_SCORE,
    use_descriptions: bool = True,
    require_agreement: bool = False,
) -> bool:
    """Return whether a photo passes every requested filter.

    A required object counts as present if the description mentions it
    or, unless detection_score is None, the object detector found it
    with at least that confidence. With require_agreement, both must.
    """

    if hours is not None:
        hour = capture_hour(
            photo
        )

        if hour is None or not hour_in_range(hour, hours):
            return False

    if near is not None:
        gps = usable_gps(
            photo.get("gps")
        )

        if gps is None or distance_km(
            near[0],
            near[1],
            gps["latitude"],
            gps["longitude"],
        ) > radius_km:
            return False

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

    for term in required_objects:
        source = object_match_source(
            photo,
            term,
            detection_score,
            use_descriptions,
        )

        if source is None:
            return False

        if require_agreement and source != "both":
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
                "detected_objects": photo.get("detected_objects") or [],
                "object_matches": {
                    term: object_match_source(
                        photo,
                        term,
                        filters.get(
                            "detection_score",
                            DEFAULT_DETECTION_SCORE,
                        ),
                        filters.get(
                            "use_descriptions",
                            True,
                        ),
                    )
                    for term in filters.get("required_objects") or []
                },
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

        confident = [
            detection
            for detection in result["detected_objects"]
            if detection["score"] >= DEFAULT_DETECTION_SCORE
        ]

        if confident:
            print(
                "   Detected: "
                + ", ".join(
                    f"{detection['label']} ({detection['score']:.2f})"
                    for detection in confident[:8]
                )
            )

        if result["face_count"]:
            print(
                f"   Faces: {result['face_count']} "
                f"({', '.join(result['persons'])})"
            )

        if result["object_matches"]:
            print(
                "   Match:  "
                + ", ".join(
                    f"{term} ({source})"
                    for term, source in result["object_matches"].items()
                )
            )

            if "detector only" in result["object_matches"].values():
                print(
                    "   Check:  the description does not mention it; the "
                    "detector only knows 80 object types and may be "
                    "naming something else."
                )

        print()

    print(
        "Descriptions are written by a vision model, and person groups "
        "by face matching. Check anything important against the photo."
    )


def print_recurring_places(
    places: list[dict[str, object]],
) -> None:
    """Print places photographed on several dates."""

    if not places:
        print("No place appears on more than one date.")
        return

    for number, place in enumerate(places, start=1):
        dates = place["dates"]

        print(
            f"{number}. {place['latitude']}, {place['longitude']}   "
            f"{len(dates)} dates, {place['photo_count']} photos   "
            f"({dates[0]} to {dates[-1]})"
        )
        print(
            f"   Dates:  {', '.join(dates)}"
        )
        print(
            f"   Photos: {', '.join(place['photos'][:10])}"
            + (" ..." if len(place["photos"]) > 10 else "")
        )
        print()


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
    parser.add_argument(
        "--time-of-day",
        default=None,
        help="night, morning, afternoon, evening, or a range like 20-06.",
    )
    parser.add_argument(
        "--near",
        default=None,
        help="LATITUDE,LONGITUDE; use with --radius-km.",
    )
    parser.add_argument("--radius-km", type=float, default=1.0)
    parser.add_argument(
        "--detection-score",
        type=float,
        default=DEFAULT_DETECTION_SCORE,
        help="Detector confidence needed for --object (default 0.35).",
    )
    parser.add_argument(
        "--descriptions-only",
        action="store_true",
        help="Match --object against descriptions only.",
    )
    parser.add_argument(
        "--detections-only",
        action="store_true",
        help="Match --object against detector labels only.",
    )
    parser.add_argument(
        "--require-agreement",
        action="store_true",
        help="Keep a photo only if description and detector both find --object.",
    )
    parser.add_argument(
        "--recurring-places",
        action="store_true",
        help="List places photographed on several different dates.",
    )
    parser.add_argument(
        "--place-radius-km",
        type=float,
        default=DEFAULT_PLACE_RADIUS_KM,
        help="Photos this close together count as one place.",
    )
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

    if arguments.recurring_places:
        _, metadata = load_photo_index(
            arguments.index_directory
        )

        print_recurring_places(
            find_recurring_places(
                metadata,
                radius_km=arguments.place_radius_km,
            )
        )

        return

    try:
        hours = (
            parse_time_of_day(arguments.time_of_day)
            if arguments.time_of_day
            else None
        )

        near = (
            tuple(
                float(part)
                for part in arguments.near.split(",")
            )
            if arguments.near
            else None
        )

    except ValueError as error:
        parser.error(
            str(error)
        )

    if near is not None and len(near) != 2:
        parser.error(
            "--near needs LATITUDE,LONGITUDE, e.g. 35.18,-111.58"
        )

    filters = {
        "hours": hours,
        "near": near,
        "radius_km": arguments.radius_km,
        "detection_score": (
            None
            if arguments.descriptions_only
            else arguments.detection_score
        ),
        "use_descriptions": not arguments.detections_only,
        "require_agreement": arguments.require_agreement,
        "start_date": arguments.from_date,
        "end_date": arguments.to_date,
        "require_gps": arguments.with_gps,
        "required_objects": arguments.objects,
        "minimum_people": arguments.min_people,
        "required_persons": arguments.persons,
        "minimum_faces": arguments.min_faces,
    }

    # Settings that adjust filters but do not select photos on their own.
    settings = {
        "radius_km",
        "detection_score",
        "use_descriptions",
        "require_agreement",
    }

    if not arguments.query and not any(
        value not in (None, False, [])
        for key, value in filters.items()
        if key not in settings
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
