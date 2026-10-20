"""Describe photo evidence with a local vision model.

Stage 2 of photo ingestion: each Stage 1 photo record gets a short
description from a vision model served by llama-server on this computer.
Descriptions are model output, not evidence content, and are marked so.
Source files are only opened for reading.
"""

import argparse
import base64
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

# Importing photo_reader also registers the HEIC opener when available.
from src.ingestion.images.photo_reader import (
    DEFAULT_OUTPUT_DIRECTORY,
    SUMMARY_FILE_NAME,
    calculate_sha256,
)


DEFAULT_SERVER_URL = (
    "http://127.0.0.1:8081"
    "/v1/chat/completions"
)

START_SERVER_COMMAND = (
    "llama-server -hf ggml-org/Qwen2.5-VL-7B-Instruct-GGUF "
    "--port 8081 -ngl 99 -c 4096 -np 1 --no-mmproj-offload"
)

DESCRIPTION_SUMMARY_FILE_NAME = "photo_description_summary.json"

MAXIMUM_IMAGE_SIDE = 1024

REQUEST_TIMEOUT_SECONDS = 600

PROMPT_VERSION = 1

PROMPT = (
    "Describe this photo for a forensic evidence log. "
    "Report only what is visible. Do not guess who people are, "
    "where the photo was taken or when, unless it is written in the photo.\n"
    "Reply with JSON only, using these keys:\n"
    "description: two or three factual sentences about what the photo shows.\n"
    "visible_text: any readable text in the photo, copied exactly, "
    "or an empty string.\n"
    'setting: "indoor", "outdoor" or "unknown".\n'
    "objects: a list of the main objects, at most ten.\n"
    "people_count: the number of people visible, 0 if none."
)

SETTINGS = {
    "indoor",
    "outdoor",
    "unknown",
}


def prepare_image_payload(
    file_path: Path,
    maximum_side: int = MAXIMUM_IMAGE_SIDE,
) -> str:
    """Return the photo as base64 JPEG, upright and downscaled.

    Works on an in-memory copy; the source file is not changed.
    """

    with Image.open(file_path) as image:
        oriented_image = ImageOps.exif_transpose(
            image
        ).convert(
            "RGB"
        )

    oriented_image.thumbnail(
        (maximum_side, maximum_side),
        Image.Resampling.LANCZOS,
    )

    buffer = io.BytesIO()

    oriented_image.save(
        buffer,
        "JPEG",
        quality=90,
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def build_chat_request(
    image_base64: str,
) -> dict[str, object]:
    """Build an OpenAI-style chat request for llama-server."""

    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                "data:image/jpeg;base64,"
                                f"{image_base64}"
                            ),
                        },
                    },
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": 400,
        "response_format": {
            "type": "json_object",
        },
    }


def send_chat_request(
    request: dict[str, object],
    server_url: str = DEFAULT_SERVER_URL,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Send a chat request to the local llama-server and return its reply."""

    http_request = Request(
        server_url,
        data=json.dumps(
            request
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(
            http_request,
            timeout=timeout,
        ) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:
        raise RuntimeError(
            f"The vision model server returned HTTP {error.code}: "
            f"{error.read().decode('utf-8', errors='replace')[:500]}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            f"Could not reach the vision model at {server_url}. "
            "Start llama-server in another window with:\n"
            f"  {START_SERVER_COMMAND}"
        ) from error


def parse_model_response(
    text: str,
) -> dict[str, object]:
    """Parse and normalise the model's JSON reply.

    Raises ValueError when the reply has no usable description.
    """

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
    )

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end < start:
        raise ValueError(
            "Model reply is not JSON."
        )

    try:
        data = json.loads(
            cleaned[start:end + 1]
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Model reply is not valid JSON: {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError(
            "Model reply is not a JSON object."
        )

    description = str(
        data.get("description") or ""
    ).strip()

    if not description:
        raise ValueError(
            "Model reply has no description."
        )

    visible_text = data.get(
        "visible_text"
    )

    if not isinstance(visible_text, str):
        visible_text = ""

    setting = str(
        data.get("setting") or ""
    ).strip().lower()

    if setting not in SETTINGS:
        setting = "unknown"

    objects = data.get(
        "objects"
    )

    if isinstance(objects, str):
        objects = [objects]

    if not isinstance(objects, list):
        objects = []

    try:
        people_count = int(
            data.get("people_count")
        )

        if people_count < 0:
            people_count = None

    except (TypeError, ValueError):
        people_count = None

    return {
        "description": description,
        "visible_text": visible_text.strip(),
        "setting": setting,
        "objects": [
            str(item).strip()
            for item in objects
            if str(item).strip()
        ],
        "people_count": people_count,
    }


def build_description_blocks(
    parsed: dict[str, object],
    model_name: str,
) -> list[dict[str, object]]:
    """Turn a parsed description into text blocks for the entity pipeline."""

    texts = [
        (
            "image_description",
            parsed["description"],
        ),
    ]

    if parsed["visible_text"]:
        texts.append(
            (
                "image_visible_text",
                parsed["visible_text"],
            )
        )

    return [
        {
            "block_number": block_number,
            "block_type": block_type,
            "raw_text": text,
            "normalized_text": text,
            "extraction_method": "vision-model",
            # Model output describing the photo, not text from the evidence.
            "model_generated": True,
            "model": model_name,
        }
        for block_number, (block_type, text) in enumerate(
            texts,
            start=1,
        )
    ]


def describe_photo_record(
    record: dict[str, object],
    source_root: Path,
    server_url: str = DEFAULT_SERVER_URL,
) -> dict[str, object]:
    """Return a copy of a Stage 1 record with a model description added."""

    file_path = (
        source_root
        / str(record["relative_path"])
    )

    if calculate_sha256(file_path) != record["sha256"]:
        raise ValueError(
            "Source file has changed since metadata extraction: "
            f"{record['relative_path']}"
        )

    image_base64 = prepare_image_payload(
        file_path
    )

    started = time.perf_counter()

    response = send_chat_request(
        build_chat_request(
            image_base64
        ),
        server_url=server_url,
    )

    seconds = time.perf_counter() - started

    try:
        content = response["choices"][0]["message"]["content"]

    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            "Server reply has no message content."
        ) from error

    parsed = parse_model_response(
        str(content)
    )

    model_name = str(
        response.get("model") or "unknown"
    )

    described = dict(
        record
    )

    described["visual_description"] = {
        **parsed,
        "model": model_name,
        "prompt_version": PROMPT_VERSION,
        "seconds": round(
            seconds,
            1,
        ),
        "described_at": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
    }

    described["blocks"] = build_description_blocks(
        parsed,
        model_name,
    )

    return described


DESCRIPTION_FIELDS = (
    "visual_description",
    "blocks",
)


def save_description(
    record_path: Path,
    described: dict[str, object],
) -> None:
    """Add the description to the record as it is on disk now.

    Describing takes about a minute; another stage may have saved its own
    fields to the same record meanwhile. Re-reading first keeps them.
    """

    current = json.loads(
        record_path.read_text(
            encoding="utf-8"
        )
    )

    for field in DESCRIPTION_FIELDS:
        current[field] = described[field]

    record_path.write_text(
        json.dumps(
            current,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def load_source_root(
    record_directory: Path,
) -> Path:
    """Read the evidence folder used by Stage 1 from its summary."""

    summary_path = (
        record_directory
        / SUMMARY_FILE_NAME
    )

    if not summary_path.is_file():
        raise FileNotFoundError(
            f"No Stage 1 summary at {summary_path}. "
            "Run photo_reader first, or pass --source-root."
        )

    summary = json.loads(
        summary_path.read_text(
            encoding="utf-8"
        )
    )

    return Path(
        summary["source_root"]
    )


def find_record_paths(
    record_directory: Path,
) -> list[Path]:
    """Find every Stage 1 photo record, excluding summary files."""

    return sorted(
        file_path
        for file_path in record_directory.rglob("*.json")
        if file_path.name not in {
            SUMMARY_FILE_NAME,
            DESCRIPTION_SUMMARY_FILE_NAME,
        }
    )


def process_photo_descriptions(
    record_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    source_root: Path | None = None,
    server_url: str = DEFAULT_SERVER_URL,
    maximum_files: int | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Describe every Stage 1 photo record that has no description yet.

    Already described records are skipped, so an interrupted run can be
    started again. Server problems stop the run; a bad reply for one
    photo is recorded as a failure and the run continues.
    """

    if source_root is None:
        source_root = load_source_root(
            record_directory
        )

    record_paths = find_record_paths(
        record_directory
    )

    results = []
    durations = []

    described_files = 0
    skipped_files = 0
    failed_files = 0

    for record_path in record_paths:
        record = json.loads(
            record_path.read_text(
                encoding="utf-8"
            )
        )

        relative_path = str(
            record.get("relative_path")
        )

        if (
            "visual_description" in record
            and not overwrite
        ):
            skipped_files += 1
            continue

        if (
            maximum_files is not None
            and described_files + failed_files >= maximum_files
        ):
            break

        print(
            f"[{described_files + failed_files + 1}] {relative_path}"
        )

        try:
            described = describe_photo_record(
                record,
                source_root=source_root,
                server_url=server_url,
            )

        except (ValueError, OSError) as error:
            failed_files += 1

            results.append(
                {
                    "relative_path": relative_path,
                    "status": "failed",
                    "error": str(error),
                }
            )

            print(
                f"  FAILED: {error}"
            )

            continue

        save_description(
            record_path,
            described,
        )

        described_files += 1

        seconds = described["visual_description"]["seconds"]
        durations.append(
            seconds
        )

        results.append(
            {
                "relative_path": relative_path,
                "status": "described",
                "seconds": seconds,
            }
        )

        print(
            f"  {seconds} s"
        )

    summary = {
        "record_directory": str(record_directory),
        "source_root": str(source_root),
        "server_url": server_url,
        "prompt_version": PROMPT_VERSION,
        "records_found": len(record_paths),
        "described_files": described_files,
        "skipped_files": skipped_files,
        "failed_files": failed_files,
        "average_seconds_per_photo": (
            round(
                sum(durations) / len(durations),
                1,
            )
            if durations
            else None
        ),
        "results": results,
    }

    (record_directory / DESCRIPTION_SUMMARY_FILE_NAME).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return summary


def print_summary(
    summary: dict[str, object],
) -> None:
    """Print a short description summary."""

    print()
    print("=" * 80)
    print("PHOTO DESCRIPTION SUMMARY")
    print("=" * 80)
    print(f"Records found:         {summary['records_found']}")
    print(f"Described this run:    {summary['described_files']}")
    print(f"Already described:     {summary['skipped_files']}")
    print(f"Failed:                {summary['failed_files']}")
    print(f"Average seconds/photo: {summary['average_seconds_per_photo']}")
    print()
    print(
        "Summary: "
        f"{Path(summary['record_directory']) / DESCRIPTION_SUMMARY_FILE_NAME}"
    )


def main() -> None:
    """Run photo description from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Describe photo evidence with a local vision model."
        )
    )

    parser.add_argument(
        "--record-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Evidence folder. Defaults to the one Stage 1 used.",
    )

    parser.add_argument(
        "--server-url",
        default=DEFAULT_SERVER_URL,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Describe only N photos. Useful for testing.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Describe photos again even if already described.",
    )

    arguments = parser.parse_args()

    if (
        arguments.limit is not None
        and arguments.limit < 1
    ):
        parser.error(
            "--limit must be at least 1."
        )

    summary = process_photo_descriptions(
        record_directory=arguments.record_directory,
        source_root=arguments.source_root,
        server_url=arguments.server_url,
        maximum_files=arguments.limit,
        overwrite=arguments.overwrite,
    )

    print_summary(
        summary
    )


if __name__ == "__main__":
    main()
