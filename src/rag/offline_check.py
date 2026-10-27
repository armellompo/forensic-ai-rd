"""Check that everything the demo needs is on this computer and works offline.

Run it with the model server started (and, for the rehearsal, Wi-Fi off):
    python -m src.rag.offline_check

Each line shows [ok], [!!] (needed, missing) or [--] (optional, missing).
The last line says READY or lists what to fix, and the exact command to
start the model server from its local files is printed. Nothing is
changed.
"""

import importlib
import os
import shutil
import socket
import time
from pathlib import Path


def result(
    name: str,
    ok: bool,
    required: bool,
    detail: str,
) -> dict[str, object]:
    """One line of the checklist."""

    return {
        "name": name,
        "ok": ok,
        "required": required,
        "detail": detail,
    }


def huggingface_cache() -> Path:
    """Where Hugging Face keeps downloaded models."""

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])

    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"

    return Path.home() / ".cache" / "huggingface" / "hub"


def find_vision_model_files(
    hub_directory: Path,
) -> tuple[Path | None, Path | None]:
    """The Qwen2.5-VL-7B model and its image projector in the cache."""

    snapshots = (
        hub_directory
        / "models--ggml-org--Qwen2.5-VL-7B-Instruct-GGUF"
        / "snapshots"
    )

    files = sorted(snapshots.glob("*/*.gguf")) if snapshots.is_dir() else []

    model = next(
        (path for path in files if not path.name.startswith("mmproj")),
        None,
    )
    projector = next(
        (path for path in files if path.name.startswith("mmproj")),
        None,
    )

    return model, projector


def check_files(
    files: list[tuple[str, Path | None, bool]],
) -> list[dict[str, object]]:
    """Whether each (label, path, required) file is present."""

    return [
        result(
            label,
            path is not None and path.is_file(),
            required,
            str(path) if path is not None else "not found",
        )
        for label, path, required in files
    ]


def check_packages(
    packages: list[tuple[str, str, bool]],
) -> list[dict[str, object]]:
    """Whether each (label, module, required) package imports."""

    results = []

    for label, module_name, required in packages:
        try:
            module = importlib.import_module(module_name)

        except Exception as error:
            results.append(result(label, False, required, str(error)))
            continue

        version = getattr(module, "__version__", "")
        results.append(result(label, True, required, f"version {version}".strip()))

    return results


def check_program(
    label: str,
    program: str,
    required: bool = True,
) -> dict[str, object]:
    """Whether a program is on the system PATH."""

    location = shutil.which(program)

    return result(
        label,
        location is not None,
        required,
        location or f"'{program}' is not on the PATH",
    )


def check_loads(
    label: str,
    loader,
    required: bool = True,
) -> dict[str, object]:
    """Whether a model loads from the local cache alone."""

    started = time.perf_counter()

    try:
        loader()

    except Exception as error:
        return result(label, False, required, str(error).splitlines()[0])

    return result(
        label,
        True,
        required,
        f"loaded offline in {time.perf_counter() - started:.1f} s",
    )


def check_server(
    server_url: str,
    sender=None,
) -> dict[str, object]:
    """Ask the model server for a one-word reply and time it."""

    if sender is None:
        from src.ingestion.images.photo_describer import (
            send_chat_request,
        )

        sender = send_chat_request

    request = {
        "messages": [
            {"role": "user", "content": "Reply with the single word OK."},
        ],
        "max_tokens": 5,
        "temperature": 0,
    }

    started = time.perf_counter()

    try:
        reply = sender(request, server_url)
        text = reply["choices"][0]["message"]["content"].strip()

    except Exception as error:
        return result(
            "Model server",
            False,
            True,
            f"not answering at {server_url} ({str(error).splitlines()[0]})",
        )

    return result(
        "Model server",
        bool(text),
        True,
        f"answered '{text}' in {time.perf_counter() - started:.1f} s",
    )


def internet_reachable() -> bool:
    """Whether a well-known address answers within two seconds."""

    try:
        with socket.create_connection(("1.1.1.1", 443), timeout=2):
            return True

    except OSError:
        return False


def check_internet(
    probe=internet_reachable,
) -> dict[str, object]:
    """Reported for the rehearsal; never blocks."""

    if probe():
        return result(
            "Internet",
            False,
            False,
            "reachable: fine for now, but turn Wi-Fi off to rehearse",
        )

    return result(
        "Internet",
        True,
        False,
        "not reachable: the demo setting",
    )


def summarise(
    results: list[dict[str, object]],
) -> dict[str, object]:
    """READY when every needed check passed; else what to fix."""

    problems = [
        item["name"]
        for item in results
        if item["required"] and not item["ok"]
    ]

    return {
        "ready": not problems,
        "problems": problems,
    }


def run_checks() -> tuple[list[dict[str, object]], str | None]:
    """Every check the demo needs; returns them and the server command."""

    # Nothing may reach the internet while the models load.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    results = [check_internet()]

    results += check_packages(
        [
            ("Pillow", "PIL", True),
            ("HEIC support (pillow-heif)", "pillow_heif", True),
            ("OpenCV", "cv2", True),
            ("NumPy", "numpy", True),
            ("PyTorch", "torch", True),
            ("PDF reader (PyMuPDF)", "pymupdf", True),
            ("DOCX reader (python-docx)", "docx", True),
            ("Search (sentence-transformers)", "sentence_transformers", True),
            ("SciPy (camera fingerprints)", "scipy", False),
            ("PyWavelets (camera fingerprints)", "pywt", False),
            ("spaCy (entity analysis)", "spacy", False),
            ("spaCy English model", "en_core_web_sm", False),
            ("GLiNER (entity analysis)", "gliner", False),
        ]
    )

    from src.ingestion.images.face_analyzer import (
        DEFAULT_OUTPUT_DIRECTORY as FACES_DIRECTORY,
        DETECTOR_MODEL,
        LABELS_FILE_NAME,
        MODEL_DIRECTORY,
        RECOGNIZER_MODEL,
        load_person_labels,
    )
    from src.ingestion.images.object_detector import (
        MODEL_FILE as OBJECT_MODEL,
    )
    from src.rag.ask_file import (
        DEMO_SERVER_URL,
    )

    model, projector = find_vision_model_files(
        huggingface_cache()
    )

    results += check_files(
        [
            ("Face detector (YuNet)", MODEL_DIRECTORY / DETECTOR_MODEL, True),
            ("Face matcher (SFace)", MODEL_DIRECTORY / RECOGNIZER_MODEL, True),
            ("Object detector (YOLOX)", MODEL_DIRECTORY / OBJECT_MODEL, True),
            ("Vision-language model (Qwen2.5-VL-7B)", model, True),
            ("Its image projector (mmproj)", projector, True),
        ]
    )

    # Imported here: the splice check needs PyTorch, which may be missing.
    try:
        from src.ingestion.images.pscc_check import (
            MODEL_DIRECTORY as PSCC_DIRECTORY,
            WEIGHTS as PSCC_WEIGHTS,
        )

        results += check_files(
            [
                (f"Splice check weights (PSCC-Net {name})", PSCC_DIRECTORY / Path(relative).name, False)
                for name, (relative, _) in PSCC_WEIGHTS.items()
            ]
        )

    except ImportError as error:
        results.append(result("Splice check (PSCC-Net)", False, False, f"cannot load: {error}"))

    labels = load_person_labels(FACES_DIRECTORY / LABELS_FILE_NAME)

    results.append(
        result(
            "Named persons for face matching",
            bool(labels),
            False,
            f"{len(set(labels.values()))} names on {len(labels)} faces"
            if labels
            else "no person_labels.csv: faces are found but not named",
        )
    )

    def load_search_model() -> None:
        from src.search.semantic_search import DEFAULT_MODEL_NAME
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(DEFAULT_MODEL_NAME)

    def load_reranker() -> None:
        from src.search.reranker import DEFAULT_RERANKER_MODEL
        from sentence_transformers import CrossEncoder

        CrossEncoder(DEFAULT_RERANKER_MODEL)

    results += [
        check_loads("Search model (all-MiniLM-L6-v2)", load_search_model),
        check_loads("Reranker (ms-marco-MiniLM-L-6-v2)", load_reranker),
        check_program("Tesseract OCR (scanned pages)", "tesseract"),
        check_program("llama-server (llama.cpp)", "llama-server"),
        check_server(DEMO_SERVER_URL),
    ]

    command = None

    if model is not None and projector is not None:
        command = (
            f'llama-server -m "{model}" --mmproj "{projector}" '
            "--port 8081 -ngl 99 -c 4096 -np 1 --no-mmproj-offload"
        )

    return results, command


def main() -> None:
    """Print the checklist, the server command and the verdict."""

    results, command = run_checks()

    print()
    print("=" * 80)
    print("OFFLINE READINESS CHECK")
    print("=" * 80)

    for item in results:
        mark = "[ok]" if item["ok"] else ("[!!]" if item["required"] else "[--]")

        print(f"{mark} {item['name']}: {item['detail']}")

    if command:
        print()
        print("Start the model server with:")
        print(f"  {command}")

    summary = summarise(results)

    print()
    print(
        "READY"
        if summary["ready"]
        else "NOT READY. Fix: " + "; ".join(summary["problems"])
    )


if __name__ == "__main__":
    main()
