"""A local web page for asking questions about a file, offline.

Open a PDF, DOCX or photo, ask questions, and see each answer with what
it rests on: the cited passages for a document; for a photo, the check
results and the photo with boxes where the checks found something
(faces, objects, copy-move regions, a suspected splice).

The page is served by Python's standard library on this computer only
(127.0.0.1) and loads nothing from the internet. Opened files are copied
to outputs/ask/uploads. Answers come from ask_file, so the model server
must be running (see offline_check).

Example:
    python -m src.rag.ask_page        (then open http://127.0.0.1:8765)
"""

import argparse
import hashlib
import io
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from src.rag.ask_file import (
    DEMO_SERVER_URL,
    WORK_DIRECTORY,
    ask,
    file_kind,
    get_photo_tools,
)
from src.rag.file_answers import HISTORY_TURNS


DEFAULT_PORT = 8765
DISPLAY_SIDE = 1600


def parse_multipart(
    body: bytes,
    content_type: str,
) -> tuple[str, bytes]:
    """The first uploaded file's name and bytes from a form upload."""

    match = re.search(r'boundary="?([^";]+)"?', content_type or "")

    if match is None:
        raise ValueError("The upload is not a file form.")

    boundary = b"--" + match.group(1).encode("ascii")

    for part in body.split(boundary):
        head, separator, data = part.partition(b"\r\n\r\n")

        if not separator:
            continue

        name = re.search(rb'filename="([^"]*)"', head)

        if name is None:
            continue

        if data.endswith(b"\r\n"):
            data = data[:-2]

        return name.group(1).decode("utf-8", errors="replace"), data

    raise ValueError("No file was received.")


def shares(
    box: list[float],
    size: tuple[int, int],
) -> list[float]:
    """A pixel box (left, top, right, bottom) as shares of the photo."""

    width, height = size

    return [
        round(box[0] / width, 4),
        round(box[1] / height, 4),
        round(box[2] / width, 4),
        round(box[3] / height, 4),
    ]


def corner_box(
    box: list[float],
) -> list[float]:
    """A (left, top, width, height) share box as (left, top, right, bottom)."""

    left, top, width, height = box

    return [
        round(left, 4),
        round(top, 4),
        round(left + width, 4),
        round(top + height, 4),
    ]


def overlay_boxes(
    findings: dict[str, object],
    size: tuple[int, int],
) -> list[dict[str, object]]:
    """What to draw on the photo, as shares of its width and height."""

    boxes = []

    faces = findings.get("faces")

    if isinstance(faces, list):
        for face in faces:
            boxes.append(
                {
                    "kind": "face",
                    "label": (
                        f"{face['match']} ({face['similarity']})"
                        if face.get("match")
                        else "face (no labelled match)"
                    ),
                    "box": corner_box(face["box"]),
                }
            )

    objects = findings.get("objects")

    if isinstance(objects, list):
        for item in objects:
            boxes.append(
                {
                    "kind": "object",
                    "label": f"{item['label']} {item['score']:.2f}",
                    "box": corner_box(item["box"]),
                }
            )

    copy_move = findings.get("copy_move")

    if (
        isinstance(copy_move, dict)
        and copy_move.get("status") in ("suspected", "weak")
        and copy_move.get("boxes")
    ):
        for side in ("a", "b"):
            boxes.append(
                {
                    "kind": "copy_move",
                    "label": f"copy-move ({copy_move['status']})",
                    "box": shares(copy_move["boxes"][side], size),
                }
            )

    splice = findings.get("splice")

    if isinstance(splice, dict) and splice.get("suspected") and splice.get("box"):
        boxes.append(
            {
                "kind": "splice",
                "label": "possible splice (PSCC-Net)",
                "box": shares(splice["box"], size),
            }
        )

    return boxes


class AskState:
    """The files opened on the page, and the one model server they share."""

    def __init__(
        self,
        work_directory: Path = WORK_DIRECTORY,
        asker=ask,
        server_url: str = DEMO_SERVER_URL,
    ):
        self.upload_directory = work_directory / "uploads"
        self.asker = asker
        self.server_url = server_url
        self.files = {}

        # The model server answers one request at a time.
        self.lock = threading.Lock()

    def add_upload(
        self,
        file_name: str,
        data: bytes,
    ) -> dict[str, object]:
        """Save an opened file; photos also get a JPEG to show in the page."""

        name = Path(file_name).name
        kind = file_kind(Path(name))

        file_id = hashlib.sha256(data).hexdigest()[:16]
        folder = self.upload_directory / file_id
        folder.mkdir(parents=True, exist_ok=True)

        path = folder / name
        path.write_bytes(data)

        entry = {
            "file_id": file_id,
            "name": name,
            "kind": kind,
            "path": path,
            "findings": None,
            "size": None,
            "display": None,
            "history": [],
        }

        if kind == "photo":
            with Image.open(path) as image:
                upright = ImageOps.exif_transpose(image).convert("RGB")

            entry["size"] = upright.size

            upright.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE))
            buffer = io.BytesIO()
            upright.save(buffer, "JPEG", quality=90)
            entry["display"] = buffer.getvalue()

        self.files[file_id] = entry

        return {
            "file_id": file_id,
            "name": name,
            "kind": kind,
            "size": list(entry["size"]) if entry["size"] else None,
            "image_url": f"/image/{file_id}" if entry["display"] else None,
        }

    def answer(
        self,
        file_id: str,
        question: str,
    ) -> dict[str, object]:
        """Ask about an opened file; a photo's checks are reused.

        Each file keeps its own conversation; the last turns go with the
        next question so follow-ups such as "what was he convicted of?"
        are understood.
        """

        if file_id not in self.files:
            raise ValueError("Open a file first.")

        entry = self.files[file_id]

        with self.lock:
            result = self.asker(
                entry["path"],
                question,
                self.server_url,
                findings=entry["findings"],
                history=entry["history"][-HISTORY_TURNS:],
            )

        # Thanks and greetings are not part of the conversation.
        if result.get("kind") != "chat":
            entry["history"].append(
                {"question": question, "answer": str(result.get("answer", ""))}
            )

        # A reply to "thank you" has no checks; keep the photo's own.
        if entry["kind"] == "photo" and result.get("kind") == "photo":
            entry["findings"] = result.get("findings")
            result["boxes"] = overlay_boxes(
                entry["findings"] or {},
                entry["size"],
            )

        return result

    def reset(
        self,
        file_id: str,
    ) -> dict[str, object]:
        """Start a new conversation about a file; its photo checks are kept."""

        if file_id not in self.files:
            raise ValueError("Open a file first.")

        self.files[file_id]["history"] = []

        return {"ok": True}


def make_server(
    state: AskState,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """The page's web server, on this computer only."""

    class Handler(BaseHTTPRequestHandler):

        def log_message(
            self,
            *_,
        ) -> None:
            """Keep the window quiet; answers are shown on the page."""

        def send(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(
            self,
            data: dict[str, object],
        ) -> None:
            self.send(
                json.dumps(data, default=str).encode("utf-8"),
                "application/json",
            )

        def do_GET(
            self,
        ) -> None:
            if self.path == "/":
                self.send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return

            if self.path.startswith("/image/"):
                entry = state.files.get(self.path.rsplit("/", 1)[-1])

                if entry and entry["display"]:
                    self.send(entry["display"], "image/jpeg")
                    return

            self.send(b"Not found", "text/plain", status=404)

        def do_POST(
            self,
        ) -> None:
            body = self.rfile.read(
                int(self.headers.get("Content-Length", 0))
            )

            # Any problem goes back to the page as a message.
            try:
                if self.path == "/upload":
                    name, data = parse_multipart(
                        body,
                        self.headers.get("Content-Type", ""),
                    )
                    self.send_json(state.add_upload(name, data))

                elif self.path == "/ask":
                    request = json.loads(body)
                    question = str(request.get("question", "")).strip()

                    if not question:
                        raise ValueError("Type a question first.")

                    self.send_json(state.answer(request.get("file_id"), question))

                elif self.path == "/reset":
                    self.send_json(state.reset(json.loads(body).get("file_id")))

                else:
                    self.send(b"Not found", "text/plain", status=404)

            except Exception as error:
                self.send_json({"error": str(error)})

    return ThreadingHTTPServer(
        (host, port),
        Handler,
    )


# The page itself: HTML, CSS and JavaScript in one file, with nothing
# loaded from the internet.
PAGE = (Path(__file__).with_name("ask_page.html")).read_text(encoding="utf-8")


def main() -> None:
    """Serve the page until stopped with Ctrl+C."""

    # Nothing may reach the internet: use the models already on this computer.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="Serve the offline question page on this computer.",
    )

    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--server-url", default=DEMO_SERVER_URL)

    arguments = parser.parse_args()

    server = make_server(
        AskState(server_url=arguments.server_url),
        port=arguments.port,
    )

    # Load the face, object and splice models now, so the first photo
    # question does not wait for them.
    threading.Thread(
        target=get_photo_tools,
        daemon=True,
    ).start()

    print(f"Open http://127.0.0.1:{arguments.port} in the browser. Ctrl+C stops it.")

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("Stopped.")

    finally:
        server.server_close()


if __name__ == "__main__":
    main()
