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

    if isinstance(splice, dict) and splice.get("suspected"):
        boxes.append(
            {
                "kind": "splice",
                "label": "splice? (experimental)",
                "box": shares(splice["peak"], size),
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
        """Ask about an opened file; a photo's checks are reused."""

        if file_id not in self.files:
            raise ValueError("Open a file first.")

        entry = self.files[file_id]

        with self.lock:
            result = self.asker(
                entry["path"],
                question,
                self.server_url,
                findings=entry["findings"],
            )

        if entry["kind"] == "photo":
            entry["findings"] = result.get("findings")
            result["boxes"] = overlay_boxes(
                entry["findings"] or {},
                entry["size"],
            )

        return result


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

                else:
                    self.send(b"Not found", "text/plain", status=404)

            except Exception as error:
                self.send_json({"error": str(error)})

    return ThreadingHTTPServer(
        (host, port),
        Handler,
    )


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forensic AI, offline</title>
<style>
  :root {
    --ink: #1c2430; --muted: #5b6573; --line: #d9dee5; --panel: #ffffff;
    --page: #f4f6f8; --accent: #1f4e8c;
    --face: #2563eb; --object: #15803d; --copy_move: #c2410c; --splice: #b91c1c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.5 "Segoe UI", system-ui, sans-serif; color: var(--ink); background: var(--page); }
  header { padding: 14px 24px; background: var(--accent); color: #fff; }
  header h1 { margin: 0; font-size: 19px; font-weight: 600; }
  header p { margin: 2px 0 0; opacity: .85; font-size: 13px; }
  main { max-width: 1180px; margin: 20px auto; padding: 0 16px; display: grid; gap: 16px; grid-template-columns: 340px 1fr; }
  section { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px; }
  h2 { margin: 0 0 10px; font-size: 15px; }
  button { background: var(--accent); color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; font: inherit; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  textarea { width: 100%; min-height: 84px; font: inherit; padding: 8px; border: 1px solid var(--line); border-radius: 6px; resize: vertical; }
  .muted { color: var(--muted); font-size: 13px; }
  .error { color: var(--splice); }
  .answer { white-space: pre-wrap; font-size: 16px; margin: 0 0 12px; }
  .entry { border-top: 1px solid var(--line); padding-top: 14px; margin-top: 14px; }
  .entry:first-child { border-top: 0; padding-top: 0; margin-top: 0; }
  .question { font-weight: 600; margin: 0 0 6px; }
  ul.basis { margin: 0; padding-left: 18px; }
  ul.basis li { margin: 4px 0; }
  .excerpt { color: var(--muted); font-size: 13px; }
  .photo { position: relative; display: inline-block; max-width: 100%; margin-top: 12px; }
  .photo img { display: block; max-width: 100%; max-height: 70vh; border-radius: 4px; }
  .box { position: absolute; border: 2px solid; pointer-events: none; }
  .box span { position: absolute; left: -2px; top: -20px; font-size: 11px; color: #fff; padding: 1px 4px; white-space: nowrap; }
  .legend span { display: inline-block; margin-right: 12px; font-size: 12px; }
  .legend i { display: inline-block; width: 10px; height: 10px; margin-right: 4px; vertical-align: -1px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>Forensic AI</h1>
  <p>Runs entirely on this computer. Answers are leads to check, with what they rest on.</p>
</header>
<main>
  <section>
    <h2>1. Open a file</h2>
    <form id="upload-form">
      <input type="file" id="file" accept=".pdf,.docx,.jpg,.jpeg,.png,.heic,.heif,.tif,.tiff,.bmp,.webp">
      <p><button type="submit">Open</button></p>
    </form>
    <p id="file-status" class="muted">PDF, Word (DOCX) or photo.</p>
    <h2>2. Ask a question</h2>
    <form id="ask-form">
      <textarea id="question" placeholder="For example: Who signed the report? Is anyone in this photo? Does it look altered?" disabled></textarea>
      <p><button type="submit" id="ask-button" disabled>Ask</button> <span class="muted">or Ctrl+Enter</span></p>
    </form>
    <p id="ask-status" class="muted"></p>
  </section>
  <section>
    <h2>Answers</h2>
    <div id="answers"><p class="muted">Open a file and ask a question. The first question about a file takes longest.</p></div>
  </section>
</main>
<script>
const COLOURS = {face: "--face", object: "--object", copy_move: "--copy_move", splice: "--splice"};
const NAMES = {face: "face", object: "object", copy_move: "copy-move region", splice: "possible splice (experimental)"};
let current = null;
let timer = null;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function colour(kind) {
  return getComputedStyle(document.documentElement).getPropertyValue(COLOURS[kind]).trim();
}

function setBusy(busy, message) {
  document.getElementById("ask-button").disabled = busy || !current;
  const status = document.getElementById("ask-status");
  clearInterval(timer);
  if (busy) {
    const started = Date.now();
    const tick = () => { status.textContent = message + " " + Math.round((Date.now() - started) / 1000) + " s"; };
    tick();
    timer = setInterval(tick, 1000);
  } else {
    status.textContent = message || "";
  }
}

document.getElementById("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.getElementById("file");
  const status = document.getElementById("file-status");
  if (!input.files.length) { status.textContent = "Choose a file first."; return; }
  const form = new FormData();
  form.append("file", input.files[0]);
  status.textContent = "Opening...";
  const reply = await (await fetch("/upload", {method: "POST", body: form})).json();
  if (reply.error) { status.textContent = reply.error; status.className = "error"; return; }
  current = reply;
  status.className = "muted";
  status.textContent = "Open: " + reply.name + " (" + (reply.kind === "photo" ? "photo" : reply.kind.toUpperCase()) + ")";
  document.getElementById("question").disabled = false;
  document.getElementById("ask-button").disabled = false;
  document.getElementById("answers").replaceChildren(element("p", "muted", "Ask a question about " + reply.name + "."));
  document.getElementById("question").focus();
});

function drawPhoto(container, boxes) {
  const frame = element("div", "photo");
  const image = element("img");
  image.src = current.image_url;
  image.alt = current.name;
  frame.appendChild(image);
  for (const item of boxes) {
    const [left, top, right, bottom] = item.box;
    const box = element("div", "box");
    box.style.left = (left * 100) + "%";
    box.style.top = (top * 100) + "%";
    box.style.width = ((right - left) * 100) + "%";
    box.style.height = ((bottom - top) * 100) + "%";
    box.style.borderColor = colour(item.kind);
    const label = element("span", "", item.label);
    label.style.background = colour(item.kind);
    box.appendChild(label);
    frame.appendChild(box);
  }
  container.appendChild(frame);
  const kinds = [...new Set(boxes.map((item) => item.kind))];
  if (kinds.length) {
    const legend = element("p", "legend");
    for (const kind of kinds) {
      const key = element("span");
      const swatch = element("i");
      swatch.style.background = colour(kind);
      key.append(swatch, NAMES[kind]);
      legend.appendChild(key);
    }
    container.appendChild(legend);
  }
}

function showAnswer(reply) {
  const entry = element("div", "entry");
  entry.appendChild(element("p", "question", reply.question));
  entry.appendChild(element("p", "answer", reply.answer));
  if (reply.kind === "photo") {
    entry.appendChild(element("p", "muted", "What the checks found:"));
    const list = element("ul", "basis");
    for (const line of (reply.findings_text || "").split("\\n")) {
      if (line) list.appendChild(element("li", "", line));
    }
    entry.appendChild(list);
    drawPhoto(entry, reply.boxes || []);
  } else {
    entry.appendChild(element("p", "muted", "Sources:"));
    const list = element("ul", "basis");
    for (const source of reply.sources || []) {
      const item = element("li", "", "[Source " + source.source + "] " + source.location);
      item.appendChild(element("div", "excerpt", source.excerpt));
      list.appendChild(item);
    }
    entry.appendChild(list);
  }
  const seconds = Object.entries(reply.seconds || {}).map(([step, value]) => step + " " + value + " s").join(", ");
  entry.appendChild(element("p", "muted", "Time: " + seconds));
  const answers = document.getElementById("answers");
  if (answers.querySelector("p.muted") && !answers.querySelector(".entry")) answers.replaceChildren();
  answers.prepend(entry);
}

async function askQuestion() {
  const question = document.getElementById("question").value.trim();
  if (!current || !question) return;
  setBusy(true, "Working: reading, checking and asking the local model...");
  try {
    const reply = await (await fetch("/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({file_id: current.file_id, question: question}),
    })).json();
    if (reply.error) { setBusy(false, reply.error); document.getElementById("ask-status").className = "error"; return; }
    document.getElementById("ask-status").className = "muted";
    showAnswer(reply);
    setBusy(false, "");
  } catch (error) {
    setBusy(false, "The page lost contact with its server: " + error);
  }
}

document.getElementById("ask-form").addEventListener("submit", (event) => { event.preventDefault(); askQuestion(); });
document.getElementById("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.ctrlKey) { event.preventDefault(); askQuestion(); }
});
</script>
</body>
</html>
"""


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
