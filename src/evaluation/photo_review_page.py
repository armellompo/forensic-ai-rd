"""A local page for grading photo descriptions one photo at a time.

Reading descriptions cell by cell in Excel is slow, so this page shows each
photo of the review sheet next to the model's description, takes the grades
with buttons, and saves them into the same sheet after every photo. It
starts at the first photo not yet graded, so grading can stop and resume.

The page is served only to this computer (127.0.0.1) and loads nothing from
the internet: the photos are evidence and stay on the machine. Photos are
shown as JPEG copies made in memory, so HEIC photos display too.

Example:
    python -m src.evaluation.photo_description_eval review
"""

import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

# Registers the HEIC opener when pillow-heif is installed.
import src.ingestion.images.photo_reader  # noqa: F401
from src.evaluation.photo_description_eval import (
    GRADE_COLUMNS,
    SHEET_COLUMNS,
    parse_review_row,
    read_review_sheet,
)

PAGE_FILE = Path(__file__).with_name("photo_review.html")
DEFAULT_PORT = 8770

# Longest side of the photo shown on the page.
DISPLAY_SIDE = 1600

SHOWN_COLUMNS = ("sample_number", "relative_path", "capture_time", "camera_model", "description", "objects", "visible_text", "people_count")


class ReviewSession:
    """The review sheet in memory, saved back after every graded photo."""

    def __init__(
        self,
        sheet_path: Path,
        source_root: Path,
    ):
        self.sheet_path = sheet_path
        self.source_root = source_root
        self.rows = read_review_sheet(sheet_path)
        self.lock = threading.Lock()

    def items(
        self,
    ) -> list[dict[str, object]]:
        """What the page shows for each photo, with any grades already given."""

        return [
            {
                **{column: row.get(column, "") for column in SHOWN_COLUMNS},
                "grades": {column: row.get(column, "") for column in (*GRADE_COLUMNS, "notes")},
                "graded": parse_review_row(row, index + 2) is not None,
            }
            for index, row in enumerate(self.rows)
        ]

    def first_ungraded(
        self,
    ) -> int:
        """Where to start: the first photo without grades, or the last one."""

        for index, row in enumerate(self.rows):
            if parse_review_row(row, index + 2) is None:
                return index

        return max(0, len(self.rows) - 1)

    def save(
        self,
        index: int,
        grades: dict[str, object],
    ) -> None:
        """Check one photo's grades as the score step would, then write the whole sheet."""

        if not 0 <= index < len(self.rows):
            raise ValueError(f"There is no photo {index + 1} in the sheet.")

        updated = dict(self.rows[index])

        for column in (*GRADE_COLUMNS, "notes"):
            updated[column] = str(grades.get(column, "")).strip()

        # Raises with the same message the score step would give.
        if parse_review_row(updated, index + 2) is None:
            raise ValueError("Choose at least whether the subject is right and a grade.")

        with self.lock:
            rows = [*self.rows[:index], updated, *self.rows[index + 1:]]
            self.write(rows)
            self.rows = rows

    def write(
        self,
        rows: list[dict[str, str]],
    ) -> None:
        """Write every row in the sheet's own columns and encoding."""

        import csv

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=SHEET_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in SHEET_COLUMNS} for row in rows)

        try:
            # utf-8-sig, as the sheet was first written, so Excel shows accents.
            self.sheet_path.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")

        except PermissionError as error:
            raise ValueError("The sheet is open in another program (Excel?). Close it, then save again.") from error

    def photo(
        self,
        index: int,
    ) -> bytes:
        """The photo as a JPEG for the page, turned upright and at most DISPLAY_SIDE pixels."""

        path = self.source_root / self.rows[index]["relative_path"]

        with Image.open(path) as image:
            shown = ImageOps.exif_transpose(image).convert("RGB")

        shown.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE))
        buffer = io.BytesIO()
        shown.save(buffer, "JPEG", quality=88)

        return buffer.getvalue()


def make_handler(
    session: ReviewSession,
):
    """The request handler for one review session."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(
            self,
            *_,
        ):
            pass

        def send(
            self,
            status: int,
            body: bytes,
            content_type: str,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(
            self,
            status: int,
            value: object,
        ) -> None:
            self.send(status, json.dumps(value).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(
            self,
        ):
            if self.path == "/":
                self.send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")

            elif self.path == "/api/items":
                self.send_json(200, {"items": session.items(), "start": session.first_ungraded()})

            elif self.path.startswith("/photo/"):
                try:
                    self.send(200, session.photo(int(self.path.rsplit("/", 1)[1])), "image/jpeg")

                except (ValueError, IndexError, OSError) as error:
                    self.send_json(404, {"error": f"The photo could not be opened: {error}"})

            else:
                self.send_json(404, {"error": "Not found"})

        def do_POST(
            self,
        ):
            if self.path != "/api/grade":
                self.send_json(404, {"error": "Not found"})
                return

            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                session.save(int(request["index"]), request.get("grades", {}))
                self.send_json(200, {"items": session.items()})

            except (ValueError, KeyError, TypeError) as error:
                self.send_json(400, {"error": str(error)})

    return Handler


def make_server(
    session: ReviewSession,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """A server for this computer only."""

    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))


def serve(
    sheet_path: Path,
    source_root: Path,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
) -> None:
    """Serve the grading page until Ctrl+C."""

    session = ReviewSession(sheet_path, source_root)
    server = make_server(session, port)
    address = f"http://127.0.0.1:{server.server_address[1]}/"

    print(f"Grading page: {address}  ({len(session.rows)} photos; answers are saved into {sheet_path})")
    print("Stop with Ctrl+C when you are done; you can come back later and continue.")

    if open_browser:
        webbrowser.open(address)

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        pass

    finally:
        server.server_close()
