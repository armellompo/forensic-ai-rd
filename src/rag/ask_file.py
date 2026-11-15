"""Ask questions about one file, fully offline: a PDF, a Word file or a photo.

Documents are read with the project's own readers (OCR for scanned
pages), indexed on their own, and answered by the same grounded,
cited question answering as the whole corpus (forensic_rag). The index
is kept, so further questions about the same file start at once.

Outlook mailboxes (PST) are read message by message (src/rag/mailbox):
answers cite the messages they rest on, and counts of messages from or to
someone come from the headers.

Photos get the project's photo checks (metadata, file structure, faces
matched against the people labelled in outputs/faces, objects,
copy-move and the pre-trained PSCC-Net splice check). The question then goes to
the local vision model with the photo and what the checks found.

One local llama-server answers both, running Qwen2.5-VL-7B:
    llama-server -m <model.gguf> --mmproj <mmproj.gguf> --port 8081
        -ngl 99 -c 4096 -np 1 --no-mmproj-offload

Examples:
    python -m src.rag.ask_file "C:\\cases\\report.pdf" "Who signed the report?"
    python -m src.rag.ask_file "C:\\cases\\IMG_2300.jpg"     (then type questions)
"""

import argparse
import inspect
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.ingestion.images.copy_move import (
    analyze_photo_copy_move,
    copy_move_status,
)
from src.ingestion.images.face_analyzer import (
    DEFAULT_OUTPUT_DIRECTORY as FACES_DIRECTORY,
    EMBEDDINGS_FILE_NAME,
    FACES_FILE_NAME,
    LABELS_FILE_NAME,
    SAME_PERSON_THRESHOLD,
    load_person_labels,
)
from src.ingestion.images.jpeg_structure import (
    JPEG_FORMATS,
    read_jpeg_structure,
)
from src.ingestion.images.photo_describer import (
    prepare_image_payload,
    send_chat_request,
)
from src.ingestion.images.photo_reader import (
    calculate_sha256,
    extract_photo_record,
)
from src.rag.file_answers import (
    HISTORY_TURNS,
    answer_file_question,
    location,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The one model server for text and photo questions.
DEMO_SERVER_URL = "http://127.0.0.1:8081/v1/chat/completions"

WORK_DIRECTORY = PROJECT_ROOT / "outputs" / "ask"
READY_FILE = "ready.json"
MAILBOX_CARD_FILE = "mailbox.json"

DOCUMENT_KINDS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pst": "pst",
    # An offline Outlook mailbox (OST) has the same format and the same reader.
    ".ost": "pst",
}

PHOTO_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".heic",
    ".heif",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}

EXCERPT_CHARACTERS = 500
PHOTO_ANSWER_TOKENS = 400

# Why there is no splice check (Decision 44).
SPLICE_OFF_NOTE = (
    "switched off: the pre-trained detector flagged 67 of 70 untouched phone "
    "photos, and after a JPEG save it missed 97% of real splices, so it cannot "
    "tell editing from compression (Experiments 31 to 34)"
)

PHOTO_INSTRUCTIONS = (
    "You are a forensic photo analysis assistant working offline. "
    "Answer the investigator's question about the photo using only what "
    "is visible in the photo and the automated check results provided. "
    "The checks are leads for a person to verify, not proof: write "
    "'the check suggests', never 'the photo was edited'. "
    "Only name a person if a face-match result names them, and give "
    "its similarity. A face with no labelled match is simply not among "
    "the persons a reviewer has named; it says nothing about whether the "
    "photo was altered. Software named in the metadata only shows that "
    "a program saved the file at some point, not what it changed or "
    "when. Do not guess where or when the photo was taken "
    "beyond the metadata. If neither the photo nor the checks answer "
    "the question, say so. Answer in two to five sentences."
)


def file_kind(
    path: Path,
) -> str:
    """'pdf', 'docx', 'pst' (an Outlook mailbox) or 'photo', from the file's extension."""

    extension = path.suffix.lower()

    if extension in DOCUMENT_KINDS:
        return DOCUMENT_KINDS[extension]

    if extension in PHOTO_EXTENSIONS:
        return "photo"

    raise ValueError(
        f"Cannot read '{path.name}'. Supported: "
        f"{', '.join(sorted(DOCUMENT_KINDS))}, "
        f"{', '.join(sorted(PHOTO_EXTENSIONS))}"
    )


def read_document(
    path: Path,
    kind: str,
) -> dict[str, object]:
    """Extract a PDF or DOCX with the project's readers."""

    if kind == "pdf":
        from src.ingestion.documents.document_reader import (
            extract_document_record,
        )

        return extract_document_record(
            path,
            source_root=path.parent,
        )

    from src.ingestion.documents.docx_reader import (
        extract_docx_record,
    )

    return extract_docx_record(
        path,
        source_root=path.parent,
    )


def read_mailbox(
    path: Path,
    folder: Path,
    corpus_directory: Path,
    server_url: str = DEMO_SERVER_URL,
) -> dict[str, object]:
    """Read a PST message by message into the corpus; return its mailbox card.

    Attachments are saved with their hashes in the file's own folder; the
    text of copies of them is read (src/ingestion/emails/attachment_text)
    and follows each message, labelled with the attachment's name.
    """

    from src.ingestion.emails.attachment_text import read_attachments, server_is_up, vision_describer
    from src.ingestion.emails.pst_ingest import ingest_pst
    from src.rag.mailbox import prepare_mailbox

    ingest_pst(
        path,
        source_root=path.parent,
        output_directory=folder / "messages",
        attachment_directory=folder / "attachments",
    )
    # Image attachments are described only if the vision model's server is running.
    describer = vision_describer(server_url) if server_is_up(server_url) else None
    read_attachments(folder / "messages", folder / "attachments", folder / "attachment_work", describer=describer)

    return prepare_mailbox(folder / "messages", corpus_directory, path.name)


def build_index(
    corpus_directory: Path,
    index_directory: Path,
) -> None:
    """Embed the file's passages with the corpus's own search model."""

    from src.search.semantic_search import (
        build_semantic_index,
    )

    build_semantic_index(
        corpus_directory=corpus_directory,
        index_directory=index_directory,
    )


def ask_document(
    path: Path,
    question: str,
    server_url: str = DEMO_SERVER_URL,
    work_directory: Path = WORK_DIRECTORY,
    index_builder=build_index,
    answerer=None,
    history: list[dict[str, str]] | None = None,
    mailbox_reader=read_mailbox,
) -> dict[str, object]:
    """Read and index the document once, then answer with cited passages.

    history holds the earlier questions and answers about this file.
    """

    kind = file_kind(path)
    started = time.perf_counter()

    sha256 = calculate_sha256(path)
    folder = work_directory / sha256[:16]
    corpus_directory = folder / "corpus"
    index_directory = folder / "index"
    ready_path = folder / READY_FILE
    card_path = folder / MAILBOX_CARD_FILE

    reused = ready_path.is_file()

    # A mailbox read by an older version (without attachment text) is read again.
    if reused and kind == "pst":
        from src.rag.mailbox import MAILBOX_VERSION

        reused = json.loads(ready_path.read_text(encoding="utf-8")).get("mailbox_version") == MAILBOX_VERSION

    if not reused:
        if kind == "pst":
            card = mailbox_reader(path, folder, corpus_directory, server_url=server_url)
            card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
            from src.rag.mailbox import MAILBOX_VERSION

            size = {"messages": card["messages"], "mailbox_version": MAILBOX_VERSION}

        else:
            record = read_document(
                path,
                kind,
            )

            corpus_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            (corpus_directory / f"{path.stem}.json").write_text(
                json.dumps(
                    record,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            size = {
                "pages": len(record.get("pages") or []),
                "blocks": len(record.get("blocks") or []),
            }

        index_builder(
            corpus_directory,
            index_directory,
        )

        ready_path.write_text(
            json.dumps(
                {
                    "file_name": path.name,
                    "sha256": sha256,
                    **size,
                }
            ),
            encoding="utf-8",
        )

    reading_seconds = time.perf_counter() - started

    if answerer is None:
        answerer = answer_file_question

    # Only a mailbox brings its own card; documents build theirs.
    if kind == "pst":
        from src.rag.mailbox import current_card

        extra = {"mailbox_card": current_card(card_path, folder / "messages", path.name)}

    else:
        extra = {}

    # Lists and timelines also come as rows, for the page and for files.
    drawn = {}

    if "extras" in inspect.signature(answerer).parameters:
        extra["extras"] = drawn

    answer, results, notes = answerer(
        question=question,
        corpus_directory=corpus_directory,
        index_directory=index_directory,
        server_url=server_url,
        history=history,
        file_name=path.name,
        **extra,
    )

    # The model reads more passages than it uses; only the cited ones are
    # evidence for the answer, and the page shows them apart.
    cited = {int(number) for number in re.findall(r"\[Source (\d+)\]", answer)}

    return {
        **{key: drawn[key] for key in ("timeline", "table") if key in drawn},
        "file_name": path.name,
        "kind": kind,
        "question": question,
        "answer": answer,
        "notes": notes,
        "sources": [
            {
                "source": number,
                "location": location(result),
                "excerpt": str(result.get("evidence", "")).strip()[
                    :EXCERPT_CHARACTERS
                ],
                "cited": number in cited,
            }
            for number, result in enumerate(results, start=1)
        ],
        "reused_index": reused,
        "seconds": {
            "reading": round(reading_seconds, 1),
            "answering": round(
                time.perf_counter() - started - reading_seconds,
                1,
            ),
        },
    }


def load_known_people(
    faces_directory: Path = FACES_DIRECTORY,
) -> dict[str, np.ndarray]:
    """Embeddings of every face a reviewer labelled, grouped by name."""

    faces_path = faces_directory / FACES_FILE_NAME
    embeddings_path = faces_directory / EMBEDDINGS_FILE_NAME

    if not (faces_path.is_file() and embeddings_path.is_file()):
        return {}

    faces = json.loads(
        faces_path.read_text(
            encoding="utf-8"
        )
    )["faces"]

    embeddings = np.load(embeddings_path)
    labels = load_person_labels(faces_directory / LABELS_FILE_NAME)

    people = {}

    for face, embedding in zip(faces, embeddings):
        name = labels.get(face["face_id"])

        if name:
            people.setdefault(name, []).append(embedding)

    return {
        name: np.stack(vectors)
        for name, vectors in people.items()
    }


def match_face(
    embedding: np.ndarray,
    people: dict[str, np.ndarray],
    threshold: float = SAME_PERSON_THRESHOLD,
) -> tuple[str | None, float]:
    """The labelled person most like this face, if similar enough.

    Similarity is the highest cosine with any of that person's labelled
    faces; the threshold is the one validated on LFW.
    """

    best_name = None
    best_similarity = -1.0

    vector = embedding / np.linalg.norm(embedding)

    for name, faces in people.items():
        similarity = float(
            (faces / np.linalg.norm(faces, axis=1, keepdims=True) @ vector).max()
        )

        if similarity > best_similarity:
            best_name, best_similarity = name, similarity

    if best_similarity < threshold:
        return None, best_similarity

    return best_name, best_similarity


def unavailable(
    reason: str,
):
    """A check that reports why it cannot run."""

    def check(
        *_,
    ):
        raise RuntimeError(reason)

    return check


def load_photo_tools() -> dict[str, object]:
    """Load the face, object and splice models once; missing ones report why."""

    tools = {}

    # Loading must not stop the demo: a missing model only disables its check.
    try:
        from src.ingestion.images.face_analyzer import (
            analyze_photo,
            load_face_models,
        )

        detect, embed = load_face_models()
        people = load_known_people()

        def faces(
            path: Path,
        ) -> list[dict[str, object]]:
            found = []

            for face in analyze_photo(path, detect, embed):
                name, similarity = match_face(face["embedding"], people)

                found.append(
                    {
                        "box": face["box"],
                        "match": name,
                        "similarity": round(similarity, 3),
                    }
                )

            return found

        tools["faces"] = faces

    except Exception as error:
        tools["faces"] = unavailable(str(error))

    try:
        from src.ingestion.images.object_detector import (
            DEFAULT_SEARCH_SCORE,
            analyze_photo_objects,
            load_object_detector,
        )

        forward = load_object_detector()

        def objects(
            path: Path,
        ) -> list[dict[str, object]]:
            return [
                detection
                for detection in analyze_photo_objects(path, forward)
                if detection["score"] >= DEFAULT_SEARCH_SCORE
            ]

        tools["objects"] = objects

    except Exception as error:
        tools["objects"] = unavailable(str(error))

    # No splice detector is reliable on camera photos yet (Decision 44).
    tools["splice"] = unavailable(SPLICE_OFF_NOTE)

    return tools


def summarise_metadata(
    record: dict[str, object],
) -> dict[str, object]:
    """The metadata a reviewer reads first."""

    exif = record.get("exif") or {}

    camera = " ".join(
        part
        for part in (exif.get("camera_make"), exif.get("camera_model"))
        if part
    )

    return {
        "format": record.get("image_format"),
        "size": f"{record.get('width')} x {record.get('height')}",
        "camera": camera or None,
        "capture_time": exif.get("capture_time"),
        "software": exif.get("software"),
        "gps": exif.get("gps"),
        "flags": record.get("metadata_flags", []),
    }


def run_photo_checks(
    path: Path,
    tools: dict[str, object],
) -> dict[str, object]:
    """Every photo check; one that fails is reported, the rest still run."""

    findings = {}

    def attempt(
        name: str,
        action,
    ) -> None:
        try:
            findings[name] = action()

        except Exception as error:
            findings[name] = {"error": str(error)}

    def copy_move() -> dict[str, object]:
        result = analyze_photo_copy_move(path)

        return {
            "status": copy_move_status(result["inliers"]),
            "matches": result["inliers"],
            "boxes": result["boxes"],
            "transform": result["transform"],
        }

    def splice() -> dict[str, object]:
        with Image.open(path) as image:
            image.load()
            is_jpeg = image.format in JPEG_FORMATS
            result = tools["splice"](image)

        return {
            "score": result["score"],
            "suspected": bool(result["suspected"]),
            "flag_level": result["flag_level"],
            "box": result["box"],
            "peak": result["peak"],
            "mask_share": result["mask_share"],
            "tiles": result.get("tiles", 1),
            "tiles_flagged": result.get("tiles_flagged", int(result["suspected"])),
            "jpeg": is_jpeg,
        }

    attempt(
        "metadata",
        lambda: summarise_metadata(
            extract_photo_record(path, source_root=path.parent)
        ),
    )
    attempt("file_structure", lambda: read_jpeg_structure(path))
    attempt("faces", lambda: tools["faces"](path))
    attempt("objects", lambda: tools["objects"](path))
    attempt("copy_move", copy_move)
    attempt("splice", splice)

    return findings


def findings_text(
    findings: dict[str, object],
) -> str:
    """The check results as short lines, for the model and for people."""

    lines = []

    def failed(
        label: str,
        value: object,
    ) -> bool:
        if isinstance(value, dict) and "error" in value:
            lines.append(f"{label}: not available ({value['error']})")
            return True

        return False

    metadata = findings.get("metadata", {})

    if not failed("Metadata", metadata):
        gps = metadata.get("gps")
        location = (
            f"GPS {gps.get('latitude')}, {gps.get('longitude')}"
            if isinstance(gps, dict) and gps.get("latitude") is not None
            else "no GPS"
        )

        lines.append(
            f"Metadata: {metadata.get('format')}, {metadata.get('size')} pixels; "
            f"camera {metadata.get('camera') or 'unknown'}; "
            f"taken {metadata.get('capture_time') or 'unknown'}; "
            f"software {metadata.get('software') or 'none recorded'}; {location}; "
            f"flags: {', '.join(metadata.get('flags') or []) or 'none'}"
        )

    structure = findings.get("file_structure", {})

    if not failed("File structure", structure):
        if structure.get("is_jpeg"):
            editor = structure.get("editor_hint")

            lines.append(
                f"File structure: JPEG saved at about quality "
                f"{structure.get('estimated_quality')}; "
                + (
                    f"an editing program is named in it ({editor})"
                    if editor
                    else "no editing program named in it"
                )
            )

        else:
            lines.append(
                f"File structure: not a JPEG ({structure.get('format')})"
            )

    faces = findings.get("faces", [])

    if not failed("Faces", faces):
        if not faces:
            lines.append("Faces: none found")

        else:
            described = [
                f"face {number} matches {face['match']} (similarity {face['similarity']})"
                if face.get("match")
                else f"face {number} matches no labelled person"
                for number, face in enumerate(faces, start=1)
            ]

            lines.append(
                f"Faces: {len(faces)} found; " + "; ".join(described)
            )

    objects = findings.get("objects", [])

    if not failed("Objects", objects):
        lines.append(
            "Objects (detector, confidence 0.35 or more): "
            + (
                ", ".join(
                    f"{item['label']} {item['score']:.2f}"
                    for item in objects
                )
                or "none"
            )
        )

    copy_move = findings.get("copy_move", {})

    if not failed("Copy-move", copy_move):
        if copy_move.get("status") == "none":
            lines.append("Copy-move check: no repeated region found")

        else:
            lines.append(
                f"Copy-move check: {copy_move['status']}, "
                f"{copy_move['matches']} matching points agree on one shift; "
                f"regions {copy_move['boxes']['a']} and {copy_move['boxes']['b']} "
                "(pixel boxes: left, top, right, bottom)"
            )

    splice = findings.get("splice", {})

    if not failed("Splice check", splice):
        tiles = splice.get("tiles") or 1
        where = f" in {splice.get('tiles_flagged')} of {tiles} full-resolution tiles" if tiles > 1 else ""

        verdict = (
            f"at or above its authors' rule {splice['flag_level']}: suspected{where}; "
            f"marked region {splice['box']} (pixel box: left, top, right, bottom), "
            f"{splice['mask_share']:.1%} of the photo"
            if splice["suspected"]
            else f"below its authors' rule {splice['flag_level']}: not flagged"
        )

        # The CASIA v2 measurements (Experiment 29), so the model weighs it right.
        lines.append(
            f"Splice check (PSCC-Net): probability edited {splice['score']:.3f}, {verdict}. "
            "On hand-made splices it flagged 0.7% of untouched JPEG photos but caught "
            "only 15% of spliced ones, so a flag is a lead to verify and no flag does "
            "not clear the photo."
            + (
                ""
                if splice.get("jpeg", True)
                else " This file is not a JPEG: uncompressed files were flagged far "
                "more often, edited or not, so a flag here is weaker."
            )
        )

    return "\n".join(lines)


PHOTO_TOOLS: dict[str, object] | None = None


def get_photo_tools() -> dict[str, object]:
    """Load the photo tools on first use and keep them for later questions."""

    global PHOTO_TOOLS

    if PHOTO_TOOLS is None:
        PHOTO_TOOLS = load_photo_tools()

    return PHOTO_TOOLS


def ask_photo(
    path: Path,
    question: str,
    server_url: str = DEMO_SERVER_URL,
    tools: dict[str, object] | None = None,
    sender=send_chat_request,
    findings: dict[str, object] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    """Run the checks (unless given), then ask the vision model.

    The last earlier questions and answers go before the new question,
    so "is she smiling?" follows on from "who is in it?".
    """

    started = time.perf_counter()

    if findings is None:
        findings = run_photo_checks(
            path,
            tools if tools is not None else get_photo_tools(),
        )

    checks_seconds = time.perf_counter() - started
    summary = findings_text(findings)

    earlier = []

    for turn in (history or [])[-HISTORY_TURNS:]:
        earlier += [
            {"role": "user", "content": turn["question"]},
            {"role": "assistant", "content": turn["answer"]},
        ]

    request = {
        "messages": [
            {
                "role": "system",
                "content": PHOTO_INSTRUCTIONS,
            },
            *earlier,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Automated check results:\n{summary}\n\n"
                            f"Question: {question}"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                "data:image/jpeg;base64,"
                                f"{prepare_image_payload(path)}"
                            ),
                        },
                    },
                ],
            },
        ],
        "temperature": 0.1,
        "max_tokens": PHOTO_ANSWER_TOKENS,
    }

    response = sender(
        request,
        server_url,
    )

    answer = response["choices"][0]["message"]["content"].strip()

    return {
        "file_name": path.name,
        "kind": "photo",
        "question": question,
        "answer": answer,
        "findings": findings,
        "findings_text": summary,
        "seconds": {
            "checks": round(checks_seconds, 1),
            "answering": round(
                time.perf_counter() - started - checks_seconds,
                1,
            ),
        },
    }


SMALL_TALK = (
    ("bye", re.compile(r"^(bye|goodbye|see you|that'?s all|that is all)$")),
    (
        "thanks",
        re.compile(
            r"^(thanks?( you)?|thank you( (very|so) much)?|thanks a lot|many thanks|thx|ty|cheers)$"
        ),
    ),
    ("hello", re.compile(r"^(hello|hi|hey|good (morning|afternoon|evening))$")),
    (
        "agree",
        re.compile(r"^(ok(ay)?|cool|great|nice|perfect|awesome|good|got it|understood|al(l )?right)$"),
    ),
)


def small_talk_reply(
    message: str,
    file_name: str,
    kind: str = "pdf",
) -> str | None:
    """A reply to thanks, greetings and the like; None for a real question.

    Sent to the model as a question, "thank you" produced a long,
    made-up summary, so such messages are answered here instead.
    """

    parts = [
        " ".join(part.split())
        for part in re.split(r"[,.!?;]+|\band\b", message.lower())
        if part.strip()
    ]

    found = []

    for part in parts:
        matched = [name for name, pattern in SMALL_TALK if pattern.match(part)]

        if not matched:
            return None

        found.append(matched[0])

    if not found:
        return None

    examples = {
        "photo": "what it shows, whether anyone is in it, or whether it looks altered",
        "pst": "who writes to whom, what a thread is about, or how many messages someone sent",
    }.get(kind, "what it is about, who is mentioned, or a specific detail")

    for name, reply in (
        ("bye", "Goodbye. Everything stays on this computer."),
        ("thanks", f"You're welcome. Ask me anything else about {file_name}, or open another file."),
        ("hello", f"Hello. Ask me about {file_name}: {examples}."),
        ("agree", f"Glad that helps. Ask another question about {file_name} whenever you like."),
    ):
        if name in found:
            return reply

    return None


def ask(
    path: Path,
    question: str,
    server_url: str = DEMO_SERVER_URL,
    findings: dict[str, object] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    """Answer a question about any supported file.

    history holds the earlier questions and answers about this file,
    oldest first, so follow-up questions can be understood.
    """

    reply = small_talk_reply(
        question,
        path.name,
        file_kind(path),
    )

    if reply is not None:
        return {
            "file_name": path.name,
            "kind": "chat",
            "question": question,
            "answer": reply,
            "notes": [],
            "seconds": {},
        }

    if file_kind(path) == "photo":
        return ask_photo(
            path,
            question,
            server_url,
            findings=findings,
            history=history,
        )

    return ask_document(
        path,
        question,
        server_url,
        history=history,
    )


def print_result(
    result: dict[str, object],
) -> None:
    """Print the answer, then what it rests on."""

    print()
    print("=" * 80)
    print(f"{result['file_name']}: {result['question']}")
    print("=" * 80)
    print(result["answer"])

    if result["kind"] == "chat":
        return

    for note in result.get("notes") or []:
        print(f"({note})")

    print()

    if result["kind"] == "photo":
        print("What the checks found:")

        for line in result["findings_text"].splitlines():
            print(f"  {line}")

    else:
        cited = [source for source in result["sources"] if source.get("cited", True)]
        others = [source for source in result["sources"] if not source.get("cited", True)]

        print("Sources cited:" if cited else "No passage cited.")

        for source in cited:
            print(f"  [Source {source['source']}] {source['location']}")
            print(f"    {source['excerpt'][:300]}")

        if others:
            print(
                "Also read, not cited: "
                + ", ".join(f"[{source['source']}] {source['location']}" for source in others)
            )

    seconds = result["seconds"]

    print()
    print(
        "Time: "
        + ", ".join(f"{step} {value} s" for step, value in seconds.items())
    )


def main() -> None:
    """Ask about a file from the command line; without a question, keep asking."""

    # Nothing may reach the internet: use the models already on this computer.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="Ask questions about a PDF, DOCX or photo, offline.",
    )

    parser.add_argument("file", type=Path)
    parser.add_argument("question", nargs="?", default=None)
    parser.add_argument("--server-url", default=DEMO_SERVER_URL)

    arguments = parser.parse_args()

    path = arguments.file.resolve()
    file_kind(path)

    if arguments.question:
        print_result(
            ask(path, arguments.question, arguments.server_url)
        )

        return

    findings = None
    history = []

    while True:
        question = input("\nQuestion (Enter to stop): ").strip()

        if not question:
            break

        result = ask(
            path,
            question,
            arguments.server_url,
            findings=findings,
            history=history,
        )

        # A photo's checks are the same for every question.
        findings = result.get("findings") or findings

        if result["kind"] != "chat":
            history.append({"question": question, "answer": result["answer"]})

        print_result(result)


if __name__ == "__main__":
    main()
