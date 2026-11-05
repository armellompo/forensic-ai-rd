"""Plain text from an Outlook RTF body.

Outlook keeps some messages with no plain-text or HTML body, only a
compressed RTF one (pypff hands it over decompressed). That RTF is one of:

- HTML wrapped in RTF ("\\fromhtml1", [MS-OXRTFEX]): the original HTML is
  rebuilt from the {\\*\\htmltag ...} groups and the text outside
  \\htmlrtf ... \\htmlrtf0 runs, then turned into text like any HTML body;
- plain text wrapped in RTF ("\\fromtext");
- ordinary RTF, written by Outlook's rich-text editor.

Formatting tables, pictures and embedded objects are skipped. Characters
come from \\'hh escapes (in the document's code page) and \\uN escapes.
"""

import re


# Groups whose content is never text.
SKIPPED_DESTINATIONS = {
    "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "objdata",
    "header", "footer", "headerl", "headerr", "footerl", "footerr",
    "listtable", "listoverridetable", "rsidtbl", "generator", "xmlnstbl",
    "themedata", "colorschememapping", "datastore", "latentstyles",
    "filetbl", "revtbl", "pgdsctbl", "fldinst", "mmathPr", "operator",
    "author", "title", "subject", "comment", "doccomm", "bkmkstart", "bkmkend",
}

# Control words that stand for characters.
CHARACTERS = {
    "par": "\n", "line": "\n", "sect": "\n", "page": "\n", "row": "\n",
    "tab": "\t", "cell": "\t",
    "emdash": "\u2014", "endash": "\u2013", "bullet": "\u2022",
    "lquote": "\u2018", "rquote": "\u2019", "ldblquote": "\u201c", "rdblquote": "\u201d",
    "emspace": " ", "enspace": " ", "qmspace": " ", "~": "\xa0", "_": "-", "-": "",
}

TOKEN = re.compile(
    r"\\(?P<word>[a-zA-Z]+)(?P<number>-?\d+)? ?"
    r"|\\'(?P<hex>[0-9a-fA-F]{2})"
    r"|\\(?P<symbol>[^a-zA-Z])"
    r"|(?P<brace>[{}])"
    r"|(?P<newline>[\r\n]+)"
    r"|(?P<text>[^\\{}\r\n]+)"
)
TOKEN_KINDS = ("word", "hex", "symbol", "brace", "newline", "text")


def rtf_kind(
    rtf: str,
) -> str:
    """'html', 'text' or 'rtf': what the RTF wraps, from its opening."""

    opening = rtf[:1024]

    if "\\fromhtml" in opening:
        return "html"

    if "\\fromtext" in opening:
        return "text"

    return "rtf"


def rtf_content(
    rtf: str,
) -> str:
    """The text the RTF carries; for wrapped HTML, the HTML itself."""

    from_html = rtf_kind(rtf) == "html"

    match = re.search(r"\\ansicpg(\d+)", rtf[:1024])
    code_page = f"cp{match.group(1)}" if match else "cp1252"

    try:
        "".encode(code_page)

    except LookupError:
        code_page = "cp1252"

    output = []
    pending_bytes = bytearray()

    # Per group: skipping it, inside \htmlrtf, characters after \u to drop.
    state = {"skip": False, "suppress": False, "uc": 1}
    stack = []
    fallback = 0
    group_start = False
    starred = False

    def flush_bytes():
        if pending_bytes:
            output.append(pending_bytes.decode(code_page, errors="replace"))
            pending_bytes.clear()

    def emit(text: str):
        if not state["skip"] and not state["suppress"]:
            output.append(text)

    for token in TOKEN.finditer(rtf):
        # (lastgroup would name "number" for a word such as \par0.)
        kind = next(name for name in TOKEN_KINDS if token.group(name) is not None)
        value = token.group(kind)

        if kind != "hex":
            flush_bytes()

        # Characters standing in for the last \u character are dropped.
        if fallback and kind in ("hex", "text", "symbol"):
            if kind == "text":
                dropped = min(fallback, len(value))
                fallback -= dropped
                value = value[dropped:]

                if not value:
                    continue

            else:
                fallback -= 1
                continue

        if kind == "brace":
            if value == "{":
                stack.append(dict(state))
                group_start = True
                starred = False

            else:
                state = stack.pop() if stack else state
                group_start = False

            continue

        if kind == "newline":
            continue

        if kind == "symbol":
            if value == "*" and group_start:
                starred = True
                continue

            if value in "\\{}":
                emit(value)

            elif value in CHARACTERS:
                emit(CHARACTERS[value])

            group_start = False
            continue

        if kind == "hex":
            if not state["skip"] and not state["suppress"]:
                pending_bytes.append(int(value, 16))

            group_start = False
            continue

        if kind == "text":
            emit(value)
            group_start = False
            continue

        # A control word.
        word = value
        number = token.group("number")

        if group_start:
            # The first word of a group says what the group is.
            if from_html and word in ("htmltag", "mhtmltag") and starred:
                state["skip"] = False
                state["suppress"] = False
                state["tag"] = True

            elif starred or word in SKIPPED_DESTINATIONS:
                state["skip"] = True

            group_start = False
            starred = False

            if state.get("tag"):
                continue

        if word == "htmlrtf":
            state["suppress"] = number != "0"

        elif word == "uc" and number is not None:
            state["uc"] = int(number)

        elif word == "u" and number is not None:
            code = int(number)
            emit(chr(code + 65536 if code < 0 else code))
            fallback = state["uc"]

        elif word in CHARACTERS:
            # Inside an HTML tag group, line breaks are not the message's.
            if not state.get("tag"):
                emit(CHARACTERS[word])

    flush_bytes()

    return "".join(output)


def rtf_to_text(
    rtf: str,
    html_to_text,
) -> tuple[str, str]:
    """Readable text and its source ('rtf-html', 'rtf-text' or 'rtf')."""

    kind = rtf_kind(rtf)
    content = rtf_content(rtf)

    if kind == "html":
        return html_to_text(content), "rtf-html"

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in content.replace("\r", "").split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    return text, "rtf-text" if kind == "text" else "rtf"
