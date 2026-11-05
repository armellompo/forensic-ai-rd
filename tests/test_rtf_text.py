import unittest

from src.ingestion.emails.pst_ingest import html_to_text
from src.ingestion.emails.rtf_text import rtf_content, rtf_kind, rtf_to_text


BACKSLASH = chr(92)


# Shaped like Outlook's rich-text editor output.
NATIVE = (
    r"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0\fswiss\fcharset0 Arial;}}"
    r"{\colortbl ;\red0\green0\blue255;}{\*\generator Riched20 10.0.19041;}"
    r"\viewkind4\uc1\pard\f0\fs20 Meet at 10:00 in Salt Lake.\par"
    "\r\n"
    r"Caf\'e9 costs " + BACKSLASH + r"u8364? 5 \endash  ok.\par"
    r"{\pict\wmetafile8 0102030405}"
    r"Braces \{ and \} stay.\par}"
)

# Shaped like [MS-OXRTFEX] HTML encapsulation.
WRAPPED_HTML = (
    r"{\rtf1\ansi\ansicpg1252\fromhtml1 \deff0{\fonttbl {\f0\fswiss\fcharset0 Arial;}}"
    "\r\n"
    r"{\*\htmltag19 <html>}{\*\htmltag34 <head>}{\*\htmltag177 <style>p \{color:red\}</style>}"
    r"{\*\htmltag41 </head>}{\*\htmltag50 <body>}\htmlrtf {\htmlrtf0"
    "\r\n"
    r"{\*\htmltag64 <p>}\htmlrtf {\htmlrtf0 The data room is in Salt Lake City\htmlrtf\par\htmlrtf0 "
    r"{\*\htmltag72 </p>}\htmlrtf }\htmlrtf0"
    "\r\n"
    r"{\*\htmltag64 <p>}\htmlrtf {\htmlrtf0 Caf\'e9 &amp; tea{\*\htmltag72 </p>}\htmlrtf }\htmlrtf0"
    r"{\*\htmltag58 </body>}{\*\htmltag27 </html>}}"
)

WRAPPED_TEXT = r"{\rtf1\ansi\ansicpg1252\fromtext \deff0{\fonttbl{\f0\fmodern Courier New;}}\f0\fs20 Line one\par Line two\par}"


class TestRtfText(
    unittest.TestCase
):

    def test_the_kind_comes_from_the_opening(
        self,
    ):
        self.assertEqual(rtf_kind(NATIVE), "rtf")
        self.assertEqual(rtf_kind(WRAPPED_HTML), "html")
        self.assertEqual(rtf_kind(WRAPPED_TEXT), "text")

    def test_ordinary_rtf_keeps_its_text_and_characters(
        self,
    ):
        text, source = rtf_to_text(NATIVE, html_to_text)

        self.assertEqual(source, "rtf")
        self.assertEqual(
            text,
            "Meet at 10:00 in Salt Lake.\nCafé costs € 5 – ok.\nBraces { and } stay.",
        )

    def test_tables_pictures_and_generator_are_skipped(
        self,
    ):
        content = rtf_content(NATIVE)

        for hidden in ("Arial", "Riched20", "0102030405", "red0"):
            self.assertNotIn(hidden, content)

    def test_wrapped_html_is_rebuilt_then_read_as_html(
        self,
    ):
        content = rtf_content(WRAPPED_HTML)

        self.assertIn("<p>The data room is in Salt Lake City</p>", content)
        self.assertIn("p {color:red}", content)

        text, source = rtf_to_text(WRAPPED_HTML, html_to_text)

        self.assertEqual(source, "rtf-html")
        self.assertIn("The data room is in Salt Lake City", text)
        self.assertIn("Café & tea", text)
        self.assertNotIn("color:red", text)

    def test_wrapped_text_keeps_its_lines(
        self,
    ):
        self.assertEqual(rtf_to_text(WRAPPED_TEXT, html_to_text), ("Line one\nLine two", "rtf-text"))


if __name__ == "__main__":
    unittest.main()
