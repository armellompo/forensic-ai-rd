import unittest

from src.ingestion.emails.attachment_text import html_tables, pair_text_tables, table_lines
from src.rag.mailbox import keyword_focus, message_window


class TestTables(
    unittest.TestCase
):

    def test_a_data_table_pairs_each_value_with_its_heading(
        self,
    ):
        lines = table_lines([["Buyer", "Seller", "Deal No."], ["NOBLEGASMARKET", "ENA", "QR4832.1"], ["ENA", "NOBLEGASMARKET", "QW8324.3"]])

        self.assertEqual(lines[1], "Buyer NOBLEGASMARKET; Seller ENA; Deal No. QR4832.1")

    def test_a_row_label_under_an_empty_corner_cell_leads_its_row(
        self,
    ):
        lines = table_lines([["", "2002", "2006"], ["Mainline West", "98%", "90%"], ["San Juan Lateral", "95%", "76%"]])

        self.assertEqual(lines[2], "San Juan Lateral: 2002 95%; 2006 76%")

    def test_a_form_laid_out_in_a_grid_is_left_as_it_is(
        self,
    ):
        rows = [["COUNTERPARTY:", "Barge Line LLC", "CONTACT:"], ["ADDRESS:", "1701 E. Market St.", ""], ["", "Jeffersonville, IN", ""], ["PHONE:", "", ""], ["FAX:", "", ""]]

        self.assertEqual(table_lines(rows), ["COUNTERPARTY: | Barge Line LLC | CONTACT:", "ADDRESS: | 1701 E. Market St.", "Jeffersonville, IN", "PHONE:", "FAX:"])

    def test_a_table_typed_as_text_under_a_row_of_years_is_paired(
        self,
    ):
        lines = pair_text_tables(["Level by segment:", "2002 2003 2006", "San Juan Lateral 95% 95% 76%", "Strategy:", "Sell 2006 capacity now"])

        self.assertEqual(lines[2], "San Juan Lateral: 2002 95%; 2003 95%; 2006 76%")
        self.assertEqual(lines[3:], ["Strategy:", "Sell 2006 capacity now"])

    def test_html_tables_are_read_cell_by_cell(
        self,
    ):
        html = "<html><body><h1>Sheet 1</h1><table><tr><td>Buyer</td><td>Price</td></tr><tr><td>ENA</td><td>5.65</td></tr></table></body></html>"

        self.assertEqual(html_tables(html), [[["Buyer", "Price"], ["ENA", "5.65"]]])


def message(paragraphs):
    blocks = [{"block_number": 1, "block_type": "email_header", "normalized_text": "From: Rapp, Bill"}]
    blocks += [{"block_number": number, "block_type": "email_body", "normalized_text": text} for number, text in enumerate(paragraphs, start=2)]

    return {"blocks": blocks, "message_label": "Message 1: from Rapp Bill"}


class TestFocus(
    unittest.TestCase
):

    def test_the_paragraphs_sharing_most_words_with_the_question_are_found(
        self,
    ):
        letter = message(["Dear all, " + " ".join(["please see the attached papers"] * 15), "This guaranty is made by Enron Corp.", "WHEREAS, Forest Oil Corporation, a New York corporation, and Enron North America Corp. are parties", "Notices go to Denver, Colorado."])

        self.assertEqual(keyword_focus(letter, "In which state is Forest Oil Corporation incorporated, according to the Enron guaranty?", set())[0], 4)

    def test_a_second_paragraph_found_is_not_crowded_out_by_the_first(
        self,
    ):
        filler = [" ".join(["filler"] * 60) for _ in range(6)]
        long = message(["Top line."] + ["The first paragraph found."] + filler + ["No problem. U can directly deliver storage devices that stored it."])
        window = message_window(long, [3, 10], set(), words=200)

        self.assertIn("The first paragraph found.", window)
        self.assertIn("deliver storage devices", window)

    def test_every_paragraph_found_comes_before_any_neighbour(
        self,
    ):
        # Experiment 56, deep-06: the first paragraph's long neighbour used the
        # room, and the second paragraph found was cut before the answer.
        filler = [" ".join(["filler"] * 60) for _ in range(6)]
        mail = message(["Top line."] + ["The first paragraph found."] + [" ".join(["neighbour"] * 150)] + filler + ["Transwestern offered the capacity at issue on its web site at the recourse rate."])
        window = message_window(mail, [3, 11], set(), words=200)

        self.assertIn("web site at the recourse rate", window)

    def test_a_row_of_numbers_is_not_a_heading_row(
        self,
    ):
        from src.ingestion.emails.attachment_text import table_lines

        # The real headings span three columns each; the first data row must not replace them.
        lines = table_lines(
            [
                ["Month", "TW", "", "", "El Paso", "", "", "PGT", "", "", "Kern River", "", ""],
                ["Oct-01", "945", "1,090", "87%", "2,099", "3,530", "59%", "1,703", "1,833", "93%", "740", "700", "106%"],
                ["Dec-00", "1,105", "1,090", "101%", "2,621", "3,530", "74%", "1,735", "1,833", "95%", "520", "700", "74%"],
            ]
        )

        self.assertEqual(lines[2], "Dec-00 | 1,105 | 1,090 | 101% | 2,621 | 3,530 | 74% | 1,735 | 1,833 | 95% | 520 | 700 | 74%")


if __name__ == "__main__":
    unittest.main()
