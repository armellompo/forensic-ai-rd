import unittest

from src.rag.mailbox import date_terms, keyword_focus, keyword_ranking, search_terms


# A first paragraph as long as the opening every window shows, so the paragraphs after it are chosen on their merits.
OPENING = " ".join(["Please find attached the latest version for your review"] * 7)


def message(paragraphs, sender="Kim Lee"):
    return {
        "email": {"sender": {"name": sender, "email": None}},
        "blocks": [{"block_number": "1", "block_type": "email_header", "normalized_text": f"From: {sender}"}]
        + [
            {"block_number": str(number), "block_type": "attachment", "normalized_text": text}
            for number, text in enumerate(paragraphs, start=2)
        ],
    }


class TestDateTerms(
    unittest.TestCase
):

    def test_one_month_whatever_the_form(
        self,
    ):
        for text in ["March 2001", "Mar-01", "Mar '01", "3/2001", "Mar. 2001"]:
            self.assertEqual(date_terms(text), {"ym200103"}, text)

    def test_a_day_also_gives_its_month(
        self,
    ):
        for text in ["3/15/01", "2001-03-15", "15-Mar-01", "March 15, 2001", "15 March 2001", "15th of March 2001"]:
            self.assertEqual(date_terms(text), {"ym200103", "ymd20010315"}, text)

    def test_unclear_forms_give_nothing(
        self,
    ):
        # "Mar 01" may be the first of March; "decided" is not December.
        for text in ["Mar 01", "Decided 2001", "at 10:30 on 3/4", "13/13/2001"]:
            self.assertEqual(date_terms(text), set(), text)

        self.assertEqual(date_terms("13/2/2001"), {"ym200102", "ymd20010213"})

    def test_dates_are_search_terms(
        self,
    ):
        self.assertIn("ym200103", search_terms("How much was nominated for March 2001?"))


class TestRareWordsChooseTheParagraph(
    unittest.TestCase
):

    def test_title_words_do_not_crowd_out_the_answer(
        self,
    ):
        # Experiment 52: in a 67-paragraph agreement, its title words are in
        # many paragraphs; the definition asked about is in one.
        paragraphs = [f"Section {n}. Under this Questar Southern Trails hub interconnect agreement, the parties agree to clause {n}." for n in range(20)]
        paragraphs.insert(12, "\"British Thermal Unit\" or \"Btu\" means the amount of heat required to raise one pound of water by one degree under this agreement.")
        mail = message(paragraphs)

        focus = keyword_focus(mail, "How does the Questar Southern Trails hub interconnect agreement define a British Thermal Unit?", set())

        self.assertEqual(focus[0], "14")

    def test_a_month_written_differently_finds_its_row(
        self,
    ):
        rows = [f"{month}-01: Delivery Point SOCAL Needles; Nominated {1000 + number}" for number, month in enumerate(["Jan", "Feb", "Mar", "Apr", "May"])]
        mail = message([OPENING] + rows)

        focus = keyword_focus(mail, "How much was nominated at SOCAL Needles for March 2001?", set())

        self.assertEqual(focus[0], "5")

    def test_a_date_alone_is_enough(
        self,
    ):
        mail = message(["Totals by month. " + OPENING, "Mar-01 | 3,990,862", "Apr-01 | 4,100,000"])

        self.assertEqual(keyword_focus(mail, "What was the figure for March 2001?", set()), ["3"])

    def test_the_second_choice_brings_words_not_shown_yet(
        self,
    ):
        # Experiment 56, deep-04: both places went to paragraphs repeating the
        # agreement's title; the answer said "increasing", the search "increase".
        mail = message(
            [
                OPENING,
                "This First Amendment to ISDA Master Agreement is made between Merced Irrigation District and Enron North America Corp.",
                "Attached is the proposed First Amendment to ISDA Master Agreement for Merced Irrigation District.",
                "Section 7 notices go to the addresses in the Schedule.",
                "E. Section 1(b) of the Enron Guaranty is hereby amended by increasing the dollar amount to $50,000,000.",
            ]
        )

        focus = keyword_focus(mail, "Enron guaranty increase, ISDA master agreement, Merced Irrigation District, first amendment", set())

        self.assertEqual(focus, ["3", "6"])

    def test_the_row_named_by_its_date_beats_the_column_headings(
        self,
    ):
        # Experiment 56, tbl-05: the headings shared four words each, the row only "May-03".
        mail = message(
            [
                OPENING,
                "Pipeline/ | Announced (A) | Docket | Capacity | Estimated | Status | Projected",
                "Project | Filed (F) | No. | (Mmcf/d) | Del. Pt. | Costs (Millions) | In-Service Date | Status/Comments",
                "Questar - Southern Trails | 01/19/99 (F) | CP99-163-000 | $155 | Jun-02",
                "Kern River | 08/01/01 (F) | CP01-422 | 885 | CA Border | 1.26 Billion | 885 | May-03",
            ]
        )

        focus = keyword_focus(mail, "What is the estimated cost of the pipeline project with an in-service date of May 2003?", set())

        self.assertIn("6", focus)

    def test_word_endings(
        self,
    ):
        from src.rag.mailbox import stem

        self.assertEqual({stem(word) for word in ["increase", "increasing", "increased"]}, {"increas"})
        self.assertEqual({stem(word) for word in ["agree", "agreed", "agreeing"]}, {"agre"})
        self.assertEqual({stem(word) for word in ["rate", "rates"]}, {"rate"})

    def test_messages_are_ranked_with_their_dates(
        self,
    ):
        mails = [message(["Volumes for Feb-01 attached."]), message(["Volumes for Mar-01 attached."])]

        self.assertEqual(keyword_ranking("Volumes for March 2001", mails, set())[0], 1)


if __name__ == "__main__":
    unittest.main()
