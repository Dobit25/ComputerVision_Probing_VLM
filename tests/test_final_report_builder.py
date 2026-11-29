import unittest

from vlm_probe import final_report_builder as fb


class FinalReportBuilderTests(unittest.TestCase):
    def test_number_formatting_uses_ascii_hyphen(self):
        self.assertEqual(fb.signed(-0.531), '-0.53')
        self.assertEqual(fb.signed(1.2), '+1.20')
        self.assertEqual(fb.ci([-2.14, -0.98]), '[-2.14, -0.98]')
        self.assertEqual(fb.count(46948), '46,948')
        for text in (fb.signed(-1), fb.ci([-1, 2])):
            self.assertFalse(any(ch in fb.FORBIDDEN for ch in text))

    def test_numbers_are_boxed_against_line_breaks(self):
        tex = fb.numbers_tex({'RTest': '[-2.14, -0.98]', 'RName': 'Bombay'})
        self.assertIn(r'\newcommand{\RTest}{\mbox{[-2.14, -0.98]}}', tex)
        self.assertIn(r'\newcommand{\RName}{Bombay}', tex)

    def test_author_initials(self):
        self.assertEqual(fb.initials('Jawahar, C. V.'), 'C. V. Jawahar')
        self.assertEqual(fb.initials('Zhang, Bo-Wen'), 'B.-W. Zhang')
        self.assertEqual(fb.initials('Van Gool, Luc'), 'L. Van Gool')

    def test_bibliography_entries_format_with_hyphens_only(self):
        bib = fb.parse_bib(fb.BIB.read_text(encoding='utf-8'))
        self.assertEqual(len(bib), 25)
        for key, entry in bib.items():
            ref = fb.format_reference(key, entry)
            self.assertIn(entry['year'], ref)
            self.assertNotIn('--', ref)
            self.assertFalse(any(ch in fb.FORBIDDEN for ch in ref), key)
        self.assertIn('Findings of ACL', fb.format_reference('chen2023altclip', bib['chen2023altclip']))
        self.assertIn(r'pp.~\mbox{5228-5238}', fb.format_reference('thrush2022winoground', bib['thrush2022winoground']))

    def test_references_follow_citation_order(self):
        bib = fb.parse_bib(fb.BIB.read_text(encoding='utf-8'))
        tex = fb.references_tex(r'\cite{lin2014coco} then \cite{radford2021clip,lin2014coco}', bib)
        self.assertLess(tex.index(r'\bibitem{lin2014coco}'), tex.index(r'\bibitem{radford2021clip}'))
        with self.assertRaises(ValueError):
            fb.references_tex(r'\cite{not_a_key}', bib)

    def test_report_is_in_sync_with_audited_artifacts(self):
        self.assertEqual(fb.check(), [])


if __name__ == '__main__':
    unittest.main()
