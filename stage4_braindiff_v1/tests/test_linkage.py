import unittest

from scripts.audit_linkage import flags


def case(comparison, old='Left frontal lesion 2 mm.', new='Left frontal lesion increased to 5 mm.'):
    return dict(date_t0='2021-01-02', date_t1='2021-02-01', interval_days=30,
                t0_evidence=old, t1_evidence=new, change='increased', prior_report=old,
                current_report=comparison+'\n'+new)


class LinkageTests(unittest.TestCase):
    def test_ambiguous_dates_never_auto_accepted(self):
        for text in ('Compared with 01/02/2021.', 'Comparison: 2021-01-02 and 2020-05-01.',
                     'Compared with [redacted].', 'Exam: 2021-01-02.',
                     'Comparison: 2021-01-02, 29 days ago.'):
            self.assertFalse(flags(case(text))['unambiguous_time_hint'])

    def test_textual_match_only_generates_review_hint(self):
        for text in ('Comparison: 2021-01-02.', 'Since January 2, 2021.', 'Compared with MRI 30 days ago.'):
            result = flags(case(text))
            self.assertTrue(result['size_review_candidate'])
            self.assertNotIn('direction_swap_verified', result)

    def test_multiple_or_different_lesions(self):
        for old in ('Right frontal lesion 2 mm.', 'Multiple left frontal lesions 2 mm.',
                    'No left frontal lesion measuring 2 mm.', 'Left parietal lesion 2 mm.'):
            self.assertFalse(flags(case('Comparison: 2021-01-02.', old))['size_review_candidate'])

    def test_disappearance_cannot_be_inferred(self):
        row = case('Comparison: 2021-01-02.')
        row['change'] = 'resolved'
        self.assertFalse(flags(row)['size_review_candidate'])
        row['prior_report'] = ''
        with self.assertRaises(ValueError):
            flags(row)
