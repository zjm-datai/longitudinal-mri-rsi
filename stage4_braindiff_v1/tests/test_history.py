import unittest
from scripts.audit_history import assess, index_studies


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(study_t0='a', study_t1='b', date_t0='2020-01-01', date_t1='2020-05-01',
                        prior_report='Right temporal lesion.', current_report='Right temporal mass increased.',
                        t1_evidence='Right temporal mass increased.')
        self.studies = {'a':{'2020-01-01'},'b':{'2020-05-01'}}

    def test_later_visit_does_not_change_prior(self):
        result = assess(self.row, dict(self.studies, c={'2021-01-01'}))
        self.assertTrue(result['sole_prior_and_matching_site'])
        self.assertFalse(result['exactly_two_indexed'])

    def test_confounders(self):
        for alt in (set(), {None}, {'2019-01-01'}, {'2020-01-01'}, {'2020-02-12'}, {'2020-05-01'}):
            self.assertFalse(assess(self.row, dict(self.studies,c=alt))['sole_earlier_indexed'])
        self.assertTrue(assess(self.row, dict(self.studies,c={'2020-02-12'}))['intervening_study'])

    def test_shared_anatomy_insufficient(self):
        for text in ('No right temporal lesion.', 'Right temporal lesions.', 'Right temporal lobe.',
                     'Right temporal mass. Left frontal mass.'):
            result = assess(dict(self.row,prior_report=text),self.studies)
            self.assertTrue(result['any_shared_site'])
            self.assertFalse(result['sole_prior_and_matching_site'])

    def test_duplicate_series_and_wrong_patient(self):
        split = dict(patient_uid='p',study_uid='s',split='train')
        series = dict(split,anon_study_date='20200501')
        self.assertEqual(index_studies({'p'},[split],[series,series])['p']['s'],{'2020-05-01'})
        with self.assertRaises(ValueError):
            index_studies({'p'},[split],[dict(series,patient_uid='other')])
