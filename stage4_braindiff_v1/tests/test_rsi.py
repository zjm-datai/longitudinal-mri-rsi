import unittest

from braindiff_rsi.rsi import propose_tasks, validate_tasks


class RSITaskTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {"case_id": "a", "partition": "train", "change": "increased", "direction_swap_verified": True},
            {"case_id": "b", "partition": "train", "change": "stable"},
            {"case_id": "v", "partition": "validation", "change": "new", "direction_swap_verified": True},
        ]
        for row in self.cases:
            row.update(patient_uid='p'+row['case_id'], modality='FLAIR', prior_report='synthetic')

    def test_only_training_errors_and_verified_swaps(self):
        errors = [
            {"case_id": "a", "error_type": "direction_confusion", "severity": 2},
            {"case_id": "v", "error_type": "direction_confusion", "severity": 99},
            {"case_id": "c", "error_type": "history_harm", "severity": 1},
        ]
        tasks = propose_tasks(self.cases, errors)
        kinds = [(task["task_type"], task["case_id"]) for task in tasks]
        self.assertIn(("direction_swap", "a"), kinds)
        self.assertNotIn(("direction_swap", "v"), kinds)
        self.assertNotIn(("history_control", "c"), kinds)
        direction = next(task for task in tasks if task["task_type"] == "direction_swap")
        self.assertEqual(direction["expect_change"], "decreased")
        validate_tasks(tasks, cases=self.cases)

    def test_unverified_direction_never_creates_a_flip(self):
        cases = [dict(self.cases[0], direction_swap_verified=False)]
        tasks = propose_tasks(cases, [{"case_id": "a", "error_type": "direction_confusion"}])
        self.assertEqual(tasks, [])

    def test_history_alternates_dropout_and_wrong_patient(self):
        cases = self.cases
        first = propose_tasks(cases, [{"case_id": "a", "error_type": "history_harm"}],
                              history_counts={("history_control", "a"): 0})
        second = propose_tasks(cases, [{"case_id": "a", "error_type": "history_harm"}],
                               history_counts={("history_control", "a"): 1})
        self.assertEqual(first[0]["history_mask"], "no_prior")
        self.assertEqual(second[0]["history_mask"], "wrong_patient")
        self.assertEqual(second[0]['donor_case_id'], 'b')
        for bad in ('a','v'):
            with self.assertRaises(ValueError):
                validate_tasks([dict(second[0],donor_case_id=bad)], cases=cases)
        cases[1]['modality'] = 'T2w'
        with self.assertRaises(ValueError):
            validate_tasks(second, cases=cases)

    def test_validation_partition_cannot_be_smuggled_in(self):
        tasks = [{"task_type": "stable_rehearsal", "case_id": "v", "partition": "validation"}]
        with self.assertRaises(ValueError):
            validate_tasks(tasks, cases=self.cases)

    def test_recheck_against_source(self):
        flip = propose_tasks(self.cases, [dict(case_id='a',error_type='direction_confusion')])[0]
        for changes in (dict(expect_change='new'), dict(current_report='leak'), dict(source_change='stable')):
            with self.assertRaises(ValueError):
                validate_tasks([dict(flip, **changes)], cases=self.cases)
        self.cases[0]['direction_swap_verified'] = False
        with self.assertRaises(ValueError):
            validate_tasks([flip], cases=self.cases)

    def test_patient_overlap_and_unverified_rewrite(self):
        self.cases[0]['text_evidence_verified'] = True
        rewrite = propose_tasks(self.cases, [dict(case_id='a',error_type='status_text_conflict')])[0]
        self.cases[0].pop('text_evidence_verified')
        with self.assertRaises(ValueError):
            validate_tasks([rewrite], cases=self.cases)
        self.cases[-1]['patient_uid'] = self.cases[0]['patient_uid']
        with self.assertRaises(ValueError):
            propose_tasks(self.cases, [])


if __name__ == "__main__":
    unittest.main()
