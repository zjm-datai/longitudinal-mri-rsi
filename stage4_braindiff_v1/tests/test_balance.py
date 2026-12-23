import unittest
from collections import Counter

from braindiff_rsi.balance import balanced_epochs, prior_adjust
from braindiff_rsi.train import LABELS


class BalanceTest(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(change=k,case_id=k+str(i),patient_uid=k+str(i),partition='train')
                   for k,n in zip(LABELS,(6,4,10,12,38)) for i in range(n)]

    def test_exposure(self):
        a,b = (balanced_epochs(self.rows,17) for _ in range(2))
        counts=Counter()
        for _ in range(30):
            items=next(a)
            self.assertEqual(items,next(b))
            self.assertEqual(Counter(r['change'] for r in items),{k:14 for k in LABELS})
            counts.update(r['case_id'] for r in items)
        for k in LABELS:
            group=[counts[r['case_id']] for r in self.rows if r['change']==k]
            self.assertGreater(min(group),0)
            self.assertLessEqual(max(group)-min(group),1)

    def test_no_validation(self):
        self.rows[0]['partition']='validation'
        with self.assertRaises(ValueError):
            next(balanced_epochs(self.rows,17))

    def test_adjustment(self):
        counts=Counter(r['change'] for r in self.rows)
        detail={r['case_id']:{'normal':{'probs':[.15,.22,.17,.16,.30]}} for r in self.rows}
        for mode,expected in [('natural','resolved'),('balanced','stable'),('balanced_ce','stable')]:
            self.assertEqual(prior_adjust(self.rows,detail,counts,mode)['predictions'],{expected:70})
