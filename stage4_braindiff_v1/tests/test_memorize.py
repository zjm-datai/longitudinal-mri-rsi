import unittest

import torch

from braindiff_rsi.memorize import select, stable_fit, monitor
from braindiff_rsi.spatial_pilot import fit
from braindiff_rsi.train import LABELS, TrainConfig


class MemorizeTests(unittest.TestCase):
    def setUp(self):
        self.pool = [dict(case_id=k+str(i), patient_uid=k+str(i), change=k, current_report='private',
                          partition='train' if i<3 else 'validation') for k in LABELS for i in range(4)]

    def test_select(self):
        rows = select(self.pool)
        self.assertEqual(rows,select(self.pool[::-1]))
        self.assertTrue(all('current_report' not in r and r['partition']=='train' for r in rows))
        for label in LABELS:
            self.assertEqual(sum(r['change']==label for r in rows),2)
        with self.assertRaises(ValueError):
            select(self.pool[2:])
        with self.assertRaises(ValueError):
            select(self.pool+[dict(self.pool[0],case_id='other',partition='test')])

    def test_stop(self):
        curve = [dict(epoch=e,correct=10) for e in (30,40,50,60)]
        self.assertFalse(stable_fit(curve[:3]))
        self.assertTrue(stable_fit(curve))
        curve[2]['correct']=9
        self.assertFalse(stable_fit(curve))

    def test_monitor_does_not_change_fit(self):
        rows = select(self.pool)
        cache = {r['case_id']:(torch.randn(2,8,768),torch.ones(2,8,dtype=torch.bool)) for r in rows}
        curve = []
        args = (rows,cache,'latest_only',TrainConfig(epochs=11),lambda:None)
        a = fit(*args)
        b = fit(*args,after_epoch=monitor(rows,cache,curve))
        self.assertEqual(a[1:],b[1:])
        self.assertEqual(curve[0]['steps'],30)
        self.assertEqual(len(curve),1)
