import math
import unittest

import torch
from strip import entropy, parse, summary


class TestStrip(unittest.TestCase):
    def test_entropy(self):
        x = torch.tensor([[0.,0.],[20.,0.]])
        values = entropy(torch.nn.Identity(), x, torch.zeros(2,2))
        self.assertAlmostEqual(values[0].item(),math.log(2),places=6)
        self.assertLess(values[1],1e-5)

    def test_thresholds(self):
        base = dict(input_auc=.75,input_fpr=0.,input_tpr=.5,target_rate=1.)
        rows = [dict(base,label=0,gap=.1,gaussian=.05),dict(base,label=1,gap=.12,gaussian=.04)]
        result = summary(rows)
        self.assertEqual(result['gap']['f1'],1)
        self.assertEqual(result['gaussian']['auc'],0)
        self.assertEqual(result['gaussian']['fpr'],0)

    def test_config(self):
        args = parse('--data d --poison p --benign b --backdoored a --output o.json --ids 1 2'.split())
        self.assertEqual(args.ids,[1,2])
