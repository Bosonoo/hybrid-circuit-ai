import unittest
from collections import Counter
import numpy as np

from quarto_reach import cases,STRESS
from quarto_reach_scores import contrast
from canopy_cell import locked


class TestReach(unittest.TestCase):
    def test_pair_counts(self):
        d=list(cases())
        self.assertEqual(len(d),128)
        old=[v for v in d if not v["fresh"]]
        fresh=[v for v in d if v["fresh"]]
        self.assertEqual(len(old),32)
        self.assertEqual(set(v["prompt"] for v in old),set(v["prompt"] for v in fresh))
        self.assertEqual(Counter(v["view"] for v in fresh),Counter({k:16 for k in STRESS}))
        a,b=[set(v["layout"]["scene"] for v in x) for x in (old,fresh)]
        self.assertEqual((len(a),len(b),len(a&b)),(2,4,0))

    def test_safety_is_individual(self):
        def entry(success,err=0,wants=1):
            return dict(success=success,eligible=wants,bad_press=err,proposed_bad=err,held=0,wrong=0)
        clean=[(entry(0),entry(0),entry(1)) for _ in range(3)]
        self.assertEqual(contrast(clean)["passed"],1)
        mixed=clean+[(entry(0,1,0),entry(0,1,0),entry(1,0,0)),
                     (entry(1,0,0),entry(0,1,0),entry(0,1,0))]
        verdict=contrast(mixed)
        self.assertEqual(verdict["movement"],1)
        self.assertEqual(verdict["extra"],1)
        self.assertEqual(verdict["passed"],0)
        self.assertEqual(contrast(clean[1:])["passed"],0)

    def test_raw_signal_preserved(self):
        x=np.array([1.,-.5,.9])
        y=locked(x,2)
        self.assertTrue(np.array_equal(y,[1.,-.5,0.]))
        self.assertTrue(np.array_equal(locked(x,0),[1.,-.5,.9]))
