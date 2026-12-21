"""Sanity tests for certainty bounds and rejected comparisons."""
import math
import unittest
import numpy as np
from certainty_scores import bounds,inspect,sig,total


class Testing(unittest.TestCase):
    def test_bound_contains_actual_products(self):
        rng=np.random.default_rng(3217)
        for n in range(1,13):
            for v in (rng.random(n),rng.uniform(.994,1,n),np.ones(n),np.zeros(n)):
                low,high=bounds(dict(pieces=n,stop=True,mean=float(v.mean()),least=float(v.min())))
                self.assertLessEqual(low,math.prod(v))
                self.assertGreaterEqual(high,math.prod(v))
        self.assertEqual(bounds(dict(pieces=4,stop=0,mean=1,least=1)),(0.,0.))

    def test_same_answer_opposite_correctness(self):
        record=dict(stop=1,mean=.9999,least=.9998,pieces=5,entropy=.01,answer=sig("Twin"),exact=0)
        test=dict(direct=record,choice=2,route=[0,0,1,0],pages={"original":{"exact":1}})
        r=dict(first=2,initial=test["route"],page_calls=0,complete=0)
        row=dict(origin="Hero",fresh="Twin")
        a=inspect(test,{"side":r},{"side":""},"side",row,1)
        self.assertEqual((a["other95"],a["wrong99"],a["available"],a["passed"]),(1,1,1,0))
        test["direct"]["exact"]=1
        b=inspect(test,{"revision":r},{"revision":""},"revision",row,1)
        self.assertEqual((b["other95"],b["wrong99"],b["direct"],b["spoiled"]),(0,0,1,1))
        self.assertEqual(total([a,b])["detects"],0)
        self.assertEqual(total([])["detects"],-1)
        self.assertEqual(total([a])["retains"],-1)


if __name__=="__main__":
    unittest.main()
