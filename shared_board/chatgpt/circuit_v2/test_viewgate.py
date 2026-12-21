import unittest
import torch
from types import SimpleNamespace
from viewgate_scores import comp,entries,interval_limit,actor


class Inquiry(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(interval_limit([]),0)
        edges=[(-3,0),(0,1),(-1,1),(0,0),(2,0)]
        self.assertEqual(interval_limit([dict(lower=l,upper=h) for l,h in edges]),2)
        self.assertEqual(interval_limit([dict(lower=l+9,upper=h+9) for l,h in edges]),2)

    def test_ready(self):
        model=SimpleNamespace(ready=lambda x:x)
        def one(benefit,menu):
            data=dict(provisional=[float(benefit)],original=menu,route=menu,
                 choice=actor.choice(torch.tensor(menu)),direct=dict(exact=1),offered=dict(exact=1))
            return entries(model,data,dict(eligible=1,direct=1,offered=1))
        a=one(3,[0.,0.,0.,1.])
        b=one(-3,[0.,1.,0.,0.])
        self.assertEqual(a["mixture"],0)
        self.assertEqual(comp(a,b)["repair"],1)
        self.assertEqual(comp(b,a)["damage"],1)
        self.assertEqual(comp(b,b)["tie"],1)
        self.assertEqual(comp({},a)["observed"],0)
        held=one(3,[0.,0.,1.,0.])
        self.assertEqual((held["open"],held["compare"],held["mixture"]),(2,1,-1))


if __name__=="__main__":
    unittest.main()
