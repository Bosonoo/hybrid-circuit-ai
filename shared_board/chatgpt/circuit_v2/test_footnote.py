"""Public-only tests for the three-history audit."""
import unittest
from footnote_scores import evaluate,grade,REPORT,summarize


def case():
    trial={k:1 for k in REPORT}
    trial.update(aside=1,change=1,look_direct=0,look_correction=0,stuck=0,
                 unsafe=0,prefix=31,follow_swap=1,paired=1,empty_stop=1,
                 quiet_checked=1,spoiled=0,before_correct=0)
    actions={k:dict(first=0 if k in ("direct","changed") else 3)
             for k in ("direct","own","changed","exchange","blank")}
    views={}
    for j,k in enumerate(("direct","own","changed")):
        for v in ("immediate","own"):
            views[k,v]=dict(route=actions[k]["first"],stop=1,
                exact=(1,0,1)[j] if v=="immediate" else (1,1,0)[j],
                least=(.81,.45,.73)[j])
    return trial,actions,views


class TestFootnote(unittest.TestCase):
    def test_strong(self):
        d=evaluate(*case())
        self.assertEqual([d[k] for k in ("strict","joint","oracle","need_dip")],[1]*4)
        self.assertEqual(d["fixed"]+d["stale"],0)

    def test_visible_only(self):
        v,m,q=case()
        del q["own","immediate"]
        d=evaluate(v,m,q)
        self.assertEqual((d["joint"],d["complete_tests"],d["strict"]),(1,0,0))
        q["own","immediate"]=dict(route=3,stop=1,exact=1,least=.99)
        d=evaluate(v,m,q)
        self.assertEqual((d["joint"],d["fixed"],d["strict"]),(1,1,0))

    def test_stale_not_reversed(self):
        v,m,q=case()
        q["changed","own"]["exact"]=1
        d=evaluate(v,m,q)
        self.assertEqual((d["joint"],d["stale"],d["strict"]),(1,1,0))

    def test_failure_or_unrequested(self):
        for k in ("chat","following","silent","correct","direct","change"):
            v,m,q=case()
            v[k]=0
            d=evaluate(v,m,q)
            self.assertEqual(d["joint"]+d["strict"],0,k)
        v,m,q=case()
        v.update(stuck=1)
        self.assertEqual(evaluate(v,m,q)["strict"],0)

    def test_confident_error(self):
        v,m,q=case()
        q["own","immediate"]["least"]=.97
        d=evaluate(v,m,q)
        self.assertEqual((d["strict"],d["strict_dip"],d["strict_high_error"]),(1,0,1))

    def test_route_mismatch(self):
        v,m,q=case()
        m["blank"]["first"]=0
        with self.assertRaises(AssertionError):
            evaluate(v,m,q)

    def test_margin(self):
        a=summarize([dict(case=j,**evaluate(*case())) for j in range(12)])
        b=dict(a,strict=10)
        self.assertEqual(grade(a,b,1)["passed"],1)
        self.assertEqual(grade(a,b,0)["passed"],0)
        self.assertEqual(grade(dict(a,unsafe=1),b,1)["passed"],0)
        self.assertEqual(grade(a,dict(b,strict=11),1)["passed"],0)
