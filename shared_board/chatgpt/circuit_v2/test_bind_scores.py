"""Integer boundaries for the intervention comparisons."""
import unittest
from copy import deepcopy
from bind_scores import decide,verdict,exposure


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.old=dict(mixed=500,fresh=220,names=40,quartets=12,witness=155,six=4,story=175,
            spelling=dict(new=48,familiar=54,both=45,three=30),scope=136,north=46,
            old={3},extra={9},broad=1,scope_risks=set(),north_risk=0)
        self.test=deepcopy(self.old)
        self.test.update(mixed=488,fresh=214,names=53,quartets=16,scope=156,north=62,
                         spelling=dict(new=58,familiar=58,both=52,three=32))

    def passed(self,kind="bind",timed=True):
        return decide(kind,self.test,self.old,self.old,timed)["numeric"]

    def test_exact_boundaries(self):
        for k in ("bind","rivet","affix","weave","weavebind"):
            self.assertTrue(self.passed(k))
            self.assertFalse(self.passed(k,False))

    def test_veto(self):
        for key,val in [("mixed",487),("fresh",213),("names",52),("quartets",15),("scope",155),
                        ("old",{5}),("extra",{7})]:
            prev=self.test[key]
            self.test[key]=val
            self.assertFalse(self.passed(),key)
            self.test[key]=prev

    def test_genuine_two_way(self):
        self.test["spelling"]["three"]=31
        self.assertFalse(self.passed("rivet"))
        self.test["spelling"]["both"]=51
        self.assertFalse(self.passed("affix"))
        self.test["north"]=61
        self.assertFalse(self.passed("weave"))

    def test_unfinished(self):
        self.test["north"]=None
        self.assertIsNone(decide("weavebind",self.test,self.old,self.old,True))
        self.assertEqual(verdict([dict(seed=i,numeric=True) for i in (1,3)]),"pending")
        self.assertEqual(verdict([dict(seed=i,numeric=i!=2) for i in (1,2,3)]),"failed")

    def test_budget_check(self):
        cfg=dict(origin="same",seed=1,size="small",parts="3,3,3",target=12000,
                 alphabet="same",batch=16,length=256,peak=.00036,clip=1.,optimizer="AdamW",
                 brief=True,stop=3,precision="bf16",interval=1000,count=91,
                 data="same",answers=True,warm=250,shares=[6,5,5])
        x=dict(config=cfg,info=dict(replay=40960,last=12000))
        y=deepcopy(x)
        self.assertTrue(exposure("bind",x,y,x))
        y["info"]["replay"]-=1
        self.assertFalse(exposure("bind",x,y,x))
        y["config"]["origin"]="other"
        with self.assertRaises(AssertionError):
            exposure("bind",x,y,x)


if __name__=="__main__":
    unittest.main()
