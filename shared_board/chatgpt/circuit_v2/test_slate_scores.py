"""Guard the boundary between mechanism scores and complete pilot claims."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

from slate_scores import compare


def fixture(kind):
    cfg=dict.fromkeys(("seed origin data parts size precision optimizer clip peak warm "
                       "interval length batch brief answers shares target stop dispatch pad "
                       "bookmark scrap count slate").split(),1)
    cfg["kind"]=kind
    return dict(fields=dict(run=kind+"base1",ordinary=500,fresh=200,scope=210,steps=12000,
                all_tests=True,actions=True,changed=27),risk=(set(),set(),set()),cfg=cfg,
                all_steps=True,initial=111,tests=dict(copy_pair=11,passed=True))


class Gate(unittest.TestCase):
    def setUp(self):
        self.a=fixture("slate")
        self.b=fixture("silt")
        self.a["tests"]["copy_pair"]=15
        self.a["fields"]["changed"]=29

    def test_pairs(self):
        self.assertTrue(compare(self.a,self.b)["passed"])
        self.a["fields"]["changed"]=26
        self.assertTrue(compare(self.a,self.b)["passed"])
        self.a["fields"]["changed"]=25
        self.assertFalse(compare(self.a,self.b)["passed"])

    def test_risk(self):
        self.a["risk"][0].add(137)
        self.assertFalse(compare(self.a,self.b)["passed"])
        self.b["risk"][0].add(137)
        self.assertTrue(compare(self.a,self.b)["passed"])
        self.a["tests"]["passed"]=False
        self.assertFalse(compare(self.a,self.b)["passed"])

    def test_partial(self):
        for place,key in (((), "all_steps"), (("fields",),"all_tests"),
                          (("fields",),"actions")):
            half=deepcopy(self.a)
            (half[place[0]] if place else half)[key]=False
            self.assertFalse(compare(half,self.b)["passed"])
        self.a["cfg"]["origin"]=2
        with self.assertRaises(AssertionError):
            compare(self.a,self.b)

    def test_preserve(self):
        for k,bound in (("ordinary",12),("fresh",6),("scope",7)):
            a=deepcopy(self.a)
            a["fields"][k]-=bound
            self.assertTrue(compare(a,self.b)["passed"])
            a["fields"][k]-=1
            self.assertFalse(compare(a,self.b)["passed"])


if __name__=="__main__":
    unittest.main()
