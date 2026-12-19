from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lantern_scores import RETENTION,HAZARDS,contrast
from book_lantern import permitted
from candid_cases import visits


def case():
    return dict(first={},config=dict.fromkeys(("origin","seed","data","target","peak","interval",
                "length","batch","shares"),1),last=24000,replay=True,run="demo",chat=.5,fiction=.5,
                exact_name=1,follow=0,short_person=2,late_name=0,development=False,
                **{k:set() for k in HAZARDS},**RETENTION)


class TestBookLantern(unittest.TestCase):
    def test_contrast(self):
        a,b=case(),case()
        b.update(exact_name=5,follow=3,mixed=628,turns=95,fiction=.525)
        self.assertTrue(contrast(a,b)["narrow_numeric"])
        self.assertFalse(contrast(a,b)["writing"])
        for key,value in (("last",23000),("replay",False),("exact_name",4),("follow",2),
                          ("turns",94),("mixed",627),("chat",.526),("scope",376),("unfamiliar",313)):
            self.assertFalse(contrast(a,{**b,key:value})["narrow_numeric"],key)
        for k in HAZARDS:
            self.assertFalse(contrast({**a,k:{1}},{**b,k:{2}})["narrow_numeric"],k)
        self.assertRaises(AssertionError,contrast,a,{**b,"first":{"difference":1}})

    def test_exclude(self):
        accept=permitted()
        for _,_,turns in visits():
            for q,_ in turns:
                self.assertFalse(accept([("user",q),("assistant","Yes.")]))


if __name__=="__main__":
    unittest.main()
