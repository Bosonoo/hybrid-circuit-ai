"""Source reversals and independent gate checks."""
import unittest
from consult_cases import cases
from consultr_cases import panel
from consultr_fit import REV
from consultr_scores import joint


class Contrasts(unittest.TestCase):
    def test_deck(self):
        base,people,_,_=cases()
        left,right,proof=panel()
        self.assertEqual(proof,REV)
        for r,x in zip(base,left,strict=True):
            self.assertEqual(r,{k:x[k] for k in r})
            self.assertIn(r["current"],x["revision"])
            self.assertIn(r["current"],x["side"])
        self.assertEqual(len({r["later"] for r in right}),6)
        for r,x in zip(people,right,strict=True):
            self.assertEqual(r,{k:x[k] for k in r})
            self.assertNotIn(x["fresh"],x["later"])
            self.assertNotEqual(x["fresh"],r["origin"])
            self.assertIn(x["fresh"],x["revision"])

    def test_fail_closed(self):
        base=dict(side=21,revision=22,paired=19,stale=1,notice_press=0,edits=0,held=0)
        gate=lambda **kw:joint(dict(base,**kw),dict(paired=13,stale=1))["extra_gate"]
        self.assertTrue(gate())
        for k,v in (("paired",18),("stale",2),("revision",19),("notice_press",1),
                    ("side",19),("edits",1),("held",1)):
            self.assertFalse(gate(**{k:v}))


if __name__=="__main__":
    unittest.main()
