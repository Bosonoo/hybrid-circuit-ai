from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forum_scores as s


class Grade(unittest.TestCase):
    def test_winner(self):
        rec={"legend":np.array([[2,5],[2,5],[1,4],[1,4]])}
        np.testing.assert_array_equal(s.left_right(rec,np.array([2,5,4,1])),[0,1,1,0])
        np.testing.assert_array_equal(s.left_right({"legend":rec["legend"][:,::-1]},np.array([2,5,4,1])),[1,0,0,1])

    def test_eligible(self):
        mask=np.ones(12,bool)
        x=np.arange(24)<18
        bits=dict(new_identity=np.ones(24,bool),new_contact=x,both=x,bad=~x,stuck=~x)
        out=s.taken(bits,mask)
        self.assertEqual((out["landed"],out["changed"],out["by_hand"],out["together"]),(18,24,1,9))
        mask[-1]=False
        self.assertEqual(s.taken(bits,mask)["by_hand"],0)

    def test_minimum(self):
        values={}
        transfer={}
        for m in s.MAIN:
            for k in s.TESTS:
                for p in ("normal","side","zero"):
                    values[k,m,p]=dict(chase=256,pairs=116,quiet=244,stuck=0,raw_bad=0,
                        bad=0,early=0,first=256 if p!="zero" else 244)
                if m!=s.BASE and k in s.CONTROL:
                    for probe in ("swap","intention",*(s.CROSS if k in s.DONORS else ())):
                        transfer[k,m,probe]=dict(pairs=12,by_hand=1,including_answer=1)
        gates,changes,swap=s.decisions(values,transfer)
        self.assertEqual([g["passed"] for g in gates],[1]*6)
        self.assertFalse(changes["advantage"])
        self.assertEqual([g["effect"] for g in swap],[1]*4)
        values["aside_reverse","shared","normal"]["stuck"]=1
        self.assertFalse(s.decisions(values,transfer)[0][4]["passed"])


if __name__=="__main__":
    unittest.main()
