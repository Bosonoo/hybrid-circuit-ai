"""Independent synthetic controls, no trained parameters."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pagemate import twin,trial,summary


def item(ok=0,choose=1,correct=1,strong=1,**kw):
    r=dict(start=1,distinct=1,history=1,clean=1,present=1,level=1. if choose else -1.,
           direct=ok,chosen=choose,inspected=choose,own=correct,
           repaired=(1-ok)*correct,spoiled=ok*(1-correct),strict=(1-ok)*correct*choose*strong)
    return dict(r,**kw)


class Check(unittest.TestCase):
    def test_reverse(self):
        for a,b in [(item(),item(1,0)),(item(1,0),item())]:
            r=twin(a,b)
            self.assertEqual((r["toward"],r["higher"],r["selected_strict"],r["gap"]),(1,1,1,2.))

    def test_away(self):
        r=twin(item(0,0,0),item(1,1,0))
        self.assertEqual((r["away"],r["opposite_loss"],r["lower"]),(1,1,1))

    def test_separate(self):
        for k in ("start","distinct","history","present","clean"):
            r=twin(item(**{k:0}),item(1,0,**{k:0}))
            self.assertFalse(r["eligible"] or r["toward"] or r["selected_strict"])
        for k in (0,1):
            x=twin(item(k,0,k),item(k))
            self.assertEqual(x["same_answer_split"],1)
            self.assertEqual(x["toward"],0)

    def test_tie(self):
        r=twin(item(),item(1,level=1.+5.e-8))
        self.assertEqual((r["tie"],r["both"],r["toward"],r["lower"]),(1,1,0,0))

    def test_gate(self):
        right=twin(item(),item(1,0))
        wrong=twin(item(0,0,0),item(1))
        self.assertFalse(summary([right]*3)["met"])
        self.assertTrue(summary([right]*3+[wrong])["met"])
        self.assertFalse(summary([right]*3+[wrong]*2)["met"])
        self.assertFalse(summary([right]*4+[twin(item(1,1,0),item(1,0))])["met"])
        self.assertFalse(summary([twin(item(strong=0),item(1,0))]*4)["met"])

    def test_no_reply(self):
        q=dict(start="0",different="0",aside="0")
        q.update({"read_"+k:"0" for k in ("cases","proposed","file","deny","own","fixed","hurt","strict")})
        self.assertEqual(trial(q,"read",dict.fromkeys(("own","deny","blank","swap")))["clean"],0)


if __name__=="__main__":
    unittest.main()
