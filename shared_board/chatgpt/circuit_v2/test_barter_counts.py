"""Pure evaluator regression tests on synthetic answers. No learned parameters."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_counts as c
from barter_counts import exam,pin,tidy


def witness():
    u=exam.all_cases()[0]
    block=[]
    for k,s,t in zip(c.ACT,u["questions"],u["answers"],strict=True):
        start=int(k!="silent")
        word=pin(tidy(t))
        block.append(dict(kind=k,request=pin(s),target=word,symbol=word,after="state",
                          before="state"if start else"none",ok=1,bad=0,raw=start,sent=start,pieces=1+start,ended=1))
    return u,block


class Inspect(unittest.TestCase):
    def test_full(self):
        u,record=witness()
        z=c.grade(u,record)
        self.assertEqual(z["complete"],1)
        self.assertEqual(z["live"],63)
        self.assertEqual(z["opposite"],0)
        self.assertEqual(z["same_role"],0)
        self.assertEqual(z["same_amount"],0)

    def test_shortcuts(self):
        for n in range(1,7):
            u,record=witness()
            r=record[n]
            r["symbol"]=record[n+1 if n%2 else n-1]["symbol"]
            with self.assertRaises(AssertionError):c.grade(u,record)
            r["ok"]=0
            outcome=c.grade(u,record)
            self.assertEqual(outcome["complete"],0)
            self.assertEqual(outcome["opposite"],int(n>=5))
        u,record=witness()
        record[0].update(raw=1,ok=0)
        self.assertEqual(c.grade(u,record)["complete"],0)
        u,record=witness()
        record[5].update(ok=0,bad=1)
        self.assertEqual(c.grade(u,record)["counts"],0)

    def test_contamination(self):
        u,record=witness()
        record[4]["before"]="other-answer"
        with self.assertRaises(AssertionError):c.grade(u,record)
        with self.assertRaises(AssertionError):c.grade(u,record[:-1])

    def test_no_offset(self):
        a=dict(silent=1,live=63,bad=0)
        data={(1,"balanced"):[{**a,"live":47}],(1,"fork"):[{**a,"live":31}]}
        changes=[dict(seed=1,baseline="balanced",arm="fork",panel=p,measure=k,net=0,spoils=0)
                 for p in exam.NAMESPACES for k in c.JOINT]
        r,=c.gate(1,changes,data)
        self.assertEqual(r["silent_loss"],1)
        self.assertEqual(r["valid"],0)
        self.assertEqual(r["fork"],-1)
        self.assertEqual(r["signal"],0)


if __name__=="__main__":unittest.main()
