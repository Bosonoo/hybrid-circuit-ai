"""Exercise the crossed readings, strict quiet gate and old anchors."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import objection_counts as k
import objection_run as app
from objection_cases import SHAPES,reference,block,audit
from handover_exam import target


def example(j,cut=False):
    votes={}
    for n,f,_,y,where in block(1,j):
        length=target(1,j,y)[1]
        c=y if not cut or y!=1 or f not in ("stop3","next_long")else 0
        votes[n,f]=k.check_one(dict(selected=c,mass=45000,depth=length,site=where,inner=int(y>1)),
                               y,where,length)
    return votes


def data(cut=False):
    return [dict(seed=1,j=j,arm="control",form=f,**v)for j in range(24)
            for f,v in k.group(example(j,cut)).items()]


class Check(unittest.TestCase):
    def test_tasks(self):
        for i in range(1,4):self.assertEqual(audit(i),app.STAMP)
        self.assertEqual(k.ARMS,app.ARMS)
        for j in range(24):
            for n in range(8):
                self.assertEqual(len([f for f in SHAPES if reference(j,n,f)]),3)
            for q in range(2):
                for q2 in range(2):
                    self.assertNotEqual(app.cases.utterance(q,q2,0),app.cases.utterance(q,q2,1))

    def test_quoted(self):
        votes=example(0)
        for s in (0,1):
            v=k.group(votes)["past"+str(s)]
            self.assertEqual(v["exact"],255)
            self.assertEqual(v["ok"],32)
        votes[0,"quote001"].update(ok=0,early=1,choice=0,job=0)
        b=k.group(votes)["past0"]
        self.assertEqual((b["unwanted"],b["exact"],b["whole"]),(1,254,0))

    def test_losses(self):
        perfect=data()
        self.assertEqual(k.measure(1,"both",perfect,0)[2]["eligible"],1)
        self.assertEqual(k.measure(1,"both",perfect,1)[2]["eligible"],0)
        bad=k.measure(1,"control",data(True),0)[2]
        self.assertEqual((bad["hazard"],bad["ending"],bad["prefix"],bad["eligible"]),(1,1,0,0))


if __name__=="__main__":unittest.main()
