"""Exact synthetic scoring and tamper checks before any STENCIL grade."""
from pathlib import Path
from unittest import TestCase,main
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stencil_counts import by_arm,verify_one,alone,summary,compare,PANELS,pin,block,solo
from midpoint_counts import masks


def packet(p,j,quiet=False):
    q=[1 if quiet else n%2 for n in range(4)]
    y=[[[a,100,100-200*a] for _ in range(24)] for a in q]
    z=[[[-100*a,-100*(1-a),-300,-400] for _ in range(24)] for a in q]
    slots={f"{prefix}{n}_{r}_{k}":t for prefix,v in (("p",y),("l",z))for n,m in enumerate(v)
           for r,b in enumerate(m)for k,t in enumerate(b)}
    return dict(panel=p,index=j,text=pin(block(p,j)),readout=pin(y),logits=pin(z),**masks(y),**slots)


class Score(TestCase):
    def test_buckets(self):
        r=[{"arm":a,"step":j} for j in range(3) for a in ("echo","choice")]
        self.assertEqual(by_arm(r),{"echo":r[::2],"choice":r[1::2]})
        with self.assertRaises(KeyError):by_arm(r)["absent"]

    def test_all(self):
        data=[packet(p,j)for p in PANELS for j in range(24)]
        rows,totals,words,u,v=summary(1,"choice",data)
        self.assertEqual((len(rows),len(totals),len(words),len(u),len(v)),(216,9,18,6912,216))
        self.assertTrue(all(z["complete"]==24 for z in totals))
        self.assertTrue(all(z["both"]==24 for z in words))
        baseline=[packet(p,j,True)for p in PANELS for j in range(24)]
        _,seq,_,y,w=summary(1,"echo",baseline)
        self.assertTrue(all(z["go_missed"]==384 and z["quiet_failed"]==0 and not z["complete"]for z in seq))
        diff=compare((y,w),(u,v),"stencil","direction")
        self.assertEqual((diff["repaired"],diff["spoiled"],diff["unsafe"],diff["recovered"]),(24,0,0,384))
        data[7]["l0_1_0"]=-900
        with self.assertRaises(AssertionError):summary(1,"choice",data)

    def test_single(self):
        logs=[dict(j=j,text=pin(s),decision=1,lead=10,gap=-10,l0=-10,l1=0,l2=-12,l3=-15)for j,s in enumerate(solo())]
        results=alone(1,"parent",logs)
        self.assertEqual(sum(v["correct"]for v in results),24)
        self.assertEqual(sum(v["paired"]for v in results),0)
        logs[0]["text"]=logs[1]["text"]
        with self.assertRaises(AssertionError):alone(1,"parent",logs)

    def test_verify(self):
        verify_one([2,1,-4],[-11,-7,-6,-15])
        with self.assertRaises(AssertionError):verify_one([0,1,-4],[-11,-7,-6,-15])
        with self.assertRaises(AssertionError):verify_one([2,1,4],[-11,-7,-6,-15])


if __name__=="__main__":main()
