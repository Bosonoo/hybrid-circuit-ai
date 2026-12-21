"""Hold the ranking, lexical inputs and eligibility separate from the confidence experiment."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import moment as m


class Study(unittest.TestCase):
    def test_independent_inputs(self):
        x=torch.arange(156).view(2,78)
        y=x+1000
        z=m.separate(x,y)
        self.assertTrue(torch.equal(z["joint"],y))
        self.assertTrue(torch.equal(z["confidence"]+z["other"],x+y))
        self.assertTrue(torch.equal(z["confidence"][:,11:],x[:,11:]))
        self.assertTrue(torch.equal(z["other"][:,7:11],x[:,7:11]))
        z["other"].zero_()
        self.assertTrue(torch.equal(x+1000,y))

    def test_confidence_change_without_generation(self):
        y=torch.tensor([[3.,2.,1.,60.]],dtype=torch.float32)
        mask=torch.tensor([1,1,1,0],dtype=torch.bool)
        head=[0.]*15
        head[7]=-10.
        head[-1]=6.
        low=dict(w=head,threshold=.5)
        a=y.clone()
        pins=[torch.zeros(4,7,dtype=torch.float64)]
        _,e=m.probe(y,mask,pins,low,"original")
        self.assertTrue(torch.equal(a,y))
        self.assertEqual(e[0]["joint_toward"],1)
        self.assertEqual(e[0]["confidence_toward"],1)
        self.assertEqual(e[0]["other_toward"],0)
        _,rev=m.probe(y,mask,pins,dict(w=[-x for x in head],threshold=.5),"original")
        self.assertEqual(rev[0]["joint_away"],1)
        self.assertEqual(rev[0]["confidence_away"],1)

    def test_missed_coverage(self):
        def event(k):
            d=dict(live=int(k==0),ready=int(k==0),prior=0,seen=-1)
            for c in m.CHANNELS:
                for lab in ("flat_call","sharp_call","same_call","toward","away"):
                    d[c+"_"+lab]=int(lab in ("flat_call","toward")) if k==0 else -1
            return d
        series=[event(i) for i in range(2*m.N)]
        s=m.scores(series,[])
        self.assertEqual(s["stopped"],23)
        self.assertEqual(m.combined({"carry":s}),{})
        self.assertEqual(m.combined(dict.fromkeys(m.PANELS,s))["qualifies"],0)
        series[5]=event(0)
        s=m.scores(series,[])
        self.assertEqual(m.combined(dict.fromkeys(m.PANELS,s))["qualifies"],1)


if __name__=="__main__":
    unittest.main()
