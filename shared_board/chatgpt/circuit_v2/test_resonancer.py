"""Unit checks of evidence channels and accounting without loading a trained circuit."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as rc
import resonancer_cell as c


class Binding(unittest.TestCase):
    def test_turns(self):
        rails=rc.alphabet()
        a=c.contact(rails,["Alba","fern"],["Long","bean"],"Alba spoke.")
        b=c.contact(rails,["Long","bean"],["Alba","fern"],"ALBA!")
        self.assertAlmostEqual(a["owner"],b["opposite"])
        self.assertAlmostEqual(a["opposite"],b["owner"])
        self.assertGreater(a["owner"],b["owner"])
        self.assertEqual(a["length"],5)
        self.assertEqual(c.contact(rails,[],[],"-")["owner"],0.)
        self.assertEqual(c.contact(rails,[],[],"x"*rc.CAP)["limited"],1)

    def test_time(self):
        rails=rc.alphabet()
        self.assertTrue(np.array_equal(c.field(rails,["high tide"]),c.field(rails,["high","","tide"])))
        self.assertFalse(np.array_equal(c.field(rails,["high tide"]),c.field(rails,["tide high"])))

    def test_disclosure(self):
        r=dict.fromkeys(c.prior.FIELDS,.1)
        r.update(sim=.5,owner=.7,copy=.7,misaligned=.54,opposite=-.2)
        x=c.currents([r])
        y=c.currents([dict(r,own=1,direct=0,event="change",truth="label")])
        self.assertEqual((x["writer"].shape,x["joint"].shape),((1,15),(1,23)))
        for k in x:
            self.assertTrue(np.array_equal(x[k],y[k]))
            self.assertTrue(np.array_equal(x[k][:,:15],x["writer"]))
        self.assertTrue((x["erase"][:,15:]==0.).all())

    def test_one_sided_gain(self):
        make=lambda a,b:dict(direct=a,correct=b,best=max(a,b),look=int(a!=b),
            helped=(1-a)*b,lost=a*(1-b),stale=0,imagined=0,charged=10*b-int(a!=b))
        g=c.paired([(make(1,1),make(1,0)),(make(0,1),make(1,1))])
        self.assertEqual([g[k] for k in ("losses","repairs","before","both","passed")],[1,1,1,1,0])

    def test_threshold(self):
        r=dict(direct=1,own=0,direct_stale=0,own_stale=1,direct_imagined=0,own_imagined=0,
               own_reply="old",direct_reply="new")
        self.assertEqual(c.choice(r,0.)["output"],"new")
        self.assertEqual(c.choice(r,1e-12)["stale"],1)


if __name__=="__main__":
    unittest.main()
