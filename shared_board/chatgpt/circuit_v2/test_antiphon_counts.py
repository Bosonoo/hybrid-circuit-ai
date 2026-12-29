"""Isolated directions, authority and matching must be counted separately."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from antiphon_counts import single,plain,pin,margins


def rows(a,quiet=False):
    out=[]
    for j,line in enumerate(plain()):
        y=1 if quiet else j%2
        out.append(dict(seed=1,arm=a,j=j,decision=y,text=pin(line),gap=100-200*y,lead=100,
                        l0=-100*y,l1=-100*(1-y),l2=-200,l3=-300))
    return out


class Exposure(unittest.TestCase):
    def test_singles(self):
        full=rows("alone")
        weak=rows("repeat",True)
        orig=single(1,"repeat",weak)
        new=single(1,"alone",full)
        self.assertEqual(sum(q["paired"]for q in new),16)
        self.assertEqual(sum(q["correct"]for q in orig),16)
        change=margins(weak,full,orig,new,"plain")
        self.assertEqual((change["delta"],change["main"],change["unsafe"],change["lost"]),(16,8,0,0))
        full[12]["l2"]=300
        with self.assertRaises(AssertionError):single(1,"alone",full)

    def test_mismatch(self):
        x=rows("alone")
        x[8],x[9]=x[9],x[8]
        with self.assertRaises(AssertionError):single(1,"alone",x)


if __name__=="__main__":unittest.main()
