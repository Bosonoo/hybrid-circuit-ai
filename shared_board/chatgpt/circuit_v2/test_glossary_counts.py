from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glossary_counts as c
from midpoint_counts import masks


def simulate(silence):
    rows=[]
    for p in c.PANELS:
        for j in range(24):
            y=[[[1 if silence else n%2,100,(-100 if silence or n%2 else 100)] for _ in range(24)] for n in range(4)]
            cells={f"p{n}_{t}_{v}":z for n,m in enumerate(y) for t,r in enumerate(m) for v,z in enumerate(r)}
            rows.append(dict(panel=p,index=j,text=c.pin(c.block(p,j)),readout=c.pin(y),**masks(y),**cells))
    return rows


class Test(unittest.TestCase):
    def test_perfect(self):
        g,s,t,a,b=c.summary(1,"fixed",simulate(False))
        self.assertEqual(len(a),4608)
        self.assertEqual(len(b),144)
        self.assertEqual(sum(r["both"] for r in t),288)
        self.assertTrue(all(r["role_ranked"]==192 for r in s))
    def test_forced_wait(self):
        _,_,_,a,b=c.summary(1,"fixed",simulate(False))
        _,s,t,d,e=c.summary(1,"fixed",simulate(True))
        self.assertTrue(all(r["complete"]==0 and r["go_missed"]==384 for r in s))
        self.assertTrue(all(r["missed"]==192 and r["unwanted"]==0 for r in t))
        outcome=c.compare((a,b),(d,e),"lexical","negative")
        self.assertEqual((outcome["lost"],outcome["spoiled"],outcome["unsafe"]),(384,24,0))
    def test_tamper(self):
        fake=simulate(True)
        fake[6]["p1_3_1"]=7
        with self.assertRaises(AssertionError):c.summary(1,"equal",fake)


if __name__=="__main__":unittest.main()
