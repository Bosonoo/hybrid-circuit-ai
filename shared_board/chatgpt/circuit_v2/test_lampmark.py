"""Unit checks on timing and a complete spelling before the next word."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lampmark_rank import rank,maximum,ordered,returned


class Test(unittest.TestCase):
    def test_tie(self):
        a=ordered([.2]*5,[0,1,0,0,1])
        self.assertEqual((a["ap"],a["auc"]),(.4,.5))
        self.assertEqual(ordered([.3,.9,.8,.2],[0,1,1,0])["ap"],1.)
        self.assertEqual(ordered([.3,.9,.8,.2],[1,0,0,1])["auc"],0.)

    def test_earlier(self):
        x=rank([([.2,.2,.1],1),([.1,.4,.8],1),([.1,.1],-1)])
        self.assertEqual((x["bound"],x["wins"],x["reachable"]),(1,0,1))
        self.assertEqual(maximum([([.2,.5],1),([.5,.1],-1)],0)["bound"],0)

    def test_sweep(self):
        g=np.random.default_rng(4567)
        for _ in range(32):
            a=[(g.integers(0,8,20),int(g.integers(-1,19))) for _ in range(12)]
            choices=[]
            for t in range(-1,8):
                b=[(np.flatnonzero(p>t)[0],q) for p,q in a if np.any(p>t)]
                ok=sum(j==q for j,q in b)
                if len(b)-ok<=2:
                    choices.append((ok,ok-len(b)))
            best=max(choices)
            self.assertEqual(maximum(a),dict(bound=best[0],errors=-best[1]))

    def test_name(self):
        f=lambda x,r="limit":returned(dict(text=x,reason=r),"Al")
        self.assertEqual(f(" Al"),(0,0,0))
        self.assertEqual(f(" Al","end"),(1,0,1))
        self.assertEqual(f(" Alba saw him."),(0,0,0))
        self.assertEqual(f("Al saw him."),(0,0,0))
        self.assertEqual(f(" Al saw him."),(1,1,0))


if __name__=="__main__":
    unittest.main()
