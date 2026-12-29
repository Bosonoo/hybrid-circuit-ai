"""Synthetic perfect, inert and reversed command traces, no model needed."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_counts as counts
from midpoint_counts import PANELS,KEYS,N,block,pin,masks


def build(a,fn):
    rows = []
    for p in PANELS:
        for j in range(len(KEYS[p])):
            u = [[[fn(n),1,1 if fn(n)==0 else -1] for _ in range(24)] for n in range(4)]
            cells = {f"p{n}_{k}_{v}":t for n,r in enumerate(u) for k,x in enumerate(r) for v,t in enumerate(x)}
            rows.append(dict(seed=1,arm=a,panel=p,index=j,text=pin(block(p,j)),readout=pin(u),**masks(u),**cells))
    return rows


class Checks(unittest.TestCase):
    def test_groups(self):
        a,b = "fixed","layer"
        x,_,_ = counts.score(1,a,build(a,lambda n:1))
        y,_,summaries = counts.score(1,b,build(b,lambda n:n%2))
        self.assertEqual(len(x["passed"]),0)
        self.assertEqual(len(y["passed"]),sum(N.values()))
        self.assertEqual(len(y["valid"]),16*sum(N.values()))
        delta = counts.contrast(1,{a:x,b:y},a,b)
        gate = counts.gate(delta,summaries)
        self.assertEqual(gate["qualified"],1)
        self.assertTrue(all(z["role_pairs"]==8*z["groups"] for z in summaries))
        delta[-1]["fresh"] = 1
        self.assertEqual(counts.gate(delta,summaries)["qualified"],0)

    def test_bad_routes_and_backwards(self):
        wrong,groups,_ = counts.score(1,"outlet",build("outlet",lambda n:2))
        self.assertEqual(len(wrong["unsafe"]),16*sum(N.values()))
        self.assertTrue(all(z["other"]==32 and not z["complete"] for z in groups))
        q = build("fixed",lambda n:1-n%2)
        _,g,_ = counts.score(1,"fixed",q)
        self.assertTrue(all(z["role_backwards"]==8 for z in g))
        q[1]["p1_4_2"] = 123
        with self.assertRaises(AssertionError): counts.score(1,"fixed",q)


if __name__=="__main__": unittest.main()
