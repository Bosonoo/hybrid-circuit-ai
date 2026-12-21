"""A correct answer can depend on both bits, neither bit, or just one."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mapfold as f


class Test(unittest.TestCase):
    def test_coverage(self):
        moves=[j for root in f.ROOTS for j in f.quartet(root)]
        self.assertEqual(len(moves),32)
        self.assertEqual(set(moves)|{j|16 for j in moves},set(range(64)))

    def test_component(self):
        m=[[1]*8 for _ in range(64)]
        x,_=f.panel(m)
        self.assertEqual((x["combined"],x["complete"]),(8,8))
        m[5][4]=0
        x,_=f.panel(m)
        self.assertEqual((x["known_missing"],x["all_locations"],x["all_clues"]),(1,7,8))

    def test_shortcuts(self):
        for use in ("constant","order","route"):
            m=[]
            for j in range(64):
                _,a,b,_,r,_=f.v.bits(j)
                prediction=f.v.HOME if r else f.v.ROUTES[{"constant":0,"order":a,"route":b}[use]]
                m.append([1]*4+[int(f.v.gold(j)[4]==prediction)]+[1]*3)
            x,_=f.panel(m)
            self.assertEqual((x["studio"],x["destination"],x["all_locations"]),(32,16,0))


if __name__=="__main__":
    unittest.main()
