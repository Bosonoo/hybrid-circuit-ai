"""A route preference cannot replace opposing choices or correct reading."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from handover_pairs import grades


class Pairs(unittest.TestCase):
    def test_cross(self):
        q=[dict(goal=g,bank=0,selected=g,margin=5-2*g,inner=int(g>1),mass=90 if g>1 else 10)
           for g in [0,1,2,1,0,1,3,1]*2]
        v=grades(q)
        self.assertEqual([v[z]for z in ("direction","ordered","separable","selection_all","stop_all")],[1]*5)
        q[0]["mass"]=92
        q[2]["mass"]=93
        v=grades(q)
        self.assertEqual((v["ordered"],v["separable"]),(1,0))
        q[2]["mass"]=92
        q[3]["selected"]=2
        q[6]["selected"]=2
        q[10]["inner"]=0
        v=grades(q)
        self.assertEqual((v["role"],v["match"],v["correct"],v["stops"],v["flat"]),(4,3,2,3,1))
        q[15]["bank"]=2
        with self.assertRaises(AssertionError):grades(q)


if __name__=="__main__":unittest.main()
