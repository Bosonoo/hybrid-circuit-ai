"""Crossing, account identity, controls and scoring for SCRUTINEER."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrutineer_counts as study
from scrutineer_cases import parts,audit


class Test(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len({audit(i)for i in (1,2,3)}),1)
        for j in (0,7,15,23):
            for m in range(32):
                for b in range(5):
                    x,y=(parts(1,j,v)for v in (m,m^(1<<b)))
                    self.assertEqual([k for k in range(len(x))if x[k]!=y[k]],[b])

    def test_exact(self):
        q=[dict(goal=y,selected=y,site=2,where=2,inner=int(y>1),depth=4,length=4)
           for y in [0,1,2,1,0,1,3,1]*2]
        self.assertEqual(study.bits(q)["complete"],1)
        for k in ("site","inner","depth"):
            u=list(q)
            u[2]=dict(u[2],**{k:0})
            self.assertEqual(study.bits(u),dict(role=15,choice=15,exact=14,withheld=255,complete=0))
        q[3]["selected"]=2
        q[6]["selected"]=2
        q[8]["selected"]=2
        self.assertEqual(study.bits(q),dict(role=11,choice=9,exact=9,withheld=253,complete=0))

    def test_intervention(self):
        table={(j,m):dict(role=15-int(bool(m&8)),choice=0,exact=0,withheld=255-3*int(bool(m&16)),
                          complete=0)for j in range(24)for m in range(32)}
        _,e=study.effects(1,"complete",table)
        self.assertEqual([(v["factor"],v["measure"],v["losses"])for v in e if v["priority"]],
                         [("choice","role",24),("withdrawal","withheld",48)])
        self.assertEqual(len(e),22)
        self.assertFalse(any(r["priority"]for r in study.effects(1,"paired",table)[1]))


if __name__=="__main__":unittest.main()
