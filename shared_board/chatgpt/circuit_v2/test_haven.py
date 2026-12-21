"""Fast HAVEN checks with fabricated tensor values only."""
from pathlib import Path
import sys
import torch
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from haven_fit import order,Control,screen
from haven_cell import review,keep
from quartet_measure import splice
from ownvoice_run import same


def state(n):
    return ((torch.full((1,3),n),),tuple(torch.tensor([n+j]) for j in range(6)))


class DeskTest(unittest.TestCase):
    def test_selection(self):
        a,b=state(10),state(40)
        s=keep(a,b)
        assert same(splice(a,b,14),s) and same(s,keep(a,s))
        assert torch.equal(b[-1][0],torch.tensor([40]))
        for k in range(4):
            menu=torch.eye(4)[k]
            assert review(menu,a,False,-1.)==(k==2)
            assert not review(menu,a,True,-1.)
            assert not review(menu,a,False,1.)
            assert not review(menu,None,False,-1.)
        assert not review(torch.eye(4)[2],state(-3),False,-1.)

    def test_balanced(self):
        x=order(1)
        assert x!=order(2) and x==order(1)
        assert len(x)==8192 and set(x)==set(range(1024))
        assert all(n==8 for n in torch.bincount(torch.tensor(x)).tolist())

    def test_reversal(self):
        m=Control()
        with torch.no_grad():
            m.offset.fill_(-2.)
        r=screen(m,("x","y"),torch.tensor([[8,9],[8,9]]),dict(equal=[("x","y")]))
        assert r["summary"][0]["both"]==0


if __name__=="__main__":
    unittest.main()
