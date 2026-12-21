"""REMIT. No trained model needed."""
from pathlib import Path
import unittest
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from remit_fit import (all_cases,settings,contacts,Control,forms,signature,LOCK,screen,count)
from inset_cell import Sheet


class Evidence(unittest.TestCase):
    def test_labels(self):
        fmt,quiz,cfg=all_cases()
        assert signature(cfg)==LOCK
        assert len(quiz["new"])==128 and len(quiz["equal"])==16
        assert all(len(v)==4096 for v in fmt.values())
        assert [x["approve"] for x in fmt["same"]]==[x["approve"] for x in fmt["paired"]]
        assert [x["text"] for x in fmt["paired"]]==[x["text"] for x in fmt["reassigned"]]
        assert [x["approve"] for x in fmt["paired"]]!=[x["approve"] for x in fmt["reassigned"]]
        assert settings(1,cfg)["steps"]==768

    def test_same_pieces(self):
        inp=torch.tensor([[[3,0,19],[7,32,26]],[[19,26,32],[3,0,0]]])
        m=Control()
        with torch.no_grad():
            m.strength.fill_(1.)
        x=contacts(Sheet(None,inp))
        assert torch.equal(x[0],x[1])
        assert count(m)==4097 and torch.equal(m(x)[0],m(x)[1])
        m(x).sum().backward()
        assert not m.strength.grad[:8].any() and m.strength.grad[19]>0

    def test_shortcut(self):
        data,held,_=all_cases()
        q=sorted({z for v in held.values() for pair in v for z in pair}|{x[-1] for x in forms()})
        m=Control()
        table=torch.full((len(q),6),21)
        verdict=screen(m,q,table,held)
        assert verdict["sets"][0]["refuse"]==128 and verdict["sets"][0]["both"]==0
        m.offset.data.fill_(1.)
        verdict=screen(m,q,table,held)
        assert verdict["sets"][0]["use"]==128 and verdict["sets"][0]["both"]==0


if __name__=="__main__":
    unittest.main()
