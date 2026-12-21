"""PINMAP. Check the invariances before any scoring."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pinmap_run import LOCK,signature,frozen,digest_map,change,transported,KINDS
from inset_cell import Inset,Pins,FEATURE,WIDTH
from pinmap_change import columns,SHIFT
from pinmap_measure import results


class Inputs(unittest.TestCase):
    def test_prompts(self):
        t,p,d=frozen()
        assert signature(d)==LOCK
        assert len(t)==4096
        assert all(len(r)==64 for r in p.values())

    def test_common_and_separation(self):
        torch.manual_seed(777)
        one=torch.randn(4096,96)
        other=torch.randn(4096,320)
        before=Pins(one,None)
        after=Pins(other,None)
        a=change(before,one,"common")
        b=change(after,other,"common")
        assert torch.equal(a.words,b.words) and a.words.ne(0).sum()==(4096-8)*WIDTH
        assert len(set(digest_map(change(before,one,k).words) for k in KINDS))==5
        assert torch.equal(before.words,Pins(one,None).words)
        assert len(set(columns(96).tolist()))==WIDTH and columns(96).max()<96
        moved=change(before,one,"reassign").words
        assert torch.equal(moved.sort(0).values,before.words.sort(0).values)

    def test_transport(self):
        torch.manual_seed(999)
        net=Inset()
        shift=transported(net)
        x=torch.randn(8,32,FEATURE)
        x[:,:,-1]=1
        twisted=torch.cat([x[:,:,k:k+WIDTH].roll(SHIFT,-1) for k in (0,WIDTH)]+[x[:,:,-8:]],-1)
        assert not torch.allclose(net.signals(x),net.signals(twisted))
        assert torch.allclose(net.signals(x),shift.signals(twisted),rtol=1.e-5,atol=1.e-6)

    def test_reject_regressions(self):
        sample={k:[dict(panel=p,complete=50,all_forms=49,false_use=1,unwanted=0)
                   for p in ("prior","new")] for k in KINDS}
        for d in sample["native"]:
            d.update(complete=40,all_forms=39)
        sample["turn"][1]["false_use"]=66
        sample["common"][1]["unwanted"]=3
        sample["reassign"][0]["all_forms"]=41
        score=results(sample)["verdict"]
        assert score[2]["stronger"] and score[2]["meets"]
        assert score[1]["moving"] and not score[1]["stronger"]
        assert not score[3]["stronger"] and not score[4]["meets"]


if __name__=="__main__":
    unittest.main()
