"""RIGGING. Check the four independent interventions, ratio and persistence of the parent."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rigging_run import selected,old,MODES,torch,cell


def run():
    saved=old.code()
    try:
        with selected():
            assert old.cell is cell and old.MODES==MODES
            raise LookupError()
    except LookupError:pass
    assert saved==old.code()and old.cell is cell.original
    x=torch.tensor([.3,.6,.1])[:,None]
    q=torch.tensor([[.1,.9]]*3)
    a=torch.tensor([0.,1.,2.])[:,None,None]
    b=torch.tensor([0.,2.,1.])[:,None,None]
    both=cell.factors("joint",x,q,a,b)
    for k,marks in (("only",(0,0,0)),("hold",(1,0,0)),("shield",(0,1,0)),
                    ("guard",(1,1,0)),("post",(0,0,1))):
        for v,w,bit in zip(cell.factors(k,x,q,a,b),both,marks,strict=True):
            assert torch.equal(v,w*bit)
    u,v,f=cell.factors("ratio",x,q,a,b)
    assert torch.equal(u,x*f)and torch.equal(v,q*f)
    assert torch.allclose(f,torch.tensor([[0.],[.8],[.2]]))
    print("RIGGING",len(MODES),"comparators, zero charge, row order and scoped restoration")


if __name__=="__main__":run()
