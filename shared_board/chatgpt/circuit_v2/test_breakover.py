"""BREAKOVER. Fixed threshold, data independence and numerical conservation."""
from pathlib import Path
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from breakover_run import LOCK,cell as c,study,task


@torch.inference_mode()
def test():
    assert task.lock()==LOCK
    study.old.old.configure()
    g=torch.tensor([[0.,.3,.5,.7],[1.,.9,.4,.12]])
    a=c.transform(g,True)
    assert tuple(a)==task.MODES and not a["hold"].any()
    assert torch.equal(a["continuous"],g) and torch.equal(a["sham"],g)
    assert torch.equal(a["cut"][0],torch.tensor([0.,0.,.5,.7]))
    assert torch.equal(a["binary"][0],torch.tensor([0.,0.,1.,1.]))
    assert (a["smooth"]>=0).all() and (a["smooth"]<=1).all()
    torch.manual_seed(555)
    for kind in ("circuit","gru"):
        net=c.prior.cell.Cautious(kind,"shared")
        start=c.deposit(net,task.held("other")[:8])
        s=start
        for n in range(1,17):
            lines=[task.line("other",j,n,"person") for j in range(8)]
            s=c.pulse(net,s,c.body.OWNER,lines,True)
            for mode,(x,h,v) in s[1].items():
                anchor=start[1][mode][0]
                assert (x.double()-anchor.double()*h[:,:,None]-v).abs().max()<c.TOL
            assert torch.equal(start[1]["hold"][0],s[1]["hold"][0])
        assert not s[1]["decay"][2].any()
    from collections import defaultdict
    data=defaultdict(list)
    c.panel(data,net,torch.zeros(32),{"joint":torch.zeros(21,dtype=torch.float64)},
            {"conditions":[]},"other",False)
    assert len(data["outcomes"])==22*8 and len(data["items"])==256*8
    print("BREAKOVER synthetic checks",LOCK)


if __name__=="__main__":
    test()
