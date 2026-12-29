"""CALLBOARD. Isolate the relay and the two additions. No writer or private files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from callboard_cell import torch,relay,split,outcomes,choice,CUTS,link


def check():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.manual_seed(364873)
    allowed=torch.ones(4096,dtype=torch.bool)
    allowed[:3]=False
    allowed[4:8]=False
    z=torch.zeros(1,4096)
    z[0,4]=1.
    z[0,3]=.5
    r=choice(z,allowed,0)
    assert r["illegal"]and r["emit"]==3 and r["attempt"]==4 and r["gap"]==500000
    z[0,3]=1.
    assert choice(z,allowed,0)["tie"]
    book=torch.randint(0,2,(4096,32)).float()*2-1
    net=torch.nn.ModuleDict(dict(relay=relay.b.Relay(book),treadle=relay.Advance("carry")))
    v=torch.randn(1,640)
    raw=torch.randn(1,4096)
    mode=torch.randn(1,4)
    old=torch.nn.functional.normalize(torch.randn(1,15,32),dim=-1)
    before=torch.randn(1,17)
    line=torch.eye(17)[list(link.LINKS)]
    memo=torch.randn(1,256)
    for k in range(4):
        order=torch.tensor([[(5. if j==k else 0.)for j in range(4)]])
        sig,pulse,a,b=link.offer(old,before,line,order,torch.tensor([2]),memo,"joint")
        groups=split(float(a),float(b),sig,pulse,old,before)
        y=outcomes(net,v,raw,mode,groups,allowed)
        assert tuple(y)==CUTS
        if k==0:assert y["joint"]==y["neither"]
        if k==1:assert y["release"]==y["neither"]and y["noroute"]==y["joint"]!=y["release"]
        if k>=2:assert y["release"]==y["joint"]and y["noroute"]==y["neither"]!=y["release"]
        assert y["vocabulary"]["attempt"]==int(raw.argmax())
        native,_=net.relay(v,raw,torch.tensor([2]),old,mode,True)
        assert y["bare"]["attempt"]==int(native.argmax())
    print("CALLBOARD all four commands, inactive cuts, solo, tie and disallowed proposal")


if __name__=="__main__":check()
