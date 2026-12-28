"""GOAHEAD. Synthetic equal-drive, gain, competition and positive-control check."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from goahead_run import torch,compare,MODES,adjust,project,POWER
from goahead_counts import MODES as names

def test():
    torch.set_num_threads(1)
    torch.manual_seed(1883419)
    n=6
    assert MODES==names and POWER==22.
    book=torch.randint(0,2,(4096,32)).float()*2.-1.
    r=project.b.Relay(book)
    raw=torch.randn(n,4096)
    a=torch.randn(n,17)
    b=torch.randn(n,17)
    x=torch.randn(n,15,32)
    p=torch.eye(5).roll(1,0)
    p=torch.cat((p,torch.full((1,5),.2)),0)
    saved=tuple(z.clone()for z in (raw,a,b,x,p))
    allow=torch.ones(4096,dtype=torch.bool)
    allow[:8]=False;allow[3]=True
    data,cmd=compare(r,raw,x,a,b,p,allow)
    assert all(torch.equal(z,v)for z,v in zip((raw,a,b,x,p),saved,strict=True))
    assert len(data)==n and len(data[0])==len(MODES)
    for j,t in enumerate(data):
        if j==n-1 or not (p[j,0]or p[j,1]):assert t[-1]==t[0]==t[-2]==t[-3]
        assert t[0][0]==project.project(r,a+b,raw,x)[j].argmax()
        assert t[1][0]==raw[j].argmax()
        assert t[2][0]==project.project(r,a,raw,x)[j].argmax()
        assert t[3][6]!=1
    c,d,e=adjust(a,raw,p,"joint")
    assert torch.equal(c[:,0],a[:,0])and torch.equal(c[:,2:],a[:,2:])
    assert torch.equal(d[:,:3],raw[:,:3])and torch.equal(d[:,4:],raw[:,4:])
    assert torch.allclose(a[:,1]-c[:,1],e)and torch.allclose(raw[:,3]-d[:,3],e)
    assert e[1]>0 and e[2]<0
    print("GOAHEAD synthetic controls passed")


if __name__=="__main__":test()
