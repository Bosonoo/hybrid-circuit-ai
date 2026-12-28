"""CARGOLIVE. Test hypothetical histories and the same reversible update on both devices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargolive_run import c,DECK,simulate,torch,fingerprint,cell
from cargo_cell import heading
from unittest.mock import patch
from types import SimpleNamespace


def unit(device):
    gen=torch.Generator(device="cpu").manual_seed(29230)
    x=torch.randn((12,24,64),generator=gen)
    x=torch.nn.functional.normalize(x,dim=-1)
    b=torch.randn((12,64,256),generator=gen)*.1
    reg=x.transpose(1,2)@x
    for a in ("balance","register","source"):
        def measure(x,b,r,a):
            u=heading(x,b,r,"advance"if a=="balance"else a)
            assert torch.isfinite(u).all()and u.norm(dim=-1).max()<2.00001
            return u
        ref=measure(x,b,reg,a)
        with torch.device(device):
            d=measure(x.to(device),b.to(device),reg.to(device),a)
        torch.testing.assert_close(d.cpu(),ref,atol=1.e-5,rtol=1.e-5)
    seen=[]
    def call(_,layer,reader,bank,args,past,r,a):
        seen.append((a,r.clone()))
        assert bank.device==r.device
        return (bank+1.,past+2.),r+3.,{}
    def hear(self,lines,prior,limit,variant):
        x=self.clock.buf
        if prior is None:b,c,v=x,x,x
        else:b,c,v=prior
        c0,v0=self.signals(self.net,None,c,None,v)
        return {},(b+1.,c0,v0)
    with patch.object(cell,"step",call),patch.object(cell.Range,"say",hear):
        t=SimpleNamespace(net=SimpleNamespace(floor=None,switchplate=None),
            lex=None,surface=None,arm="focus",allowed=None,clock=SimpleNamespace(buf=torch.zeros((2,5),device=device)))
        w=cell.Writer(t,"register")
        _,s=w.say(["a","a"])
        start=fingerprint(s)
        _,b=w.say(["b","b"],s)
        _,z=w.say(["b","b"],tuple(x.clone()for x in s))
        assert (b[-1]==6.).all()and (s[-1]==3.).all()
        assert fingerprint(z)==fingerprint(b)and start==fingerprint(s)
        assert len(seen)==3
    print("CARGOLIVE device",device)


class Toy:
    write="check"
    def __init__(self):self.clock=SimpleNamespace(ticks=0)
    def say(self,cue,state=None,limit=128):
        assert len(cue)==12 and limit>0
        self.clock.ticks+=1
        x=torch.tensor([len(w)for w in cue])
        v=x if state is None else x+state[0]
        return c.pin(cue),(v,x,x,x)


def check():
    assert c.seal()==DECK
    one,two=Toy(),Toy()
    assert simulate(one,False,lambda:None)==simulate(two,True,lambda:None)
    assert one.clock.ticks==two.clock.ticks
    unit("cpu")
    if torch.cuda.is_available():unit("cuda")
    print("CARGOLIVE tests passed",DECK)


if __name__=="__main__":check()
