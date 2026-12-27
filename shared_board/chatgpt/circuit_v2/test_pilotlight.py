"""PILOTLIGHT controls. These are fixtures, never writer evidence."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilotlight_read as r
import pilotlight_cases as c
import test_pilotlight_public as g
import torch,seafold_wire
from seafold_read import Clock


class Indicator(torch.nn.Module):
    # Artificial signal for checking forks, timing, and the examiner only.
    def initial(self,n):
        return tuple((torch.zeros(n,640),torch.zeros(n,640))for _ in range(12))+(
            (torch.zeros(n,6144),torch.zeros(n,1)),(torch.zeros(n,6144),torch.zeros(n,32)),
            *((torch.zeros(n,128),torch.zeros(n,128),torch.zeros(n,1),torch.zeros(n,1))for _ in range(2)))

    def forward(self,tokens,state):
        old,delay,owner,level=state[-2]
        choice=torch.where((tokens==8)|(tokens==9),tokens.float(),old)
        side=torch.where(tokens<4,(tokens==1).float(),owner)
        fade=torch.where((side==0)&(tokens>=8),math.exp(-1./32.),1.)
        strength=torch.where(tokens==1,1.,level*fade)
        fresh=state[:-2]+((choice,delay,side,strength),state[-1])
        logits=torch.zeros(len(tokens),1,4096)
        logits[:,:,8]=torch.where(choice[:,:1]==8,3.,1.)
        logits[:,:,9]=torch.where(choice[:,:1]==9,3.,1.)
        logits[:,:,3]=torch.where((tokens==8)|(tokens==9),4.,0.)
        return logits,fresh


class Decode:
    def decode(self,v):
        return "".join(("Counter","Test")[j]for j in v)


def run():
    torch.set_num_threads(1)
    r.torch,r.w=torch,seafold_wire
    clock=Clock(Indicator(),"cpu")
    mask=torch.ones(4096,dtype=torch.bool)
    names=["Counter","Test"]
    ids=lambda text:(8+names.index(text),)
    cases=[[dict(actor=names[z],rival=names[1-z])for z in (0,1)]for _ in range(12)]
    batches=[dict(write=[[0,1,8+z,3,2]]*12,probe=[[0,1,8+z,3,2]]*12,
        prompt={age:[[21]*(4+n)for _ in range(12)]for n,age in enumerate(c.CLOCKS)},ask=[[3,1,20,3,2]]*12)for z in (0,1)]
    results=[r.measurement(clock,cases,batches,mask,Decode(),ids,again,lambda:None)
             for again in (False,True)]
    assert results[0]==results[1]
    block=results[0]["trials"]["long"]
    for mode,twins in block.items():
        name="rival"if mode in ("donor","request","raised_swap")else "actor"
        for values in twins.values():
            assert all(q["word"]==q["ask"]==g.classify(q,"guided")==name for q in values["rows"])
    print("PILOTLIGHT neutral, opposing, component, read level, timing and reverse replay controls passed")


if __name__=="__main__":run()
