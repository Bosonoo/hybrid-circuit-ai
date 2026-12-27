"""MULLING. Extra RC settling at the same drive. No other state advances."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import norm,torch,F
from bobbin_say import Pulse as Parent

MODES=("one","two","four","eight","start","later","half")


def charge(layer,x,previous,drive,out,masks):
    """Apply with a 1-position input. Keep the original normalized delay.
    No word, clock, permission edge or bank is consumed during extra substeps.
    """
    k,d,r=drive.float().chunk(3,-1)
    assert k.shape==x.shape and x.shape[1]==1
    original,(v,delay)=out
    z=v[:,None]
    a=(k+layer.leak).sigmoid()
    u=d.tanh()
    b=(1.-a)*u
    two=a*z+b
    four=a*two+b
    four=a*four+b
    eight=four
    for _ in range(4):eight=a*eight+b
    half=a.sqrt()*previous[:,None]+(1.-a.sqrt())*u
    m2,m4,m8,mh=masks
    use=(m2|m4|m8|mh)
    high=torch.where(m8,eight,torch.where(m4,four,torch.where(m2,two,half)))
    y=x+layer.port(norm(high)*F.silu(r)).float()
    h,p=layer.mix(norm(y)).chunk(2,-1)
    y=y+layer.back(F.silu(h)*p).float()
    return torch.where(use,y,original),(torch.where(use[:,0],high[:,0],v),delay)


class Pulse(Parent):
    def __init__(self,model):
        self.schedule=model.embedding.weight.new_zeros((),dtype=torch.long)
        self.totals=model.embedding.weight.new_zeros(12,2,dtype=torch.long)
        super().__init__(model)

    def tune(self,mode):
        self.schedule.fill_(MODES.index(mode))

    def step(self):
        # Capture the exact native drive after RIVET, subject and lag.
        held=[]
        layer=self.net.base.layers[-1]
        def cache(_module,args,output):
            held.append(output)
        def apply(module,args,output):
            x,(z,delay),reset=args
            start=self.x.eq(2).unsqueeze(-1)
            later=self.x.ge(8).unsqueeze(-1)&self.current.abs().sum(-1,True).gt(0.)
            active=(start|later)&~reset
            self.totals.add_(torch.cat((start[:,0],later[:,0]),1).long())
            which=self.schedule
            extended=(which==2)|((which==4)&start)|((which==5)&later)
            mask=(active&(which==1),active&extended,active&(which==3),active&(which==6))
            return charge(module,x,z,held[0],output,mask)
        cached=layer.drive.register_forward_hook(cache)
        changed=layer.register_forward_hook(apply)
        try:
            values=super().step()
            assert len(held)==1
            return values
        finally:
            changed.remove()
            cached.remove()
