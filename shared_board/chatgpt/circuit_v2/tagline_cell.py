"""TAGLINE. Context-dependent changes to the five class voltages and attention of one vote."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ballotbox_cell import Vote,views,threader_cell,torch,nn,NEW,F

ARMS=("sites","words","carry","cross")
ALL=("before",*ARMS)


def inputs(x,past,before,arm):
    # Frozen Guide is not run as another decision maker. Apply updates to
    # the same unpooled six voltages and perform a single competition.
    sites,last,valid,original=past
    assert arm in ARMS and before.arm=="guide" and x.shape[-1]==39
    common=before.send(before.receive(sites).tanh())
    v=sites if arm in ("sites","carry")else torch.cat((sites[:,:,:29],x,sites[:,:,-28:]),2)
    assert sites.shape==v.shape
    return v,common,valid,original


class Edit(Vote):
    def __init__(self,arm):
        super().__init__("guide")
        assert arm in ARMS
        self.arm=arm
        t=torch.arange(52)
        steps=t[:,None]-t[None,:]
        # The two causal convolutions are closed forms of leaky accumulation.
        trace=(steps>0)*(.25*.75**(steps-1).clamp_min(0))
        self.register_buffer("contact",trace,persistent=False)
        assert sum(v.numel()for v in self.parameters())==NEW

    def forward(self,v,common,valid,original,flat=False):
        z=self.receive(v).tanh()
        live=z*valid[:,:,None]
        left,right=live.chunk(2,dim=-1)
        n=z.size(1)
        p=self.contact[:n,:n]
        trace=torch.cat((p@left,p.T@right),-1)
        cross=trace*z.roll(16,2)
        local=z+(2. if self.arm in ("carry","cross")else 0.)*cross
        offer=common+self.send(local)
        raw=offer[:,:,5]
        if flat:raw=raw*0.
        raw=raw.masked_fill(~valid,-1.e4)
        add=(raw.softmax(1)[:,None]@offer[:,:,:5]).squeeze(1)
        return original+add,raw,add


class Merged(nn.Module):
    def __init__(self,layer,guide,edit):
        super().__init__()
        self.layer=layer
        self.guide=guide
        self.edit=edit
        assert not any(x.requires_grad for x in guide.parameters())

    @property
    def line(self):return self.layer.line

    def forward(self,x,valid):
        pack,loc=views(self.layer,x,valid)
        now=inputs(x,pack,self.guide,self.edit.arm)
        return self.edit(*now)[0],loc

    current=threader_cell.Gate.current
