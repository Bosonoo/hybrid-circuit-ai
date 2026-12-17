"""K0. Sensory contacts and physical keys of a single V2BK.

No task, glyph atlas, screen labels, language output or physical device
driver in this file. All contacts are recomputed from light and actual
body feedback on each tick, on the same top layer as the existing hand.
"""
import torch
from torch import nn
import contract as io
from actuator import ToolEye
from aperture import Aperture


class TypeEye(ToolEye):
    def __init__(self):
        super().__init__()
        self.register_buffer("cells",torch.tensor([[[12.,4.],[12.,12.]]]),persistent=False)

    def aperture(self,obs,centres):
        # Use the same finite sharp-sample allowance. On a monochrome
        # pane trade two of the three checks for aligned fine print.
        neutral=(obs.pixels[:,0]-obs.pixels[:,2]).abs().amax((1,2))<.001
        fine=torch.where(neutral[:,None,None],self.cells,centres[:,2:4])
        return super().aperture(obs,torch.cat((centres[:,:2],fine,centres[:,4:]),1))


class Writer(Aperture):
    taps=64+128+6
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=TypeEye()
        self.fingers=nn.Linear(self.taps,404,bias=True)
        self.detach_top=False
        self.glyph_cut=False
        self.focus_cut=False

    def start_from_hand(self,d):
        marks=self.load_state_dict(d["model"],strict=False)
        assert set(marks.missing_keys)=={"fingers.weight","fingers.bias"} and not marks.unexpected_keys
        self.core.refresh()
        with torch.no_grad():
            self.keyboard.bias.fill_(-2.)
            self.keyboard.bias[0]=2.
            nn.init.normal_(self.keyboard.weight,std=.01)
        return self

    def learn_keys(self):
        self.requires_grad_(False)
        self.keyboard.requires_grad_(True)
        self.fingers.requires_grad_(True)
        return [v for v in self.parameters() if v.requires_grad]

    def currents(self,obs,p,st):
        a=p.local
        focus=a[:,5,0].flatten(1)
        glyph=a[:,3:5,0].flatten(1)
        # Contrast and polarity normalization. A white cell is also the
        # printable Space, so absence of ink alone never means "stop".
        focus=(focus-focus.mean(1,keepdim=True)).abs()
        glyph=(glyph-glyph[:,:1]).abs()
        focus=focus/focus.amax(1,keepdim=True).clamp_min(.025)
        glyph=glyph/glyph.amax(1,keepdim=True).clamp_min(.025)
        if self.glyph_cut:
            glyph=glyph*0.
        if self.focus_cut:
            focus=focus*0.
        old=st.held[:,3:]
        b=torch.stack((obs.keys[:,:io.K].amax(1),obs.keys[:,io.K],
             old[:,:io.K].amax(1),old[:,io.K],obs.fresh.float(),(obs.age/.04).clamp(0.,2.)),1)
        return torch.cat((focus,glyph,b*4.),-1)

    def key_logits(self,v,t):
        if self.detach_top:
            v=torch.full_like(v,.5)
        u=4.*torch.tanh(.5*self.fingers(t))
        contact=(torch.logit(v.clamp(.000001,.999999))+u).sigmoid()
        return self.keyboard(2.*contact-1.)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,state,packet=super().tick(obs,st,text,valid,cut)
        t=self.currents(obs,packet,st)
        if cut:
            t=t*0.
        v=state.charges.v4
        a=self.key_logits(v,t)
        out=y._replace(keys=a[:,:io.K+1].softmax(1),modifiers=a[:,io.K+1:].sigmoid())
        # Non-recurrent cache for evaluating training loss on the same
        # pre-contact voltages. No answer ever comes back from this cache.
        return out,state,packet._replace(optical=torch.cat((v,t),-1))
