"""V2WORD. Stimulation from a short visual phrase across the existing hand.

One tick, one PaperState. The ordinary page, rehearsal and control routes
stay active. A separately marked owner request has no answer caret. It
charges a local trace of visual activity but never writes a language fact.
All additional projections and the electrical echo live inside the cell.
"""
import torch
from torch import nn
import torch.nn.functional as F

from core import VOCAB
from joined import JoinedEye
from key_phase import Phased
from page import current,header


D=1024
BASE=75
WIDTH=D+2*VOCAB+2


def identify(light):
    # Known owner strip. This marker is identical for every message,
    # all four possible actions, all blanks and all matched negatives.
    centered=light-light.mean(-1,keepdim=True)
    return (centered[:,1::2]-centered[:,::2]).mean(1,keepdim=True).abs()>.34


def unpack(vision):
    return vision.activity[:,BASE:].split((D,VOCAB,VOCAB,1,1),1)


class WordEye(JoinedEye):
    def __init__(self):
        super().__init__()
        self.discharge=nn.Linear(D,4)
        self.directions=nn.Parameter(torch.zeros(4,64),requires_grad=False)
        with torch.no_grad():
            self.discharge.weight.zero_()
            self.discharge.bias.zero_()

    def start(self,n):
        st=super().start(n)
        return st._replace(activity=F.pad(st.activity,(0,WIDTH)))

    def evidence(self,x):
        return self.discharge(F.normalize(x,dim=1,eps=1.e-5))

    def sample(self,obs,prev):
        p,v=super().sample(obs,prev._replace(activity=prev.activity[:,:BASE]))
        trace,_,_,complete,_=unpack(prev)
        logits=self.evidence(trace)
        powers=(16.*logits).softmax(1)
        energy=(powers @ self.directions)*complete
        stripe=identify(p.local[:,5,0].flatten(1))
        enabled=stripe&(~header(obs.pixels)[:,None])
        # Stimulation of existing last-layer contacts. This is not an
        # instruction to a simulator. An action has to emerge as before.
        updated=torch.where(enabled,energy,p.optical[:,32:96])
        sensory=torch.cat((p.optical[:,:32],updated,p.optical[:,96:]),1)
        extended=torch.cat((v.activity,prev.activity[:,BASE:]),1)
        return p._replace(optical=sensory),v._replace(activity=extended)


class Instructions(Phased):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=WordEye()
        gen=torch.Generator().manual_seed(9551053)
        projection=torch.randint(2,(3,VOCAB,D),generator=gen).float()*2.-1.
        self.register_buffer("random_contacts",projection,persistent=False)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,new,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,new,p
        mark=identify(p.local[:,5,0].flatten(1))
        page=header(obs.pixels)[:,None]
        present=mark&page
        trace,one,two,ready,lit=unpack(st.retina)
        enter=present&(lit<.5)
        # Read the same local light charges as the normal language port.
        # This evaluation of the shared reader retains a soft derivative.
        t=self.currents(obs,p,st)
        energies=self.read(t[:,64:192])
        reading=current(energies)
        symbol=reading[:,:VOCAB]
        end=reading[:,VOCAB:]
        open_line=present&obs.fresh[:,None]&((ready<.5)|enter)
        advance=open_line&(end<.5)
        blank=enter.float()
        old=trace*(1.-blank)
        one=one*(1.-blank)
        two=two*(1.-blank)
        a,b,c=self.random_contacts.unbind(0)
        here=symbol @ a
        previous=one @ b
        earlier=two @ c
        increment=here*(.40+.70*previous+previous*earlier)
        trace=old+advance.float()*.06*increment
        two=torch.where(advance,one,two)
        one=torch.where(advance,symbol,one)
        # A new line discharges the previous instruction. Continued
        # excitation needs both the presented owner field and the mark.
        ready=torch.where(open_line,end,ready*(1.-blank))
        ready=ready*mark.float()
        live=torch.cat((new.retina.activity[:,:BASE],trace,one,two,ready,present.float()),1)
        shift=F.pad(st.scan[:,:-1],(1,0))
        scan=torch.where(advance,shift,new.scan)
        gaze=torch.where(present,scan @ self.row_pos,new.retina.gaze)
        # Report the electrical scan edges in the same diagnostic columns
        # as an ordinary page. These columns are never fed back.
        audit=p.optical.clone()
        audit[:,34]=torch.maximum(audit[:,34],advance[:,0].float())
        audit[:,36]=torch.maximum(audit[:,36],open_line[:,0].float()*end[:,0])
        result=new._replace(scan=scan,retina=new.retina._replace(activity=live,gaze=gaze))
        return out,result,p._replace(optical=audit)
