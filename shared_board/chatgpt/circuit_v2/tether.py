"""Use the held question to bias the next letter until a native read begins.

No answer string, prompt lookup, position counter or speaker state outside the
CFB. The six current groups and spelling boundaries were supervised in training.
"""
import torch
from torch import nn
from torch.nn import functional as F
import preface as p
from signet import Signet


K=p.t.ROWS
WINDOW=4*p.z.WIRES
DIM=(WINDOW+1)*p.t.VOCAB*K
PENALTY=1.e-6


class Sustain(nn.Module):
    def __init__(self):
        super().__init__()
        self.response=nn.Parameter(torch.zeros(K,p.t.VOCAB,WINDOW+1))

    def forward(self,contact,trace,force):
        # A negative polarity identifies a released current. Feed back the
        # measured activity on the delay line, including generated letters.
        strength,row=(-contact).max(1)
        samples=F.pad(trace[:,:WINDOW],(0,1),value=1.)
        predicted=F.linear(samples,self.response.flatten(0,1))
        level=F.one_hot(row,K).to(samples.dtype)
        raw=(predicted.reshape(-1,K,p.t.VOCAB)*level[:,:,None]).sum(1)
        top=raw.amax(1,keepdim=True)
        support=p.amplitude(torch.minimum(strength[:,None],top))
        power=support*(force<=0.).to(support.dtype)
        pos=raw.clamp_min(0.)
        drive=pos/pos.sum(1,keepdim=True).clamp_min(1.e-6)
        return drive,power


def continue_voice(held,after,trace,valid,now,drive,force,continuation):
    # Spent consumes a request only on an actual supported first letter.
    # While the polarity is negative it cannot relaunch the original contact.
    line=now[:,:1]>.5
    consumed=(held.amax(1,keepdim=True)>.6)&(after.amax(1,keepdim=True)==0.)&~line
    peak,which=held.max(1)
    release=-F.one_hot(which,K).to(held.dtype)*peak[:,None]
    choice,level=continuation(held,trace,force)
    live=valid[:,None]
    charge=level*live*~line
    prior=held.amin(1,keepdim=True)<0.
    spent=torch.where(charge>0.,held,0.)
    carry=torch.where(prior&~line,spent,after)
    tail=torch.where(live,torch.where(consumed,release,carry),held)
    mixed=torch.where(charge>0.,choice,drive)
    return tail,mixed,force+charge


class TetherCore(p.Spent):
    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.hold=Sustain()

    def contact(self,key,now,valid):
        extra,drive,force=super().contact(key,now,valid)
        slot=p.z.CUT-p.t.PREVIOUS
        tail,mix,level=continue_voice(key[:,p.WIDTH:],extra[:,-K:],extra[:,slot:slot+WINDOW],
                                     valid,now,drive,force,self.hold)
        return torch.cat((extra[:,:-K],tail),1),mix,level


class Tether(Signet):
    core_type=TetherCore
