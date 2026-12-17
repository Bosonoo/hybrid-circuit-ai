"""A learned inhibitory direction competing against three action currents.

Only the strongest local charge or its full-line counterpart, never an
extra decision maker. No mapping from words to action in this module.
"""
import torch
import torch.nn.functional as F
from page import header
from word_contact import unpack,identify,BASE,D
from word_power import Evidence,EvidenceEye


def trace_features(x):
    # Reserve the last capacitor, without changing the pair-wise width.
    return F.normalize(F.pad(x[...,:-1],(0,1)),dim=-1,eps=1.e-5)


def regroup(inhibit,action):
    return torch.cat((inhibit,action-action.amax(-1,keepdim=True)),-1)


class SeparateEye(EvidenceEye):
    def evidence(self,x):
        energy=self.discharge(trace_features(x))
        return regroup(energy[:,:1],energy[:,1:])


class LocalEye(SeparateEye):
    def evidence(self,x):
        energy=self.discharge(trace_features(x))
        denial=torch.logit(x[:,-1:],eps=1.e-6)
        return regroup(denial,energy[:,1:])

    def inhibit(self,features):
        return F.linear(F.normalize(features,dim=-1,eps=1.e-5),
                        self.discharge.weight[:1],self.discharge.bias[:1])


class Separate(Evidence):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=SeparateEye()


class Local(Separate):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=LocalEye()

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,new,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,new,p
        old,_,older,_,lit=unpack(st.retina)
        _,one,two,_,_=unpack(new.retina)
        mark=identify(p.local[:,5,0].flatten(1))&header(obs.pixels)[:,None]
        enter=mark&(lit<.5)
        old_peak=old[:,-1:]*(~enter)
        read=mark&(p.optical[:,34:35]>.5)
        a,b,c=self.random_contacts.unbind(0)
        single=one @ a
        previous=two @ b
        earlier=older @ c
        event=single*(.4+.7*previous+previous*earlier)
        moment=self.retina.inhibit(event).sigmoid()
        peak=torch.where(read,torch.maximum(moment,old_peak),old_peak)
        index=BASE+D-1
        live=torch.cat((new.retina.activity[:,:index],peak,new.retina.activity[:,index+1:]),1)
        return out,new._replace(retina=new.retina._replace(activity=live)),p
