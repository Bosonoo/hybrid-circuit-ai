"""Two supervised evidence projections and a single persistent action contact.

The 1,024 coefficients of the prior refusal row are split across two 512
current fields. Both fields see the same light-driven, completed spelling.
There is no label, stored training example or string comparison here.
"""
import torch
from torch.nn import functional as F
from inhibit import trace_features,regroup
from linked import LinkedEye
from page import header
from unshade import Unshade
from weave import M
from word_contact import identify,unpack,BASE,D


class AffirmEye(LinkedEye):
    def evidence(self,x):
        energy=self.discharge(trace_features(x))
        denial=12.*((x[:,-1:]-1.).abs()-.5)
        return regroup(denial,energy[:,1:])

    def pulse(self,patterns):
        pair=self.discharge.weight[0].reshape(2,M)
        votes=F.linear(patterns,pair)+self.discharge.bias[:1]
        support,against=votes.sigmoid().unbind(1)
        return torch.maximum(support,2.*against)


class Affirm(Unshade):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=AffirmEye()

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,after,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,after,p
        x,prior,_,_,lit=unpack(st.retina)
        _,symbol,_,_,_=unpack(after.retina)
        marked=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        entering=marked&(lit<.5)
        was=(prior @ self.spelling_active)>.5
        delim=(symbol @ self.spelling_active)<.5
        closed=marked&~entering&(p.optical[:,34:35]>.5)&was&delim
        pulse=self.retina.pulse(F.normalize(x[:,:M],dim=1,eps=1.e-5))[:,None]
        old=torch.where(entering,0.,x[:,-1:])
        value=torch.where(closed,torch.maximum(old,pulse),old)
        k=BASE+D-1
        live=after.retina.activity
        extended=torch.cat((live[:,:k],value,live[:,k+1:]),1)
        return y,after._replace(retina=after.retina._replace(activity=extended)),p
