"""Single bounded permission capacitor. Same world and action projection as Weave."""
import torch
import torch.nn.functional as F

from inhibit import LocalEye
from page import header
from weave import M,Weave
from word_contact import BASE,D,identify,unpack


class Barrier(Weave):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=LocalEye()

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,after,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,after,p
        x,prior,_,_,lit=unpack(st.retina)
        _,symbol,_,_,_=unpack(after.retina)
        mark=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        entering=mark&(lit<.5)
        was=(prior @ self.spelling_active)>.5
        delim=(symbol @ self.spelling_active)<.5
        closed=mark&~entering&(p.optical[:,34:35]>.5)&was&delim
        # Keep the evidence for complete contacts, never individual letters.
        event=self.retina.inhibit(F.pad(x[:,:M],(0,M))).sigmoid()
        old=torch.where(entering,0.,x[:,-1:])
        value=torch.where(closed,torch.maximum(old,event),old)
        act=after.retina.activity
        k=BASE+D-1
        new=torch.cat((act[:,:k],value,act[:,k+1:]),1)
        return out,after._replace(retina=after.retina._replace(activity=new)),p
