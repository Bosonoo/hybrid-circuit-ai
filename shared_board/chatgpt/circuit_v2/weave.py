"""V2WEAVE. Multiplicative contacts over the visible spelling of a word.

This is one circuit tick. No host vocabulary, scene, current task, target
or reinforcement enters it. The optical code, separators, rotation, current
split and wiring are supplied. Only action and inhibition weights are fitted.
"""
import torch
from inhibit import SeparateEye
from page import header
from page_fit import symbols
from residual import Residual,advance
from word_contact import BASE,D,identify,unpack
from colour import voltage


M=D//2
GAIN=.20


def move(x,letter,prev,signs):
    """x is last word and superposition. Last active word remains legible at a stop."""
    last,total=x.split(M,1)
    carry=torch.where(prev,torch.roll(last,37,1),GAIN)
    value=carry*signs
    subtract=torch.where(prev,last,0.)
    updated=torch.cat((value,total+(value-subtract)),1)
    return torch.where(letter,updated,x)


class Weave(Residual):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=SeparateEye()
        alphabet=symbols()
        mapping=[alphabet.index(char.lower()) for char in alphabet]
        active=[float(char.isalpha() or char=="'") for char in alphabet]
        self.register_buffer("spelling_active",torch.tensor(active)[:,None],persistent=False)
        self.register_buffer("spelling_signs",self.random_contacts[0,mapping,:M].clone(),persistent=False)

    def change(self,st,charge,x):
        old=voltage(st)
        after=advance(old[:,:M],charge,x[:,:M])
        return torch.cat((after,old[:,M:]),1)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,after,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,after,p
        old,previous,_,_,lit=unpack(st.retina)
        _,symbol,_,_,_=unpack(after.retina)
        marked=identify(p.local[:,5,0].flatten(1))&header(obs.pixels)[:,None]
        enter=marked&(lit<.5)
        read=marked&(p.optical[:,34:35]>.5)
        prior=torch.where(enter,0.,old)
        letter=(symbol @ self.spelling_active)>.5
        prev=((previous @ self.spelling_active)>.5)&~enter
        signs=symbol @ self.spelling_signs
        x=move(prior,read&letter,prev,signs)
        val=after.retina.activity
        updated=torch.cat((val[:,:BASE],x,val[:,BASE+D:]),1)
        return out,after._replace(retina=after.retina._replace(activity=updated)),p


@torch.no_grad()
def replay(net,pad,messages):
    """Training or privileged diagnostic only. Never used in the transition."""
    dev=net.spelling_signs.device
    n=max(map(len,messages))
    val=torch.as_tensor([pad.encode(line)+[0]*(n-len(line)) for line in messages],device=dev)
    x=net.spelling_signs.new_zeros((len(messages),D))
    prev=torch.zeros_like(val[:,:1],dtype=torch.bool)
    active=net.spelling_active>.5
    for ids in val.unbind(1):
        letter=active[ids]
        x=move(x,letter,prev,net.spelling_signs[ids])
        prev=letter
    return x
