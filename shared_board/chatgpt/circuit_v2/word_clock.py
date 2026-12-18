"""The same ordered contact using one cyclic step per word boundary."""
import torch
from series_order import Ordered,K,STOP,END,rotate
from weave import M,GAIN


def change(memory,spelling,sign,previous,delimiter,step=rotate):
    full,held=memory.split(K,1)
    a=step(full,torch.where(previous,spelling,0.)+sign)
    b=step(torch.where(previous,full,held),sign)
    return torch.where(delimiter,torch.cat((a,b),1),memory)


class Cadence(Ordered):
    def chronological(self,st,p,old,last,owner):
        enter=owner&(old[4]<.5)
        start=st.slow.flatten(1)[:,STOP:END]
        prior=torch.where(enter,0.,start)
        scan=owner&(p.optical[:,34:35]>.5)
        previous=((old[1] @ self.spelling_active)>.5)&~enter
        delimiter=scan&((last @ self.spelling_active)<.5)
        spelling=old[0][:,:K]/GAIN
        sign=last @ self.spelling_signs[:,:K]
        return change(prior,spelling,sign,previous,delimiter)


def stimulation(net,pad,lines,step=rotate):
    """Teacher-side surrogate for word boundaries from the existing reader."""
    lengths=torch.tensor(list(map(len,lines)))
    n=max(map(len,lines))
    ids=torch.tensor([pad.encode(s)+[0]*(n-len(s)) for s in lines])
    values=torch.zeros(len(lines),2*K)
    spelling=torch.zeros(len(lines),M)
    prev=torch.zeros((len(lines),1),dtype=torch.bool)
    for j,idx in enumerate(ids.unbind(1)):
        signs=net.spelling_signs[idx]
        alpha=net.spelling_active[idx]>.5
        take=~alpha&(j<lengths)[:,None]
        values=change(values,spelling[:,:K],signs[:,:K],prev,take,step)
        spelling=torch.where(prev,torch.roll(spelling,37,1),1.)*signs
        prev=alpha
    return values[:,K:]
