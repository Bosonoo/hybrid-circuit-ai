"""Parameter-matched GRU with exactly the same tokens and hard visit boundaries."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

from book_cell import SIZES,VOCAB,norm


def pack_index(rows):
    """Interleave visits by elapsed time, longest first, preserving exact chronology.

    A visible BOS resets a reader. The start of a training block does not.
    """
    n,t=rows.shape
    start=rows.eq(0).detach().cpu().numpy()
    reset=start[:,0].copy()
    start[:,0]=True
    begins=np.flatnonzero(start)
    widths=np.diff(np.append(begins,n*t))
    order=np.argsort(-widths,kind="stable")
    maximum=widths[order[0]]
    sizes=(len(begins)-np.cumsum(np.bincount(widths,minlength=maximum+1)[:-1])).astype(np.int64)
    series=np.arange(len(order))[None,:]<sizes[:,None]
    flat=(begins[order][None,:]+np.arange(maximum)[:,None])[series]
    reader=begins[order]//t
    remembered=(begins[order]%t==0)&~reset[reader]
    last=np.argsort(order)[np.cumsum(start.sum(axis=1))-1]
    def index(a):
        return torch.as_tensor(a,device=rows.device)
    return index(flat),index(np.argsort(flat)),torch.as_tensor(sizes),index(reader),index(remembered),index(last)


class Matched(nn.Module):
    def __init__(self,size):
        super().__init__()
        d,l=SIZES[size]
        self.d=d
        self.depth=round(l*10/6)
        self.embedding=nn.Embedding(VOCAB,d)
        nn.init.normal_(self.embedding.weight,std=.025)
        self.blocks=nn.GRU(d,d,self.depth,batch_first=True)

    def initial(self,n):
        return tuple((v,) for v in self.embedding.weight.new_zeros(self.depth,n,self.d).unbind(0))

    def forward(self,tokens,previous=None,current=None):
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        if previous is None:
            previous=self.initial(len(tokens))
        h=torch.stack([pair[0] for pair in previous])
        with torch.autocast(device_type=x.device.type,enabled=False):
            if tokens.size(1)==1:
                y,tail=self.blocks(x,h*(tokens!=0)[None,:,:])
            else:
                perm,reverse,sizes,reader,carry,last=pack_index(tokens)
                packed=PackedSequence(x.flatten(0,1)[perm],sizes)
                output,hidden=self.blocks(packed,(h[:,reader]*carry[None,:,None]).contiguous())
                y=output.data[reverse].view_as(x)
                tail=hidden[:,last]
        return F.linear(norm(y),self.embedding.weight),tuple((v,) for v in tail.unbind(0))
