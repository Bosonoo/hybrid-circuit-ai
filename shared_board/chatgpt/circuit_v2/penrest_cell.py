"""One consent and story current from the same pieces that reach the writer.

No text patterns, case table or UI messages here. A control can destroy
the order before the same circuit. A separate GRU is an experimental arm.
"""
import torch
from torch import nn
from torch.nn import functional as F

D=32
WIDTH=4096
VOLTS=48.
PRESSED=("rc","bag","gru","sham")
COUNT=WIDTH*D+6*D*(D+1)+3*(D+1)


def padded(sequences):
    n=max(map(len,sequences))
    assert n>0 and all(seq and min(seq)>=8 and max(seq)<WIDTH for seq in sequences)
    x=torch.zeros((len(sequences),n),dtype=torch.long)
    for i,seq in enumerate(sequences):x[i,:len(seq)]=torch.as_tensor(seq)
    return x


class Onset(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in PRESSED
        self.arm=arm
        self.wire=nn.Embedding(WIDTH,D,padding_idx=0)
        if arm=="gru":self.loop=nn.GRU(D,D,batch_first=True)
        else:
            self.local=nn.Linear(2*D,2*D)
            nn.init.constant_(self.local.bias[D:],1.7)
            self.expand=nn.Linear(D,D)
            self.reduce=nn.Linear(D,D)
            self.normal=nn.LayerNorm(D)
        self.out=nn.Linear(D,3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        assert sum(t.numel()for t in self.parameters())==COUNT

    def layer(self,ids,serial):
        mask=ids.ne(0)
        n=mask.long().sum(1)
        assert int(n.min())>0
        if self.arm=="bag":
            # Canonical sort keeps counts, removes all evidence of word order.
            ids=ids.sort(1,descending=True).values
        e=self.wire(ids).tanh()
        if self.arm=="gru":
            z,_=self.loop(e)
            return z[torch.arange(len(n)),n-1]
        pair=torch.cat((F.pad(e[:,:-1],(0,0,1,0)),e),-1)
        drive,logits=self.local(pair).chunk(2,-1)
        weight=.7*logits.neg().sigmoid()*mask[:,:,None]
        source=drive.tanh()*weight
        if serial:
            y=torch.zeros_like(source[:,0])
            for t in range(e.size(1)):
                y=y*(1-weight[:,t])+source[:,t]
        else:
            # Integral of the same held conductances, zero charge on padding.
            decay=torch.log1p(-weight).flip(1).cumsum(1).flip(1)
            y=(source*F.pad(decay[:,1:],(0,0,0,1)).exp()).sum(1)
        return self.normal(y+self.reduce(self.expand(y).tanh()).tanh())

    def forward(self,ids,serial=False):
        return self.out(self.layer(ids,serial))


def make(seed,arm):
    torch.manual_seed(398231+seed)
    return Onset(arm)


def adjust(late,early,choice,onset,mode="selected"):
    assert mode in ("original","full","selected","silence","story")
    if mode=="original":return late
    if mode=="full":return early
    silence,_,story=choice.unbind(-1)
    gain=story if mode!="silence"else torch.zeros_like(story)
    value=late+gain[:,None]*(early-late)
    if mode!="story":
        value[:,3]+=VOLTS*torch.relu(2.*silence-1.)*onset.float()
    return value
