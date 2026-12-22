"""TURNVOTE. Short-timescale owner response and persistent control of stale reads."""
import torch
import torch.nn as nn
import torch.nn.functional as F

MODES=("electrical","sorted","gru")
INPUT=4096
WIDTH=12
RC=93
GATED=75


def charge(x,source,rate):
    # One observed piece per tick. Fixed unit capacitance and nonnegative total conductance.
    equilibrium=source.tanh()
    mixing=-torch.expm1(-F.softplus(rate))
    return x+mixing*(equilibrium-x)


class Vote(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.width=GATED if mode=="gru" else RC
        self.sense=nn.Embedding(INPUT,WIDTH,padding_idx=0)
        if mode=="gru":
            self.flow=nn.GRU(WIDTH,GATED,batch_first=True)
        else:
            self.flow=nn.Linear(WIDTH+RC,2*RC)
        self.out=nn.Linear(self.width,1)

    def forward(self,tokens):
        # Right padding only. Read the voltage exactly at the last observed piece.
        masks=tokens.ne(0)
        last=masks.sum(1)-1
        if self.mode=="sorted":
            tokens=tokens.masked_fill(~masks,INPUT).sort(dim=1).values
            tokens=tokens.masked_fill(~masks,0)
        drive=self.sense(tokens)
        if self.mode=="gru":
            path,_=self.flow(drive)
        else:
            v=drive.new_zeros((len(drive),RC))
            history=[]
            for x in drive.unbind(1):
                target,rate=self.flow(torch.cat((x,v),-1)).chunk(2,dim=-1)
                v=charge(v,target,rate)
                history.append(v)
            path=torch.stack(history,dim=1)
        return self.out(path[torch.arange(len(path)),last])[:,0]

    @torch.no_grad()
    def drive(self,ids):
        if not len(ids):
            return -1.
        return float(torch.tanh(self(torch.tensor([ids],dtype=torch.long)))[0])


def count(net):
    return sum(p.numel() for p in net.parameters())
