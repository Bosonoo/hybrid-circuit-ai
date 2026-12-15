"""V2. Simultaneous local delta currents followed by the inherited pooled event."""
import torch
from torch import nn
import torch.nn.functional as F

from alias_model import Blended
from consolidate import basis
from lessons import WORK,W,L
from pulse import D,BANKS,KEYS,CONTENT,Charge,Recurrent,Turn,State


class Currents(nn.Module):
    """Temporary per-word keys. Neither their gates nor their values persist."""
    def __init__(self,arm,h):
        super().__init__()
        size = 128 if arm=="C" else 112
        self.cells = (Charge if arm=="C" else Recurrent)(7*D,size,fast=True)
        self.local = nn.Linear(size,BANKS*(KEYS+1))
        self.global_drive = nn.Linear(h,BANKS)
        with torch.no_grad():
            self.local.weight.reshape(BANKS,-1,size)[:,-1].mul_(.38)
            self.local.bias.reshape(BANKS,-1)[:,-1].fill_(-2.)
            self.global_drive.weight.mul_(.07)
            self.global_drive.bias.zero_()

    def forward(self,x,h,valid):
        n,t,j,d = x.shape
        padded = F.pad(x.flatten(0,1),(0,0,3,3))
        near = torch.cat([padded[:,k:k+j] for k in range(7)],-1)
        y = self.cells(near)[0]
        u = self.local(y).reshape(n,t,j,BANKS,KEYS+1).permute(0,3,1,2,4)
        k = F.normalize(u[...,:-1],dim=-1,eps=.05)
        # Normalize simultaneous writes that compete for the same direction.
        # A learned global current lets even a word in a non-initial position
        # respond to the voltage left by the entire message.
        g = self.global_drive(h).transpose(1,2)[...,None,None]
        a = (2.*(u[...,-1:]+g)).sigmoid()*valid[:,None,:,:,None]
        gram = (k @ k.transpose(-1,-2)).abs()
        other = (gram @ a - gram.diagonal(dim1=-2,dim2=-1)[...,None]*a).clamp_min(0.)
        return k,a/(1.+other)


class Several(Blended):
    def __init__(self,arm,c,seed,blocked=False):
        super().__init__(arm,c,seed)
        torch.manual_seed(seed+713003)
        self.blocked = blocked
        self.currents = Currents(arm,self.widths[1])
        self.literal = nn.Identity()

    def hear(self,q,state=None,weights=None,save=False):
        weights = self.physical() if weights is None else weights
        msg,value,sel = self.encode(q,weights)
        h,voltage = self.think(msg,None if state is None else state.voltage,weights[1])
        n,t = h.shape[:2]
        key,gate = self.plastic(h).reshape(n,t,BANKS,KEYS+1).transpose(1,2).split((KEYS,1),-1)
        key,rate = F.normalize(key,dim=-1),gate.sigmoid()
        ids = q[...,0].long()
        x = self.wires(ids).tanh()
        k,beta = self.currents(x,h,ids.ne(0))
        # sum_i b_i k_i (v_i - k_i^T M). All i see the same old M.
        write = (beta*k).transpose(-1,-2)
        decay = write @ k
        literals = self.literal(q[...,2:].long())
        if self.blocked:
            # The same keys, strength, semantic value, level and full speaker.
            # All slots now see the original pooled spelling for this bank.
            evidence = write.sum(-1,keepdim=True)*value[...,:W*L].unsqueeze(-2)
        else:
            bit = x.new_zeros(*literals.shape,L).scatter_(-1,literals[...,None],1.)
            evidence = write @ bit.flatten(-2)[:,None]
        drive = torch.cat((evidence,write @ x[:,None],write.sum(-1,keepdim=True)),-1)
        # Slow weights start at zero in V2. Keep the same residual convention.
        bk = basis(k)
        drive = drive-((write @ bk).flatten(2,3) @ self.slow).view_as(drive)
        prior = basis(key)@self.slow
        m = x.new_zeros(n,BANKS,KEYS,CONTENT) if state is None else state.matrix
        reads = []
        for j in range(t):
            m = m+(drive[:,:,j]-decay[:,:,j]@m)
            a = key[:,:,j:j+1]
            change = rate[:,:,j:j+1]*(value[:,:,j:j+1]-prior[:,:,j:j+1]-a@m)
            m = m+a.transpose(-1,-2)@change
            reads.append(a@m+prior[:,:,j:j+1])
        read = torch.cat(reads,2).transpose(1,2).reshape(n*t,BANKS,CONTENT)
        spelling,meaning,strength = read.split((W*L,D,1),-1)
        returned = torch.cat((meaning,strength.expand(-1,-1,8)),-1).flatten(1).tanh()
        return Turn(torch.cat((h.flatten(0,1),returned),-1),spelling.reshape(n*t,BANKS,W,L),
                    State(voltage,m if save else None),key,rate,sel)


def initial(name,c,device,source,blocked=False):
    obj = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    net = Several(name[0],c,int(name[1]),blocked)
    changes = net.load_state_dict(obj["model"],strict=False)
    assert not changes.unexpected_keys and changes.missing_keys
    assert all(k.startswith("currents.") for k in changes.missing_keys)
    assert obj["meta"]["name"]==name
    return net.to(device),obj["meta"]


def restore(name,c,device,prefix):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    m = obj["meta"]
    assert name==m["name"] and m["blocked"]==prefix.endswith("u")
    net = Several(name[0],c,int(name[1]),m["blocked"])
    net.load_state_dict(obj["model"],strict=True)
    return net.to(device).eval(),m
