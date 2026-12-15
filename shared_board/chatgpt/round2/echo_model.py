"""R1R. No extra state. The speaker can change the same fast matrices."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_model import Blended
from lessons import WORK,W,L
from pulse import D,BANKS,KEYS,CONTENT,update,State,Turn
from consolidate import basis
from reply_model import Replies,LIMIT

ADDED = (D+1)*BANKS*(KEYS+1+D)


class Echo(Blended):
    def __init__(self,arm,c,seed,blocked=False):
        super().__init__(arm,c,seed)
        torch.manual_seed(815915+seed)
        self.blocked = blocked
        self.shunt = nn.Linear(D,BANKS*(KEYS+1+D))
        with torch.no_grad():
            self.shunt.bias.view(BANKS,-1)[:,KEYS].fill_(-1.6)

    def current(self,incoming,spoken,fixed):
        ids = incoming if self.blocked else spoken
        live = (ids!=0)&(ids!=3)
        x = self.wires(ids.long()).tanh()
        y = (x*live[...,None]).sum(-2)/live.sum(-1,keepdim=True).clamp_min(1).sqrt()
        z = self.shunt(y.tanh()).reshape(*y.shape[:-1],BANKS,-1)
        k,rate,w = z.split((KEYS,1,D),-1)
        # The echo carries a learned continuous value on the ordinary
        # semantic lanes. It never spells a word for the model.
        k = F.normalize(k,dim=-1,eps=.001)
        v = F.pad((2.*w).tanh(),(W*L,0))
        v = torch.cat((v,torch.ones_like(rate)),dim=-1)
        return (2.*rate).sigmoid(),torch.cat((k,v),dim=-1)

    def finish(self,matrix,drive):
        beta,kv = drive
        key,val = kv.unsqueeze(2).split((KEYS,CONTENT),-1)
        return update(key,beta.unsqueeze(2),val-basis(key)@self.slow,matrix,True)[1]

    def demonstration(self,q,spoken,fixed):
        # Voltage is advanced by the user's words only. At reply end, a
        # second drive uses the same update. The first read precedes it.
        msg,value,sel = self.encode(q,fixed)
        h,voltage = self.think(msg,None,fixed[1])
        n,t,_ = h.shape
        key,gate = self.plastic(h).reshape(n,t,BANKS,-1).transpose(1,2).split((KEYS,1),-1)
        key,rate = F.normalize(key,dim=-1),gate.sigmoid()
        beta,kv = self.current(q[...,0],spoken,fixed)
        address,payload = kv.split((KEYS,CONTENT),-1)
        def alternate(a,b):
            return torch.stack((a,b.transpose(1,2)),3).flatten(2,3)
        loc = alternate(key,address)
        strength = alternate(rate,beta)
        prior = basis(loc)@self.slow
        wire = alternate(value,payload)-prior
        output = []
        matrix = None
        for i in range(0,2*t,6):
            sl = slice(i,i+6)
            u,matrix = update(loc[:,:,sl],strength[:,:,sl],wire[:,:,sl],matrix,True)
            output.append((u+prior[:,:,sl])[:,:,::2])
        read = torch.cat(output,2).transpose(1,2).reshape(n*t,BANKS,CONTENT)
        spelling,meaning,level = read.split((W*L,D,1),-1)
        returned = torch.cat((meaning,level.expand(-1,-1,8)),-1).flatten(1).tanh()
        return Turn(torch.cat((h.flatten(0,1),returned),-1),spelling.reshape(n*t,BANKS,W,L),
                    State(voltage,matrix),key,rate,sel)


class Speaking(Replies):
    def respond(self,turn,uniforms=None,limit=LIMIT,operation=None):
        y,meta,drive = self.speak(turn,uniforms,limit)
        if operation is not None:
            drive = operation(drive)
        st = turn.state
        return y,meta,st._replace(matrix=self.net.finish(st.matrix,drive))

    def generate(self,turn,limit=LIMIT):
        y,m,st = self.respond(turn,limit=limit)
        turn.state.matrix.copy_(st.matrix)
        return y,m


def initial(name,c,device,source,blocked=False):
    item = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    net = Echo(name[0],c,int(name[1]),blocked)
    result = net.load_state_dict(item["model"],strict=False)
    assert not result.unexpected_keys and set(result.missing_keys)=={"shunt.weight","shunt.bias"}
    assert item["meta"]["name"]==name
    return net.to(device),item["meta"]


def restore(name,c,device,prefix):
    item = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Echo(name[0],c,int(name[1]),item["meta"]["blocked"])
    net.load_state_dict(item["model"],strict=True)
    assert item["meta"]["name"]==name and net.blocked==prefix.endswith("u")
    return net.to(device).eval(),item["meta"]
