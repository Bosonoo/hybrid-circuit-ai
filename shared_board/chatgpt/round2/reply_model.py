"""R1. A lexical current onto the existing feedback voltage at reply end.
No dialogue cache. The previous word codes already feed the same speaker
within its own sentence. Now a learned shunt can also affect the next turn.
"""
from collections import namedtuple
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,W,L,unspell,print_words
from pulse import D,Turn,State,KEYS,BANKS,update
from consolidate import basis
from alias_model import Blended,Linked

# The incoming message is available within this event only. Neither
# this structure nor its word list carries over to the next message.
Exchange = namedtuple("Exchange",[*Turn._fields,"incoming"])
TEMPERATURE = .8
LIMIT = 24


class Reply(Blended):
    def __init__(self,arm,c,seed,blocked=False):
        super().__init__(arm,c,seed)
        torch.manual_seed(511035+seed)
        self.blocked = blocked
        self.shunt = nn.Linear(D,2*self.widths[1])

    def current(self,incoming,spoken,fixed):
        ids = incoming if self.blocked else spoken
        active = (ids!=0)&(ids!=3)
        v = self.wires(ids.long()).tanh()
        words = (v*active[...,None]).sum(-2)/active.sum(-1,keepdim=True).clamp_min(1).sqrt()
        g,d = self.shunt(words.tanh()).chunk(2,-1)
        # alpha = 1-exp(-softplus(3*g-2.8)). Equilibrium is bounded.
        # A unit change for the GRU is already at activation scale. The
        # C voltage is upstream of a steep firing curve. Limit its input
        # in the same units. Both variants modify the existing voltage.
        alpha = torch.sigmoid(3.*g-2.8)
        value = torch.tanh(2.*d)
        if self.arm=="C":
            value = value*(4./fixed[1][3]).clamp(max=1.)
        return alpha,value

    @staticmethod
    def finish(voltage,drive):
        return torch.lerp(voltage,drive[1],drive[0])

    def demonstration(self,q,spoken,fixed):
        # Training only. Earlier reply IDs come from demonstrations.
        # Even in practice there is no path from this reply to its own
        # logits. Only the NEXT utterance sees the changed voltage.
        msg,content,sel = self.encode(q,fixed)
        alpha,value = self.current(q[...,0],spoken,fixed)
        voltage = None
        h = []
        for i in range(q.shape[1]):
            row,voltage = self.think(msg[:,i:i+1],voltage,fixed[1])
            voltage = self.finish(voltage,(alpha[:,i],value[:,i]))
            h.append(row)
        h = torch.cat(h,1)
        b,t = h.shape[:2]
        key,gate = self.plastic(h).reshape(b,t,BANKS,KEYS+1).transpose(1,2).split((KEYS,1),-1)
        key,gate = F.normalize(key,dim=-1),gate.sigmoid()
        prior = basis(key) @ self.slow
        matrix = None
        parts = []
        # Same short blocks as Q1. Carry the actual state with gradients.
        for i in range(0,t,6):
            sl = slice(i,i+6)
            read,matrix = update(key[:,:,sl],gate[:,:,sl],content[:,:,sl]-prior[:,:,sl],matrix,True)
            parts.append(read+prior[:,:,sl])
        read = torch.cat(parts,2).transpose(1,2).reshape(b*t,BANKS,-1)
        spelling,meaning,level = read.split((W*L,D,1),-1)
        returned = torch.cat((meaning,level.expand(-1,-1,8)),-1).flatten(1).tanh()
        return Turn(torch.cat((h.flatten(0,1),returned),-1),spelling.reshape(b*t,BANKS,W,L),
                    State(voltage,matrix),key,gate,sel)


class Replies(Linked):
    def observe(self,prompts,state=None,frame=None,shuffle=None,geometry=None):
        if state is None:
            state = self.net.start(len(prompts))
        x = self.tensor(prompts)
        t,eye = self.net.listen_once(x,state,frame,self.fixed,self.command_fixed,
                                     self.ink_fixed,geometry,shuffle,self.params)
        return Exchange(*t,x[:,0,:,0]),eye

    def speak(self,turn,uniforms=None,limit=LIMIT):
        n = len(turn.context)
        letters = turn.spelling.argmax(-1).tolist()
        strings = [[unspell(v) for v in row] for row in letters]
        loop = torch.tensor([[self.c.inp.get(w.lower(),1) for w in row]
                             for row in strings],device=self.device)
        vocab = len(self.c.lex)
        prev = torch.full((n,1),2,device=self.device,dtype=torch.long)
        ended = torch.zeros_like(prev,dtype=torch.bool)
        state = (None,None)
        tokens,ids = [],[]
        if uniforms is not None:
            assert uniforms.shape==(n,limit)
        for j in range(limit):
            logits,state = self.net.say(turn.context,prev,self.fixed,state)
            if uniforms is None:
                ix = logits.argmax(-1)
            else:
                # Fixed per-token randomness, no re-draw or vocabulary mask.
                # Sum in double precision. Include both spelling alternatives.
                cumulative = torch.softmax(logits[:,0].double()/TEMPERATURE,-1).cumsum(-1)
                ix = torch.searchsorted(cumulative,uniforms[:,j:j+1].contiguous(),right=True)
                ix = ix.clamp_max(cumulative.shape[1]-1)
            tokens.append(ix)
            source = loop.gather(1,(ix-vocab).clamp_min(0))
            prev = torch.where(ix<vocab,self.feedback[ix.clamp_max(vocab-1)],source)
            ended = ended|(ix==0)
            ids.append(prev.masked_fill(ended,0))
            if (j+1)%4==0 and ended.all():
                break
        spoken = torch.cat(ids,1)
        drive = self.net.current(turn.incoming,spoken,self.fixed)
        y,ok = [],[]
        for row,spelling in zip(torch.cat(tokens,1).tolist(),strings):
            seq = row[:row.index(0)] if 0 in row else row
            y.append(print_words([self.c.lex[i] if i<vocab else spelling[i-vocab] for i in seq]))
            ok.append(0 in row)
        return y,dict(finished=ok),drive

    def respond(self,turn,uniforms=None,limit=LIMIT,operation=None):
        y,meta,drive = self.speak(turn,uniforms,limit)
        if operation is not None:
            drive = operation(drive)
        st = turn.state
        return y,meta,st._replace(voltage=self.net.finish(st.voltage,drive))

    def generate(self,turn,limit=LIMIT):
        # Adapter for earlier greedy retention tests. These use the turn
        # object's own new voltage for the next step after generation.
        y,m,after = self.respond(turn,limit=limit)
        turn.state.voltage.copy_(after.voltage)
        return y,m


def initial(name,c,device,source,blocked=False):
    item = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    net = Reply(name[0],c,int(name[1]),blocked)
    result = net.load_state_dict(item["model"],strict=False)
    assert not result.unexpected_keys and set(result.missing_keys)=={"shunt.weight","shunt.bias"}
    assert item["meta"]["name"]==name
    return net.to(device),item["meta"]


def restore(name,c,device,prefix):
    item = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Reply(name[0],c,int(name[1]),item["meta"]["blocked"])
    net.load_state_dict(item["model"],strict=True)
    assert item["meta"]["name"]==name and net.blocked==prefix.endswith("u")
    return net.to(device).eval(),item["meta"]
