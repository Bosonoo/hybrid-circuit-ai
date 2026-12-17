"""R3LEX. One pulse, with the earlier visual-change contacts inside its state.

No earlier verb classifier, editor policy, teacher or second live state.
A measured contact can inhibit a word as a noun. A new readout can close
or open two physical switches from that same visual change.
"""
from collections import namedtuple
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lex_world import Packet,CODE,APPLY,LESSONS,STAGES
from settle_cell import Settled,OUT,HOME,TAGS,record,think,checksum
from trail import Pulse,connect
from focus_cell import Focus,build,packed,ROWS,BANK,SIGNALS,VALUE
from mep_world import WORDS,CHARS
from mep_exam import load
from mep_fit import store
from gesture_world import fingerprint

State=namedtuple("State",(*Pulse._fields,"lessons"))
ARMS=("old","unmasked","single","all")
CLAMPS=3
COILS=14


def numeric(state):
    return (*state.sensory,*state[1:])


def restored(st):
    return State(type(st.sensory)(*(v.clone() for v in st.sensory)),*(v.clone() for v in st[1:]))


def message(data,t):
    return Packet(*(x[:,t:t+1] for x in data))


def choose(condition,a,b):
    return torch.where(condition.reshape(-1,*([1]*(a.ndim-1))),a,b)


class Lens(nn.Module):
    """Retain the change detector and word-repetition contacts only."""
    def __init__(self,origin):
        super().__init__()
        self.eye=origin.eye
        for name in ("dictionary","level","digits"):
            self.register_buffer(name,getattr(origin,name).clone())
        self.variant="full"

    lexical=Focus.lexical
    overlap=Focus.overlap

    def row(self,word,frame):
        symbol=packed(word)
        pos=torch.searchsorted(self.dictionary,symbol)
        weight=torch.where(self.dictionary[pos]==symbol,self.level[pos],1.)*symbol.ne(0)
        lanes=((symbol[...,None]//self.digits)%1024).float()/1024.
        literal=F.pad(torch.cat((lanes.flatten(-2),weight),-1),(0,6))
        icon,old,_,held,settled=frame.float().unbind(-2)
        def patch(a,b):
            delta=(a-b).abs().view(len(a),4,2,4,2)
            return delta.mean((-3,-1)).flatten(-2)
        optical=torch.cat((patch(old,held),patch(old,settled),patch(held,settled)),-1)
        effect=self.eye(optical).tanh()
        write=old.ne(held).any(-1,keepdim=True)
        return torch.cat((literal,F.normalize(icon,dim=-1),effect,write.float()),-1)

    def read(self,row,bank):
        literal,icon=row[:,:SIGNALS],row[:,SIGNALS:SIGNALS+64]
        key,context,effect,live=bank.split((SIGNALS,64,VALUE,1),-1)
        similar=self.overlap(literal[:,None],key,live.transpose(-2,-1)).squeeze(1)
        place=(icon[:,None] @ context.transpose(-2,-1)).squeeze(1).clamp(0.,1.)
        contact=similar.pow(12)*place.pow(8)*live[:,:,0]
        weight=contact/contact.sum(-1,keepdim=True).clamp_min(.4)
        v=(weight[:,None] @ effect).squeeze(1)
        x=F.pad(torch.cat((v,contact.amax(-1,keepdim=True)),-1),(1,0),value=1.)
        # The same whole-word contact can cancel the candidate current
        # of a verb that would otherwise look like a third object name.
        w,g=self.lexical(literal)
        z,h=self.lexical(key)
        same=w[:,:,None,None]==z[:,None]
        response=torch.where(same,h[:,None],0.).amax(-1)*g[:,:,None]
        signal=(response.pow(12)*place[:,None].pow(8)*live[:,None,:,0]).amax(-1)
        return x,signal


class Lex(Settled):
    def __init__(self,tag,arm="all",fitting=False):
        super().__init__(tag,"motion")
        self.mode=arm
        origin,_=build(tag[0]+"D"+tag[-1])
        self.lens=Lens(origin)
        self.register_buffer("coils",torch.zeros(COILS,CLAMPS))
        self.eval().requires_grad_(False)
        if not fitting:
            proof=load(OUT/CODE/(tag+"_fit.json"))
            assert proof["parent"]==checksum(self)
            if arm!="old":
                source="single" if arm=="single" else "all"
                fit=torch.load(HOME/CODE/(tag+".pt"),weights_only=True,map_location="cpu")
                self.coils.copy_(fit[source])
                assert proof["models"][source]==checksum(self)

    def initial(self,n):
        p=super().initial(n)
        return State(*p,p.charge.new_zeros(n,ROWS,BANK))

    def observe(self,packet,state=None,film=None,force=None):
        # The introductory board has no open tool, hence exactly
        # the original update at every event. With the five crops the
        # caller provides one utterance at a time.
        if state is None:
            state=self.initial(len(packet.tail))
        advance=self.wiring.observe(packet,Pulse(*state[:-1]))
        bank=state.lessons
        if film is None:
            assert force is None
            return State(*advance,bank)
        assert packet.tokens.size(1)==1 and film.shape==(len(bank),5,64)
        text=packet.tokens[:,0].long()
        assert not text[:,WORDS:].any() and not text[:,:,CHARS:].any()
        row=self.lens.row(text[:,:WORDS,:CHARS],film)
        x,contact=self.lens.read(row,bank)
        active=film[:,0].ne(0).any(-1)
        watch=row[:,-1].bool()&active
        fresh=choose(watch,torch.cat((row[:,None],bank[:,:-1]),1),bank)

        wiring=self.wiring.control
        count=wiring.candidates(text).sum(-1)
        # The display format and name detector are supplied structure.
        # A visible tool and at least two candidate names enable the
        # three possible actions. A one-name query stays on the old path.
        edit=active&~watch&(count>=2)
        inhibit=F.pad(contact,(0,text.size(1)-WORDS))>.4
        heard=text if self.mode=="unmasked" else text.masked_fill(inhibit[:,:,None],0)
        pair=wiring(heard)[0]
        address=self.wiring.terminals(text)
        scores=x @ self.coils
        choice=scores.argmax(-1) if force is None else torch.full_like(count,force)
        direction=pair.sum(-2)
        # No name or target is passed in. Direction still comes from the
        # R3SWITCHR lexical scores for the two remaining candidates.
        launch=(direction[:,None,None,:] @ address).squeeze(-2)
        written=connect(state.conductance,address,pair,choice.eq(2).float())
        charge=launch*choice.ne(0)[:,None,None]
        if self.mode=="old":
            edit=edit&False
        circuit=State(*advance,fresh)
        circuit=circuit._replace(conductance=choose(edit,written,circuit.conductance),
                                charge=choose(edit,charge,circuit.charge))
        # A witnessed release changes only a lesson row and the live
        # visual input. It never supplies a route or an answer by itself.
        v=State(state.sensory,state.conductance,state.charge,advance.rate,advance.image,fresh)
        mix=lambda a,b:choose(watch,a,b)
        sensory=type(v.sensory)(*(mix(a,b) for a,b in zip(v.sensory,circuit.sensory,strict=True)))
        result=State(sensory,*(mix(a,b) for a,b in zip(v[1:],circuit[1:],strict=True)))
        return result,x,choice,edit,contact,launch.sum(-1).mean(-1)


def show(net,deck,st,t,force=None,alternate=False):
    words=deck.swap if alternate else deck.events
    return net.observe(message(words,0 if alternate else t),st,deck.films[:,t],force)


def prefix(net,deck):
    state=net.observe(deck.intro)
    for t in (0,1):
        state=show(net,deck,state,t)[0]
    return state


def run_three(net,deck,st,turn,force=None,alternate=False):
    index=APPLY[turn]
    outputs=[]
    for j in range(3):
        before=st
        st,x,c,active,w,launched=show(net,deck,st,index+j,force if j==0 else None,
                                     alternate=alternate and j==0)
        same=st.conductance.eq(before.conductance).flatten(1).all(1)
        if j==0:
            cue=x
            valid=active
            choice=c
            change=~same
            mass=launched
        else:
            assert same.all() and not active.any()
        st,y,_=record(net,st)
        outputs.append(y)
    return st,torch.stack(outputs,1),cue,choice,change,valid,mass


def correct(y,target):
    assert y.shape[:-1]==target.shape[:-1] and y.size(-1)==12 and target.size(-1)==11
    return (y[...,0]==target[...,0])&((target[...,1]<0)|y[...,2:].eq(target[...,1:]).all(-1))
