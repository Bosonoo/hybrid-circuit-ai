"""R3LINK. One event changes the visual, speech and hand parts of one state.

The trained native speaker is the only source of output characters.
The motor contacts can move on their own clock within a sensory event.
No references, transcripts or semantic lookup tables enter either path.
"""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_current import (Verbatim,SLOTS,TERM,COPY,encode,render,spelling,weights,router)
from spelling_train import restore as spelling_head
from topic_revision import load as ear
from link_lesson import restore as coupling
from link_cell import ORDINARY,IDENTIFY,DRAW
from ink_radial import Radial,CODE as HAND
from ink_world import SIDE,HORIZON,STOP
from ink_hand import Hand,prepare
from ink_fit import load as motor

IMAGES,FOCUS,FINGERS=19,20,21
REST=7


def hand_view(state):
    return Hand(*state[FINGERS:])


def copy_into(state,idx,new):
    for dest,value in zip(state,new,strict=True):
        dest.index_copy_(0,idx,value)


class Linked(Verbatim):
    def __init__(self,base,dev,selector,sense,bridge,cross,stylus):
        super().__init__(base,dev,selector,sense,bridge)
        self.cross=cross
        self.stylus=stylus

    def initial(self,n):
        ordinary=super().initial(n)
        images=torch.zeros(n,SLOTS,2,SIDE,SIDE,device=self.dev)
        context=ordinary[12].new_zeros(n,SLOTS,ordinary[12].size(1))
        hand=prepare(images[:,0],torch.zeros(n,2,device=self.dev,dtype=torch.long))
        return (*ordinary,images,context,*hand._replace(running=~hand.running))

    def step(self,x,state,extras=None):
        if x is None:
            # One fast hand tick. The unchanged part of the state is
            # physically shared with the input and character ticks.
            a,hand=self.stylus.step(hand_view(state))
            return a,(*state[:FINGERS],*hand),()
        prob,later,trace=super().step(x,state[:IMAGES])
        clear=(state[11]&x.eq(0))
        tail=[]
        for t in state[IMAGES:]:
            reset=clear.reshape(-1,*([1]*(t.ndim-1)))
            tail.append(torch.where(reset,0,t))
        return prob,(*later,*tail),trace

    def run_motor(self,state,idx,go,art):
        # Each drawing has a clean surface. Only the actuator position
        # is inherited from the preceding action. No target coordinates.
        n=len(go)
        pos=hand_view(state).xy.index_select(0,idx)
        selectors=torch.where(go)[0]
        tape=torch.full((n,HORIZON),STOP,dtype=torch.long,device=self.dev)
        if len(selectors)==0:
            return tape,pos
        active=idx.index_select(0,selectors)
        start=pos.index_select(0,selectors)
        h=prepare(art.index_select(0,selectors),start)
        batch=(*state[:FINGERS],*h)
        # The motor branch never reads text again once the analog view
        # has been selected. Only active rows advance on its clock.
        actions=[]
        for tick in range(HORIZON):
            a,batch,_=self.step(None,batch)
            actions.append(a)
            if (tick+1)%16==0 and not hand_view(batch).running.any():
                break
        tape[selectors,:len(actions)]=torch.stack(actions,1)
        copy_into(state[FINGERS:],active,batch[FINGERS:])
        return tape,pos

    def observe(self,state,idx,raw,rgb=None):
        dev=self.dev
        n=len(raw)
        if rgb is None:
            rgb=state[IMAGES].new_zeros(n,3,3,SIDE,SIDE)
        assert rgb.shape==(n,3,3,SIDE,SIDE)
        ids=encode(raw,dev)
        before=state[12].index_select(0,idx)
        memory=state[IMAGES].index_select(0,idx)
        letters=state[13].index_select(0,idx)
        intent,choice,peak,image,flash,_,_=self.cross.sense(ids,rgb,memory,letters)
        ordinary=intent.eq(ORDINARY)
        found=choice.ne(SLOTS)
        refer=~ordinary
        reject=refer & ~found
        # Both types of grounded request ask the SAME native speaker to
        # identify the remembered item. The 24 stored values drive the
        # previously learned input wave. No question string is inserted.
        accept,term,wave,new=self.ear.hear(ids,before)
        context=state[FOCUS][idx,peak]
        query=self.ear.wave(torch.cat((torch.zeros_like(context),context),1))
        ask=query.view(n,wave.shape[1],-1).argmax(-1)
        wave=torch.where(refer[:,None],ask,wave)
        term=torch.where(refer,TERM,term)
        enable=refer | (accept>0)
        asserted=enable & term.ne(TERM) & wave.eq(COPY).any(-1)
        next_topic=torch.where(ordinary[:,None],new,torch.where(found[:,None],context,before))
        state[12].index_copy_(0,idx,next_topic)
        decisions=torch.cat((enable.long()[:,None],term[:,None],wave),1).tolist()
        phrases=[render(q,*v[:2],v[2:]) for q,v in zip(raw,decisions,strict=True)]
        incoming=encode(phrases,dev)
        code=self.message(state,idx,incoming)
        # An unmatched address opens the unused eighth context. Its
        # links start at rest. The model must still decide what to say.
        code=torch.where(reject,REST,code)
        state[9].index_copy_(0,idx,code)
        self.release(state,idx,code,asserted|reject)
        old=state[13][idx,code]
        state[13][idx,code]=torch.where(asserted[:,None,None],spelling(ids,term),old)
        # A new assertion with no pointer can rename an existing picture.
        state[FOCUS][idx,code]=torch.where(asserted[:,None],next_topic,state[FOCUS][idx,code])
        old=state[IMAGES][idx,code]
        strength=(flash*asserted)[:,None,None,None]
        state[IMAGES][idx,code]=torch.lerp(old,image,strength)
        state[14].index_copy_(0,idx,enable)
        state[15].index_copy_(0,idx,incoming.ne(0).sum(1)+7)
        state[16].index_fill_(0,idx,1.)
        state[17].index_fill_(0,idx,0.)
        state[18].index_fill_(0,idx,0.)
        # The hand reads the same final address as the speaking circuit.
        # A motor command couples the current view for a single stroke.
        go=intent.eq(DRAW)&found
        tape,start=self.run_motor(state,idx,go,state[IMAGES][idx,code])
        return phrases,code,(intent,choice,peak,asserted,go,tape,start)

    def listen(self,state,idx,raw):
        spoken,which,_=self.observe(state,idx,raw)
        return spoken,which


def factory(tag,dev,source=None):
    base=weights(int(tag[-1])) if source is None else source
    name=tag[0]+"PE"+tag[1]
    return Linked(base,dev,router(tag,dev),ear(tag,dev),spelling_head(tag,dev),
                  coupling(tag,dev),motor(name,dev,Radial,HAND))
