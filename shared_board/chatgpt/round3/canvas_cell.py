"""R3CANVAS. An asynchronous circuit with a single physical state.

The old vowels and consonants share one set of 65 terminals. The
new field changes only the stimulus and the location of a release.
One motor tick can be taken with all speech voltages held.
"""
import json
from pathlib import Path
import sys
from typing import NamedTuple

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from slow_contact import Slow,get_base,HOME,OUT,checksum
from spelling_current import TERM,render
from glyph_words import encode
from glyph_cell import Contacts,canvas,OCC,CELLS,TILE,SIDE,CODE as LESSON
from return_test import load as motor,Branch,DONE,LIMIT,TOUCH,modelsum
from return_field import Trail
from stream_cfb import weights

CODE="R3CANVAS"
REST=7
INK,VOICE,AIM,FIND,HAND=20,21,22,23,24


class Observed(NamedTuple):
    passive: torch.Tensor
    missing: torch.Tensor
    update: torch.Tensor
    selection: torch.Tensor
    command: torch.Tensor
    drawing: torch.Tensor
    target: torch.Tensor
    actions: torch.Tensor
    start: torch.Tensor
    finish: torch.Tensor
    active: torch.Tensor


def tip(st):
    return Trail(*st[HAND:])


def replace(st,ids,parts):
    for current,proposed in zip(st,parts,strict=True):
        current.index_copy_(0,ids,proposed)


def load_lesson(tag,dev,code=LESSON,cls=Contacts):
    how=cls(tag[0])
    how.load_state_dict(torch.load(HOME/code/(tag+".pt"),map_location="cpu",weights_only=True))
    receipt=json.loads((OUT/code/(tag+"_fit.json")).read_text(encoding="utf8"))
    assert checksum(how)==receipt["model"] and receipt["tag"]==tag
    return how.eval().requires_grad_(False).to(dev)


class Canvas(Slow):
    def __init__(self,tag,dev,n,source,sight,stylus,settle="normal"):
        super().__init__(tag,dev,source,get_base(tag,dev),n,"main")
        self.sight,self.stylus=sight,stylus
        self.settle=settle
        assert settle in ("normal","local","brief")
        i=torch.arange(CELLS,device=dev)
        self.centre=torch.stack([i%3,i//3],1)*TILE+TILE//2
        # One fixed oscillator for an unidentified visual question.
        # Take the strongest *learned* attention voltage of the ordinary
        # listener. Nothing depends on which visitor or motif this is.
        neuron=self.ear.salience.weight[:,0].argmax()
        carrier=self.ear.voltage.weight[neuron].tanh()
        wave=self.ear.wave(torch.cat((0.*carrier,carrier))).view(-1,66)
        self.neutral=render(" ",1,TERM,wave.argmax(-1).tolist())

    def initial(self,n):
        base=super().initial(n)
        v=self.sight.start(n)
        z=torch.zeros(n,dtype=torch.bool,device=self.dev)
        p=torch.full((n,2),SIDE//2,dtype=torch.long,device=self.dev)
        wet=self.stylus.activate(v.new_zeros(n,SIDE,SIDE),p)
        return (*base,v,z,p,z.clone(),*wet._replace(running=z.clone()))

    def motion(self,st):
        # The pointed-at tile supplies a narrow current to the same
        # eight directional contacts. No ink or pressing while pointing.
        hand=tip(st)
        act,later=self.stylus.step(hand,self.settle)
        d=(st[AIM]-hand.position).sign()
        moving=(d[:,None]==self.stylus.command[:9]).all(-1).long().argmax(1)
        reach=torch.where(d.ne(0).any(1)&hand.running,moving,DONE)
        run=st[FIND]
        selected=torch.where(run,reach,act)
        moved=Trail(*self.stylus.apply_action(hand,reach),hand.first)
        state=tuple(torch.where(run.view(-1,*([1]*(t.ndim-1))),s,t)
                    for t,s in zip(later,moved,strict=True))
        return selected,(*st[:HAND],*state),()

    def step(self,x,state,extras=None):
        if x is None:
            return self.motion(state)
        output,nxt,record=super().step(x,state[:INK])
        # A fast visual name takes a single initial pulse. It must then
        # traverse the existing learned output links and end on its own.
        fire=state[VOICE] & state[14] & state[15].eq(1)
        after=list(nxt)
        phase=after[17]
        active=phase.new_zeros(phase.shape)
        active[:,0]=1.
        after[16]=torch.where(fire,0.,after[16])
        after[17]=torch.where(fire[:,None],active,phase)
        impulse=self.bridge.output(output,active,self.selected_letters(state))
        output=torch.where(fire[:,None],impulse,output)
        clear=state[11]&x.eq(0)
        tail=tuple(torch.where(clear.view(-1,*([1]*(t.ndim-1))),0,t) for t in state[INK:])
        return output,(*after,*tail),record

    def admit(self,st,idx,raw,rgb):
        data=st[INK].index_select(0,idx)
        nxt,result=self.sight(data,encode(raw).to(self.dev),rgb,sharp=True)
        st[INK].index_copy_(0,idx,nxt)
        # An active frame or a previously charged visual group is the
        # physical supply for the visual request branch.
        lit=rgb.amax((1,2,3)).gt(0) | data[:,:,OCC].amax(1).gt(0)
        visual=lit & result.passive.lt(.5)
        st[VOICE].index_copy_(0,idx,visual)
        rows,others=torch.where(visual)[0],torch.where(~visual)[0]
        code=torch.full_like(idx,REST)
        lines=[self.neutral]*len(idx)
        if len(others):
            keep=others.tolist()
            phrases,answer=super().listen(st,idx[others],[raw[i] for i in keep])
            for j,q in zip(keep,phrases,strict=True):
                lines[j]=q
            code[others]=answer
        if len(rows):
            ids=idx[rows]
            st[9][ids]=REST
            st[6].view(-1,8,6144)[ids,REST]=.5
            sound=result.sound[rows]
            st[13][ids,REST]=sound.view(-1,14,54)
            st[14][ids]=sound.amax(1)>.5
            st[15][ids]=len(self.neutral)+7
            st[16][ids]=1.
            st[17][ids]=0.
            st[18][ids]=0.
        return lines,code,visual,result

    def act(self,state,idx,visual,outcome):
        point=outcome.point.amax(1).gt(.5)&visual
        draw=outcome.paint.gt(.5)&visual
        active=torch.where(point|draw)[0]
        origin=tip(state).position.index_select(0,idx)
        tape=torch.full((len(idx),LIMIT),DONE,dtype=torch.long,device=self.dev)
        who=outcome.point.argmax(1)
        if len(active):
            take=idx[active]
            wet=self.stylus.activate(canvas(outcome.field[active]),origin[active])
            height=self.centre.index_select(0,who[active])
            # These contacts have no read of the original input once
            # the drawing starts. There is no reference trajectory.
            batch=(*state[:AIM],height,point[active],*wet)
            actions=[]
            for k in range(LIMIT):
                step,batch,_=self.step(None,batch)
                actions.append(step)
                if (k+1)%16==0 and not tip(batch).running.any():
                    break
            tape[active,:len(actions)]=torch.stack(actions,1)
            replace(state[AIM:],take,batch[AIM:])
        return Observed(~visual,visual&outcome.unknown.gt(.5),outcome.update.gt(.5),
            outcome.row.argmax(1),outcome.mode.argmax(1),draw,torch.where(point,who,-1),tape,
            origin,tip(state).position.index_select(0,idx),tip(state).running.index_select(0,idx))

    def observe(self,st,idx,raw,rgb=None):
        if rgb is None:
            rgb=st[INK].new_zeros(len(raw),2,SIDE,SIDE)
        received,code,visual,out=self.admit(st,idx,raw,rgb)
        return received,code,self.act(st,idx,visual,out)

    def listen(self,state,idx,raw):
        return self.observe(state,idx,raw)[:2]


def factory(tag,dev,n,source=None,kind="U",settle="normal",lesson=load_lesson):
    if source is None:
        source=weights(int(tag[-1]))
    vision=lesson(tag[0]+kind+tag[1],dev)
    drive=motor(tag[0]+"PE"+tag[1],dev)
    return Canvas(tag,dev,n,source,vision,drive,settle)
