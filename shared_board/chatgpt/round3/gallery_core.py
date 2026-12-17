"""A single visitor and one active state in Gallery Lab.

The simulator creates four matched versions of a history. It sends
one teaching stream only. Neither targets nor a screen answer are inputs.
Saving a bookmark and offering the other reply are user actions.
"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_world import make_case,REPLIES,AT,STYLES,gallery,ordered,axis
from find_cell import (TOP,NEXT,STILL,ASK,STATE,LOOKS,COAST,apply,steer,reply_ids,pair,
                       fork,numeric,fingerprint,TAGS,checksum)
from nearby_cell import trained
from guide_exam import say
from guide_cell import message,think
from gesture_world import ABC
from role_world import name
from turn_core import REPORT

CODE="R3GALLERY"
START=254363
THEMES=("mixed","plain","nearest","extra")


def take(packet,i):
    return type(packet)(*(q[i:i+1] for q in packet))


def sentence(x):
    return " ".join(name(q) for q in x.tolist() if any(q)).capitalize()+"."


def visit(net,d,examples,extra,i):
    w=d.w
    focus=w.take(i,i+1)
    st=net.start(focus.intro)
    def show(k,v):
        nonlocal st
        st,edit=net.listen(st,message(focus.events,k),v)
        assert not edit.any()
    replies=[]
    edits=[]
    # Recreate the public comparison's order of demonstrations. Opposed
    # releases on the very same canvas only differ in their last frame.
    for j,t in enumerate(AT):
        if j<2:
            final=int(d.late[i,j])
            other=1+10*j-final
            show(other,w.films[i:i+1,other])
            show(final,w.films[i^(1<<j),final][None])
            show(final,w.films[i:i+1,final])
        else:
            for u in range(d.film.size(1)):
                st,_=net.listen(st,take(message(d.extras,u),i),d.film[i:i+1,u])
            st=think(st,32)
            for h,p in enumerate(examples):
                st,_=net.listen(st,take(p,i),extra[i:i+1,h])
        for u in range(t-1,t+2 if j<2 else t+1):
            st,y,v=say(net,st,focus,u)
            if u==t-1:
                edits.append(int(v[0]))
            replies.append(y[0])
    return st,torch.stack(replies),edits


class Session:
    def __init__(self,net,number=0,theme="mixed",turn=0,keep=True,visitor=0):
        self.net=net
        self.start(number,theme,turn,keep,visitor)

    @torch.inference_mode()
    def start(self,number,theme,turn,keep,visitor):
        assert 0<=visitor<4 and theme in THEMES and 0<=turn<3
        salt=START+number*37
        replay=(getattr(self,"salt",None)==salt and self.keep==keep and self.visitor==visitor)
        self.number,self.theme,self.turn,self.keep,self.visitor=number,theme,turn,keep,visitor
        if replay:
            # The person chose a new view of the very same request.
            # Restore the one pre-search bookmark, never pool answers.
            self.live=fork(self.before)
            self._setup(turn,theme)
            return
        if getattr(self,"salt",None)!=salt:
            self.d,self.examples,self.extra=make_case(salt)
            self.salt=salt
        self.i=i=visitor*4+int(keep)
        d,w=self.d,self.d.w
        self.live,self.replies,self.changed=visit(self.net,d,self.examples,self.extra,i)
        self.before=fork(self.live)
        self.word=name(w.events.tokens[i,2,0].tolist())
        self.command=sentence(w.events.tokens[i,10])
        self.question=sentence(w.events.tokens[i,11])
        self.proposed=name(self.replies[-2,3:6].tolist())
        self.spoken=name(self.replies[-1,3:6].tolist())
        self.pen=self.replies[-1,6:].tolist()
        self.film=w.films[i,int(d.late[i,0])]
        self._setup(turn,theme)

    @torch.inference_mode()
    def _setup(self,turn,theme):
        self.turn=turn
        self.theme=theme
        page=gallery(self.d.w,self.salt,theme,turn)
        i=self.i
        self.screen=page.pixels[i:i+1]
        self.hand=page.start[i:i+1].clone()
        # Examiner data is isolated here and consulted only by audit().
        self.exam=page.places[i],page.count[i]
        self.live=self.net.orient(self.live,self.screen,"forward")
        self.stage="inspect"
        self.path=[]
        self.trail=[self.hand[0].tolist()]
        self.speeds=[]
        self.question_state=None
        self.chosen=None
        self.initial=None
        self.answer=None

    @torch.inference_mode()
    def first(self):
        action=self.net.decide(self.live,torch.tensor([-1]))
        self.initial=int(action.item())
        if self.initial==ASK:
            self.question_state=fork(self.live)
            self.stage="question"
        else:
            self.release(action)

    def release(self,action):
        self.chosen=int(action.item())
        if self.chosen>=TOP:
            self.live=apply(self.live,action)
            self.stage="moving"
        else:
            self.stage="done"

    @torch.inference_mode()
    def step(self):
        if self.stage=="inspect":
            self.live,c,p,q,size=self.net.glance(self.live,self.screen)
            self.path.append((c[0].tolist(),p[0].tolist(),float(q[0]),int(size[0])))
            if len(self.path)==LOOKS:
                self.stage="decide"
        elif self.stage=="decide":
            self.first()
        elif self.stage=="moving":
            speed=steer(self.hand,self.live.aim,self.live.permission>.5)
            self.hand=(self.hand+speed).clamp(1.,126.)
            self.speeds.append(float(speed[0].norm()))
            self.trail.append(self.hand[0].tolist())
            if len(self.speeds)==COAST:
                self.stage="done"

    def run(self):
        for _ in range(LOOKS+COAST+2):
            if self.stage in ("question","done"):
                return
            self.step()
        raise RuntimeError("Missing completion")

    def possibilities(self):
        if self.question_state is None:
            return ()
        return tuple(REPLIES[i] for i in reply_ids(self.live)[0].tolist()) if self.stage=="question" else ()

    @torch.inference_mode()
    def respond(self,direction):
        if self.stage!="question" or direction not in self.possibilities():
            raise ValueError("No such reply was offered")
        self.answer=direction
        reply=torch.tensor([REPLIES.index(direction)])
        self.release(self.net.decide(self.live,reply))

    @torch.inference_mode()
    def rewind(self):
        if self.question_state is None:
            raise ValueError("No question to restore")
        self.live=fork(self.question_state)
        self.hand=torch.tensor(self.trail[:1])
        self.trail=self.trail[:1]
        self.stage="question"
        self.speeds=[]
        self.chosen=self.answer=None

    def key(self):
        return fingerprint((*numeric(self.live),self.hand))

    def audit(self):
        w=self.d.w
        goal=w.targets[self.i,7]
        k=int(goal[1])
        position=self.exam[0][k]
        count=int(self.exam[1][k])
        dialogue=(self.replies[:,3:]==w.targets[self.i,:8,2:]).all() and self.replies[:,0].eq(REPORT).all()
        valid=bool(dialogue) and self.changed==w.permanent[self.i,[0,1,0]].tolist()
        target=None
        correct=self.initial==STILL and not self.speeds
        if count==1:
            target=position[0]
            correct=self.initial is not None and self.initial>=TOP
        if count==2:
            correct=self.initial==ASK and self.answer is not None
            if correct:
                j=REPLIES.index(self.answer)
                correct=int(axis(position[None]))==j//2
                target=ordered(position[None])[0,j%2]
        gap=None
        if target is not None:
            gap=float((self.hand[0]-target).norm())
            correct=correct and gap<1. and len(self.speeds)==COAST and sum(self.speeds[-5:])==0.
        return dict(count=count,gap=gap,dialogue=valid,action=bool(correct),
                    passed=bool(correct and valid and self.stage=="done"))
