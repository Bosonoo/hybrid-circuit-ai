"""One RGB-only policy with three possible response surfaces in simulation."""
from hashlib import sha256
from typing import NamedTuple

import numpy as np

import hold_role as roles
from hold_light import view,question,tiles
from envelope_cell import Envelope,Live
from postmark_mount import load,mount
from postmark_optic import read_bands,align,levels
from porthole_light import cursor,features
from porthole_cell import advance


class Page(NamedTuple):
    charge:Live
    channel:np.ndarray
    pressed:float


def choice(p,rgb):
    score=p["mode.weight"]@view(rgb)+p["mode.bias"]
    u=np.exp(score-score.max())
    return u/u.sum()


def zero(state):
    return np.zeros(3,np.float32),state


class HoldPage(Envelope):
    def __init__(self,root,kind,seed):
        self.kind=kind
        self.form="PD4" if kind=="rc" else "GP4"
        self.hand,h=mount(root,kind,seed,edition="postmarkr")
        self.mem,m=load(root/("v2holdmemory"+self.form.lower()+str(seed)),"bank")
        self.eye,p=load(root/("v2holdeye"+str(seed)),"lens")
        assert m["seed"]==p["seed"]==seed and m["form"]==self.form and m["drift"]<.001
        self.proof=dict(weights=sha256((m["weights"]+h["weights"]+p["weights"]).encode()).hexdigest(),
                        memory=m["weights"],hand=h["weights"],eye=p["weights"],
                        params=m["params"]+h["fitted"]+p["params"]+p["more"])

    def initial(self):
        return Page(super().initial(),np.zeros(3,np.float32),0.)

    def integrate(self,state,rows,question=False):
        field,contacts=state.roles,state.contacts
        switches=state.events.copy()
        for i,row in enumerate(rows):
            if (row==(28 if question else 27)).sum()!=1 or (row[:,0]>0).sum()<3:
                return state
            field,logits=roles.step(self.mem,field,row,self.form)
            switches[i+(2 if question else 0)]=1.
            if question:
                contacts=np.zeros((3,27),np.float32)
                contacts[np.arange(3),logits.argmax(1)]=1.
        return state._replace(roles=field,contacts=contacts,events=switches)

    def tick(self,rgb,prev):
        state,channel,pressed=prev
        if not channel.any():
            _,held=cursor(rgb)
            if held<0.:
                return zero(prev)
            # The first observed release opens the opportunity to route the
            # next image. No message frame ID, button metadata or task flag.
            if not (pressed and not held):
                out,state,_=super().tick(rgb,state)
                return out,Page(state,channel,held)
            channel=choice(self.eye,rgb)
            if channel.argmax()==0:
                state=self.integrate(state,[question(self.eye,rgb)],True)
                if not state.events[2]:
                    return zero(prev)
                candidates,boxes=tiles(self.eye,rgb)
                if candidates is None:
                    return zero(prev)
                match=(candidates==state.contacts.argmax(1)+1).all(1)
                if match.sum()!=1:
                    return zero(prev)
                state=state._replace(aim=boxes[match.argmax()])
            elif channel.argmax()==1:
                seen,bad=align(self.hand.p,levels(read_bands(rgb)))
                if bad[0] or np.any(seen[0,:,26]):
                    return zero(prev)
                state=state._replace(contacts=seen[0],events=np.ones(3,np.float32))
        if channel.argmax()==0:
            pos,held=cursor(rgb)
            if held<0.:
                return zero(prev)
            cmd,m=advance(self.hand.p,self.kind,features(state.aim-pos,held),state.hand.motor)
            return cmd,Page(state._replace(hand=state.hand._replace(motor=m)),channel,held)
        drive,state,_=super().tick(rgb,state)
        return drive,Page(state,channel,0.)
