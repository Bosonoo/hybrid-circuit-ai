"""Single image-driven transition, frozen numerical coefficients.

The state holds the two electrical stores, motor state and the pending contact
levels. Colour, line positions, transaction order and prefix inhibition are
explicit apparatus. This policy cannot import a fixture or observe trial labels.
"""
from hashlib import sha256
from typing import NamedTuple

import numpy as np

import envelope_role as roles
from envelope_eye import sense
from porthole_cell import advance
from porthole_light import features,cursor
from postmark_cell import zero,Trace
from postmark_mount import load,mount
from postmark_optic import align,blank


class Live(NamedTuple):
    roles:roles.Bank
    hand:Trace
    contacts:np.ndarray
    events:np.ndarray
    aim:np.ndarray


def panel(rgb):
    # White field with a coloured outline. Look along two rows of pixels.
    edge=rgb[[184,238],80:720]
    loose=(edge[:,:,0]==184)&(edge[:,:,1]==200)&(edge[:,:,2]==207)
    tight=(edge[:,:,0]==0)&(edge[:,:,1]==105)&(edge[:,:,2]==88)
    if tight.sum()>800:
        return 3,None
    if loose.sum()>800:
        iy,ix=np.nonzero(loose)
        return 2,np.array((ix.mean()+80,iy.mean()*54+184),np.float32)
    band=rgb[290:371]
    teal=(band[:,:,0]==0)&(band[:,:,1]==105)&(band[:,:,2]==88)
    y,x=np.nonzero(teal)
    if len(y)>750:
        return 1,np.array((x.mean(),y.mean()+290),np.float32)
    return 0,None


class Envelope:
    def __init__(self,root,kind,seed):
        self.form="PD4" if kind=="rc" else "GP4"
        self.kind=kind
        self.hand,f=mount(root,kind,seed,edition="postmarkr")
        self.mem,m=load(root/("v2envelopememory"+self.form.lower()+str(seed)),"bank")
        self.eye,v=load(root/("v2envelopeeye"+str(seed)),"lens")
        assert m["form"]==self.form and m["seed"]==v["seed"]==seed
        assert m["changed"]==0 and m["drift"]<.001
        weights=sha256((f["weights"]+m["weights"]+v["weights"]).encode()).hexdigest()
        self.record=dict(weights=weights,hand=f["weights"],role=m["weights"],eye=v["weights"],
                         params=f["fitted"]+m["params"]+v["params"],coefficients=f["count"]+
                         sum(q.size for p in (self.mem,self.eye) for q in p.values()))

    def initial(self):
        return Live(roles.init(),zero(self.hand.p),blank(),np.zeros(3,np.float32),np.zeros(2,np.float32))

    def integrate(self,state,rows,question=False):
        # Do not commit a blank or truncated line. Terminator is an observable
        # punctuation current. A statement has one dot and a question one '?'.
        field=state.roles
        contacts=state.contacts
        switches=state.events.copy()
        for i,x in enumerate(rows):
            if ((x==(28 if question else 27)).sum()!=1 or (x[:,0]>0).sum()<3):
                return state
            field,z=roles.step(self.mem,field,x,self.form)
            switches[i+(2 if question else 0)]=1.
            if question:
                contacts=np.zeros((3,27),np.float32)
                contacts[np.arange(3),z.argmax(1)]=1.
        return state._replace(roles=field,contacts=contacts,events=switches)

    def tick(self,rgb,prev):
        # Only one 800 x 450 image, with the cursor visibly superposed.
        assert rgb.shape==(450,800,3) and rgb.dtype==np.uint8
        stage,aim=panel(rgb)
        if not prev.events[0]:
            if stage==1:
                prev=self.integrate(prev,sense(self.eye,rgb))
            if not prev.events[0]:
                return np.zeros(3,np.float32),prev,0
        if stage in (2,3) and not prev.events[2]:
            prev=self.integrate(prev,sense(self.eye,rgb,True),True)
            if not prev.events[2]:
                return np.zeros(3,np.float32),prev,0
        if stage==3:
            hand=prev.hand
            # Refresh only if the light on the answer line actually changed.
            strip=rgb[199:223,58:122,1]
            if np.array_equal(strip,hand.bands[1]):
                bands,contacts,excess=hand.bands,hand.received,hand.excess
            else:
                echo,many=align(self.hand.p,(255.-strip[None].astype(np.float32))/208.)
                bands=np.stack((np.zeros_like(strip),strip))
                contacts=np.stack((prev.contacts,echo[0]))
                excess=np.array((False,many[0]))
            actor,hand,diag=self.hand.drive(rgb,hand,bands,contacts,excess,prev.contacts,contacts[1])
            return actor,prev._replace(hand=hand),int(diag[0])
        pos,pressed=cursor(rgb)
        if pressed<0.:
            return np.zeros(3,np.float32),prev,0
        # The blue pressed paint hides the green button. Preserve its last aim
        # across that release using the observed red cursor contact.
        if not stage:
            if not pressed:
                return np.zeros(3,np.float32),prev,0
            aim=prev.aim
        drive,motor=advance(self.hand.p,self.kind,features(aim-pos,pressed),prev.hand.motor)
        return drive,prev._replace(hand=prev.hand._replace(motor=motor),aim=aim),0
