"""SAMEWINDOWR. One enlarged evidence field drives the old contact voltage.

The calibrated observation includes a measured capture age in milliseconds.
The examiner may ablate channels. No request, expected event, layout or target.
"""
import numpy as np
import torch
from samewindow_cell import State,Command,wall,held,evidence,advance,locate,header,contact


def optical(rgb):
    strip=rgb[132:180:3,60:636]
    assert strip.shape==(16,576,3)
    a=strip[...,0]
    b=strip[...,1]
    c=strip[...,2]
    hidden=((a==24)&(b==80)&(c==160))|((a==187)&(b==50)&(c==90))
    marks=np.where(hidden,-1,b.astype(np.int16))
    return np.stack((contact.light(rgb),marks))


def permission(rgb,prev,raw,mode,model,age,arm,menu):
    assert arm in ("both","age","strip","neither")
    assert type(age) is int and age>=0
    pixels=optical(rgb)
    stored=pixels if prev.image is None else prev.image
    watch=2 if menu and arm in ("both","strip") else 1
    delta=contact.currents(stored[:watch],pixels[:watch])
    # The first five currents encode visible change. The last is occlusion.
    x=delta[0].clone()
    if watch==2:
        x[:5]=torch.maximum(x[:5],delta[1,:5])
    if age and arm in ("both","age"):
        x[:5]=torch.maximum(x[:5],x.new_full((5,),min(1.,age/20.)))
    vote,h=contact.compare(x[None,None,:],mode,model,prev.permit)
    level=float(vote[0,0].sigmoid())
    return (raw if level>=.5 else np.zeros_like(raw)),stored.copy(),h,level


class Visitor:
    def __init__(self,hand,revoker):
        self.hand=hand
        self.revoke=revoker
        self.kind=revoker.kind

    def birth(self):
        return State(self.hand.ready(),None,None,0,0,0)

    def tick(self,rgb,s,age=0,arm='both'):
        h=self.hand
        t=s.ticks+1
        b=s.body
        p=s.phase
        if not wall(rgb):
            # Never feed synthetic text or a line boundary during silence.
            # Preserve the activity in the writer. The visual field ages.
            complete=evidence(rgb)
            blank=(s.empty+1 if complete or p in (0,3) else 0)
            good=p in (0,3) or (p==2 and complete)
            shadow=advance(rgb,locate(rgb),b.surface)
            page=b.page._replace(opening=True) if complete else b.page
            b=b._replace(page=page,surface=shadow)
            n=State(b,s.reference,s.permit,0 if good else 4,min(1024,blank),t)
            raw=held(0.)
            return raw._replace(withdraw=not good),n
        if p==0:
            if s.empty<8:
                return held(0.),s._replace(phase=4,ticks=t)
            # Clear consumed routing outputs only on a fresh arrival. The page,
            # random stream, eye, pen memory, slow associations and time remain.
            b=b._replace(choice=-1,first=-1,closed=0,viewed=False)
            s=s._replace(body=b,reference=None,permit=None,phase=1)
            p=1
        if p==4:
            return held(0.)._replace(withdraw=True),s._replace(ticks=t)
        if p==3:
            return held(0.),s._replace(ticks=t)
        menu=p==1
        if menu:
            try:
                r,b=h.move(rgb,b)
            except ValueError as exc:
                if str(exc)!="unsupported word count":
                    raise
                return held(0.)._replace(withdraw=True),s._replace(phase=4,ticks=t)
            if b.closed==5:
                joined=h.join(rgb,b)
                if joined is None:
                    p=4
                else:
                    b=b._replace(page=joined)
                    p=2
            elif b.closed:
                p=3 if b.closed==1 else 4
        else:
            assert p==2
            r,page=h.act(rgb,b.page)
            b=b._replace(page=page,surface=advance(rgb,locate(rgb),b.surface))
            if page.fault or header(rgb)!=1:p=4
        prev=contact.State(s.body,s.reference,s.permit)
        a,image,permit,level=permission(rgb,prev,r,self.kind,self.revoke,age,arm,menu)
        revoked=level<.5 or p==4
        if revoked:
            p=4
            a=np.zeros_like(r)
        return Command(r,a,bool(revoked),level),State(b,image,permit,p,0,t)
