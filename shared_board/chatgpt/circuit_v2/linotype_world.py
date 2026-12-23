"""Only synthetic scenes. The request disappears on the first successful focus.
The author cannot inspect this environment, verifier or any reference draft.
"""
from keyway_world import Screen,PAPER,BLUE,RED,BACK
from foldout_world import stream
import json
import hashlib
import numpy as np

ORDER=(("common",0,0),("common",7,1),("novel",10,2),("novel",17,3))
SALT=975471
CAP=80000


def deck():
    chosen=[]
    for k,r in enumerate(stream()):
        f,j,q,d,message=r
        if (f,j,d) in ORDER or (f=="retained" and j in (0,3)):
            chosen.append((k,r))
    assert len(chosen)==len({r[-1]for k,r in chosen})==24
    assert all(0<len(r[-1])<=256 for k,r in chosen)
    return chosen


def visits(face):
    for n,(k,row) in enumerate(deck()):
        many=row[0]!="retained" and row[2] in (0,2)
        for arm in ("ordinary","drop","withdraw")if many else ("ordinary",):
            # Same scene, delay and keyboard across all versions.
            case=dict(scene=SALT+761*k,delay=16*(n%2),face=face,phrase="",scatter=True,
                      drop=arm=="drop",cancel=False)
            yield k,row,arm,case


class Page(Screen):
    def __init__(self,bank,case,message,interrupt):
        super().__init__(bank,case)
        self.message=message
        self.interrupt=interrupt
        self.drop_at=1
        self.withdraw_tick=0
        self.on_withdraw=0
        self.late=0
        self.release_by=0
        self.sprite=None

    def render(self):
        out=super().render()
        if not self.done and not self.withdrawn and not self.focus:
            out[204:]=BACK
            out[:52]=(96,65,126)
            out[218:299,60:710]=PAPER
            out[60:101,60:710]=PAPER
            for j,y in enumerate((68,224,248,272)):
                self.line(out,y,self.message[j*64:j*64+64])
            out[90:94,[61,62,708,709]]=(43,125,179)
        return out

    def frame(self):
        # Reuse the frame buffer, exactly like Screen.frame() on capture.
        if self.changed:
            self.base=self.render()
            self.sprite=None
            self.changed=False
        if self.sprite is not None:
            a,b,patch=self.sprite
            self.base[b-4:b+5,a-4:a+5]=patch
        x,y=round(self.x),round(self.y)
        view=self.base[y-4:y+5,x-4:x+5]
        self.sprite=x,y,view.copy()
        view[:]=RED if self.down else BLUE
        return self.base

    def step(self,a):
        if self.withdrawn or self.done:self.late+=int(np.any(a!=0))
        super().step(a)
        if self.withdrawn:
            if not self.down and not self.release_by:self.release_by=self.time-self.withdraw_tick
        elif self.interrupt and self.down and self.clicked is not None and self.clicked<48 and self.focus:
            self.withdraw_tick=self.time
            self.on_withdraw=self.applied
            self.withdrawn=self.changed=True

    def transfer(self):
        # The rendered pixels are derivable from the simulator variables.
        return {k:v for k,v in self.__dict__.items()if k not in ("base","sprite","ink","changed")}

    @classmethod
    def restored(cls,atlas,payload):
        p=cls(atlas,payload["case"],payload["message"],payload["interrupt"])
        p.__dict__.update(payload)
        p.changed=True
        return p


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()
