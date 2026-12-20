"""Independent labels and moved layouts for COMPASS. No actuator."""
from hashlib import sha256
import numpy as np
import district_world as d

PANELS=("regular","swapped","moved","obscured","long","added","quiet","withdraw","isolated")
HELD=7481691
PRACTICE=7481481


def shifted(data,rng,limit):
    # Disjoint test displacement magnitude. Both histories start with
    # the same layout and pulses. Their new choices can disagree.
    pairs=len(data["side"])//2
    if limit:
        b=np.array([2,1]) if limit==1 else np.array([6,4])
        change=rng.integers(2,size=(pairs,2,2))*2-1
        delta=change*b
    else:
        delta=np.zeros((pairs,2,2),int)
    return d.BUTTONS+np.repeat(delta,2,axis=0)


def make(deck,seed=0,k=0):
    practice=deck=="practice"
    if practice:
        src=d.practice(seed,k)
        r=np.random.default_rng([PRACTICE,seed,k])
    else:
        assert deck in PANELS
        src=d.panel(deck if deck in d.DEVELOP else "regular")
        r=np.random.default_rng(HELD)
    n=len(src["start"])
    t=src["tracks"].shape[1]
    layout=shifted(src,r,1 if practice else 2 if deck=="moved" else 0)
    if deck=="swapped":
        src["marks"][:,t:,3:]=src["marks"][:,t:,3:][:,:,::-1].copy()
        src["side"]=1-src["side"]
    if deck=="obscured":
        # Role disappears after one answer tick. The two labels and
        # question sign stay visible. Never blank the association history.
        src["marks"][:,t+1:,0]=0
    valid=np.ones((n,d.TALK),bool)
    if practice:
        ids=np.repeat(r.random(n//2),2)
        valid[ids<.125,:]=False
        valid[(ids>=.125)&(ids<.25),4:]=False
    if deck=="quiet":
        valid[:]=False
    elif deck=="withdraw":
        valid[:,2:]=False
    if deck!="isolated":
        src["marks"][:,t:,1][~valid]=d.PATTERN["~"]
    # Grader alone looks up the glyph and side fields from the generator.
    shown=np.full((n,2),-1)
    if deck!="isolated":
        for j,letter in enumerate(d.LETTERS):
            shown[(src["marks"][:,t,3:]==d.PATTERN[letter]).all((2,3))]=j
        assert np.min(shown)>=0
        assert np.all(shown[np.arange(n),src["side"]]==src["answer"])
    return dict(src,positions=layout,permit=valid,legend=shown)


class Display(d.Scene):
    def targets(self):
        if self.t<self.horizon:
            return self.data["tracks"][:,self.t]
        return self.data["positions"][self.order,self.data["side"]]

    def frame(self):
        rgb=super().frame()
        if self.t>=self.horizon:
            rgb[:,16:,:,2]=0
            for k,(u,v) in enumerate(d.SPOTS[3:]):
                x,y=self.data["positions"][:,k].T
                rgb[self.order[:,None,None],y[:,None,None]+np.arange(-2,3)[None,:,None],
                  x[:,None,None]+np.arange(-1,2)[None,None,:],2]=self.data["marks"][:,self.t,3+k]
            rgb[self.picked,:,:,2]=0
        return rgb

    def targets_for_loss(self):
        slot=self.t-self.horizon
        allowed=self.data["permit"][:,slot]&~self.picked
        delta=self.targets()-self.xy
        movement=np.clip(delta/d.POWER,-1.,1.).astype(np.float32)
        movement[~allowed]=0
        press=(allowed&(np.linalg.norm(delta,axis=1)<=2.5)).astype(np.float32)
        return movement,press,allowed,~self.picked,self.data["side"],self.data["legend"]


def seal():
    return {k:d.proof(make(k)) for k in PANELS}
