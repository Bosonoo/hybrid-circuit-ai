"""JOINLINER. A learned separator drive. Only occupied editor light and the pending piece enter."""
from pathlib import Path
import copy
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joinline_cell import Occupied
from ribbon_port import RETURN

# Ordinary visible glyphs are ASCII minus 32. An absent preceding character is -1.
SPACE=0
NCLASS=9
WIDTH=2*NCLASS+1
RIDGE=0.5


def channel(code):
    if code<0:
        return 0
    if code in (SPACE,RETURN):
        return 1
    ch=chr(code+32)
    if ch.isupper():
        return 2
    if ch.islower():
        return 3
    if ch.isdigit():
        return 4
    if ch in "([{":
        return 5
    if ch in ".,!?;:)]}":
        return 6
    if ch in "\"'":
        return 7
    return 8


def currents(left,right):
    out=np.zeros(WIDTH,np.float64)
    out[channel(left)]=1.
    out[NCLASS+channel(right)]=1.
    out[-1]=1.
    return out


def fit(examples,i,permuted):
    xs=np.stack([currents(a,b) for a,b,y in examples])
    ys=np.array([1. if y else -1. for a,b,y in examples])
    if permuted:
        ys=ys[np.random.default_rng(60437+i).permutation(len(ys))]
    w=np.linalg.solve(xs.T@xs+RIDGE*np.eye(WIDTH),xs.T@ys)
    assert w.shape==(WIDTH,) and np.isfinite(w).all()
    return w


def vote(w,last,first):
    return float(currents(last,first)@w)>0.


class Boundary(Occupied):
    def __init__(self,parent,contact,consume=False):
        super().__init__(parent,parent.signal,parent.active_turn,parent.position.contact)
        self.gap=contact
        self.consume=consume
        self.port=copy.copy(self.port)
        self.n=len(self.port.output)
        self.space=int(self.port.single[SPACE])
        assert list(self.port.output[self.space])==[SPACE] and self.n==4096
        # An extended motor plan retains the chosen piece while the extra
        # key is in flight. No vocabulary entry or sampling probability is added.
        self.port.output=self.port.output+[
            None if a is None else np.append(np.int16(SPACE),a)
            for a in self.port.output]

    def join(self,rgb,s):
        st=super().join(rgb,s)
        if st is None or s.choice!=0 or st.pending==3:
            return st
        tail=st.memory.expected
        last=int(tail[-1]) if len(tail) else -1
        first=int(self.port.output[st.pending][0])
        if not vote(self.gap,last,first):
            return st
        assert st.memory.index==0 and 0<=st.pending<self.n
        return st._replace(pending=self.space if self.consume else self.n+st.pending)

    def feedback(self,rgb,st):
        # Only a visible successful echo advances the pending key. A delayed
        # or lost key uses exactly the original clock and retry path.
        result=super().feedback(rgb,st)
        if st.pending>=self.n and result.memory.index:
            assert result.pending==st.pending and result.memory.index==1
            result=result._replace(pending=st.pending-self.n,memory=result.memory._replace(index=0))
        return result
