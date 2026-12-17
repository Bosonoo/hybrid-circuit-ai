"""R3RETEACHR. A conjunctive write contact and an internal use trace."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_cell import Relearn as First,ROWS,BANK,SIGNALS,VALUE,put
from mep_world import WORDS,CHARS

CODE="R3RETEACHR"
SALTS=(121883,436151)
ARMS=("prior","subset","protect","both")
SITE=54
assert WORDS==9 and CHARS==10 and SITE==WORDS*6 and SITE<SIGNALS


def nested(x,g,y,h):
    # For each pair of lexical fields, does at least one have every
    # strong location in the other? Ignoring order is inherited from
    # the existing coincidence circuit. It can fail on role reversals.
    left=g>.93
    right=h>.93
    eq=x[:,None,:,None].eq(y[:,:,None])&left[:,None,:,None]&right[:,:,None]
    all_left=(eq.any(-1)|~left[:,None]).all(-1)&left.any(-1)[:,None]
    all_right=(eq.any(-2)|~right).all(-1)&right.any(-1)
    return all_left|all_right


def evict(q):
    # Rows are already ordered by last write. Prefer an old site
    # lacking use. If none, fall back to the lowest trace.
    slots=torch.arange(q.shape[1])
    oldest=torch.where(q<=.1,slots,-1).amax(1)
    return torch.where(oldest>=0,oldest,q.argmin(-1))


class Relearn(First):
    def __init__(self,tag,rule="both"):
        assert rule in ARMS
        super().__init__(tag,rule)

    def contacts(self,bank,row,strict=False):
        key,ctx,_,live=bank.split((SIGNALS,64,VALUE,1),-1)
        heard=self.lens.overlap(row[:,None,:SIGNALS],key,live.transpose(-1,-2)).squeeze(1)
        icon=row[:,None,SIGNALS:SIGNALS+64]
        familiar=(icon @ ctx.transpose(-2,-1)).squeeze(1).clamp(0.,1.)
        v=heard.pow(12)*live[:,:,0]*familiar.pow(8)
        if strict:
            v=v*nested(*self.lens.lexical(row[:,:SIGNALS]),*self.lens.lexical(key))
        return v

    def revise(self,bank,new):
        row=new[:,0]
        v=self.contacts(bank,row,self.rule in ("subset","both"))
        peak,site=v.max(-1)
        target=evict(bank[:,:,SITE]) if self.rule in ("protect","both") else ROWS-1
        index=torch.where(peak>.4,site,target)
        return put(bank,row,index)

    def observe(self,packet,state=None,film=None,force=None):
        out=super().observe(packet,state,film,force)
        if film is None or self.rule not in ("protect","both"):
            return out
        st,x,c,enabled,contact,mass=out
        bank=st.lessons.clone()
        q=.985*bank[:,:,SITE]
        # Read activity, regardless of later correctness, refreshes a
        # use-dependent current in the row. No right-answer feedback.
        if enabled.any():
            words=packet.tokens[:,0,:WORDS,:CHARS].long()
            row=self.lens.row(words,film)
            use=self.contacts(bank,row)*enabled[:,None]
            q=q+(1.-q)*use
        bank[:,:,SITE]=q
        return st._replace(lessons=bank),x,c,enabled,contact,mass
