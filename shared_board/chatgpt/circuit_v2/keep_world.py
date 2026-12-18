"""Private interference generator and diagnostic inspection only.

None of the names, contacts under inspection, target colours or examinations
in this file are inputs accepted by a policy. Even the lessons are rendered.
"""
from itertools import product

import numpy as np
import torch

from alias_visits import history
import alias_school as words
import house_school as drawing
import mini_windows as ui
import twin
from weave import replay


ORIGINS={"check":(14911303,),"dev":(14931311,14951329),"fresh":(14971337,14991341)}
INSPECT=(0,1,8,14,15,16,24,32)
COUNT=34


def layout(origin,n):
    assert n==(8 if origin==ORIGINS["check"][0] else 32)
    h=history(origin,n)
    rng=np.random.default_rng(origin+721)
    # The first word always fits the 47-character surface. New initial
    # consonants are held away from the four used for house practice.
    pool=["".join(x) for x in product("vwxz",words.TAIL,words.START,words.TAIL)]
    first=rng.permutation(pool).tolist()[:n]
    others=[w for w in words.invented(origin+933,COUNT*n,"stress") if w not in first]
    names=[first]+[others[n*j:n*(j+1)] for j in range(COUNT-1)]
    assert len(set(w for row in names for w in row))==COUNT*n
    h["names"]=first*4
    h["vocab"]=[row*4 for row in names]
    h["colours"]=[h["corrected"]]+[np.tile(rng.permutation(n)%10,4) for _ in range(COUNT-1)]
    triples=drawing.themes(True)
    features=[triples[j] for j in rng.permutation(len(triples))[:n]]
    assert all(sum(k)%2 for k in features)
    modes=rng.permutation(n)%4
    def message(forms):
        return [drawing.line(forms[m],f,name) for m,f,name in zip(modes,features,first,strict=True)]
    approve=message(drawing.TRANSFER)
    refuse=message(drawing.VETO)
    h.update(features=features*4,requests=approve+approve+refuse+approve)
    assert (h["corrected"]!=h["original"]).all()
    assert (h["corrected"]!=h["fav"]).all()
    return h


def present(h,n,origin):
    # 0, 1, 0 (correction), followed by thirty-two real competitors.
    for t,j in enumerate([0,1]+[0]+list(range(2,COUNT))):
        rng=np.random.default_rng(origin+1073*t)
        display=origin+1031*(t+1)
        tag="original" if t==0 else "other" if t==1 else "corrected" if t==2 else "competitor"
        colour=h["original"] if t==0 else h["colours"][j]
        approved=[not (j==0 and k>=3*n) for k in range(4*n)]
        forms=words.REWORD if t==2 else words.SHOW
        lines=[rng.choice(forms if flag else words.NEG).format(name)
               for flag,name in zip(approved,h["vocab"][j],strict=True)]
        yield t,tag,display,approved,lines,colour


class Examiner:
    """Read-only, after transmission. Never advances a word or a tick."""
    def __init__(self,net,pad,h,n,device):
        self.field=net.field
        self.n=n
        # Only the privileged diagnostic derives a contact from literal
        # characters. The live writer exclusively sees the rendered page.
        vocab=[w for row in h["vocab"] for w in row]
        key=twin.contacts(replay(net,pad,vocab))
        self.key=key.view(COUNT,4*n,-1).transpose(0,1)
        self.colours=torch.tensor(ui.colour.SWATCH,device=device,dtype=torch.float32)/255.
        self.target=self.colours[torch.as_tensor(np.stack(h["colours"],1),device=device)]
        self.early=self.colours[torch.as_tensor(h["original"],device=device)]
        self.collisions=int((twin.rate(self.key[:,None],self.key[:,:,None])>=.95).sum()-COUNT*4*n)

    def inspect(self,w,t,donor=False):
        n=self.n
        m=max(1,t)
        key=self.key[:,:m]
        present,spectrum,_,_=self.field.many(w,key)
        expected=self.target[:,:m].clone()
        if t<2:
            expected[:,0]=self.early
        if donor:
            expected[:2*n]=expected[:2*n].roll(n,0)
        accepted=torch.ones((4*n,m),device=w.device,dtype=torch.bool)
        accepted[3*n:,0]=False
        found=present[:,:,0]
        right=found&((spectrum-expected).norm(dim=2)<=.10)
        yes=right&accepted
        pair=yes[:3*n,:2].all(1)
        unknown=found[3*n:,0]
        remembered=right[:,0].clone()
        remembered[3*n:]=~unknown
        protected=right[:,1] if m>=2 else torch.ones_like(remembered)
        stale=(spectrum[:3*n,0]-self.early[:3*n]).norm(dim=1)<=.10
        correct=remembered&protected
        stats=dict(step=t,depth=m,images=4*n,asked=3*n,pairs=int(pair.sum()),
             total=int(accepted.sum()),right=int(yes.sum()),first=int(yes[:,0].sum()),
             second=int(yes[:,1].sum()) if m>=2 else None,
             missing=int((~found&accepted).sum()),wrong=int((found&accepted&~right).sum()),
             stale=int((stale&found[:3*n,0]).sum()) if t>=2 and not donor else None,
             unknown=int(unknown.sum()),remaining=int(yes[:,2:].sum()))
        return stats,correct.tolist()
