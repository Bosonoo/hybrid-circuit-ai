"""R3LEX. Transfer a tool convention from editing pictures to editing links.

Every group of four gets the very same words, pictures and movements.
An independent release in each of two tools determines which graph edges
should stick. The examiner alone has the alias and spelling targets.
"""
from pathlib import Path
import sys
from typing import NamedTuple
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_world import EASY,HELD,plates,lexicon
from exchange_world import Cards,Packet,render,pools,VOCAB,unique
from gesture_world import ABC,fingerprint
from turn_core import DECLINE,REPORT

CODE="R3LEX"
TRAIN=1024
N=256
SALTS=(271987,591097)
STYLES=("english","mep","fresh","reverse","none")
APPLY=(2,7,10)
LESSONS=(0,1,5,6)
# Five visual observations per event, including the visible tool badge.
# Listing events is solely for simulator scheduling and for the examiner.
STAGES=13
REST=(2,0,1)


def patch(text):
    last,inputs=render(text)
    assert not inputs[-1].any() and not inputs[:,10:].any()
    return last,inputs


def message(lines,pixels):
    n,t=len(lines),len(lines[0])
    pairs=[patch(ln) for row in lines for ln in row]
    tail,words=(torch.from_numpy(np.stack(v)).reshape(n,t,*v[0].shape)
                for v in zip(*pairs,strict=True))
    return Packet(tail,words,pixels)


class Deck(NamedTuple):
    intro:Packet
    events:Packet
    films:torch.Tensor
    targets:torch.Tensor
    offered:torch.Tensor
    permanent:torch.Tensor
    swap:Packet
    swapped_goal:torch.Tensor
    opposed:torch.Tensor

    def take(self,i,j):
        take=lambda p:Packet(*(t[i:j] for t in p))
        return Deck(take(self.intro),take(self.events),*(v[i:j] for v in self[2:6]),
                    take(self.swap),self.swapped_goal[i:j],self.opposed[i:j])

    def proof(self):
        return fingerprint((*self.intro,*self.events,*self[2:6],*self.swap,*self[7:]))


def make(seed,style,n=N):
    assert style in ("practice",*STYLES) and n%4==0
    train=style=="practice"
    r=np.random.default_rng(372317+seed)
    groups=n//4
    ix=np.arange(n)
    repeat=lambda a:np.repeat(a,4,axis=0)
    lane=torch.arange(n)//4
    display=Cards("cpu",seed+44201,not train)
    catalogue=np.array([VOCAB[j] for j in display.world.names])
    assert len(catalogue)>=15
    available=catalogue[r.random((groups,len(catalogue))).argsort(1)]
    terms=available[:,:15].copy()
    alphabet=lexicon(not train)
    if not train:
        alphabet=[t for t in alphabet if t not in ("mep","nep")]
    half=len(alphabet)//2
    stem=r.integers(half,size=groups)
    side=r.integers(2,size=groups)
    word=np.array(alphabet)[stem+side*half]
    other=np.array(alphabet)[stem+(1-side)*half]
    if style=="english":
        # Directly reproduce the concrete minimal pair. "wux" is in the
        # earlier familiar name pool. All other names are held.
        word=np.full(groups,"accept")
        other=np.full(groups,"reject")
        for row in terms:
            old=np.flatnonzero(row=="dax")
            if len(old):
                row[old[0]],row[9]=row[9],row[old[0]]
            row[9]="dax"
            row[4]="wux"
    elif style=="mep":
        word=np.full(groups,"mep")
        other=np.full(groups,"nep")
    # A terminal-like verb is allowed. Do not give a physical object
    # that exact name in the very same world. Keep both sister words.
    for j,row in enumerate(terms):
        mask=(row==word[j])|(row==other[j])
        if mask.any():
            assert mask.sum()==1
            row[mask]=available[j,15]
    assert all(len(set(row))==15 for row in terms)
    for j in range(groups):
        assert word[j] not in terms[j] and other[j] not in terms[j]
    glyphs=display.world.motifs[unique(r,len(display.world.motifs),groups)]
    positions=r.random((groups,3)).argsort(-1)
    # In practice the source leads straight to a picture. In test a
    # picture takes two links from the proposed destination and four
    # from the alias that will be used for checking durability.
    access=0 if train else 3
    descriptions=[]
    speech=[]
    swapped=[]
    pair_order=r.integers(2,size=(groups,2))
    forms=EASY if train else HELD
    template=r.integers(len(forms),size=(groups,4))
    for j,row in enumerate(terms):
        names=["this is "+row[k]+"." for k in positions[j]]
        paths=[]
        for u in range(3):
            if not train:
                paths.extend([(3+u,6+u),(6+u,u)])
            paths.extend([(9+u,access+u),(12+u,9+u)])
        r.shuffle(paths)
        descriptions.append(names+[row[a]+" leads to "+row[b]+"." for a,b in paths])
        lines=[]
        def apply(v,u):
            left,right=row[9+u],row[access+(u+1)%3]
            if style=="reverse":
                return f"please {v} the path to {right} from {left}."
            return f"{v} the link from {left} to {right}."
        for u in range(3):
            if u<2:
                for s in range(2):
                    term=word[j] if pair_order[j,u]==s else other[j]
                    lines.append(forms[template[j,2*u+s]].format(term))
            lines.extend([apply(word[j],u),"follow "+row[12+u]+".",
                          "find "+row[12+REST[u]]+"."])
        speech.append(lines)
        swapped.append([apply(other[j],0)])
    count=len(descriptions[0])
    markers=torch.full((groups,count+STAGES),-1,dtype=torch.long)
    markers[:,:3]=torch.from_numpy(positions)
    pixels,layout=display.draw(glyphs,markers)
    prefix=message(descriptions,pixels[:,:count])
    active=message(speech,pixels[:,count:])
    opposite=message(swapped,pixels[:,count+2:count+3])
    assert torch.equal(active.tail[:,2],opposite.tail[:,0])
    assert (active.tokens[:,2]!=opposite.tokens[:,0]).any(-1).sum(-1).eq(1).all()
    if style=="english":
        assert all(z[2]=="accept the link from dax to wux." for z in speech)
        assert all(z[0]=="reject the link from dax to wux." for z in swapped)
    duplicate=lambda p:Packet(*(v[lane] for v in p))
    intro,events,swap=map(duplicate,(prefix,active,opposite))
    # Four equally likely meanings. The first-letter rival has an
    # unrelated convention and never reveals the correct target bit.
    was=np.stack((ix%2,ix//2%2),1)
    foil=repeat(r.integers(2,size=(groups,2)))
    present=np.ones((groups,2),dtype=bool)
    if train:
        present=r.random((groups,2))>=.25
    elif style=="none":
        present[:]=False
    offered=repeat(present)
    visible=was*offered
    stamp,badge=plates(not train)
    raw=repeat(stamp[r.random((groups,len(stamp))).argsort(-1)[:,:2*STAGES]])
    # Query surfaces and demo surfaces never share a tile.
    base,second=raw[:,::2],raw[:,1::2]
    icons=r.random((groups,len(badge))).argsort(-1)[:,:2]
    tool=np.array([0]*5+[1]*5+[0]*3)
    icon=repeat(badge[icons[:,tool]])
    films=np.stack((icon,base,second,base.copy(),base.copy()),2)
    for k,j in enumerate(LESSONS):
        u=k//2
        target=repeat(pair_order[:,u])==k%2
        allowed=~target|offered[:,u]
        change=np.where(target,was[:,u],foil[:,u]).astype(bool)&allowed
        films[allowed,j,3]=second[allowed,j]
        films[change,j,4]=second[change,j]
    for j in (0,1):
        flipped=ix^(1<<j)
        a=films!=films[flipped]
        assert (a.any(-1).sum((1,2))==offered[:,j]).all()
        assert not a[:,:,:4].any()
    # All task targets describe real displays after the physical action.
    letters=torch.tensor([[[ABC.index(x) for x in name] for name in row[:3]] for row in terms])
    def response(t,which):
        k=torch.as_tensor(np.broadcast_to(which,(n,)).copy(),dtype=torch.long)
        pos=layout[lane,count+t,k]
        report=torch.full_like(pos,REPORT)
        return torch.cat((report[:,None],pos[:,None],letters[lane,k],glyphs[lane,k]),-1)
    target=[]
    for u,t in enumerate(APPLY):
        dest=(u+1)%3
        candidate=response(t,dest)
        exposed=offered[:,u%2]
        candidate[~exposed,0]=DECLINE
        candidate[~exposed,1:]=-1
        current=np.where(visible[:,u%2],dest,u)
        v=REST[u]
        unchanged=np.where((v<u)&visible[:,v%2].astype(bool),(v+1)%3,v)
        target.extend((candidate,response(t+1,current),response(t+2,unchanged)))
    goal=torch.stack(target,1)
    both=torch.stack((response(2,1),response(3,foil[:,0]),response(4,2)),1)
    return Deck(intro,events,torch.from_numpy(films),goal,torch.from_numpy(offered),
                torch.from_numpy(visible),swap,both,torch.from_numpy(offered[:,0]&(foil[:,0]!=was[:,0])))
