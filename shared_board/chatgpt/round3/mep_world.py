"""R3MEP. A small visual editor. Hidden rules occur only in the simulator.

There are two tapestries in an editor, original and alternative. One
button previews the alternative until release, the other retains it.
A volunteer teaches words by making the visible change on other shapes.
"""
from functools import lru_cache
import hashlib
import re
from pathlib import Path
import sys
from typing import NamedTuple
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

CHARS,WORDS=10,9
PER_TOOL=8
AT=(8,17,18)
DURATIONS=(0,1,2,4)
ROWS=16
LENGTH=19
SIDE=8
PRACTICE=4096
SALT=(276977,834497)
PAIRS=128
TEST=4*PAIRS
KIND=("familiar","fixed","new","order","away")
# Every token is read as an ordered array. Format positions are teacher-only.
EASY=("{} this shape.","Please {} it.","{} the tile now.","Can you {} the mark?",
      "For this shape {}.","Try to {} the tile.","Now {} this.","Here {} the mark.",
      "On this tile please {}.","Use {} on the shape.","Could you {} it?",
      "I want you to {} this.","{} the mark on this tile.","Please try to {} it.",
      "On the mark use {} now.","For this tile {} the shape.")
HELD=("Please {} the shape on this tile.","This time {} the mark.",
      "I want you to {} the tile now.","Please use {} here.","On this shape can you {}?",
      "Try to {} the mark on it.","Could you {} this shape now?","{} this mark for me.",
      "Here please {} the mark.","The shape on this tile please {}.",
      "Now try to {} it.","On the tile use {}.","{} the shape for me now.",
      "Would you {} this tile?","For the shape try {} now.","{} it this time please.")
assert not set(EASY)&set(HELD)
ACTIONS=("wait","preview","commit")


def checksum(*parts):
    h=hashlib.blake2b(digest_size=16)
    for v in parts:
        h.update(str((tuple(v.shape),v.dtype)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def glyphs(text):
    words=re.findall("[a-z]+",text.lower())
    assert len(words)<=WORDS and 0<max(map(len,words))<=CHARS
    a=np.zeros((WORDS,CHARS),np.uint8)
    for i,x in enumerate(words):
        a[i,:len(x)]=[ord(c)-96 for c in x]
    return a


def lexicon(held):
    # Each target has another word differing only in the first letter.
    # Both the long and short parts of the word remain available.
    starts="mn" if held else "df"
    tails=("ep","il","at","uk","am","ig","os","ut")
    if held:
        tails=(*tails,*(x+y for x in tails for y in tails))
    else:
        tails=tuple(x+y for x in tails for y in ("o","e"))
    forms=[p+t for p in starts for t in tails]
    assert len(set(forms))==len(forms)
    forbidden=set(re.findall("[a-z]+"," ".join(EASY+HELD).lower()))
    assert not set(forms)&forbidden
    return forms


@lru_cache(maxsize=2)
def plates(held):
    # Practice stamps have 7..13 lit pixels, tests 18..25. A base and an
    # alternate tile differ. Tool badges always have the same total light.
    r=np.random.default_rng(801833+int(held))
    n=320
    count=r.integers(18,26,n) if held else r.integers(7,14,n)
    a=r.random((n,64)).argsort(-1)<count[:,None]
    if held:
        # New straight-edged designs rather than the sparse practice marks.
        seen=set()
        for k in range(n):
            while True:
                x,y=np.indices((8,8))
                centre=r.uniform(1.5,5.5,2)
                theta=r.uniform(-np.pi,np.pi)
                u=np.abs((x-centre[0])*np.cos(theta)+(y-centre[1])*np.sin(theta))
                v=np.abs((x-centre[0])*np.sin(theta)-(y-centre[1])*np.cos(theta))
                d=(u/r.uniform(.6,1.6)+v) if k%2 else np.maximum(u/r.uniform(.6,1.6),v)
                shape=(d.flatten().argsort().argsort()<count[k])
                if shape.tobytes() not in seen:
                    seen.add(shape.tobytes())
                    a[k]=shape
                    break
    assert np.unique(a,axis=0).shape[0]==n
    badge=r.random((32,64)).argsort(-1)<24
    assert (badge.sum(-1)==24).all()
    return a.astype(np.uint8),badge.astype(np.uint8)


def basis():
    # No outcomes, labels or test images. Fit an orthonormal 12-coordinate
    # target encoder on the 320 practice stamp rasters, then freeze it.
    x=plates(False)[0].astype(np.float64)
    m=x.mean(0,keepdims=True)
    _,_,v=np.linalg.svd(x-m,full_matrices=False)
    v=v[:12]
    v*=np.sign(v[np.arange(len(v)),np.abs(v).argmax(1)])[:,None]
    return torch.tensor(m,dtype=torch.float32),torch.tensor(v.T,dtype=torch.float32)


class World(NamedTuple):
    text:torch.Tensor
    frames:torch.Tensor
    goal:torch.Tensor
    facts:torch.Tensor
    length:torch.Tensor

    def take(self,idx):
        return World(*(v.index_select(0,idx) for v in self))


def sequence(seed,n=PRACTICE,style="practice",variable=True,shots=None,sham=False,witness=False):
    assert n%4==0 and style in ("practice",*KIND)
    train=style=="practice"
    if train:
        assert shots is None and not sham
    else:
        assert shots in DURATIONS
    fresh=style in ("new","away")
    new_order=style in ("order","away")
    r=np.random.default_rng(931211+seed)
    groups=n//4
    def draw(size,*tail):
        return np.repeat(r.integers(size,size=(groups,*tail)),4,0)
    # Four matched histories. The response in A and B is independent.
    i=np.arange(n)
    response=np.stack((i%2,i//2%2),1)
    other=draw(2,2)
    hidden=draw(2,2)
    count=draw(8)
    count=np.where(count==0,0,np.where(count>4,2,1)) if train else np.full(n,shots)
    vocabulary=lexicon(fresh)
    half=len(vocabulary)//2
    # There are 16 stems with two possible initial letters. In fixed
    # practice each of the 32 spellings has a stable meaning on each of
    # two visible sets of tools. The two words sharing a stem span all
    # 16 possible combinations of rules. Either may be the requested word.
    # Vary only the spellings tied to the same frames in variable practice.
    target_side=draw(2)
    fixed=(style=="fixed")
    mapping=r.random((groups,4)).argsort(1).flatten()
    prior=i%4
    if train and variable:
        prior=mapping
    foil_rule=other[:,0]+2*other[:,1]
    stem=np.where(target_side==0,prior+4*foil_rule,4*prior+foil_rule)
    if not train and not fixed:
        stem=draw(half)
    word=stem+target_side*half
    foil=stem+(1-target_side)*half
    assert not np.any(word==foil)
    if fixed or (train and not variable):
        outcome=lambda v:np.where(v<half,v%4,(v%half)//4)
        assert (outcome(word)==i%4).all() and (outcome(foil)==foil_rule).all()
    inventory=HELD if new_order else EASY
    names=np.array([[glyphs(f.format(v)) for f in inventory] for v in vocabulary])
    lines=np.zeros((n,LENGTH,WORDS,CHARS),np.uint8)
    frames=np.zeros((n,LENGTH,5,64),np.uint8)
    stamps,badges=plates(not train)
    if not train and style in ("fixed","familiar","order"):
        badges=plates(False)[1]
    icons=draw(16,2)+np.array([0,16])
    if style=="away":
        # The visible tool can be drawn from the other icon set. The
        # physical badge still identifies it. No group index is supplied.
        icons=np.where(draw(2,1).astype(bool),icons[:,::-1],icons)
    # The same observed objects and candidate possibilities in all four arms.
    # All demonstration operands and requested operands are distinct.
    motifs=np.repeat(r.random((groups,len(stamps))).argsort(-1)[:,:2*LENGTH],4,0)
    base=stamps[motifs[:,::2]]
    swap=stamps[motifs[:,1::2]]
    frames[:,:,1],frames[:,:,2]=base,swap
    frames[:,:,3]=frames[:,:,4]=base
    for tool in (0,1):
        first=tool*9
        for k in range(4):
            flip=draw(2)
            for t in range(2):
                j=first+2*k+t
                actual=flip==t
                text=np.where(actual,word,foil)
                lines[:,j]=names[text,draw(len(inventory))]
                settled=np.where(actual,(hidden if sham else response)[:,tool],other[:,tool])
                frames[:,j,0]=badges[icons[:,tool]]
                offered=(k<count)
                frames[:,j,3]=np.where(offered[:,None],swap[:,j],base[:,j])
                frames[:,j,4]=np.where((offered&(settled==1))[:,None],swap[:,j],base[:,j])
    for j,tool in zip(AT,(0,1,0)):
        lines[:,j]=names[word,draw(len(inventory))]
        frames[:,j,0]=badges[icons[:,tool]]
    facts=response[:,[0,1,0]]+1
    goal=np.where(count[:,None]>0,facts,0)
    if not train and not fixed:
        assert (lines==lines[i//4*4]).all()
        assert (frames[:,:,:4]==frames[i//4*4,:,:4]).all()
        assert (frames[:,AT]==frames[i//4*4][:,AT]).all()
        assert (facts[i^1,0]!=facts[:,0]).all() and (facts[i^1,1]==facts[:,1]).all()
        if not shots or sham:
            assert (frames==frames[i//4*4]).all()
    world=World(*(torch.from_numpy(np.ascontiguousarray(v)) for v in (lines,frames,goal,facts,count)))
    if witness:
        # Measurement-only probe. It is never a feature of the learner.
        assert not train
        extra=names[foil,draw(len(inventory))]
        target=np.array([glyphs(vocabulary[j])[0] for j in word])
        truth=np.where(count>0,1+other[:,0],0)
        return world,torch.from_numpy(extra),torch.from_numpy(truth),torch.from_numpy(target)
    return world


def consequences(query,meaning):
    # Simulator only. Replay each of three available choices on the same
    # original tile. The demonstrator then toggles the tile once according
    # to the private convention. The model never observes these result frames.
    old=query[...,1,:].float()
    new=query[...,2,:].float()
    shown=torch.stack((old,new,new),-2)
    final=torch.stack((old,old,new),-2)
    toggled=torch.stack((new,new,old),-2)
    follow=torch.where((meaning==2)[...,None,None],toggled,final)
    outcome=torch.stack((shown,final,follow),-2)
    attempt=torch.where((meaning!=0)[...,None],new,old)
    finish=torch.where((meaning==2)[...,None],new,old)
    immediate=shown.eq(attempt[...,None,:]).all(-1)
    delayed=final.eq(finish[...,None,:]).all(-1)
    damage=(final!=old[...,None,:]).any(-1)&~delayed
    # Score actual visible end states, including an unwanted lasting change.
    utility=immediate.float()+delayed.float()-2.*damage
    return outcome,immediate,delayed,utility


def check():
    assert not set(lexicon(False))&set(lexicon(True))
    assert all(not set(map(tuple,plates(False)[i]))&set(map(tuple,plates(True)[i])) for i in (0,1))
    a,b=[sequence(9,64,variable=v) for v in (False,True)]
    assert all(torch.equal(x,y) for x,y in zip(a[1:],b[1:]))
    assert not torch.equal(a.text,b.text)
    for name in KIND:
        w=sequence(11,32,name,shots=1)
        outcomes,h,d,u=consequences(w.frames[:,AT],w.goal)
        assert torch.equal((h&d).long().argmax(-1),w.goal)
        assert (h&d).sum(-1).eq(1).all() and u.argmax(-1).eq(w.goal).all()
    print("Splits, matched frames and intervention outcomes checked.")


if __name__=="__main__":
    check()
