"""R3ROLER. Release outcomes can vary independently of the original verb."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from role_world import (make_words,scene,text,name,replace,proof)

SALTS=(619639,589219)
N=96
LESSONS=("clear","double","same","free","shared")
STYLES=("before","reverse","end","gap","bridge","middle")
CHECK=("before","reverse","end","gap","bridge")
RANDOM=("free","shared")


def independent(n,salt):
    # Balance the four new binary lesson pairs between groups. Every
    # one of them is crossed with all four old A and B histories.
    assert n%16==0
    g=torch.Generator().manual_seed(salt+70927)
    key=torch.randperm(n//4,generator=g)%4
    return torch.stack((key%2,key//2),1).repeat_interleave(4,dim=0).bool()


def make(d,lesson,salt):
    sub={"free":"double","shared":"same"}.get(lesson,lesson)
    lessons,film,requests=make_words(d,sub)
    w=d.w
    if lesson in RANDOM:
        flag=independent(len(w.targets),salt)
        film[:,:,4]=torch.where(flag[:,:,None],film[:,:,3],film[:,:,1])
    left=[]
    middle=[]
    for sent in w.events.tokens[:,10].tolist():
        v,x,y=(name(sent[q]) for q in (0,4,6))
        if sub=="same":
            v=y
        left.append(f"from the first {x} to that other {y} {v}.")
        middle.append(f"from the {x} please {v} this link to {y}.")
    requests.update(bridge=text(left),middle=text(middle))
    return lessons,film,requests


def donor(w,lesson,salt):
    t=torch.arange(len(w.targets))
    if lesson=="shared":
        flip=w.permanent[:,0].bool()^independent(len(t),salt)[:,1]
        return t^flip.long()
    return t^int(lesson=="same")
