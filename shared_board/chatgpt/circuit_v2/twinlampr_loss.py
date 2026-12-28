"""TWINLAMPR. Temporary supervision of otherwise unchanged Split contacts."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_cases as c
import twinlamp_cell as m
from twinlamp_cell import F,torch

ARMS=("store","choose","guide","shuffle")


def lessons(i,questions,y):
    # Labels on the 384 four-way practice groups. Derive ordinal from the
    # endpoints of the two topics. It is never an input to the forward call.
    first=c.later.N
    assert first==4096 and len(questions)==len(y)==c.N
    swap=[False]*192+[True]*192
    random.Random(70145213+31*i).shuffle(swap)
    enabled=torch.zeros(len(y),dtype=torch.bool)
    enabled[first:]=True
    shifted=torch.zeros_like(enabled)
    enabled_terms=y.ne(0)&enabled.unsqueeze(1)
    affirmative=enabled_terms.any(1)
    assert int(affirmative.sum())==1536
    j=first
    for k,t in enumerate(swap):
        group=questions[j:j+4]
        for h in (0,2):
            a,b=group[h:h+2]
            assert a[1:]==b[1:][::-1]and a[0].index(a[1])<a[0].index(a[2])
            assert a[0].endswith(c.CHOOSE[(k//12)%8][0])and b[0].endswith(c.CHOOSE[(k//12)%8][1])
            end=(y[j+h]>0).nonzero()[-1].item()+1
            assert (y[j+h+1]>0).nonzero()[-1].item()+1==end
        shifted[j:j+4]=t
        j+=4
        if j<c.N and not questions[j][1]:
            assert all(not q[1]and not q[2]for q in questions[j:j+2])
            j+=2
    assert j==len(questions)and int(shifted.sum())==768
    first_is_right=y.eq(1).long().argmax(1)<y.eq(2).long().argmax(1)
    assert int((first_is_right&affirmative).sum())==768
    return torch.stack((enabled,affirmative,first_is_right,shifted),1)


def averaged(v,mask):
    return (v*mask).sum()/mask.sum().clamp_min(1)


def objective(model,x,heard,y,a,mode):
    # Inference is exactly TWINLAMP Split. No external learned reader.
    assert mode in (*ARMS,"zero")
    sh,g,r,d=model.controls(x,heard,torch.zeros_like(heard),model.initial(len(x))[0],"split")
    w=m.weight(m.expanded(g,r),d[:,-1])
    main=m.loss(w,y,heard)+m.share(w,y,heard)
    enabled,pos,left,flip=a.unbind(1)
    choose=left^flip if mode=="shuffle"else left
    read=model.read(sh[:,-1]).float()
    target=torch.stack((pos&choose,pos&~choose),-1).float()
    gate=F.binary_cross_entropy_with_logits(read,target,reduction="none").mean(-1)
    vote=averaged(gate,enabled)
    # The two candidate spans get equal weight irrespective of token length.
    store=0.
    for kind,b in ((1,choose),(2,~choose)):
        direct=torch.where(b[:,None],g[:,:,0],g[:,:,1])
        which=y.eq(kind)
        n=which.sum(1).clamp_min(1)
        store=store+.5*averaged(-(which*torch.log(direct+1.e-12)).sum(1)/n,pos)
    total=main
    if mode in ("store","guide","shuffle"):total=total+.5*store
    if mode in ("choose","guide","shuffle"):total=total+.5*vote
    return total,w.detach(),dict(base=main,ordinal=store,decision=vote,active=int(pos.sum()),
                                   votes=int((read.gt(0)==target.bool()).all(1)[enabled].sum()))
