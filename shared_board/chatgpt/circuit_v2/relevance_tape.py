"""RELEVANCE. Once-only practice packing from a frozen printed history."""
from collections import Counter
import torch
from relevance_cell import VISIBLE
from relevance_cases import MODES,MAIN
from notepad_train import proof
from notepad_cases import HISTORY
from notepad_course import lessons,codes
from consult_cell import join_recent,strength


def contact(port,row):
    text=row[0]
    return list(port.encode(codes(text))) if text else [0]


def messages(port,course):
    ids=[[contact(port,r) for r in q] for q in course]
    width=max(len(r) for h in ids for r in h)
    tensor=torch.zeros(len(ids),HISTORY,width,dtype=torch.long)
    for i,rows in enumerate(ids):
        for j,v in enumerate(rows):
            tensor[i,j,:len(v)]=torch.tensor(v)
    return tensor


def marks(region,tape,j):
    # Only compute pre-existing signed read signals. All correct strings
    # are targets for the teacher after the corresponding observation.
    ids=torch.arange(j,min(j+64,len(tape.kind)))
    pulse,tag,active,act,word=tape.take(ids)
    n,span=active.shape
    x=region.layers(pulse,tag.flatten(0,1))
    current,retained,offered=(z.reshape(n,span,*z.shape[1:]) for z in x)
    s=region.rest(n)
    signals=[]
    actions=[]
    labels=act.clone()
    labels[~active]=-1
    guide={}
    for t in range(span):
        # Controlled erasure is a training intervention on the bank
        # before the question. There is no accompanying flag in the input.
        erase=(ids<MAIN)&(ids%len(MODES)==MODES.index("erased"))&(t==2)
        s=s._replace(bank=torch.where(erase[:,None,None],0.,s.bank))
        old,s=region.update(current[:,t],retained[:,t],offered[:,t],tag[:,t],s)
        feature=join_recent(s,tag[:,t],strength(s.read))
        signals.append(feature)
        actions.append(old)
        if t not in (2,3):
            continue
        relevant=(ids<MAIN)&((ids%len(MODES)<=1) if t==2 else (ids%len(MODES)==2))
        if not relevant.any():
            continue
        assert (act[relevant,t]==3).all() and (act[relevant,t+1]==1).all()
        wanted=word[:,1]
        assert (wanted[relevant,0]>0).all()
        consistent=(s.read*region.alphabet[wanted]>0).all(-1)
        clean=((wanted==0)|consistent).all(-1)&(s.speech>=0)
        direct=relevant&clean
        labels[direct,t]=1
        labels[direct,t+1]=-1
        for idx in torch.where(relevant)[0].tolist():
            guide[int(ids[idx])]=int(clean[idx])
    return torch.stack(actions,1),torch.stack(signals,1),labels,guide


@torch.no_grad()
def pack(actor,bank,course):
    tape,receipt=lessons(actor,bank,course)
    ids=messages(actor.port,course)
    n=len(course)
    features=torch.zeros(n,HISTORY,VISIBLE)
    old=torch.zeros(n,HISTORY,4)
    label=torch.full((n,HISTORY),-1,dtype=torch.long)
    routes=Counter()
    for j in range(0,n,64):
        y,x,truth,extra=marks(actor.net.region,tape,j)
        size,turns=truth.shape
        old[j:j+size,:turns]=y
        features[j:j+size,:turns]=x
        label[j:j+size,:turns]=truth
        for a,b in extra.items():
            routes[MODES[a%len(MODES)]+("_direct" if b else "_look")]+=1
    assert sum(routes.values())==MAIN//2
    assert torch.isfinite(features).all() and torch.isfinite(old).all()
    present=label>=0
    # Nothing contributes loss beyond the end of a demonstration.
    assert not ((~present[:,:-1])&present[:,1:]).any()
    records=(old,features,ids,label)
    measured=dict(practice=receipt,spec=[proof(t) for t in records],
                  labels=int(present.sum()),routes=dict(routes),width=ids.shape[-1])
    return records,measured
