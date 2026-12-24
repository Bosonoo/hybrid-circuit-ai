"""FLYTALER. Exact old number and timing of supervised events, new practice stream."""
import random
from flyvault_cases import PAIRS,HOLD,build

ARMS=("plain","order","gaps","joint")
FRESH=("fresh","blind","broken","hidden")
PANEL=("familiar","contrast","reword","combined","pause","far","opposite","canonical")+FRESH


def pairs():
    r=random.Random(3294281)
    used={p for row in build(12) for p in row[:2]}
    held=[]
    for j in range(24):
        v=list(range(11))
        r.shuffle(v)
        prefix=tuple(r.randrange(15)+15*(v[k]<4)for k in range(11))
        last=HOLD[j%3]
        a,b=prefix+(last,),prefix+(last+15,)
        assert a not in used and b not in used
        used.update((a,b))
        held.append((a,b))
    return held


def reverse_clause(words,w,join):
    out=words.copy()
    assert words[-4]==w["but"]and words[-3]==w["kept"]
    out[-6:-1]=words[-3:-1]+[w[join]]+words[-6:-4]
    return out


def batch(i,j,arm):
    import torch
    import flytale_cases as old
    assert arm in ARMS
    x,y=old.batch(i,j)
    orig=x.clone()
    w=old.W
    ro=random.Random(372511+i*104729+j)
    rg=random.Random(822311+i*104729+j)
    changes=moves=inside=0
    for col in range(x.shape[1]):
        stream=x[:,col].tolist()
        first=0
        for k,v in enumerate(stream):
            if v not in (w["."],w["?"]):continue
            n=next(t for t in range(first,k+1)if stream[t])-first
            words=stream[first+n:k+1]
            assert 0<=n<=2 and 0 not in words
            if len(words)==9:
                switch=ro.randrange(2)
                if switch and arm in ("order","joint"):
                    words=reverse_clause(words,w,"and")
                    changes+=1
            where=sorted([rg.randrange(1,len(words))for _ in range(n)],reverse=True)
            inside+=n
            if arm in ("gaps","joint"):
                for pos in where:words.insert(pos,0)
                moves+=n
            else:words=[0]*n+words
            assert len(words)==k+1-first
            stream[first:k+1]=words
            first=k+1
        assert first and not any(stream[first:])
        x[:,col]=torch.tensor(stream)
    assert torch.equal((orig==0).sum(0),(x==0).sum(0))
    for stop in (w["."],w["?"]):assert torch.equal(x==stop,orig==stop)
    if arm=="plain":assert torch.equal(orig,x)
    return x,y,orig,(changes,moves,inside)


def blocks(panel):
    import torch
    import flytale_cases as old
    w=old.W
    assert panel in PANEL
    if panel in old.PANELS:
        yield from old.blocks(panel)
        return
    blind=panel in ("blind","hidden")
    delay=panel in ("broken","hidden")
    for k in range(0,24,4):
        paths=[p for pair in pairs()[k:k+4]for p in pair for _ in range(6)]
        turns=[k+j//12 for j in range(48)]
        oldx,oldy,y,_,dots=old.arrange(list(range(6))*8,paths,"combined",turns)
        columns=[]
        marks=[]
        for b in range(48):
            s=oldx[:,b].tolist()
            if blind:
                col=b-b%12+b%6
                u=int(dots[-2,b]+1)
                s[u:]=oldx[u:,col].tolist()
            first=0
            stream=[]
            new=[]
            for j,stop in enumerate(dots[:,b].tolist()+[len(s)-2]):
                words=s[first:stop+1]
                # The source carries "kept ... but swapped ...".
                if 1<=j<=12 and (j+turns[b])%2:
                    assert words[-6]==w["kept"] and words[-3]==w["swapped"]
                    words[-6:-1]=words[-3:-1]+[w["but"]]+words[-6:-4]
                if delay:
                    for pos in ([3,2,2,2,1]if j==13 else [6,5,5,5,2]):words.insert(pos,0)
                stream.extend(words)
                if j<=12:new.append(len(stream)-1)
                first=stop+1
            columns.append(stream+[0])
            marks.append(new)
        x=torch.tensor(columns).T.contiguous()
        z=torch.tensor(marks).T.contiguous()
        idx=torch.arange(48)
        assert (x[z,idx]==w["."]).all()and (x[-2]==w["?"]).all()
        paired=x.view(len(x),4,2,6)
        assert ((paired[:,:,0]!=paired[:,:,1]).sum(0)==(0 if blind else 2)).all()
        assert torch.equal(paired[:,:,0].sort(0).values,paired[:,:,1].sort(0).values)
        want=oldy.new_zeros((len(x),48,16))
        want[:,:,15]=1
        want[z,idx]=oldy[dots,idx]
        ends=z.clone()
        ends[-1]=len(x)-1
        yield x,want,y,ends,z
