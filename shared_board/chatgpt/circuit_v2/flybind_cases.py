"""FLYBIND. All held account orders, positions and pause counts generated before scoring."""
import random
from functools import lru_cache
from flytaler_cases import pairs
from flyvault_cases import PAIRS,HOLD,build

OLD=("fresh","broken")
NEW=("familiar","standard","spaced","long","hidden")
PANELS=OLD+NEW
NAMES="abcdef"
WORDS=("bag","coat")


@lru_cache(None)
def paired():
    r=random.Random(7193753)
    seen={p for pair in pairs()for p in pair}|{p for a in build(12) for p in a[:2]}
    groups=[]
    for j in range(32):
        u=list(range(11))
        r.shuffle(u)
        front=tuple(r.randrange(15)+15*(n<5)for n in u)
        k=HOLD[j%3]
        a,b=front+(k,),front+(k+15,)
        assert a not in seen and b not in seen
        seen.update((a,b))
        groups.append((a,b))
    return tuple(groups)


def histories(panel):
    assert panel in PANELS
    return tuple(pairs())if panel in OLD else paired()


def target(pair,which):
    # One 12-character vector after each sentence and one more after the question.
    v=[list(range(6))for _ in range(2)]
    txt=lambda:"".join(NAMES[j]for row in v for j in row)
    rows=[txt()]
    for trades in zip(*pair,strict=True):
        for j,z in enumerate(trades):
            if z//15!=WORDS.index(which):continue
            a,b=PAIRS[z%15]
            v[j]=[a if k==b else b if k==a else k for k in v[j]]
        rows.append(txt())
    rows.append(rows[-1])
    assert sum(a!=b for a,b in zip(rows[-1][:6],rows[-1][6:]))==2
    return "".join(rows)


def clock(panel,j,k,n):
    # A shared schedule across each history pair, including all six starting people.
    count={"spaced":5,"long":9,"hidden":5}.get(panel,0)
    rng=random.Random(73119703+137*j+k)
    bins=[0]*n
    for _ in range(count):bins[rng.randrange(1,n)]+=1
    return bins


def block(panel,j):
    import torch
    import flytale_cases as g
    import flytaler_cases as prior
    if panel in OLD:
        from itertools import islice
        return next(islice(prior.blocks(panel),j,j+1))
    pairs=histories(panel)
    assert 0<=j<4
    paths=[path for pair in pairs[8*j:8*j+8]for path in pair for _ in range(6)]
    turns=[j*8+b//12 for b in range(96)]
    simple=panel=="familiar"
    original=g.arrange(list(range(6))*16,paths,"familiar"if simple else "combined",turns)
    x,r,y,_,dots=original
    word=g.W
    columns=[]
    marks=[]
    for b in range(96):
        seen=x[:,b].tolist()
        if panel=="hidden":
            a=b-b%12+b%6
            seen[int(dots[-2,b])+1:]=x[int(dots[-2,b])+1:,a].tolist()
        out=[]
        idx=[]
        begin=0
        for k,stop in enumerate(dots[:,b].tolist()+[len(seen)-2]):
            part=seen[begin:stop+1]
            if not simple and 1<=k<=12 and (turns[b]+k)%2:
                assert part[-6]==word["kept"]and part[-3]==word["swapped"]
                part[-6:-1]=part[-3:-1]+[word["but"]]+part[-6:-4]
            for v,count in zip(part,clock(panel,turns[b],k,len(part)),strict=True):
                out.extend([0]*count)
                out.append(v)
            if k<=12:idx.append(len(out)-1)
            begin=stop+1
        columns.append(out+[0])
        marks.append(idx)
    x=torch.tensor(columns).T.contiguous()
    idx=torch.tensor(marks).T.contiguous()
    u=torch.arange(96)
    assert (x[idx,u]==word["."]).all()and (x[-2]==word["?"]).all()
    twin=x.view(len(x),8,2,6)
    assert ((twin[:,:,0]!=twin[:,:,1]).sum(0)==(0 if panel=="hidden"else 1 if simple else 2)).all()
    if not simple:assert torch.equal(twin[:,:,0].sort(0).values,twin[:,:,1].sort(0).values)
    w=r.new_zeros((len(x),96,16))
    w[:,:,15]=1
    w[idx,u]=r[dots,u]
    end=idx.clone()
    end[-1]=len(x)-1
    return x,w,y,end,idx


def blocks(panel):
    if panel in OLD:
        import flytaler_cases
        yield from flytaler_cases.blocks(panel)
    else:
        for j in range(4):yield block(panel,j)


def checks():
    import torch
    for n in ("fresh","standard"):
        for pair in histories(n):
            for w in WORDS:assert len(target(pair,w))==168
    for j in range(4):
        ref=block("standard",j)
        for n in ("familiar","spaced","long","hidden"):
            q=block(n,j)
            assert torch.equal(ref[2],q[2])
            count=14*{"spaced":5,"hidden":5,"long":9}.get(n,0)+1
            assert ((q[0]==0).sum(0)==count).all()
            if n in ("spaced","long"):
                for x,z in zip(ref[0].T,q[0].T,strict=True):assert torch.equal(x[x!=0],z[z!=0])
    return True
